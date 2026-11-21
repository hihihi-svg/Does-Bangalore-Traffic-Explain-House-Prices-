"""
Standalone Real Estate Valuation & Uncertainty Inference CLI
=============================================================
Project: Does Bangalore Traffic Explain House Prices?
Model: Hybrid Gaussian Dual Adjacency Graph Neural Network (GDAG-GNN)
Checkpoint: models/gdag_hybrid_housing_model_corrected.pt

Key Characteristics:
- 100% self-contained from the serialized checkpoint bundle (zero CSV dependencies).
- Exact target inversion: y = ln(Price_in_Lakhs) -> Price_INR = exp(y) * 100,000.
- 90% Split Conformal Prediction Interval: [exp(y - q_hat), exp(y + q_hat)] * 100,000.
- Strict input validation: raises explicit errors for unknown localities or invalid dimensions.
- Displays valuation, lower/upper bounds, and interval width in both Lakhs and INR.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import math
import numpy as np
import torch
from rapidfuzz import process, fuzz

from src.models import HybridGDAGHousingModel

DEFAULT_CHECKPOINT_PATH = "models/gdag_hybrid_housing_model_corrected.pt"

class StandaloneHousingPredictor:
    """
    Inference engine operating strictly from the serialized checkpoint bundle.
    Contains model weights, architecture config, feature scalers, locality commute vectors,
    node feature matrices, graph adjacency tensors, and the conformal calibration threshold.
    """
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT_PATH, device="cpu"):
        self.device = device
        self.checkpoint_path = checkpoint_path
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint bundle not found at {checkpoint_path}. Run training pipeline first.")
            
        self.ckpt = torch.load(checkpoint_path, weights_only=False)
        
        # Verify required keys in checkpoint
        required_keys = [
            "model_state_dict", "architecture_config", "tabular_features",
            "tabular_continuous", "area_dummy_cols", "commute_features",
            "gnn_node_features", "tab_standardizers", "commute_standardizers",
            "node_mean", "node_std", "norm_dam", "locality_id_map",
            "q_hat_conformal", "locality_commute_table", "canonical_locality_names",
            "node_features_raw"
        ]
        for k in required_keys:
            if k not in self.ckpt:
                raise KeyError(f"Missing essential artifact in checkpoint bundle: '{k}'")
                
        # Reconstruct model architecture
        self.model = HybridGDAGHousingModel(**self.ckpt["architecture_config"])
        self.model.load_state_dict(self.ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        
        # Pre-process graph node tensor & normalized adjacency
        node_raw = self.ckpt["node_features_raw"]
        node_mean = self.ckpt["node_mean"]
        node_std = self.ckpt["node_std"]
        node_norm = (node_raw - node_mean) / node_std
        self.node_tensor = torch.tensor(node_norm, dtype=torch.float32).to(self.device)
        self.norm_dam_tensor = torch.tensor(self.ckpt["norm_dam"], dtype=torch.float32).to(self.device)
        
        self.canonical_names = self.ckpt["canonical_locality_names"]
        self.commute_table = self.ckpt["locality_commute_table"]
        self.q_hat = float(self.ckpt["q_hat_conformal"])
        
    def resolve_locality(self, query_str: str):
        """
        Resolves query string to canonical Bangalore locality.
        Never substitutes arbitrary localities: raises ValueError if no match >= 70% confidence.
        """
        if not query_str or not isinstance(query_str, str) or not query_str.strip():
            raise ValueError("Locality name cannot be empty.")
            
        clean_query = query_str.strip()
        
        # Exact match check
        for can in self.canonical_names:
            if can.lower() == clean_query.lower():
                return can, 100.0
                
        # Fuzzy match using token_sort_ratio
        match = process.extractOne(
            clean_query,
            self.canonical_names,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=70.0
        )
        if match:
            return match[0], float(match[1])
            
        # Partial ratio fallback
        match_partial = process.extractOne(
            clean_query,
            self.canonical_names,
            scorer=fuzz.partial_ratio,
            score_cutoff=80.0
        )
        if match_partial:
            return match_partial[0], float(match_partial[1])
            
        # Top 3 closest suggestions for error message
        top3 = process.extract(clean_query, self.canonical_names, limit=3)
        suggestions = [f"'{t[0]}' ({t[1]:.0f}% match)" for t in top3 if t[1] > 40]
        sugg_text = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise ValueError(f"Unknown locality: '{query_str}'. Locality not found in Bangalore canonical network.{sugg_text}")

    def predict(
        self,
        bhk: int,
        total_sqft: float,
        locality: str,
        bath: int = None,
        balcony: int = 1,
        is_ready_to_move: int = 1,
        area_type: str = "Super built-up  Area"
    ):
        """
        Executes property valuation inference with exact conformal prediction intervals.
        """
        # 1. Input Dimension Validation
        if bhk is None or bhk <= 0 or bhk > 12:
            raise ValueError(f"Invalid BHK: {bhk}. Must be a positive integer between 1 and 12.")
        if total_sqft is None or total_sqft < 150.0 or total_sqft > 30000.0:
            raise ValueError(f"Invalid square footage: {total_sqft}. Must be between 150 and 30,000 sqft.")
            
        if bath is None:
            bath = max(1, bhk)
        elif bath <= 0 or bath > bhk + 4:
            raise ValueError(f"Invalid bathroom count: {bath} for a {bhk} BHK property.")
            
        valid_area_types = ["Super built-up  Area", "Built-up  Area", "Plot  Area", "Carpet Area"]
        if area_type not in valid_area_types:
            raise ValueError(f"Invalid area_type: '{area_type}'. Must be one of {valid_area_types}.")

        # 2. Locality Resolution & Commute Features Extraction
        matched_loc, match_score = self.resolve_locality(locality)
        loc_info = self.commute_table[matched_loc]
        loc_id = loc_info["locality_id"]
        commute_dict = loc_info["commute_features"]
        meta_dict = loc_info["metadata"]
        
        # 3. Tabular Features Standardization (using training parameters)
        tab_scalers = self.ckpt["tab_standardizers"]
        raw_tab_vals = {
            'bhk': float(bhk),
            'total_sqft_cleaned': float(total_sqft),
            'bath_cleaned': float(bath),
            'balcony_cleaned': float(balcony),
            'is_ready_to_move': float(is_ready_to_move)
        }
        norm_tab = []
        for col in self.ckpt["tabular_continuous"]:
            m, s = tab_scalers[col]
            norm_tab.append((raw_tab_vals[col] - m) / s)
            
        # One-hot area dummies
        for col in self.ckpt["area_dummy_cols"]:
            cat_name = col.replace("area_", "")
            norm_tab.append(1.0 if area_type == cat_name else 0.0)
            
        bx_tab = torch.tensor(np.array(norm_tab, dtype=np.float32).reshape(1, -1)).to(self.device)
        
        # 4. Commute Features Standardization (using training parameters)
        comm_scalers = self.ckpt["commute_standardizers"]
        norm_comm = []
        for col in self.ckpt["commute_features"]:
            raw_c = commute_dict[col]
            m, s = comm_scalers[col]
            norm_comm.append((raw_c - m) / s)
            
        bx_comm = torch.tensor(np.array(norm_comm, dtype=np.float32).reshape(1, -1)).to(self.device)
        b_loc = torch.tensor([loc_id], dtype=torch.long).to(self.device)
        
        # 5. Model Inference (Point Prediction & MC Uncertainty)
        with torch.no_grad():
            mu_point, logvar_point = self.model(bx_tab, bx_comm, b_loc, self.node_tensor, self.norm_dam_tensor)
            mu_val = float(mu_point.item())
            aleatoric_std = float(torch.exp(0.5 * logvar_point).item())
            
        # MC Dropout for epistemic uncertainty
        mc_mu, total_std, epistemic_std, _ = self.model.predict_mc_dropout(
            bx_tab, bx_comm, b_loc, self.node_tensor, self.norm_dam_tensor, n_samples=30
        )
        mu_pred = float(mc_mu[0])
        sig_epistemic = float(epistemic_std[0])
        sig_total = float(total_std[0])
        
        # 6. Target Inverse Transformations
        # Target during training was: y = ln(Price_in_Lakhs)
        # Price_in_Lakhs = exp(y)
        # Price_in_INR = Price_in_Lakhs * 100,000
        pred_price_lakhs = round(float(math.exp(mu_pred)), 2)
        pred_price_inr = int(round(pred_price_lakhs * 100000.0))
        price_per_sqft = round(pred_price_inr / total_sqft, 1)
        
        # 7. Split Conformal Prediction Interval (calculated in log-price space, transformed monotonically)
        lower_log = mu_pred - self.q_hat
        upper_log = mu_pred + self.q_hat
        
        lower_lakhs = round(float(math.exp(lower_log)), 2)
        upper_lakhs = round(float(math.exp(upper_log)), 2)
        width_lakhs = round(upper_lakhs - lower_lakhs, 2)
        
        lower_inr = int(round(lower_lakhs * 100000.0))
        upper_inr = int(round(upper_lakhs * 100000.0))
        width_inr = upper_inr - lower_inr
        
        return {
            "query": {
                "bhk": bhk, "total_sqft": total_sqft, "locality": locality,
                "bath": bath, "balcony": balcony, "area_type": area_type,
                "is_ready_to_move": is_ready_to_move
            },
            "locality_resolution": {
                "matched_name": matched_loc,
                "locality_id": loc_id,
                "confidence_score": match_score,
                "zone": meta_dict["zone"],
                "quadrant": meta_dict["spatial_quadrant"],
                "nearest_metro": f"{meta_dict['nearest_metro_station']} ({meta_dict['nearest_metro_line']} Line, {meta_dict['dist_to_metro_km']:.1f} km)"
            },
            "valuation": {
                "expected_price_lakhs": pred_price_lakhs,
                "expected_price_inr": pred_price_inr,
                "price_per_sqft_inr": price_per_sqft
            },
            "conformal_interval_90": {
                "lower_lakhs": lower_lakhs,
                "upper_lakhs": upper_lakhs,
                "width_lakhs": width_lakhs,
                "lower_inr": lower_inr,
                "upper_inr": upper_inr,
                "width_inr": width_inr,
                "q_hat": round(self.q_hat, 4),
                "nominal_coverage": "90.0%",
                "guarantee": "Finite-sample distribution-free marginal coverage >= 90.0%"
            },
            "uncertainty_breakdown": {
                "epistemic_std": round(sig_epistemic, 4),
                "aleatoric_std": round(aleatoric_std, 4),
                "total_predictive_std": round(sig_total, 4)
            },
            "commute_friction": commute_dict
        }

    def get_all_localities_df(self):
        """Returns a DataFrame containing spatial, graph and transit metadata for all 152 localities."""
        import pandas as pd
        records = []
        raw_feats = self.ckpt["node_features_raw"]
        for idx, name in enumerate(self.canonical_names):
            meta = self.commute_table[name]["metadata"]
            records.append({
                "locality_id": idx,
                "locality_name": name,
                "latitude": float(raw_feats[idx, 0]),
                "longitude": float(raw_feats[idx, 1]),
                "zone": meta.get("zone", "Bangalore"),
                "spatial_quadrant": meta.get("spatial_quadrant", "Central"),
                "node_degree": int(raw_feats[idx, 2]),
                "nearest_metro_station": meta.get("nearest_metro_station", "N/A"),
                "nearest_metro_line": meta.get("nearest_metro_line", "N/A"),
                "dist_to_metro_km": float(meta.get("dist_to_metro_km", 0.0)),
                "commute_metro_access_min": float(meta.get("commute_metro_access_min", 0.0)),
                "avg_congestion_ratio": float(raw_feats[idx, 8])
            })
        return pd.DataFrame(records)

    def get_top_graph_neighbors(self, locality: str, top_k: int = 5):
        """Returns top_k connected localities from the Gaussian Dual Adjacency Matrix (DAM)."""
        matched_loc, _ = self.resolve_locality(locality)
        loc_id = self.commute_table[matched_loc]["locality_id"]
        weights = self.ckpt["norm_dam"][loc_id]
        sorted_indices = np.argsort(weights)[::-1]
        
        neighbors = []
        raw_feats = self.ckpt["node_features_raw"]
        for idx in sorted_indices:
            if idx == loc_id:
                continue
            nbr_name = self.canonical_names[idx]
            meta = self.commute_table[nbr_name]["metadata"]
            neighbors.append({
                "neighbor_id": int(idx),
                "neighbor_name": nbr_name,
                "dam_weight": round(float(weights[idx]), 4),
                "latitude": float(raw_feats[idx, 0]),
                "longitude": float(raw_feats[idx, 1]),
                "zone": meta.get("zone", "Bangalore"),
                "nearest_metro_station": meta.get("nearest_metro_station", "N/A"),
                "dist_to_metro_km": float(meta.get("dist_to_metro_km", 0.0))
            })
            if len(neighbors) >= top_k:
                break
        return neighbors

    def get_commute_comparison(self, locality: str):
        """Returns peak vs off-peak commute times to the 5 major Bangalore employment hubs."""
        matched_loc, _ = self.resolve_locality(locality)
        comm = self.commute_table[matched_loc]["commute_features"]
        hubs = [
            ("Whitefield", comm["commute_whitefield_peak_min"], comm["commute_whitefield_offpeak_min"]),
            ("Bellandur / ORR", comm["commute_bellandur_orr_peak_min"], comm["commute_bellandur_orr_offpeak_min"]),
            ("Electronic City", comm["commute_electronic_city_peak_min"], comm["commute_electronic_city_offpeak_min"]),
            ("Manyata Tech Park", comm["commute_manyata_tech_park_peak_min"], comm["commute_manyata_tech_park_offpeak_min"]),
            ("MG Road / CBD", comm["commute_mg_road_cbd_peak_min"], comm["commute_mg_road_cbd_offpeak_min"])
        ]
        comparison = []
        for name, peak, offpeak in hubs:
            delay = round(peak - offpeak, 1)
            ratio = round(peak / max(offpeak, 1.0), 2)
            comparison.append({
                "hub": name,
                "peak_min": round(peak, 1),
                "offpeak_min": round(offpeak, 1),
                "delay_min": delay,
                "congestion_ratio": ratio
            })
        return comparison

def format_report(res: dict) -> str:
    """Formats inference result into a clean terminal presentation."""
    q = res["query"]
    loc = res["locality_resolution"]
    v = res["valuation"]
    c = res["conformal_interval_90"]
    u = res["uncertainty_breakdown"]
    comm = res["commute_friction"]
    
    lines = [
        "=" * 82,
        "          BANGALORE RESIDENTIAL PROPERTY VALUATION & UNCERTAINTY INFERENCE         ",
        "         Road-Network GDAG-GNN + Heteroscedastic Head + Conformal Calibration       ",
        "=" * 82,
        f"PROPERTY  : {q['bhk']} BHK ({q['total_sqft']:.0f} sqft) | {q['bath']} Bath | {q['balcony']} Balcony | {q['area_type']}",
        f"LOCALITY  : {loc['matched_name']} ({loc['zone']} Zone, {loc['quadrant']} Quadrant) [Match: {loc['confidence_score']:.1f}%]",
        f"TRANSIT   : {loc['nearest_metro']}",
        "-" * 82,
        "ESTIMATED VALUATION:",
        f"  • Expected Market Price : ₹ {v['expected_price_lakhs']:,.2f} Lakhs  (₹ {v['expected_price_inr']:,} INR)",
        f"  • Unit Valuation Rate   : ₹ {v['price_per_sqft_inr']:,.1f} / sqft",
        "-" * 82,
        f"90% CONFORMAL PREDICTION INTERVAL (Statistical Guarantee: {c['nominal_coverage']}):",
        f"  • Lower Bound (Lakhs)   : ₹ {c['lower_lakhs']:,.2f} Lakhs",
        f"  • Upper Bound (Lakhs)   : ₹ {c['upper_lakhs']:,.2f} Lakhs",
        f"  • Interval Width (Lakhs): ₹ {c['width_lakhs']:,.2f} Lakhs",
        f"  • Value Range (INR)     : [ ₹ {c['lower_inr']:,}  --  ₹ {c['upper_inr']:,} INR ]",
        f"  • Range Width (INR)     : ₹ {c['width_inr']:,} INR",
        f"  • Quantile Bound        : +/- {c['q_hat']:.4f} log-price units",
        "-" * 82,
        "UNCERTAINTY DECOMPOSITION:",
        f"  • Epistemic Std (Model Parameter Spread) : {u['epistemic_std']:.4f}  (Low: High training locality support)",
        f"  • Aleatoric Std (Market Observation Noise) : {u['aleatoric_std']:.4f}  (Unit quality, view, floor level)",
        f"  • Total Predictive Uncertainty (Std Dev)  : {u['total_predictive_std']:.4f}",
        "-" * 82,
        "PEAK VS. OFF-PEAK COMMUTE FRICTION (To 5 Tech Hubs):",
        f"  • Whitefield         : {comm['commute_whitefield_peak_min']:.1f} min (peak) / {comm['commute_whitefield_offpeak_min']:.1f} min (off-peak)",
        f"  • Bellandur / ORR    : {comm['commute_bellandur_orr_peak_min']:.1f} min (peak) / {comm['commute_bellandur_orr_offpeak_min']:.1f} min (off-peak)",
        f"  • Electronic City    : {comm['commute_electronic_city_peak_min']:.1f} min (peak) / {comm['commute_electronic_city_offpeak_min']:.1f} min (off-peak)",
        f"  • Manyata Tech Park  : {comm['commute_manyata_tech_park_peak_min']:.1f} min (peak) / {comm['commute_manyata_tech_park_offpeak_min']:.1f} min (off-peak)",
        f"  • MG Road / CBD      : {comm['commute_mg_road_cbd_peak_min']:.1f} min (peak) / {comm['commute_mg_road_cbd_offpeak_min']:.1f} min (off-peak)",
        "=" * 82
    ]
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Predict property valuation and 90% confidence intervals in Bangalore.")
    parser.add_argument("--bhk", type=int, required=True, help="Number of bedrooms (BHK, e.g. 2, 3)")
    parser.add_argument("--sqft", type=float, required=True, help="Total property area in square feet (e.g. 1400)")
    parser.add_argument("--locality", type=str, required=True, help="Bangalore locality name (e.g. 'Whitefield', 'Indiranagar')")
    parser.add_argument("--bath", type=int, default=None, help="Number of bathrooms (default: equals BHK)")
    parser.add_argument("--balcony", type=int, default=1, help="Number of balconies (default: 1)")
    parser.add_argument("--ready_to_move", type=int, default=1, choices=[0, 1], help="1 if Ready To Move, 0 if Under Construction")
    parser.add_argument("--area_type", type=str, default="Super built-up  Area",
                        choices=["Super built-up  Area", "Built-up  Area", "Plot  Area", "Carpet Area"],
                        help="Property area category")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH, help="Path to model checkpoint")

    args = parser.parse_args()

    try:
        engine = StandaloneHousingPredictor(checkpoint_path=args.checkpoint)
        res = engine.predict(
            bhk=args.bhk,
            total_sqft=args.sqft,
            locality=args.locality,
            bath=args.bath,
            balcony=args.balcony,
            is_ready_to_move=args.ready_to_move,
            area_type=args.area_type
        )
        print(format_report(res))
    except Exception as e:
        print(f"\n[INFERENCE ERROR] {e}\n", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()