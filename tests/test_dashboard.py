"""
Automated Test Suite for Interactive Streamlit Dashboard (dashboard.py / app.py)
================================================================================
Verifies:
1. Reused StandaloneHousingPredictor initialization from models/gdag_hybrid_housing_model_corrected.pt.
2. Complete locality metadata loading (152 canonical localities with coordinates and metro links).
3. Dual Adjacency Matrix (DAM) neighborhood extraction.
4. Modelled commute comparisons across the 5 Bangalore tech hubs.
5. End-to-end prediction execution with 90% split conformal bounds.
6. Streamlit headless server startup and HTTP 200 health probe.
"""

import sys
import os
import subprocess
import time
import urllib.request
import pytest
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.predict import StandaloneHousingPredictor

CHECKPOINT_PATH = "models/gdag_hybrid_housing_model_corrected.pt"

def test_1_checkpoint_and_predictor_initialization():
    print("\n[TEST 1] Testing Standalone Checkpoint & Predictor Initialization...")
    assert os.path.exists(CHECKPOINT_PATH), f"Checkpoint not found at {CHECKPOINT_PATH}"
    engine = StandaloneHousingPredictor(checkpoint_path=CHECKPOINT_PATH)
    assert engine.model is not None, "Model failed to instantiate."
    assert len(engine.canonical_names) == 152, f"Expected 152 canonical localities, got {len(engine.canonical_names)}"
    assert engine.q_hat > 0.0, f"Invalid conformal threshold: {engine.q_hat}"
    print(f"  --> PASS: Checkpoint loaded successfully with 152 localities and q_hat={engine.q_hat:.4f}.")

def test_2_locality_metadata_coverage():
    print("\n[TEST 2] Testing Locality Metadata Coverage...")
    engine = StandaloneHousingPredictor(checkpoint_path=CHECKPOINT_PATH)
    df = engine.get_all_localities_df()
    assert isinstance(df, pd.DataFrame), "Expected pandas DataFrame."
    assert len(df) == 152, f"Expected 152 rows, got {len(df)}"
    
    required_cols = [
        "locality_id", "locality_name", "latitude", "longitude",
        "zone", "spatial_quadrant", "node_degree",
        "nearest_metro_station", "nearest_metro_line", "dist_to_metro_km",
        "commute_metro_access_min", "avg_congestion_ratio"
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing expected column '{col}' in locality metadata."
        
    # Check valid coordinate bounds for Bangalore (lat ~ 12.7 to 13.3, lon ~ 77.3 to 77.9)
    assert df["latitude"].between(12.6, 13.4).all(), "Latitude out of Bangalore bounding box."
    assert df["longitude"].between(77.2, 78.0).all(), "Longitude out of Bangalore bounding box."
    print("  --> PASS: All 152 localities contain valid coordinates, degrees, and metro transit data.")

def test_3_dual_adjacency_graph_neighbors():
    print("\n[TEST 3] Testing Dual Adjacency Matrix (DAM) Neighbors Extraction...")
    engine = StandaloneHousingPredictor(checkpoint_path=CHECKPOINT_PATH)
    
    # Test for Whitefield
    nbrs = engine.get_top_graph_neighbors("Whitefield", top_k=5)
    assert len(nbrs) == 5, f"Expected 5 neighbors, got {len(nbrs)}"
    for n in nbrs:
        assert "neighbor_name" in n and "dam_weight" in n
        assert n["dam_weight"] > 0.0, f"Expected positive DAM weight, got {n['dam_weight']}"
        assert n["neighbor_name"] != "Whitefield", "Self-loop should be excluded from neighbors list."
        
    # Verify top neighbor is an expected nearby locality (e.g. Pattandur Agrahara)
    top_nbr = nbrs[0]["neighbor_name"]
    assert top_nbr in ["Pattandur Agrahara", "Channasandra", "Kadugodi", "Kodi"], f"Unexpected top neighbor: {top_nbr}"
    print(f"  --> PASS: DAM neighbors for Whitefield correctly retrieved (Top neighbor: {top_nbr}, weight={nbrs[0]['dam_weight']:.4f}).")

def test_4_commute_accessibility_comparison():
    print("\n[TEST 4] Testing Modelled Commute Comparison Across 5 Tech Hubs...")
    engine = StandaloneHousingPredictor(checkpoint_path=CHECKPOINT_PATH)
    
    comp = engine.get_commute_comparison("Bellandur")
    assert len(comp) == 5, f"Expected 5 tech hubs, got {len(comp)}"
    
    hub_names = [c["hub"] for c in comp]
    expected_hubs = ["Whitefield", "Bellandur / ORR", "Electronic City", "Manyata Tech Park", "MG Road / CBD"]
    assert hub_names == expected_hubs, f"Hub names mismatch: {hub_names}"
    
    for c in comp:
        assert c["peak_min"] >= c["offpeak_min"], f"Peak time should be >= off-peak time for {c['hub']}"
        assert c["congestion_ratio"] >= 1.0, f"Congestion ratio should be >= 1.0 for {c['hub']}"
    print("  --> PASS: Commute comparisons verified with logical peak/off-peak delays across all 5 hubs.")

def test_5_end_to_end_prediction_with_uncertainty():
    print("\n[TEST 5] Testing End-to-End Prediction with Uncertainty...")
    engine = StandaloneHousingPredictor(checkpoint_path=CHECKPOINT_PATH)
    
    test_cases = [
        {"bhk": 2, "sqft": 1200, "locality": "Whitefield", "bath": 2, "area_type": "Super built-up  Area"},
        {"bhk": 3, "sqft": 1800, "locality": "Indiranagar", "bath": 3, "area_type": "Super built-up  Area"},
        {"bhk": 1, "sqft": 650, "locality": "Electronic City", "bath": 1, "area_type": "Built-up  Area"}
    ]
    
    for tc in test_cases:
        res = engine.predict(
            bhk=tc["bhk"],
            total_sqft=tc["sqft"],
            locality=tc["locality"],
            bath=tc["bath"],
            area_type=tc["area_type"]
        )
        
        # Verify structure
        assert "valuation" in res and "conformal_interval_90" in res and "uncertainty_breakdown" in res
        
        val = res["valuation"]
        conf = res["conformal_interval_90"]
        unc = res["uncertainty_breakdown"]
        
        assert val["expected_price_lakhs"] > 0, "Price should be positive"
        assert conf["lower_lakhs"] < val["expected_price_lakhs"] < conf["upper_lakhs"], "Conformal bounds violation"
        assert unc["epistemic_std"] > 0 and unc["aleatoric_std"] > 0, "Uncertainty metrics should be positive"
        
        print(f"  • {tc['bhk']} BHK in {tc['locality']}: ₹ {val['expected_price_lakhs']:.2f} L [90% Range: ₹ {conf['lower_lakhs']:.2f} L - ₹ {conf['upper_lakhs']:.2f} L]")
        
    print("  --> PASS: End-to-end predictions conform to mathematical interval guarantees.")

def test_6_streamlit_headless_startup_and_health():
    print("\n[TEST 6] Testing Streamlit Server Headless Startup & Health Endpoint...")
    proc = subprocess.Popen(
        ["python", "-m", "streamlit", "run", "dashboard.py", "--server.port", "8502", "--server.headless", "true"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    connected = False
    start_time = time.time()
    last_err = None
    
    # Retry polling for up to 15 seconds
    while time.time() - start_time < 15:
        time.sleep(1.5)
        try:
            req = urllib.request.urlopen("http://127.0.0.1:8502/_stcore/health", timeout=3)
            status = req.getcode()
            if status == 200:
                connected = True
                print(f"  --> PASS: Streamlit server successfully launched on port 8502 and returned HTTP {status} (OK).")
                break
        except Exception as e:
            last_err = e
            
    try:
        if not connected:
            stdout, stderr = proc.communicate(timeout=2)
            print("STDOUT:", stdout)
            print("STDERR:", stderr)
            raise RuntimeError(f"Streamlit failed to become healthy within 15s. Last error: {last_err}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)

if __name__ == "__main__":
    print("=" * 80)
    print("RUNNING STREAMLIT DASHBOARD VALIDATION SUITE")
    print("=" * 80)
    test_1_checkpoint_and_predictor_initialization()
    test_2_locality_metadata_coverage()
    test_3_dual_adjacency_graph_neighbors()
    test_4_commute_accessibility_comparison()
    test_5_end_to_end_prediction_with_uncertainty()
    test_6_streamlit_headless_startup_and_health()
    print("=" * 80)
    print("ALL 6 DASHBOARD VALIDATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)
