"""
Master Experiment Runner (Corrected & Leakage-Free Pipeline)
============================================================
Phase 2 ML Pipeline Corrections:
1. Leakage-Free Preprocessing:
   - Data split into train/val/test BEFORE fitting outlier bounds and feature scalers.
   - Outlier thresholds and standardization parameters fitted strictly on training data.
2. Heteroscedastic Gaussian NLL Training:
   - Trains both head_mean and head_logvar with numerical stability clamping.
   - Verifies non-zero gradients on head_logvar.
   - Evaluates epistemic and aleatoric variance separately.
3. Split Conformal Prediction with Absolute Residuals:
   - Evaluated on independent validation set; tested on random and LLO splits.
4. Two Rigorously Separated LLO Protocols:
   - Protocol A: Transductive LLO (full graph topology visible during training).
   - Protocol B: Inductive LLO (held-out localities masked from adjacency and node features).
5. Comprehensive Checkpoint Bundle:
   - Serializes model weights, architecture config, feature scalers, graph tensors, and metadata.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.logger import ServerLogger, log_system_telemetry
from src.gdag_preprocessing import LocalGlobalIQRPreprocessor
from src.gdag_spatial_graph import GaussianDualAdjacencyGraph
from src.models import (
    TabularMLP, HybridGDAGHousingModel,
    heteroscedastic_nll_loss, ConformalPredictionCalibrator
)
from src.evaluation import compute_point_metrics, compute_uncertainty_metrics, log_evaluation_summary

logger = ServerLogger.get_logger()

# Deterministic seeding
torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def encode_area_type(df: pd.DataFrame) -> pd.DataFrame:
    """Consistently one-hot encodes area_type across any split."""
    area_categories = ['Super built-up  Area', 'Built-up  Area', 'Plot  Area', 'Carpet Area']
    for cat in area_categories[1:]: # Drop first to match drop_first=True
        col_name = f"area_{cat}"
        df[col_name] = (df['area_type'] == cat).astype(np.float32)
    return df

def run():
    log_system_telemetry()
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("STARTING CORRECTED & LEAKAGE-FREE ML EXPERIMENTAL PIPELINE (PHASE 2)")
    logger.info(f"Compute Device: {DEVICE}")
    logger.info("=" * 80)

    # --------------------------------------------------------------------------
    # 1. LOAD DATASETS & LOCALITIES
    # --------------------------------------------------------------------------
    data_path = "data/bangalore_housing_spatial_commute_dataset.csv"
    nodes_path = "data/bangalore_locality_graph_nodes.csv"
    edges_path = "data/bangalore_locality_graph_edges.csv"

    df_raw = pd.read_csv(data_path)
    df_nodes = pd.read_csv(nodes_path)
    df_edges = pd.read_csv(edges_path)

    loc_name_to_id = {row['canonical_locality_name']: int(row['locality_id']) for _, row in df_nodes.iterrows()}
    df_raw['locality_node_id'] = df_raw['canonical_locality_name'].map(loc_name_to_id)
    df_raw = df_raw[df_raw['locality_node_id'].notna()].copy()
    df_raw['locality_node_id'] = df_raw['locality_node_id'].astype(int)

    # --------------------------------------------------------------------------
    # 2. FEATURE COLUMN DEFINITIONS
    # --------------------------------------------------------------------------
    tabular_continuous = ['bhk', 'total_sqft_cleaned', 'bath_cleaned', 'balcony_cleaned', 'is_ready_to_move']
    area_dummy_cols = ['area_Built-up  Area', 'area_Plot  Area', 'area_Carpet Area']
    tabular_features = tabular_continuous + area_dummy_cols

    commute_features = [
        'commute_whitefield_peak_min', 'commute_whitefield_offpeak_min',
        'commute_bellandur_orr_peak_min', 'commute_bellandur_orr_offpeak_min',
        'commute_electronic_city_peak_min', 'commute_electronic_city_offpeak_min',
        'commute_manyata_tech_park_peak_min', 'commute_manyata_tech_park_offpeak_min',
        'commute_mg_road_cbd_peak_min', 'commute_mg_road_cbd_offpeak_min',
        'min_commute_peak_min', 'avg_commute_peak_min',
        'avg_congestion_ratio', 'dist_to_metro_km', 'commute_metro_access_min'
    ]

    gnn_node_cols = [
        'latitude', 'longitude', 'node_degree',
        'commute_whitefield_peak_min', 'commute_bellandur_peak_min',
        'commute_ecity_peak_min', 'commute_manyata_peak_min',
        'commute_mgroad_peak_min', 'avg_congestion_ratio',
        'dist_to_metro_km', 'commute_metro_access_min'
    ]

    # Construct Gaussian Dual Adjacency Matrix
    gdag = GaussianDualAdjacencyGraph(sigma=1.2, dynamic_threshold=0.30)
    DAM, norm_DAM = gdag.build_dual_adjacency_matrix(df_nodes, df_edges)
    norm_dam_tensor = torch.tensor(norm_DAM, dtype=torch.float32).to(DEVICE)

    # Standardize node features (unsupervised spatial graph features)
    node_feat_raw = df_nodes[gnn_node_cols].values.astype(np.float32)
    node_mean = np.mean(node_feat_raw, axis=0)
    node_std = np.std(node_feat_raw, axis=0) + 1e-6
    node_feat_norm = (node_feat_raw - node_mean) / node_std
    node_feat_tensor = torch.tensor(node_feat_norm, dtype=torch.float32).to(DEVICE)

    # --------------------------------------------------------------------------
    # 3. LEAKAGE-FREE RANDOM SPLIT PREPROCESSING (TASK 1)
    # --------------------------------------------------------------------------
    logger.info(">>> TASK 1: LEAKAGE-FREE TRAIN/VAL/TEST SPLITTING & PREPROCESSING <<<")
    df_raw = encode_area_type(df_raw)

    train_raw = df_raw[df_raw['split_random'] == 'train'].copy().reset_index(drop=True)
    val_raw = df_raw[df_raw['split_random'] == 'val'].copy().reset_index(drop=True)
    test_raw = df_raw[df_raw['split_random'] == 'test'].copy().reset_index(drop=True)

    # Fit outlier bounds strictly on train_raw
    iqr_prep = LocalGlobalIQRPreprocessor(iqr_multiplier=1.5)
    iqr_prep.fit(train_raw, continuous_cols=['total_sqft_cleaned', 'price_per_sqft'])

    # Apply training-fitted bounds to all partitions
    df_train = iqr_prep.filter_outliers(train_raw)
    df_val = iqr_prep.filter_outliers(val_raw)
    df_test = iqr_prep.filter_outliers(test_raw)

    logger.info(f"Leakage-free partitions after Algorithm 1: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}")

    # Fit continuous standardizers strictly on df_train
    tab_prep = LocalGlobalIQRPreprocessor()
    tab_prep.fit_standardize(df_train, tabular_continuous)

    comm_prep = LocalGlobalIQRPreprocessor()
    comm_prep.fit_standardize(df_train, commute_features)

    # Transform continuous features using training parameters
    X_tab_cont_train = tab_prep.transform_standardize(df_train, tabular_continuous)
    X_tab_cont_val = tab_prep.transform_standardize(df_val, tabular_continuous)
    X_tab_cont_test = tab_prep.transform_standardize(df_test, tabular_continuous)

    # Append one-hot categorical features
    X_tab_train = np.hstack([X_tab_cont_train, df_train[area_dummy_cols].values]).astype(np.float32)
    X_tab_val = np.hstack([X_tab_cont_val, df_val[area_dummy_cols].values]).astype(np.float32)
    X_tab_test = np.hstack([X_tab_cont_test, df_test[area_dummy_cols].values]).astype(np.float32)

    X_comm_train = comm_prep.transform_standardize(df_train, commute_features)
    X_comm_val = comm_prep.transform_standardize(df_val, commute_features)
    X_comm_test = comm_prep.transform_standardize(df_test, commute_features)

    y_train = df_train['log_price'].values.astype(np.float32)
    y_val = df_val['log_price'].values.astype(np.float32)
    y_test = df_test['log_price'].values.astype(np.float32)

    loc_ids_train = df_train['locality_node_id'].values.astype(np.int64)
    loc_ids_val = df_val['locality_node_id'].values.astype(np.int64)
    loc_ids_test = df_test['locality_node_id'].values.astype(np.int64)

    results_records = []

    # --------------------------------------------------------------------------
    # 4. EXPERIMENT 1: BASELINE TABULAR (LEAKAGE-FREE)
    # --------------------------------------------------------------------------
    logger.info(">>> EXPERIMENT 1: BASELINE TABULAR (LEAKAGE-FREE) <<<")
    # XGBoost
    xgb_exp1 = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08, random_state=42)
    xgb_exp1.fit(X_tab_train, y_train)
    pred_xgb1 = xgb_exp1.predict(X_tab_test)
    m_xgb1 = compute_point_metrics(y_test, pred_xgb1)
    log_evaluation_summary("Exp 1: Baseline XGBoost (Corrected)", "Random Test", m_xgb1)
    results_records.append({"Experiment": "Exp 1: Baseline XGBoost (Corrected)", "Split": "Random", **m_xgb1})

    # Tabular MLP
    mlp_exp1 = TabularMLP(in_features=len(tabular_features)).to(DEVICE)
    opt_mlp1 = torch.optim.Adam(mlp_exp1.parameters(), lr=0.003, weight_decay=1e-4)
    crit_mse = nn.MSELoss()

    train_ds1 = TensorDataset(torch.tensor(X_tab_train).to(DEVICE), torch.tensor(y_train).to(DEVICE))
    loader1 = DataLoader(train_ds1, batch_size=128, shuffle=True)

    mlp_exp1.train()
    for _ in range(35):
        for bx, by in loader1:
            opt_mlp1.zero_grad()
            out = mlp_exp1(bx)
            loss = crit_mse(out, by)
            loss.backward()
            opt_mlp1.step()

    mlp_exp1.eval()
    with torch.no_grad():
        pred_mlp1 = mlp_exp1(torch.tensor(X_tab_test).to(DEVICE)).cpu().numpy()
    m_mlp1 = compute_point_metrics(y_test, pred_mlp1)
    log_evaluation_summary("Exp 1: Baseline MLP (Corrected)", "Random Test", m_mlp1)
    results_records.append({"Experiment": "Exp 1: Baseline MLP (Corrected)", "Split": "Random", **m_mlp1})

    # --------------------------------------------------------------------------
    # 5. EXPERIMENT 2: COMMUTE-AWARE TABULAR (LEAKAGE-FREE)
    # --------------------------------------------------------------------------
    logger.info(">>> EXPERIMENT 2: COMMUTE-AWARE TABULAR (LEAKAGE-FREE) <<<")
    X_exp2_train = np.hstack([X_tab_train, X_comm_train])
    X_exp2_test = np.hstack([X_tab_test, X_comm_test])

    xgb_exp2 = XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08, random_state=42)
    xgb_exp2.fit(X_exp2_train, y_train)
    pred_xgb2 = xgb_exp2.predict(X_exp2_test)
    m_xgb2 = compute_point_metrics(y_test, pred_xgb2)
    log_evaluation_summary("Exp 2: XGBoost (+ Commute, Corrected)", "Random Test", m_xgb2)
    results_records.append({"Experiment": "Exp 2: XGBoost (+ Commute, Corrected)", "Split": "Random", **m_xgb2})

    # --------------------------------------------------------------------------
    # 6. EXPERIMENT 3: GDAG-GNN WITH HETEROSCEDASTIC NLL (TASK 3)
    # --------------------------------------------------------------------------
    logger.info(">>> EXPERIMENT 3: GDAG-GNN WITH HETEROSCEDASTIC GAUSSIAN NLL (TASK 3) <<<")
    hybrid_model = HybridGDAGHousingModel(
        tabular_dim=len(tabular_features),
        gnn_node_dim=len(gnn_node_cols),
        commute_dim=len(commute_features),
        locality_emb_dim=32,
        hidden_dim=64,
        mc_dropout=0.20
    ).to(DEVICE)

    optimizer_hybrid = torch.optim.Adam(hybrid_model.parameters(), lr=0.003, weight_decay=1e-4)
    train_ds3 = TensorDataset(
        torch.tensor(X_tab_train).to(DEVICE),
        torch.tensor(X_comm_train).to(DEVICE),
        torch.tensor(loc_ids_train).to(DEVICE),
        torch.tensor(y_train).to(DEVICE)
    )
    loader3 = DataLoader(train_ds3, batch_size=128, shuffle=True)

    hybrid_model.train()
    grad_verified = False
    for epoch in range(40):
        total_loss = 0.0
        for bx_tab, bx_comm, b_loc, by in loader3:
            optimizer_hybrid.zero_grad()
            mu, logvar = hybrid_model(bx_tab, bx_comm, b_loc, node_feat_tensor, norm_dam_tensor)
            loss = heteroscedastic_nll_loss(by, mu, logvar)
            loss.backward()

            # Verify non-zero gradients on head_logvar!
            if not grad_verified:
                assert hybrid_model.head_logvar.weight.grad is not None, "Logvar weight grad is None!"
                grad_norm = float(hybrid_model.head_logvar.weight.grad.abs().sum().item())
                assert grad_norm > 0, "Logvar weight gradient is zero!"
                logger.info(f"[VERIFIED] Non-zero gradient confirmed for head_logvar: ||grad|| = {grad_norm:.6f}")
                grad_verified = True

            optimizer_hybrid.step()
            total_loss += loss.item() * len(by)

        if (epoch + 1) % 10 == 0:
            logger.debug(f"Epoch {epoch+1:02d}/40 - Heteroscedastic NLL Loss: {total_loss / len(train_ds3):.4f}")

    hybrid_model.eval()
    with torch.no_grad():
        test_bx_tab = torch.tensor(X_tab_test).to(DEVICE)
        test_bx_comm = torch.tensor(X_comm_test).to(DEVICE)
        test_b_loc = torch.tensor(loc_ids_test).to(DEVICE)
        pred_mu3, pred_logvar3 = hybrid_model(test_bx_tab, test_bx_comm, test_b_loc, node_feat_tensor, norm_dam_tensor)
        pred_mu3 = pred_mu3.cpu().numpy()
        pred_aleatoric_std = torch.exp(0.5 * pred_logvar3).cpu().numpy()

    m_gdag = compute_point_metrics(y_test, pred_mu3)
    log_evaluation_summary("Exp 3: GDAG-GNN (Heteroscedastic Corrected)", "Random Test", m_gdag)
    results_records.append({"Experiment": "Exp 3: GDAG-GNN (Heteroscedastic Corrected)", "Split": "Random", **m_gdag})

    # --------------------------------------------------------------------------
    # 7. EXPERIMENT 4: UNCERTAINTY QUANTIFICATION (MC DROPOUT & CONFORMAL)
    # --------------------------------------------------------------------------
    logger.info(">>> EXPERIMENT 4: UNCERTAINTY QUANTIFICATION (TASK 3 & 4) <<<")
    # A. Monte Carlo Dropout (evaluating epistemic and aleatoric variance separately)
    mc_mean, mc_total_std, mc_epistemic_std, mc_aleatoric_std = hybrid_model.predict_mc_dropout(
        test_bx_tab, test_bx_comm, test_b_loc, node_feat_tensor, norm_dam_tensor, n_samples=30
    )

    logger.info(f"Uncertainty Partitioning: Mean Epistemic Std={np.mean(mc_epistemic_std):.4f} | Mean Aleatoric Std={np.mean(mc_aleatoric_std):.4f} | Total Std={np.mean(mc_total_std):.4f}")

    m_mc_pt = compute_point_metrics(y_test, mc_mean)
    m_mc_uq = compute_uncertainty_metrics(y_test, mc_mean, mc_total_std)
    log_evaluation_summary("Exp 4: Heteroscedastic MC Dropout", "Random Test", {**m_mc_pt, **m_mc_uq})
    results_records.append({
        "Experiment": "Exp 4: Heteroscedastic MC Dropout (Epistemic + Aleatoric)",
        "Split": "Random",
        "epistemic_std": round(float(np.mean(mc_epistemic_std)), 4),
        "aleatoric_std": round(float(np.mean(mc_aleatoric_std)), 4),
        **m_mc_pt,
        **m_mc_uq
    })

    # B. Split Conformal Prediction (Fitted strictly on independent validation set)
    with torch.no_grad():
        val_bx_tab = torch.tensor(X_tab_val).to(DEVICE)
        val_bx_comm = torch.tensor(X_comm_val).to(DEVICE)
        val_b_loc = torch.tensor(loc_ids_val).to(DEVICE)
        val_mu, _ = hybrid_model(val_bx_tab, val_bx_comm, val_b_loc, node_feat_tensor, norm_dam_tensor)
        val_mu = val_mu.cpu().numpy()

    calibrator = ConformalPredictionCalibrator(alpha=0.10)
    q_hat = calibrator.calibrate(y_val, val_mu)
    conf_lower, conf_upper = calibrator.predict_interval(pred_mu3)
    conf_pseudo_std = np.full_like(pred_mu3, q_hat / 1.645)
    m_conf = compute_uncertainty_metrics(y_test, pred_mu3, conf_pseudo_std, lower=conf_lower, upper=conf_upper)
    log_evaluation_summary("Exp 4: Split Conformal Prediction (10% alpha)", "Random Test", {**m_gdag, **m_conf})
    results_records.append({"Experiment": "Exp 4: Split Conformal Prediction", "Split": "Random", **m_gdag, **m_conf})

    # --------------------------------------------------------------------------
    # 8. LEAVE-LOCALITY-OUT (LLO) BENCHMARK: TRANSDUCTIVE & INDUCTIVE (TASK 2)
    # --------------------------------------------------------------------------
    logger.info("=" * 80)
    logger.info(">>> TASK 2: 5-FOLD LEAVE-LOCALITY-OUT (TRANSDUCTIVE VS INDUCTIVE) <<<")
    logger.info("=" * 80)

    llo_trans_rmse_exp1, llo_trans_rmse_exp2, llo_trans_rmse_exp3 = [], [], []
    llo_ind_rmse_exp3, llo_coverage_conf_trans, llo_coverage_conf_ind = [], [], []

    # Map static edges for inductive nearest training locality graph projection
    static_edge_dict = {}
    for _, edge in df_edges.iterrows():
        u = int(edge['source_locality_id'])
        v = int(edge['target_locality_id'])
        d = float(edge['distance_km'])
        if u not in static_edge_dict:
            static_edge_dict[u] = []
        static_edge_dict[u].append((v, d))

    for fold in range(5):
        logger.info(f"--- Running LLO Fold {fold}/5 ---")
        train_fold_raw = df_raw[df_raw['split_llo_fold'] != fold].copy().reset_index(drop=True)
        test_fold_raw = df_raw[df_raw['split_llo_fold'] == fold].copy().reset_index(drop=True)

        # 1. Leakage-free fold preprocessing (Task 1)
        fold_iqr = LocalGlobalIQRPreprocessor(iqr_multiplier=1.5)
        fold_iqr.fit(train_fold_raw, continuous_cols=['total_sqft_cleaned', 'price_per_sqft'])
        df_tr_fold = fold_iqr.filter_outliers(train_fold_raw)
        df_te_fold = fold_iqr.filter_outliers(test_fold_raw)

        # Fit scalers strictly on df_tr_fold
        f_tab_prep = LocalGlobalIQRPreprocessor()
        f_tab_prep.fit_standardize(df_tr_fold, tabular_continuous)
        f_comm_prep = LocalGlobalIQRPreprocessor()
        f_comm_prep.fit_standardize(df_tr_fold, commute_features)

        X_tr_tab = np.hstack([f_tab_prep.transform_standardize(df_tr_fold, tabular_continuous), df_tr_fold[area_dummy_cols].values]).astype(np.float32)
        X_te_tab = np.hstack([f_tab_prep.transform_standardize(df_te_fold, tabular_continuous), df_te_fold[area_dummy_cols].values]).astype(np.float32)

        X_tr_comm = f_comm_prep.transform_standardize(df_tr_fold, commute_features)
        X_te_comm = f_comm_prep.transform_standardize(df_te_fold, commute_features)

        y_tr_fold = df_tr_fold['log_price'].values.astype(np.float32)
        y_te_fold = df_te_fold['log_price'].values.astype(np.float32)

        loc_ids_tr = df_tr_fold['locality_node_id'].values.astype(np.int64)
        loc_ids_te = df_te_fold['locality_node_id'].values.astype(np.int64)

        # Baseline Exp 1 on fold
        xgb1_f = XGBRegressor(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42)
        xgb1_f.fit(X_tr_tab, y_tr_fold)
        p1_f = xgb1_f.predict(X_te_tab)
        llo_trans_rmse_exp1.append(math.sqrt(mean_squared_error(y_te_fold, p1_f)))

        # Baseline Exp 2 on fold
        X_tr_exp2 = np.hstack([X_tr_tab, X_tr_comm])
        X_te_exp2 = np.hstack([X_te_tab, X_te_comm])
        xgb2_f = XGBRegressor(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42)
        xgb2_f.fit(X_tr_exp2, y_tr_fold)
        p2_f = xgb2_f.predict(X_te_exp2)
        llo_trans_rmse_exp2.append(math.sqrt(mean_squared_error(y_te_fold, p2_f)))

        # ----------------------------------------------------------------------
        # PROTOCOL A: TRANSDUCTIVE LLO (Full Graph Topology Available)
        # ----------------------------------------------------------------------
        model_trans = HybridGDAGHousingModel(
            len(tabular_features), len(gnn_node_cols), len(commute_features),
            locality_emb_dim=32, hidden_dim=64, mc_dropout=0.20
        ).to(DEVICE)
        opt_trans = torch.optim.Adam(model_trans.parameters(), lr=0.003, weight_decay=1e-4)

        ds_tr_f = TensorDataset(
            torch.tensor(X_tr_tab).to(DEVICE), torch.tensor(X_tr_comm).to(DEVICE),
            torch.tensor(loc_ids_tr).to(DEVICE), torch.tensor(y_tr_fold).to(DEVICE)
        )
        ldr_tr_f = DataLoader(ds_tr_f, batch_size=128, shuffle=True)

        model_trans.train()
        for _ in range(25):
            for bx, bc, bl, by in ldr_tr_f:
                opt_trans.zero_grad()
                mu, lv = model_trans(bx, bc, bl, node_feat_tensor, norm_dam_tensor)
                loss = heteroscedastic_nll_loss(by, mu, lv)
                loss.backward()
                opt_trans.step()

        model_trans.eval()
        with torch.no_grad():
            t_tab = torch.tensor(X_te_tab).to(DEVICE)
            t_comm = torch.tensor(X_te_comm).to(DEVICE)
            t_loc = torch.tensor(loc_ids_te).to(DEVICE)
            p3_trans, _ = model_trans(t_tab, t_comm, t_loc, node_feat_tensor, norm_dam_tensor)
            p3_trans = p3_trans.cpu().numpy()

        rmse_trans = math.sqrt(mean_squared_error(y_te_fold, p3_trans))
        llo_trans_rmse_exp3.append(rmse_trans)
        cov_trans = np.mean((y_te_fold >= (p3_trans - q_hat)) & (y_te_fold <= (p3_trans + q_hat))) * 100.0
        llo_coverage_conf_trans.append(cov_trans)

        # ----------------------------------------------------------------------
        # PROTOCOL B: INDUCTIVE LLO (Mask Held-Out Locality Nodes & Edges)
        # ----------------------------------------------------------------------
        test_loc_ids_set = set(df_te_fold['locality_node_id'].unique())
        train_loc_ids_set = set(df_tr_fold['locality_node_id'].unique())

        # Construct strictly masked adjacency: zero out rows and columns of held-out test nodes
        DAM_masked = DAM.copy()
        for tid in test_loc_ids_set:
            DAM_masked[tid, :] = 0.0
            DAM_masked[:, tid] = 0.0
            DAM_masked[tid, tid] = 1.0 # Preserve isolated self-loop

        # Re-normalize masked dual adjacency
        deg_m = np.sum(DAM_masked, axis=1)
        deg_m_inv = np.power(deg_m, -0.5, where=deg_m > 0)
        deg_m_inv[deg_m == 0] = 0.0
        norm_dam_masked = np.diag(deg_m_inv) @ DAM_masked @ np.diag(deg_m_inv)
        norm_dam_masked_tensor = torch.tensor(norm_dam_masked, dtype=torch.float32).to(DEVICE)

        # Zero out test node features during inductive training
        node_feat_masked = node_feat_tensor.clone()
        for tid in test_loc_ids_set:
            node_feat_masked[tid] = 0.0

        model_ind = HybridGDAGHousingModel(
            len(tabular_features), len(gnn_node_cols), len(commute_features),
            locality_emb_dim=32, hidden_dim=64, mc_dropout=0.20
        ).to(DEVICE)
        opt_ind = torch.optim.Adam(model_ind.parameters(), lr=0.003, weight_decay=1e-4)

        model_ind.train()
        for _ in range(25):
            for bx, bc, bl, by in ldr_tr_f:
                opt_ind.zero_grad()
                mu, lv = model_ind(bx, bc, bl, node_feat_masked, norm_dam_masked_tensor)
                loss = heteroscedastic_nll_loss(by, mu, lv)
                loss.backward()
                opt_ind.step()

        # Inductive Inference Procedure:
        # Held-out test localities are projected into trained embedding space using their
        # physical road proximity to nearest training localities:
        # h_test = sum_{u in N_train(v)} w_uv * h_u / sum(w)
        model_ind.eval()
        with torch.no_grad():
            trained_embs = model_ind.gnn_encoder(node_feat_masked, norm_dam_masked_tensor) # [152, 32]
            
            # Construct inductive embeddings for test localities
            inductive_embs = trained_embs.clone()
            for tid in test_loc_ids_set:
                neighbors = static_edge_dict.get(tid, [])
                train_neighbors = [(u, d) for u, d in neighbors if u in train_loc_ids_set]
                if train_neighbors:
                    weights = [math.exp(-d / 4.0) for _, d in train_neighbors]
                    total_w = sum(weights) + 1e-6
                    h_ind = torch.zeros(32, device=DEVICE)
                    for (u, _), w in zip(train_neighbors, weights):
                        h_ind += (w / total_w) * trained_embs[u]
                    inductive_embs[tid] = h_ind

            # Evaluate test listings with inductive embeddings
            h_tab = model_ind.tab_proj(t_tab)
            h_comm = model_ind.commute_proj(t_comm)
            h_loc_ind = inductive_embs[loc_ids_te]
            rep_ind = model_ind.trunk(torch.cat([h_tab, h_loc_ind, h_comm], dim=-1))
            p3_ind = model_ind.head_mean(rep_ind).squeeze(-1).cpu().numpy()

        rmse_ind = math.sqrt(mean_squared_error(y_te_fold, p3_ind))
        llo_ind_rmse_exp3.append(rmse_ind)
        cov_ind = np.mean((y_te_fold >= (p3_ind - q_hat)) & (y_te_fold <= (p3_ind + q_hat))) * 100.0
        llo_coverage_conf_ind.append(cov_ind)

        logger.info(f"  Fold {fold}: Exp1 RMSE={llo_trans_rmse_exp1[-1]:.4f} | Exp2 RMSE={llo_trans_rmse_exp2[-1]:.4f} | Exp3 Transductive RMSE={rmse_trans:.4f} | Exp3 Inductive RMSE={rmse_ind:.4f}")

    logger.info("=" * 80)
    logger.info("FINAL LEAVE-LOCALITY-OUT (LLO) SUMMARY:")
    logger.info(f"  Exp 1 Tabular Only:            Mean RMSE = {np.mean(llo_trans_rmse_exp1):.4f} +/- {np.std(llo_trans_rmse_exp1):.4f}")
    logger.info(f"  Exp 2 Tabular + Commute:       Mean RMSE = {np.mean(llo_trans_rmse_exp2):.4f} +/- {np.std(llo_trans_rmse_exp2):.4f}")
    logger.info(f"  Exp 3 GDAG-GNN (Transductive): Mean RMSE = {np.mean(llo_trans_rmse_exp3):.4f} +/- {np.std(llo_trans_rmse_exp3):.4f} | Conformal PICP = {np.mean(llo_coverage_conf_trans):.2f}%")
    logger.info(f"  Exp 3 GDAG-GNN (Inductive):    Mean RMSE = {np.mean(llo_ind_rmse_exp3):.4f} +/- {np.std(llo_ind_rmse_exp3):.4f} | Conformal PICP = {np.mean(llo_coverage_conf_ind):.2f}%")
    logger.info("=" * 80)

    # Append LLO results
    results_records.append({
        "Experiment": "Exp 1: Baseline XGBoost (LLO 5-Fold)",
        "Split": "5-Fold LLO",
        "rmse": round(float(np.mean(llo_trans_rmse_exp1)), 4),
        "rmse_std": round(float(np.std(llo_trans_rmse_exp1)), 4)
    })
    results_records.append({
        "Experiment": "Exp 2: XGBoost (+ Commute, LLO 5-Fold)",
        "Split": "5-Fold LLO",
        "rmse": round(float(np.mean(llo_trans_rmse_exp2)), 4),
        "rmse_std": round(float(np.std(llo_trans_rmse_exp2)), 4)
    })
    results_records.append({
        "Experiment": "Exp 3: GDAG-GNN (Transductive LLO 5-Fold)",
        "Split": "5-Fold LLO (Transductive)",
        "rmse": round(float(np.mean(llo_trans_rmse_exp3)), 4),
        "rmse_std": round(float(np.std(llo_trans_rmse_exp3)), 4),
        "picp_90_pct": round(float(np.mean(llo_coverage_conf_trans)), 2)
    })
    results_records.append({
        "Experiment": "Exp 3: GDAG-GNN (Inductive LLO 5-Fold)",
        "Split": "5-Fold LLO (Inductive)",
        "rmse": round(float(np.mean(llo_ind_rmse_exp3)), 4),
        "rmse_std": round(float(np.std(llo_ind_rmse_exp3)), 4),
        "picp_90_pct": round(float(np.mean(llo_coverage_conf_ind)), 2)
    })

    # --------------------------------------------------------------------------
    # 9. EXPORT RESULTS & STANDALONE INFERENCE CHECKPOINT (TASK 5)
    # --------------------------------------------------------------------------
    df_results = pd.DataFrame(results_records)
    results_csv_path = "models/benchmark_results_corrected.csv"
    df_results.to_csv(results_csv_path, index=False)
    logger.info(f"Corrected benchmark results exported to {results_csv_path}")

    # Complete standalone inference checkpoint bundle
    corrected_model_path = "models/gdag_hybrid_housing_model_corrected.pt"
    torch.save({
        "model_state_dict": hybrid_model.state_dict(),
        "architecture_config": {
            "tabular_dim": len(tabular_features),
            "gnn_node_dim": len(gnn_node_cols),
            "commute_dim": len(commute_features),
            "locality_emb_dim": 32,
            "hidden_dim": 64,
            "mc_dropout": 0.20
        },
        "tabular_features": tabular_features,
        "tabular_continuous": tabular_continuous,
        "area_dummy_cols": area_dummy_cols,
        "commute_features": commute_features,
        "gnn_node_features": gnn_node_cols,
        "tab_standardizers": tab_prep.standardizers,
        "commute_standardizers": comm_prep.standardizers,
        "node_mean": node_mean,
        "node_std": node_std,
        "norm_dam": norm_DAM,
        "locality_id_map": loc_name_to_id,
        "q_hat_conformal": q_hat,
        "iqr_global_bounds": iqr_prep.global_bounds,
        "iqr_local_bounds": iqr_prep.local_bounds,
        "metadata": {
            "version": "2.0-corrected",
            "training_objective": "heteroscedastic_gaussian_nll",
            "leakage_free_preprocessing": True,
            "conformal_method": "split_conformal_absolute_residuals",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
    }, corrected_model_path)
    logger.info(f"Complete reproducible checkpoint saved to {corrected_model_path}")

    elapsed = time.time() - start_time
    logger.info(f"CORRECTED PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS")
    logger.info("=" * 80)

if __name__ == "__main__":
    run()
