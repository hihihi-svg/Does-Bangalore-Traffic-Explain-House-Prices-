"""
Automated Validation Suite for Standalone Inference Engine (predict.py)
=======================================================================
Verifies:
1. Standalone checkpoint bundle loading (zero CSV dependencies).
2. Exact target inverse transformations (ln(Price_Lakhs) -> Lakhs & INR).
3. Conformal prediction interval calculations and multiplicative symmetry.
4. Robust input validation (rejection of unknown localities and invalid inputs).
5. Numerical consistency against known test set examples.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import math
import numpy as np
import pandas as pd
import torch

from scripts.predict import StandaloneHousingPredictor

def test_1_standalone_checkpoint_loading():
    print("[TEST 1] Testing Standalone Checkpoint Loading...")
    engine = StandaloneHousingPredictor("models/gdag_hybrid_housing_model_corrected.pt")
    assert engine.model is not None, "Model failed to instantiate."
    assert engine.q_hat > 0, "Conformal q_hat is invalid."
    assert len(engine.canonical_names) == 152, f"Expected 152 canonical localities, got {len(engine.canonical_names)}"
    assert engine.norm_dam_tensor.shape == (152, 152), "norm_dam shape mismatch."
    assert engine.node_tensor.shape == (152, 11), "node_tensor shape mismatch."
    print("  --> PASS: Checkpoint bundle loaded standalone with all 152 localities and graph tensors.")

def test_2_input_validation_and_locality_rejection():
    print("[TEST 2] Testing Strict Input Validation...")
    engine = StandaloneHousingPredictor("models/gdag_hybrid_housing_model_corrected.pt")
    
    # 1. Unknown locality
    try:
        engine.predict(bhk=2, total_sqft=1200, locality="Atlantis Ocean View")
        assert False, "Should have rejected unknown locality 'Atlantis Ocean View'"
    except ValueError as e:
        assert "Unknown locality" in str(e)
        print(f"  --> PASS: Rejected unknown locality ({e})")
        
    # 2. Invalid BHK
    try:
        engine.predict(bhk=-2, total_sqft=1200, locality="Whitefield")
        assert False, "Should have rejected negative BHK"
    except ValueError as e:
        assert "Invalid BHK" in str(e)
        print("  --> PASS: Rejected negative BHK.")
        
    # 3. Invalid square footage
    try:
        engine.predict(bhk=2, total_sqft=50, locality="Whitefield")
        assert False, "Should have rejected tiny sqft"
    except ValueError as e:
        assert "Invalid square footage" in str(e)
        print("  --> PASS: Rejected invalid square footage.")

def test_3_target_inversion_and_interval_space():
    print("[TEST 3] Testing Target Inverse Transformation & Interval Space...")
    engine = StandaloneHousingPredictor("models/gdag_hybrid_housing_model_corrected.pt")
    res = engine.predict(bhk=3, total_sqft=1500, locality="Bellandur", area_type="Super built-up  Area")
    
    v = res["valuation"]
    c = res["conformal_interval_90"]
    
    # Exact Lakhs -> INR conversion check
    expected_inr = int(round(v["expected_price_lakhs"] * 100000.0))
    assert abs(v["expected_price_inr"] - expected_inr) <= 1, "INR conversion mismatch."
    
    # Multiplicative conformal ratio check: upper / lower = exp(2 * q_hat)
    expected_ratio = math.exp(2.0 * c["q_hat"])
    actual_ratio = c["upper_lakhs"] / c["lower_lakhs"]
    assert abs(actual_ratio - expected_ratio) < 0.01, f"Conformal multiplicative ratio mismatch: {actual_ratio} vs {expected_ratio}"
    
    # Monotonicity check
    assert c["lower_lakhs"] < v["expected_price_lakhs"] < c["upper_lakhs"], "Conformal interval does not bracket mean prediction."
    assert c["width_lakhs"] == round(c["upper_lakhs"] - c["lower_lakhs"], 2)
    print(f"  --> PASS: Target inversion verified. Multiplicative ratio = {actual_ratio:.3f} matches exp(2*q_hat) = {expected_ratio:.3f}.")

def test_4_numerical_consistency_with_test_listings():
    print("[TEST 4] Testing Numerical Consistency Against Test Set Listings...")
    df = pd.read_csv("data/bangalore_housing_spatial_commute_dataset.csv")
    test_samples = df[df['split_random'] == 'test'].head(5)
    
    engine = StandaloneHousingPredictor("models/gdag_hybrid_housing_model_corrected.pt")
    
    errors = []
    for _, row in test_samples.iterrows():
        actual_price_lakhs = float(row['price_lakhs'])
        res = engine.predict(
            bhk=int(row['bhk']),
            total_sqft=float(row['total_sqft_cleaned']),
            locality=row['canonical_locality_name'],
            bath=int(row['bath_cleaned']),
            balcony=int(row['balcony_cleaned']),
            area_type=row['area_type']
        )
        pred_lakhs = res["valuation"]["expected_price_lakhs"]
        log_err = abs(math.log(pred_lakhs) - math.log(actual_price_lakhs))
        errors.append(log_err)
        print(f"  Locality: {row['canonical_locality_name']:<22} | Actual: ₹{actual_price_lakhs:>6.1f} L | Predicted: ₹{pred_lakhs:>6.1f} L | Log Error: {log_err:.4f}")
        
    mean_log_err = np.mean(errors)
    assert mean_log_err < 0.35, f"Mean log error too high: {mean_log_err}"
    print(f"  --> PASS: Mean test sample log error = {mean_log_err:.4f} closely aligns with test RMSE (0.2399).")

def run_all_inference_tests():
    print("=" * 80)
    print("RUNNING STANDALONE INFERENCE ENGINE VALIDATION SUITE")
    print("=" * 80)
    test_1_standalone_checkpoint_loading()
    test_2_input_validation_and_locality_rejection()
    test_3_target_inversion_and_interval_space()
    test_4_numerical_consistency_with_test_listings()
    print("=" * 80)
    print("ALL STANDALONE INFERENCE TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    run_all_inference_tests()
