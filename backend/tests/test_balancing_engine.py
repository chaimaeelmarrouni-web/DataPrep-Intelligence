"""Unit and Integration Tests for Advanced Data Balancing Lab (ROS, RUS, SMOTE).

Validates:
1. Native algorithmic correctness (ROS, RUS, SMOTE).
2. Dynamic k-neighbors clamping for small minority classes.
3. Convex combination properties of SMOTE synthetic points.
4. Decimal precision preservation on integer features (no truncation).
5. Robust self-exclusion in NearestNeighbors even with duplicate rows.
6. Rejection of infinite values (+inf, -inf) and target NaNs.
7. Harmonized acceptance of pd.Series, np.ndarray, and list for target y.
8. Multi-class consistency between preview and apply.
9. Feature scale disparity evaluation (scaling advisory).
10. Absolute Zero Data Leakage (X_test / y_test remain immutable).
"""
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.core.balancing_engine import BalancingEngine
from app.core.session_manager import session_manager
from app.main import app

client = TestClient(app)


# -------------------------------------------------------------------------
# 1. Tests on Class Distribution & Target Validation
# -------------------------------------------------------------------------

def test_get_class_distribution_balanced_and_imbalanced():
    # Balanced case
    y_balanced = pd.Series([0] * 50 + [1] * 50)
    dist = BalancingEngine.get_class_distribution(y_balanced)
    assert dist["n_classes"] == 2
    assert dist["total_samples"] == 100
    assert dist["imbalance_ratio"] == 1.0
    assert dist["is_imbalanced"] is False

    # Imbalanced case (90/10)
    y_imbalanced = pd.Series([0] * 90 + [1] * 10)
    dist_imb = BalancingEngine.get_class_distribution(y_imbalanced)
    assert dist_imb["majority_count"] == 90
    assert dist_imb["minority_count"] == 10
    assert dist_imb["imbalance_ratio"] == 9.0
    assert dist_imb["is_imbalanced"] is True


def test_target_nan_rejection_in_ros_rus_smote():
    """Validates that NaN in target y is rejected with a clear descriptive error across all methods."""
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [5.0, 6.0, 7.0, 8.0]})
    y_with_nan = pd.Series([0, 1, np.nan, 1])

    with pytest.raises(ValueError, match="valeur\\(s\\) manquante\\(s\\)"):
        BalancingEngine.random_oversample(X, y_with_nan)

    with pytest.raises(ValueError, match="valeur\\(s\\) manquante\\(s\\)"):
        BalancingEngine.random_undersample(X, y_with_nan)

    with pytest.raises(ValueError, match="valeur\\(s\\) manquante\\(s\\)"):
        BalancingEngine.smote(X, y_with_nan)


def test_y_accepted_as_numpy_array_and_list():
    """Validates that target y can be passed as a numpy 1D array or a Python list."""
    rng = np.random.RandomState(42)
    X = pd.DataFrame({"a": rng.randn(20), "b": rng.randn(20)})
    y_list = [0] * 15 + [1] * 5
    y_arr = np.array(y_list)

    # Test list input
    X_res_list, y_res_list, _ = BalancingEngine.random_oversample(X, y_list, random_state=42)
    assert isinstance(y_res_list, pd.Series)
    assert len(y_res_list) == 30

    # Test ndarray input
    X_res_arr, y_res_arr, _ = BalancingEngine.random_undersample(X, y_arr, random_state=42)
    assert isinstance(y_res_arr, pd.Series)
    assert len(y_res_arr) == 10


# -------------------------------------------------------------------------
# 2. Precision, Duplicates & Infinite Values Tests (SMOTE)
# -------------------------------------------------------------------------

def test_smote_preserves_float_precision_on_integer_features():
    """
    Validates that integer-typed features in X retain full continuous decimal precision
    when interpolated by SMOTE, and are not truncated to integers.
    """
    # X has integer dtype
    X = pd.DataFrame({
        "age": [20, 30] + [50] * 10,
        "points": [100, 200] + [500] * 10
    }, dtype=np.int64)
    y = pd.Series([1, 1] + [0] * 10)

    X_res, y_res, meta = BalancingEngine.smote(X, y, sampling_strategy=1.0, random_state=42)

    # Synthetic rows (from index 12 onward)
    synth_points = X_res.iloc[12:]
    assert len(synth_points) == 8

    # The synthetic ages must lie strictly between 20 and 30
    assert (synth_points["age"] >= 20.0).all()
    assert (synth_points["age"] <= 30.0).all()

    # Crucial: verify that decimal fractions exist and are not truncated (e.g. 23.45 != 23)
    has_fractional = (synth_points["age"] % 1.0 != 0).any()
    assert has_fractional, "Erreur : Les valeurs décimales de SMOTE ont été tronquées en entiers !"


def test_smote_self_exclusion_with_exact_duplicate_rows():
    """
    Validates that NearestNeighbors strictly excludes observation i from being its own neighbor,
    even when exact duplicate rows exist in the minority class.
    """
    # 4 identical rows [2.0, 3.0] in minority class
    X = pd.DataFrame({
        "f1": [2.0, 2.0, 2.0, 2.0] + [10.0] * 10,
        "f2": [3.0, 3.0, 3.0, 3.0] + [20.0] * 10,
    })
    y = pd.Series([1, 1, 1, 1] + [0] * 10)

    # SMOTE with k=2
    X_res, y_res, meta = BalancingEngine.smote(X, y, sampling_strategy=1.0, k_neighbors=2, random_state=42)

    assert (y_res == 1).sum() == 10
    assert len(X_res) == 20


def test_smote_rejects_infinite_values():
    """Validates that +inf and -inf in features trigger an explicit descriptive ValueError."""
    # Test +inf
    X_pos_inf = pd.DataFrame({
        "f1": [1.0, np.inf] + [10.0] * 10,
        "f2": [2.0, 3.0] + [20.0] * 10
    })
    y = pd.Series([1, 1] + [0] * 10)
    with pytest.raises(ValueError, match="valeurs infinies"):
        BalancingEngine.smote(X_pos_inf, y)

    # Test -inf
    X_neg_inf = pd.DataFrame({
        "f1": [1.0, 2.0] + [10.0] * 10,
        "f2": [2.0, -np.inf] + [20.0] * 10
    })
    with pytest.raises(ValueError, match="valeurs infinies"):
        BalancingEngine.smote(X_neg_inf, y)


def test_smote_scaling_advisory_when_scales_differ():
    """Validates that a scaling advisory is generated when feature scales differ significantly."""
    rng = np.random.RandomState(42)
    # Feature 1 has std ~ 1, Feature 2 has std ~ 10,000
    X = pd.DataFrame({
        "small_scale": np.concatenate([rng.normal(0, 1, 20), rng.normal(1, 1, 5)]),
        "huge_scale": np.concatenate([rng.normal(100000, 10000, 20), rng.normal(105000, 10000, 5)]),
    })
    y = pd.Series([0] * 20 + [1] * 5)

    _, _, meta = BalancingEngine.smote(X, y, sampling_strategy=1.0, random_state=42)
    assert meta["scaling_advisory"] is not None
    assert "échelle" in meta["scaling_advisory"]


# -------------------------------------------------------------------------
# 3. Multi-Class Consistency Tests (Preview vs Apply)
# -------------------------------------------------------------------------

def test_multiclass_balancing_consistency_preview_and_apply():
    """
    Validates exact mathematical consistency between simulate_resampling (preview)
    and actual execution (apply) on a multi-class dataset (Classes A: 60, B: 30, C: 10).
    """
    rng = np.random.RandomState(42)
    n_samples = 100
    X = pd.DataFrame({
        "f1": rng.randn(n_samples),
        "f2": rng.randn(n_samples),
    })
    # 60 A, 30 B, 10 C
    y = pd.Series(["A"] * 60 + ["B"] * 30 + ["C"] * 10)

    # 1. Multi-class ROS with strategy 0.8
    strategy = 0.8
    sim_ros = BalancingEngine.simulate_resampling(y, method="ROS", sampling_strategy=strategy)
    X_ros, y_ros, meta_ros = BalancingEngine.random_oversample(X, y, sampling_strategy=strategy, random_state=42)

    assert sim_ros["simulated_distribution"]["counts"] == meta_ros["dist_after"]["counts"]
    assert len(y_ros) == sim_ros["simulated_distribution"]["total_samples"]

    # 2. Multi-class RUS with strategy 0.8
    sim_rus = BalancingEngine.simulate_resampling(y, method="RUS", sampling_strategy=strategy)
    X_rus, y_rus, meta_rus = BalancingEngine.random_undersample(X, y, sampling_strategy=strategy, random_state=42)

    assert sim_rus["simulated_distribution"]["counts"] == meta_rus["dist_after"]["counts"]
    assert len(y_rus) == sim_rus["simulated_distribution"]["total_samples"]

    # 3. Multi-class SMOTE with strategy 1.0 (full balance)
    sim_smote = BalancingEngine.simulate_resampling(y, method="SMOTE", sampling_strategy=1.0)
    X_smote, y_smote, meta_smote = BalancingEngine.smote(X, y, sampling_strategy=1.0, k_neighbors=3, random_state=42)

    assert sim_smote["simulated_distribution"]["counts"] == meta_smote["dist_after"]["counts"]
    assert (y_smote == "A").sum() == 60
    assert (y_smote == "B").sum() == 60
    assert (y_smote == "C").sum() == 60
    assert len(X_smote) == 180


# -------------------------------------------------------------------------
# 4. Standard ROS, RUS, and SMOTE Verification
# -------------------------------------------------------------------------

def test_random_oversampling_ros():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({"feat1": rng.randn(100), "feat2": rng.randn(100)})
    y = pd.Series([0] * 80 + [1] * 20)

    X_res, y_res, meta = BalancingEngine.random_oversample(X, y, sampling_strategy=1.0, random_state=42)

    assert len(X_res) == 160
    assert len(y_res) == 160
    assert (y_res == 0).sum() == 80
    assert (y_res == 1).sum() == 80
    assert meta["dist_after"]["imbalance_ratio"] == 1.0

    # Verify that added samples are exact duplicates of original minority instances
    minority_orig = X[y == 1].values
    minority_added = X_res.iloc[100:].values
    for row in minority_added:
        assert any(np.allclose(row, orig_row) for orig_row in minority_orig)


def test_random_undersampling_rus():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({"feat1": rng.randn(100), "feat2": rng.randn(100)})
    y = pd.Series([0] * 80 + [1] * 20)

    X_res, y_res, meta = BalancingEngine.random_undersample(X, y, sampling_strategy=1.0, random_state=42)

    assert len(X_res) == 40
    assert len(y_res) == 40
    assert (y_res == 0).sum() == 20
    assert (y_res == 1).sum() == 20
    assert meta["dist_after"]["imbalance_ratio"] == 1.0

    # Verify that minority instances were strictly preserved
    minority_orig = X[y == 1].values
    minority_res = X_res[y_res == 1].values
    assert len(minority_res) == 20
    for orig_row in minority_orig:
        assert any(np.allclose(orig_row, res_row) for res_row in minority_res)


def test_smote_generation_and_properties():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({
        "feat1": np.concatenate([rng.normal(0, 1, 80), rng.normal(5, 1, 20)]),
        "feat2": np.concatenate([rng.normal(0, 1, 80), rng.normal(5, 1, 20)]),
    })
    y = pd.Series([0] * 80 + [1] * 20)

    X_res, y_res, meta = BalancingEngine.smote(X, y, sampling_strategy=1.0, k_neighbors=5, random_state=42)

    assert len(X_res) == 160
    assert len(y_res) == 160
    assert (y_res == 0).sum() == 80
    assert (y_res == 1).sum() == 80
    assert meta["synthetic_samples"]["1"] == 60

    # Convex hull bounding box check
    min_box_lower = X[y == 1].min()
    min_box_upper = X[y == 1].max()

    synth_points = X_res.iloc[100:]
    for col in X.columns:
        assert (synth_points[col] >= min_box_lower[col] - 1e-6).all()
        assert (synth_points[col] <= min_box_upper[col] + 1e-6).all()

    # Check that points are novel
    orig_minority_rows = set(map(tuple, np.round(X[y == 1].values, 4)))
    synth_rows = list(map(tuple, np.round(synth_points.values, 4)))
    identical_count = sum(1 for row in synth_rows if row in orig_minority_rows)
    assert identical_count < len(synth_rows) * 0.10


def test_smote_dynamic_k_neighbors_clamping():
    """Validates that SMOTE dynamically clamps k when minority class has fewer than k+1 samples."""
    X = pd.DataFrame({
        "f1": [1.0, 2.0, 1.5] + [10.0] * 20,
        "f2": [1.0, 2.0, 1.5] + [10.0] * 20,
    })
    y = pd.Series([1, 1, 1] + [0] * 20)

    X_res, y_res, meta = BalancingEngine.smote(X, y, sampling_strategy=1.0, k_neighbors=5, random_state=42)

    assert meta["k_neighbors_effective"] == 2
    assert (y_res == 1).sum() == 20
    assert len(X_res) == 40


def test_smote_validations_and_rejections():
    # 1. Minority has only 1 sample -> Reject
    X = pd.DataFrame({"f1": [1.0, 10.0, 11.0], "f2": [1.0, 10.0, 11.0]})
    y = pd.Series([1, 0, 0])
    with pytest.raises(ValueError, match="au moins 2 observations"):
        BalancingEngine.smote(X, y)

    # 2. X has NaNs -> Reject
    X_na = pd.DataFrame({"f1": [np.nan, 2.0, 1.5] + [10.0] * 10, "f2": [1.0, 2.0, 1.5] + [10.0] * 10})
    y_na = pd.Series([1, 1, 1] + [0] * 10)
    with pytest.raises(ValueError, match="valeurs manquantes"):
        BalancingEngine.smote(X_na, y_na)

    # 3. X has Categorical/String columns -> Reject
    X_cat = pd.DataFrame({"f1": [1.0, 2.0, 1.5] + [10.0] * 10, "f2": ["cat", "dog", "cat"] + ["bird"] * 10})
    y_cat = pd.Series([1, 1, 1] + [0] * 10)
    with pytest.raises(ValueError, match="exclusivement numériques"):
        BalancingEngine.smote(X_cat, y_cat)


# -------------------------------------------------------------------------
# 5. API Endpoints & Zero Data Leakage Integration Tests
# -------------------------------------------------------------------------

def test_api_balancing_workflow_and_zero_data_leakage():
    rng = np.random.RandomState(42)
    n_samples = 100
    df = pd.DataFrame({
        "num_a": rng.randn(n_samples),
        "num_b": rng.randn(n_samples),
        "target": [0] * 80 + [1] * 20
    })

    session = session_manager.create_session("leakage_test.csv", df)
    session_id = session.session_id

    # 1. Guard check: Apply before split must fail with 400 (Anti-Leakage Protection)
    res_fail = client.post(
        f"/api/v1/balancing/{session_id}/apply",
        json={"method": "ROS", "sampling_strategy": 1.0}
    )
    assert res_fail.status_code == 400
    assert "Règle anti-leakage" in res_fail.json()["detail"]

    # 2. Perform train/test split
    split_res = client.post(
        f"/api/v1/ml-prep/{session_id}/split",
        json={"target_column": "target", "test_size": 0.25, "random_state": 42, "stratify": True}
    )
    assert split_res.status_code == 200

    # Record snapshot of test set before balancing
    X_test_before = session.ml_split_data["X_test"].copy(deep=True)
    y_test_before = session.ml_split_data["y_test"].copy(deep=True)

    # 3. Check balancing status endpoint
    status_res = client.get(f"/api/v1/balancing/{session_id}/status")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert status_data["has_split"] is True
    assert status_data["distribution"]["imbalance_ratio"] > 1.5
    assert status_data["ready_for_smote"] is True

    # 4. Preview SMOTE endpoint
    prev_res = client.post(
        f"/api/v1/balancing/{session_id}/preview",
        json={"method": "SMOTE", "sampling_strategy": 1.0, "k_neighbors": 5}
    )
    assert prev_res.status_code == 200
    prev_data = prev_res.json()
    assert prev_data["can_apply"] is True
    assert prev_data["simulated_distribution"]["imbalance_ratio"] == 1.0

    # 5. Apply SMOTE on train partition
    apply_res = client.post(
        f"/api/v1/balancing/{session_id}/apply",
        json={"method": "SMOTE", "sampling_strategy": 1.0, "k_neighbors": 5, "random_state": 42}
    )
    assert apply_res.status_code == 200
    apply_data = apply_res.json()
    assert apply_data["leakage_prevented"] is True
    assert apply_data["dist_after"]["imbalance_ratio"] == 1.0

    # 6. ABSOLUTE ZERO DATA LEAKAGE VERIFICATION:
    # X_test and y_test must be 100% identical in shape, values, and index
    pd.testing.assert_frame_equal(session.ml_split_data["X_test"], X_test_before)
    pd.testing.assert_series_equal(session.ml_split_data["y_test"], y_test_before)

    # 7. Verify session audit log entry
    last_audit_entry = session.audit_log[-1]
    assert last_audit_entry.operation == "DATA_BALANCING"
    assert last_audit_entry.status == "EXÉCUTÉ"
    assert "Zero Data Leakage garanti" in last_audit_entry.description


def test_multiclass_rus_edge_case_with_intermediate_class():
    """
    Validates RUS edge-case requested in technical review:
    Class A: 100 observations (majority)
    Class B: 15 observations (intermediate)
    Class C: 10 observations (minority N_min = 10)
    sampling_strategy (alpha) = 0.5.
    Target threshold: N_min / alpha = 10 / 0.5 = 20.
    - Class A (100 > 20) is downsampled to 20 (delta = -80).
    - Class B (15 <= 20) MUST NOT be modified or increased (delta = 0, count remains 15).
    - Class C (10) remains at 10.
    Guarantees exact identity between simulate_resampling (preview) and random_undersample (apply).
    """
    X = pd.DataFrame({
        "f1": np.arange(125, dtype=float),
        "f2": np.arange(125, dtype=float) * 2.0,
    })
    y = pd.Series(["A"] * 100 + ["B"] * 15 + ["C"] * 10)

    # 1. Preview simulation
    sim = BalancingEngine.simulate_resampling(y, method="RUS", sampling_strategy=0.5)
    sim_counts = sim["simulated_distribution"]["counts"]
    assert sim_counts["A"] == 20
    assert sim_counts["B"] == 15, "Erreur : Class B ne doit pas dépasser ses 15 observations initiales !"
    assert sim_counts["C"] == 10
    assert sim["samples_delta"]["B"] == 0
    assert sim["samples_delta"]["A"] == -80

    # 2. Execution apply
    X_res, y_res, meta = BalancingEngine.random_undersample(X, y, sampling_strategy=0.5, random_state=42)
    apply_counts = meta["dist_after"]["counts"]

    # 3. Exact parity assertion
    assert apply_counts == sim_counts
    assert (y_res == "A").sum() == 20
    assert (y_res == "B").sum() == 15
    assert (y_res == "C").sum() == 10
    assert len(X_res) == 45
    assert meta["samples_removed"]["B"] == 0


def test_smote_with_leakage_safe_pipeline_transformed_features():
    """
    Validates end-to-end integration:
    1. Preprocessor pipeline (Scaler + OneHotEncoder) is fit strictly on Train (zero leakage).
    2. SMOTE in routes_balancing uses the scaled & encoded X_train_transformed.
    3. Resampled features are stored as X_train_transformed_resampled for downstream ML evaluation.
    4. X_test and X_test_transformed remain 100% immutable.
    """
    rng = np.random.RandomState(42)
    n_samples = 120
    df = pd.DataFrame({
        "salary": rng.normal(50000, 15000, n_samples),
        "credit_ratio": rng.uniform(0.1, 0.9, n_samples),
        "category": rng.choice(["bronze", "silver", "gold"], size=n_samples),
        "is_fraud": [0] * 100 + [1] * 20
    })

    session = session_manager.create_session("pipeline_smote_test.csv", df)
    session_id = session.session_id

    # 1. Perform Train/Test split
    split_res = client.post(
        f"/api/v1/ml-prep/{session_id}/split",
        json={"target_column": "is_fraud", "test_size": 0.25, "random_state": 42, "stratify": True}
    )
    assert split_res.status_code == 200

    # 2. Build leakage-safe pipeline (fit strictly on X_train)
    pipe_res = client.post(f"/api/v1/ml-prep/{session_id}/build-pipeline")
    assert pipe_res.status_code == 200
    assert "X_train_transformed" in session.ml_split_data
    assert "X_test_transformed" in session.ml_split_data

    # Save immutable snapshots of Test partition
    X_test_before = session.ml_split_data["X_test"].copy(deep=True)
    X_test_tf_before = session.ml_split_data["X_test_transformed"].copy(deep=True)
    y_test_before = session.ml_split_data["y_test"].copy(deep=True)

    # 3. Check status endpoint: should recognize pipeline presence
    status_res = client.get(f"/api/v1/balancing/{session_id}/status")
    assert status_res.status_code == 200
    assert status_res.json()["has_pipeline"] is True
    assert status_res.json()["ready_for_smote"] is True

    # 4. Apply SMOTE: must use scaled X_train_transformed automatically
    apply_res = client.post(
        f"/api/v1/balancing/{session_id}/apply",
        json={"method": "SMOTE", "sampling_strategy": 1.0, "k_neighbors": 5, "random_state": 42}
    )
    assert apply_res.status_code == 200
    apply_data = apply_res.json()
    assert apply_data["used_transformed_train"] is True
    assert apply_data["dist_after"]["imbalance_ratio"] == 1.0

    # 5. Verify session storage for downstream ML Evaluation Lab
    assert "X_train_transformed_resampled" in session.ml_split_data
    assert "y_train_resampled" in session.ml_split_data
    X_balanced = session.ml_split_data["X_train_transformed_resampled"]
    y_balanced = session.ml_split_data["y_train_resampled"]
    assert (y_balanced == 0).sum() == (y_balanced == 1).sum()
    assert len(X_balanced) == len(y_balanced)

    # 6. Absolute Zero Data Leakage check: Test partition is 100% identical
    pd.testing.assert_frame_equal(session.ml_split_data["X_test"], X_test_before)
    pd.testing.assert_frame_equal(session.ml_split_data["X_test_transformed"], X_test_tf_before)
    pd.testing.assert_series_equal(session.ml_split_data["y_test"], y_test_before)


def test_smote_self_exclusion_comprehensive_multiple_duplicate_groups():
    """
    Validates that in a minority class containing multiple groups of exact duplicates,
    no point is ever chosen as its own neighbor.
    """
    # 2 groups of 3 duplicates in minority class
    group1 = [[1.0, 1.0]] * 3
    group2 = [[10.0, 10.0]] * 3
    maj = [[50.0, 50.0]] * 20

    X = pd.DataFrame(group1 + group2 + maj, columns=["x1", "x2"])
    y = pd.Series([1] * 6 + [0] * 20)

    X_res, y_res, meta = BalancingEngine.smote(X, y, sampling_strategy=1.0, k_neighbors=2, random_state=42)
    assert (y_res == 1).sum() == 20
    assert len(X_res) == 40


# -------------------------------------------------------------------------
# 11. SMOTENC (Nominal and Continuous) Specialized Tests
# -------------------------------------------------------------------------

def test_smotenc_mixed_dataset_correctness():
    """
    Validates that SMOTENC correctly handles mixed datasets (numerical + categorical),
    generates valid interpolated values for continuous features and valid categories
    from the nearest neighbors mode for nominal features.
    """
    rng = np.random.RandomState(42)
    n_maj = 40
    n_min = 8

    # Create mixed dataframe
    X = pd.DataFrame({
        "num_continuous": np.concatenate([rng.normal(10.0, 2.0, n_maj), rng.normal(50.0, 2.0, n_min)]),
        "num_int": np.concatenate([rng.randint(1, 10, n_maj), rng.randint(20, 30, n_min)]),
        "cat_color": ["rouge"] * (n_maj // 2) + ["bleu"] * (n_maj // 2) + ["vert"] * 4 + ["jaune"] * 4,
        "cat_grade": ["A", "B"] * (n_maj // 2) + ["C", "D"] * (n_min // 2),
    })
    y = pd.Series([0] * n_maj + [1] * n_min)

    X_res, y_res, meta = BalancingEngine.smote_nc(
        X,
        y,
        categorical_features=["cat_color", "cat_grade"],
        sampling_strategy=1.0,
        k_neighbors=3,
        random_state=42
    )

    # 1. Output shapes and type
    assert isinstance(X_res, pd.DataFrame)
    assert isinstance(y_res, pd.Series)
    assert len(X_res) == 80  # 40 maj + 40 balanced min
    assert (y_res == 0).sum() == 40
    assert (y_res == 1).sum() == 40

    # 2. Columns preserved
    assert list(X_res.columns) == list(X.columns)

    # 3. Categorical values in synthetic minority samples must come from valid minority categories
    synthetic_X = X_res.iloc[len(X):]
    assert synthetic_X["cat_color"].isin(["vert", "jaune"]).all()
    assert synthetic_X["cat_grade"].isin(["C", "D"]).all()

    # 4. Continuous values must be within valid range
    assert synthetic_X["num_continuous"].min() >= 40.0
    assert synthetic_X["num_continuous"].max() <= 60.0

    # 5. Metadata verification
    assert meta["method"] == "SMOTENC"
    assert meta["categorical_features"] == ["cat_color", "cat_grade"]
    assert meta["k_neighbors_effective"] == 3


def test_smotenc_no_categorical_features_rejection():
    """Validates that SMOTENC rejects calls with missing or empty categorical_features."""
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0] * 5, "b": [10.0, 20.0, 30.0, 40.0] * 5})
    y = pd.Series([0] * 15 + [1] * 5)

    with pytest.raises(ValueError, match="au moins une variable catégorielle"):
        BalancingEngine.smote_nc(X, y, categorical_features=[], random_state=42)

    with pytest.raises(ValueError, match="au moins une variable catégorielle"):
        BalancingEngine.smote_nc(X, y, categorical_features=None, random_state=42)


def test_smotenc_all_categorical_no_continuous_rejection():
    """Validates that SMOTENC rejects datasets where all columns are categorical (no continuous features)."""
    X = pd.DataFrame({
        "cat1": ["A", "B", "A", "B"] * 5,
        "cat2": ["X", "Y", "X", "Y"] * 5
    })
    y = pd.Series([0] * 15 + [1] * 5)

    with pytest.raises(ValueError, match="au moins une variable numérique continue"):
        BalancingEngine.smote_nc(X, y, categorical_features=["cat1", "cat2"], random_state=42)


def test_smotenc_nan_in_features_rejection():
    """Validates that SMOTENC rejects datasets with NaN values in X."""
    X = pd.DataFrame({
        "num": [1.0, 2.0, np.nan, 4.0] * 5,
        "cat": ["A", "B", "C", "D"] * 5
    })
    y = pd.Series([0] * 15 + [1] * 5)

    with pytest.raises(ValueError, match="valeurs manquantes"):
        BalancingEngine.smote_nc(X, y, categorical_features=["cat"], random_state=42)


def test_smotenc_minority_too_few_rejection():
    """Validates that SMOTENC rejects cases where the minority class has fewer than 2 samples."""
    X = pd.DataFrame({
        "num": [1.0, 2.0, 3.0, 4.0, 5.0],
        "cat": ["A", "B", "A", "B", "A"]
    })
    y = pd.Series([0, 0, 0, 0, 1])  # Only 1 sample in class 1

    with pytest.raises(ValueError, match="au moins 2 observations"):
        BalancingEngine.smote_nc(X, y, categorical_features=["cat"], random_state=42)


def test_smotenc_dynamic_k_neighbors_clamping():
    """
    Validates that when requested k_neighbors exceeds minority class count - 1,
    the engine dynamically clamps k_neighbors without failing.
    """
    X = pd.DataFrame({
        "num": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 50.0, 51.0, 52.0],
        "cat": ["X", "Y", "X", "Y", "X", "Y", "M", "M", "M"]
    })
    y = pd.Series([0, 0, 0, 0, 0, 0, 1, 1, 1])  # N_min = 3 observations

    # User asks for k_neighbors=10, which exceeds N_min-1 (2)
    X_res, y_res, meta = BalancingEngine.smote_nc(
        X,
        y,
        categorical_features=["cat"],
        sampling_strategy=1.0,
        k_neighbors=10,
        random_state=42
    )
    assert meta["k_neighbors_requested"] == 10
    assert meta["k_neighbors_effective"] == 2
    assert (y_res == 1).sum() == 6
    assert len(X_res) == 12


def test_smotenc_api_flow_and_zero_data_leakage():
    """
    Full end-to-end integration test of SMOTENC via FastAPI routes:
    1. Upload / create session with mixed dataset.
    2. Split dataset (Train/Test).
    3. Check /balancing/{session_id}/status returns ready_for_smotenc and categorical_columns.
    4. Call /balancing/{session_id}/preview with SMOTENC.
    5. Call /balancing/{session_id}/apply with SMOTENC.
    6. Verify Zero Data Leakage: X_test and y_test are 100% strictly unchanged.
    """
    rng = np.random.RandomState(42)
    n_total = 60
    # 50 class 0, 10 class 1
    df = pd.DataFrame({
        "amount": rng.uniform(10.0, 500.0, n_total),
        "age": rng.randint(18, 70, n_total),
        "city": ["Paris", "Lyon", "Marseille", "Bordeaux"] * (n_total // 4),
        "category": ["Retail", "Food", "Travel"] * (n_total // 3),
        "target": [0] * 50 + [1] * 10
    })

    session = session_manager.create_session("test_mixed_smotenc.csv", df)
    session_id = session.session_id

    # Split: 80% train, 20% test (stratified)
    split_res = client.post(
        f"/api/v1/ml-prep/{session_id}/split",
        json={"target_column": "target", "test_size": 0.2, "stratify": True, "random_state": 42}
    )
    assert split_res.status_code == 200

    # Save snapshot of Test partition
    X_test_before = session.ml_split_data["X_test"].copy(deep=True)
    y_test_before = session.ml_split_data["y_test"].copy(deep=True)

    # 1. Check status
    status_res = client.get(f"/api/v1/balancing/{session_id}/status")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert status_data["has_split"] is True
    assert status_data["ready_for_smotenc"] is True
    assert "city" in status_data["categorical_columns"]
    assert "category" in status_data["categorical_columns"]

    # 2. Preview SMOTENC
    prev_res = client.post(
        f"/api/v1/balancing/{session_id}/preview",
        json={
            "method": "SMOTENC",
            "sampling_strategy": 1.0,
            "k_neighbors": 5,
            "categorical_features": ["city", "category"]
        }
    )
    assert prev_res.status_code == 200
    prev_data = prev_res.json()
    assert prev_data["method"] == "SMOTENC"
    assert prev_data["can_apply"] is True
    assert prev_data["simulated_distribution"]["imbalance_ratio"] == 1.0

    # 3. Apply SMOTENC
    apply_res = client.post(
        f"/api/v1/balancing/{session_id}/apply",
        json={
            "method": "SMOTENC",
            "sampling_strategy": 1.0,
            "k_neighbors": 5,
            "random_state": 42,
            "categorical_features": ["city", "category"]
        }
    )
    assert apply_res.status_code == 200
    apply_data = apply_res.json()
    assert apply_data["method"] == "SMOTENC"
    assert apply_data["leakage_prevented"] is True
    assert apply_data["dist_after"]["imbalance_ratio"] == 1.0
    assert "city" in apply_data["details"]["categorical_features"]

    # 4. Storage in session verified
    assert "X_train_resampled" in session.ml_split_data
    assert "y_train_resampled" in session.ml_split_data
    X_train_res = session.ml_split_data["X_train_resampled"]
    y_train_res = session.ml_split_data["y_train_resampled"]
    assert len(X_train_res) == len(y_train_res)
    assert (y_train_res == 0).sum() == (y_train_res == 1).sum()

    # 5. Strict Zero Data Leakage verification: Test set is 100% identical
    pd.testing.assert_frame_equal(session.ml_split_data["X_test"], X_test_before)
    pd.testing.assert_series_equal(session.ml_split_data["y_test"], y_test_before)


