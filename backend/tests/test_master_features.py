"""Comprehensive tests for Master Features:
- Learning Paradigm Intelligence
- Advanced Transformations & Math Feature Engineering
- Feature Selection (Variance, Correlation, Mutual Info)
- Data Readiness Score
- Data Leakage Guardian
- What-If Experiment Lab
- Smart Pipeline Builder & Python Code Generation
- Dataset Versioning
"""
import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.core.session_manager import session_manager
from app.core.learning_paradigm_engine import LearningParadigmEngine, LearningParadigm, SubTask
from app.core.transformation_engine import TransformationEngine
from app.core.feature_selection_engine import FeatureSelectionEngine
from app.core.data_readiness_engine import DataReadinessEngine
from app.core.leakage_guardian_engine import LeakageGuardianEngine
from app.core.pipeline_builder_engine import PipelineBuilderEngine
from app.core.experiment_lab_engine import ExperimentLabEngine

client = TestClient(app)

@pytest.fixture
def sample_dataset():
    np.random.seed(42)
    n = 120
    df = pd.DataFrame({
        "client_id": [f"ID_{i}" for i in range(n)],
        "age": np.random.randint(18, 70, n),
        "income": np.random.exponential(scale=30000, size=n) + 15000,
        "credit_score": np.random.normal(loc=650, scale=80, size=n),
        "collinear_income": np.nan,  # Will fill with 0.99*income
        "category": np.random.choice(["Tier1", "Tier2", "Tier3"], size=n),
        "is_fraud": np.random.choice([0, 1], size=n, p=[0.85, 0.15]),
    })
    df["collinear_income"] = df["income"] * 1.02 + np.random.normal(0, 50, n)
    # Add a few missing cells
    df.loc[0:4, "credit_score"] = np.nan
    return df

def test_learning_paradigm_candidate_target_ranking(sample_dataset):
    """Verifies that 'is_fraud' is scored high as a binary classification target and 'client_id' is penalized."""
    analysis = LearningParadigmEngine.analyze_dataset(sample_dataset)
    candidates = {c["column"]: c for c in analysis["candidate_targets"]}

    assert "is_fraud" in candidates
    assert candidates["is_fraud"]["target_score"] >= 0.50
    assert candidates["is_fraud"]["suggested_subtask"] == SubTask.BINARY_CLASSIFICATION.value

    # client_id should have low score due to identifier penalty
    assert candidates["client_id"]["target_score"] < 0.20
    assert any(e["factor"] == "IDENTIFIER_PENALTY" for e in candidates["client_id"]["evidence"])

def test_learning_paradigm_regression_detection():
    """Verifies that a continuous price target is recognized as regression."""
    np.random.seed(42)
    df = pd.DataFrame({
        "sqft": np.random.uniform(500, 3000, 100),
        "bedrooms": np.random.randint(1, 5, 100),
        "house_price": np.random.uniform(100000, 800000, 100),
    })
    analysis = LearningParadigmEngine.analyze_dataset(df)
    assert analysis["recommended_target"] == "house_price"
    assert analysis["recommended_subtask"] == SubTask.REGRESSION.value

def test_advanced_power_transform_box_cox_and_yeo_johnson():
    """Tests power transformations and ensures Box-Cox rejects non-positive values."""
    np.random.seed(42)
    df_pos = pd.DataFrame({"pos_feature": np.random.exponential(5, 50) + 1.0})
    df_transformed, info = TransformationEngine.power_transform(df_pos, ["pos_feature"], method="BOX_COX")
    assert "pos_feature" in df_transformed.columns
    assert info["method"] == "BOX_COX"

    # Box-Cox must reject values <= 0
    df_with_neg = pd.DataFrame({"neg_feature": [-2.0, 0.0, 5.0, 10.0]})
    with pytest.raises(ValueError, match="Box-Cox requiert x > 0"):
        TransformationEngine.power_transform(df_with_neg, ["neg_feature"], method="BOX_COX")

    # Yeo-Johnson must accept values <= 0
    df_yj, info_yj = TransformationEngine.power_transform(df_with_neg, ["neg_feature"], method="YEO_JOHNSON")
    assert len(df_yj) == 4
    assert info_yj["method"] == "YEO_JOHNSON"

def test_feature_engineering_math_and_binning():
    """Verifies ratio feature creation and quantile binning."""
    df = pd.DataFrame({
        "revenue": [100.0, 200.0, 300.0, 400.0],
        "cost": [50.0, 100.0, 150.0, 200.0]
    })
    df_res, info = TransformationEngine.create_math_feature(df, "revenue", "cost", operation="RATIO")
    assert "revenue_ratio_cost" in df_res.columns
    assert np.allclose(df_res["revenue_ratio_cost"], 2.0)

    # Binning
    df_binned, info_bin = TransformationEngine.bin_feature(df, "revenue", n_bins=2, strategy="EQUAL_WIDTH")
    assert "revenue_bin_2" in df_binned.columns
    assert df_binned["revenue_bin_2"].nunique() == 2

def test_feature_selection_variance_and_correlation(sample_dataset):
    """Verifies variance threshold drops zero-variance columns and correlation filter removes collinear features."""
    df = sample_dataset.copy()
    df["constant_col"] = 42.0

    # Variance threshold
    df_var, info_var = FeatureSelectionEngine.apply_variance_threshold(df, threshold=0.001)
    assert "constant_col" in info_var["dropped_columns"]
    assert "constant_col" not in df_var.columns

    # Correlation filter
    df_corr, info_corr = FeatureSelectionEngine.apply_correlation_filter(df_var, threshold=0.95, target_column="is_fraud")
    assert len(info_corr["dropped_columns"]) >= 1

def test_data_readiness_score_computation(sample_dataset):
    """Verifies transparent 0-100 DRS score calculation and component deductions."""
    res = DataReadinessEngine.calculate_readiness_score(
        sample_dataset,
        target_column="is_fraud",
        learning_paradigm=LearningParadigm.SUPERVISED_CLASSIFICATION.value
    )
    assert 0 <= res["overall_score"] <= 100
    assert "components" in res
    assert "completeness" in res["components"]
    assert "prescriptive_actions" in res
    assert len(res["deductions"]) > 0

def test_leakage_guardian_detects_target_leakage():
    """Verifies detection of high correlation target leakage."""
    np.random.seed(42)
    n = 100
    target = np.random.choice([0, 1], n)
    df = pd.DataFrame({
        "feature_ok": np.random.randn(n),
        "leakage_feature": target.astype(float) * 0.999 + np.random.normal(0, 0.001, n),
        "target": target
    })
    audit = LeakageGuardianEngine.audit_leakage_risks(df, target_column="target")
    assert audit["critical_count"] >= 1
    leaks = [f for f in audit["findings"] if f["category"] == "TARGET_LEAKAGE"]
    assert len(leaks) >= 1
    assert leaks[0]["feature"] == "leakage_feature"

def test_what_if_experiment_lab(sample_dataset):
    """Verifies empirical What-If benchmarks return real computed statistics."""
    res = ExperimentLabEngine.compare_imputation_strategies(sample_dataset, "credit_score")
    assert res["feature"] == "credit_score"
    assert len(res["benchmarks"]) >= 2
    for b in res["benchmarks"]:
        assert "latency_ms" in b
        assert "new_mean" in b

def test_pipeline_builder_and_code_generation(sample_dataset):
    """Verifies pipeline steps recommendation and python script export."""
    steps = PipelineBuilderEngine.recommend_pipeline(
        sample_dataset,
        target_column="is_fraud",
        learning_paradigm="SUPERVISED_CLASSIFICATION",
        problem_type="BINARY_CLASSIFICATION"
    )
    assert len(steps) >= 3

    code = PipelineBuilderEngine.generate_python_code(
        "test.csv",
        steps,
        target_column="is_fraud"
    )
    assert "import pandas as pd" in code
    assert "ColumnTransformer" in code
    assert "X_train, X_test, y_train, y_test" in code

def test_dataset_versioning_and_rollback(sample_dataset):
    """Verifies creating checkpoints and rolling back to earlier versions."""
    session = session_manager.create_session("version_test.csv", sample_dataset)

    # Checkpoint v1
    v1 = session.create_checkpoint("Avant modifications")
    assert v1["version"] == "v1"

    # Drop column
    df_dropped = session.df_current.drop(columns=["client_id"])
    session.commit_transformation(df_dropped, "DROP", ["client_id"], {}, "Drop client_id")
    assert "client_id" not in session.df_current.columns

    # Restore v1
    ok = session.restore_checkpoint("v1")
    assert ok is True
    assert "client_id" in session.df_current.columns

def test_exact_8_axis_diagnostics(sample_dataset):
    """Verifies that IntelligenceEngine produces exactly 8 axes, numbered 1 to 8 without gaps."""
    from app.core.intelligence_engine import IntelligenceEngine

    diagnoses = IntelligenceEngine.synthesize_diagnostics(
        df=sample_dataset,
        target_column="is_fraud",
        learning_paradigm="SUPERVISED_CLASSIFICATION"
    )

    assert len(diagnoses) == 8
    axis_numbers = [d["axis_number"] for d in diagnoses]
    assert axis_numbers == [1, 2, 3, 4, 5, 6, 7, 8]

    # Verify each diagnosis has required academic fields
    for d in diagnoses:
        assert "id" in d
        assert "title" in d
        assert "severity" in d
        assert d["severity"] in ["CRITICAL", "WARNING", "INFO", "CONFORME"]
        assert "problem" in d
        assert "numerical_evidence" in d
        assert "reasoning" in d
        assert "proposed_solution" in d
        assert "scientific_justification" in d
        assert "expected_impact" in d
        assert "limitations" in d
        assert "alternatives" in d
        assert "action_tab" in d

def test_sample_banking_fraud_benchmark_dataset():
    """Verifies that the banking fraud benchmark dataset conforms to all 14 required columns and properties."""
    from scripts.generate_fraud_dataset import generate_fraud_dataset
    df = generate_fraud_dataset(500)
    expected_cols = [
        "transaction_id", "client_id", "date", "heure", "montant", "devise",
        "type_transaction", "lieu", "canal", "moyen_paiement",
        "categorie_commerce", "device_utilise", "score_risque_client", "is_fraud"
    ]
    assert list(df.columns) == expected_cols
    assert df.shape == (500, 14)
    assert set(df["is_fraud"].unique()) == {0, 1}
    assert df["score_risque_client"].isna().sum() > 0  # has missingness to exercise imputation
    assert df["montant"].max() > 10000.0  # has outliers to exercise outlier detection

def test_ml_state_invalidation_on_data_mutation(sample_dataset):
    """Verifies that any mutation (commit, undo, redo, reset, restore) invalidates stale ML split data."""
    from app.core.session_manager import session_manager
    session = session_manager.create_session("mutation_test.csv", sample_dataset)
    session.target_column = "is_fraud"

    # Simulate ML split
    session.ml_split_data = {
        "X_train": sample_dataset.drop(columns=["is_fraud"]).iloc[:80],
        "X_test": sample_dataset.drop(columns=["is_fraud"]).iloc[80:],
        "y_train": sample_dataset["is_fraud"].iloc[:80],
        "y_test": sample_dataset["is_fraud"].iloc[80:],
    }
    session.ml_meta = {
        "has_split": True,
        "split_config": {"test_size": 0.2},
        "balancing": {"method": "SMOTE"},
    }
    assert session.ml_split_data is not None
    assert session.ml_meta.get("has_split") is True

    # 1. Mutate dataset via commit_transformation
    mutated_df = session.df_current.copy()
    mutated_df["income"] = mutated_df["income"] * 1.1
    session.commit_transformation(
        new_df=mutated_df,
        operation="SCALE",
        columns=["income"],
        parameters={"factor": 1.1},
        description="Scaling income",
    )
    # ML split should be invalidated
    assert session.ml_split_data is None
    assert session.ml_meta.get("has_split") is False
    assert session.ml_meta.get("split_invalidated") is True
    assert "balancing" not in session.ml_meta

    # Set split again to test undo
    session.ml_split_data = {"X_train": mutated_df.iloc[:80], "X_test": mutated_df.iloc[80:]}
    session.ml_meta["has_split"] = True
    session.undo()
    assert session.ml_split_data is None
    assert session.ml_meta.get("has_split") is False

    # Set split again to test redo
    session.ml_split_data = {"X_train": sample_dataset.iloc[:80], "X_test": sample_dataset.iloc[80:]}
    session.redo()
    assert session.ml_split_data is None

    # Set split again to test reset_to_raw
    session.ml_split_data = {"X_train": sample_dataset.iloc[:80], "X_test": sample_dataset.iloc[80:]}
    session.reset_to_raw()
    assert session.ml_split_data is None

def test_target_column_dropped_resets_gracefully(sample_dataset):
    """Verifies that dropping the target column clears target_column and resets paradigm state safely."""
    from app.core.session_manager import session_manager
    session = session_manager.create_session("target_drop_test.csv", sample_dataset)
    session.target_column = "is_fraud"
    session.learning_paradigm = {
        "paradigm": "SUPERVISED_CLASSIFICATION",
        "target_column": "is_fraud",
        "user_confirmed": True,
    }

    # Drop target column
    df_no_target = session.df_current.drop(columns=["is_fraud"])
    session.commit_transformation(
        new_df=df_no_target,
        operation="DROP_COLUMNS",
        columns=["is_fraud"],
        parameters={},
        description="Dropped target column is_fraud",
    )

    assert session.target_column is None
    assert session.learning_paradigm["target_column"] is None
    assert session.learning_paradigm["user_confirmed"] is False




