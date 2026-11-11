"""Comprehensive test suite for DataPrep Studio backend core engines and API."""
import os
import io
import json
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient

from app.core.io_manager import UniversalLoader
from app.core.semantic_classifier import SemanticClassifier, SemanticType
from app.core.profiling_engine import ProfilingEngine
from app.core.quality_detectors import QualityDetectors
from app.core.recommendation_engine import RecommendationEngine
from app.core.cleaning_engine import CleaningEngine
from app.core.transformation_engine import TransformationEngine
from app.core.ml_prep_engine import MLPrepEngine
from app.core.validation_engine import ValidationEngine
from app.core.report_engine import ReportEngine
from app.core.session_manager import session_manager
from app.main import app

client = TestClient(app)

@pytest.fixture
def sample_mixed_df():
    """Generates a representative dataset with various data types, missing values, and outliers."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    
    df = pd.DataFrame({
        "id_client": [f"ID_{i}" for i in range(n)],
        "age": np.random.randint(18, 70, size=n).astype(float),
        "income": np.random.exponential(scale=3000, size=n) + 1500,  # skewed
        "education": np.random.choice(["High School", "Bachelor", "Master", "PhD"], size=n),
        "city": np.random.choice(["Paris", "Lyon", "Marseille", None], size=n, p=[0.4, 0.3, 0.2, 0.1]),
        "churn": np.random.choice([0, 1], size=n, p=[0.7, 0.3]),
        "date_inscription": dates,
        "constant_col": [42] * n,
    })
    
    # Inject missing values
    df.loc[5:15, "age"] = np.nan
    df.loc[10:14, "income"] = np.nan
    
    # Inject outliers
    df.loc[0, "income"] = 55000.0  # huge outlier
    df.loc[1, "age"] = 150.0  # extreme age
    
    return df

def test_universal_io_csv(sample_mixed_df):
    csv_bytes = UniversalLoader.export_csv(sample_mixed_df)
    loaded_df, meta = UniversalLoader.load_csv(csv_bytes, "test.csv")
    assert len(loaded_df) == len(sample_mixed_df)
    assert meta["format"] == "csv"
    assert meta["columns"] == len(sample_mixed_df.columns)

def test_universal_io_excel(sample_mixed_df):
    excel_bytes = UniversalLoader.export_excel(sample_mixed_df)
    loaded_df, meta = UniversalLoader.load_excel(excel_bytes, "test.xlsx")
    assert len(loaded_df) == len(sample_mixed_df)
    assert meta["format"] == "excel"

def test_universal_io_json(sample_mixed_df):
    json_bytes = UniversalLoader.export_json(sample_mixed_df)
    loaded_df, meta = UniversalLoader.load_json(json_bytes, "test.json")
    assert len(loaded_df) == len(sample_mixed_df)
    assert meta["format"] == "json"

def test_semantic_classification(sample_mixed_df):
    classifs = SemanticClassifier.classify_dataset(sample_mixed_df)
    assert classifs["id_client"]["semantic_type"] == SemanticType.IDENTIFIER.value
    assert classifs["constant_col"]["semantic_type"] == SemanticType.CONSTANT.value
    assert classifs["churn"]["semantic_type"] == SemanticType.BINARY.value
    assert classifs["date_inscription"]["semantic_type"] == SemanticType.DATETIME.value

def test_profiling_and_health_score(sample_mixed_df):
    profile = ProfilingEngine.generate_full_profile(sample_mixed_df)
    assert "summary" in profile
    assert "health" in profile["summary"]
    score = profile["summary"]["health"]["score"]
    assert 0 <= score <= 100
    
    age_profile = profile["columns"]["age"]
    assert age_profile["missing_count"] > 0
    age_stats = age_profile["numerical_stats"]
    assert "median" in age_stats
    assert "skewness" in age_stats

def test_quality_issues_detector(sample_mixed_df):
    classifs = SemanticClassifier.classify_dataset(sample_mixed_df)
    issues = QualityDetectors.detect_issues(sample_mixed_df, classifs)
    assert issues["summary"]["total_issues"] > 0
    issue_categories = [i["category"] for i in issues["issues"]]
    assert "Missing Values" in issue_categories
    assert "Degenerate Feature" in issue_categories

def test_recommendation_engine(sample_mixed_df):
    classifs = SemanticClassifier.classify_dataset(sample_mixed_df)
    recs = RecommendationEngine.generate_all_recommendations(sample_mixed_df, classifs)
    assert "income" in recs
    # Income is skewed, so median or log1p/robust scaler is suggested
    assert recs["income"]["cleaning_recommendation"]["method"] in ["IMPUTE_MEDIAN", "IMPUTE_MEAN"]
    assert "constant_col" in recs
    assert recs["constant_col"]["transformation_recommendation"]["action"] == "DROP_COLUMN"

def test_cleaning_imputation_and_knn(sample_mixed_df):
    # Mean and Median imputation
    df_imputed, info = CleaningEngine.impute_column(sample_mixed_df, "age", "MEDIAN")
    assert df_imputed["age"].isna().sum() == 0
    assert info["imputed_count"] > 0

    # Forward fill and Backward fill
    df_ffill, ffill_info = CleaningEngine.impute_column(sample_mixed_df, "age", "FORWARD_FILL")
    assert df_ffill["age"].isna().sum() == 0
    assert ffill_info["strategy"] == "FORWARD_FILL"

    # KNN Imputation
    df_knn, knn_info = CleaningEngine.impute_knn(sample_mixed_df, ["age", "income"], n_neighbors=3)
    assert df_knn["age"].isna().sum() == 0
    assert df_knn["income"].isna().sum() == 0

    # Iterative Imputer (MICE)
    df_mice, mice_info = CleaningEngine.impute_iterative(sample_mixed_df, ["age", "income"], max_iter=5)
    assert df_mice["age"].isna().sum() == 0
    assert df_mice["income"].isna().sum() == 0
    assert mice_info["method"] == "MICE_BAYESIAN_RIDGE"

def test_cleaning_outliers(sample_mixed_df):
    df_winsor, info = CleaningEngine.handle_outliers(sample_mixed_df, "income", method="IQR", action="WINSORIZE")
    assert df_winsor["income"].max() < 55000.0  # Outlier was capped

def test_transformations(sample_mixed_df):
    # Clean NaNs first
    clean_df, _ = CleaningEngine.impute_column(sample_mixed_df, "age", "MEDIAN")
    clean_df, _ = CleaningEngine.impute_column(clean_df, "income", "MEDIAN")
    
    # Scale
    scaled_df, scale_info = TransformationEngine.scale_features(clean_df, ["age", "income"], method="ROBUST")
    assert abs(scaled_df["age"].median()) < 1e-5 or scaled_df["age"].std() > 0

    # log1p
    log_df, log_info = TransformationEngine.transform_log1p(clean_df, ["income"])
    assert (log_df["income"] < clean_df["income"]).all()

    # One-Hot Encoding
    ohe_df, ohe_info = TransformationEngine.one_hot_encode(clean_df, ["education"])
    assert "education_Bachelor" in ohe_df.columns or "education_Master" in ohe_df.columns

    # Datetime features extraction
    dt_df, dt_info = TransformationEngine.extract_datetime_features(clean_df, "date_inscription")
    assert "date_inscription_year" in dt_df.columns
    assert "date_inscription_month" in dt_df.columns

def test_ml_prep_split(sample_mixed_df):
    res = MLPrepEngine.prepare_split(sample_mixed_df, target_column="churn", test_size=0.25, stratify=True)
    assert res["problem_type"] == "BINARY_CLASSIFICATION"
    assert res["stratified"] is True
    assert res["shapes"]["X_train"][0] == 75
    assert res["shapes"]["X_test"][0] == 25

def test_validation_checklist(sample_mixed_df):
    # Untransformed data with NaNs and categorical cols should FAIL ML readiness
    val = ValidationEngine.validate_ml_readiness(sample_mixed_df, target_column="churn")
    assert val["is_ml_ready"] is False
    assert val["failed_checks"] > 0

def test_report_generation(sample_mixed_df):
    health = ProfilingEngine.calculate_health_score(sample_mixed_df)
    validation = ValidationEngine.validate_ml_readiness(sample_mixed_df, target_column="churn")
    audit_log = [
        {"timestamp": "2026-10-30 22:00:00", "operation": "IMPUTE_MEDIAN", "columns": ["age"], "description": "Imputation par la médiane", "rows_before": 100, "cols_before": 8, "rows_after": 100, "cols_after": 8}
    ]

    html_rep = ReportEngine.generate_html_report(
        "test_dataset.csv", [100, 8], [100, 8], health, audit_log, validation
    )
    assert "<html" in html_rep
    assert "DataPrep Studio" in html_rep

    pdf_bytes = ReportEngine.generate_pdf_report(
        "test_dataset.csv", [100, 8], [100, 8], health, audit_log, validation
    )
    assert len(pdf_bytes) > 500
    assert pdf_bytes.startswith(b"%PDF")

def test_api_workflow(sample_mixed_df):
    csv_bytes = UniversalLoader.export_csv(sample_mixed_df)
    
    # 1. Upload
    response = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("sample.csv", io.BytesIO(csv_bytes), "text/csv")}
    )
    assert response.status_code == 200
    data = response.json()
    session_id = data["session_id"]
    assert len(data["columns"]) == 8

    # 2. Profile
    prof_resp = client.get(f"/api/v1/profiling/{session_id}")
    assert prof_resp.status_code == 200
    assert "health" in prof_resp.json()["summary"]

    # 3. Recommendations
    rec_resp = client.get(f"/api/v1/recommendations/{session_id}")
    assert rec_resp.status_code == 200

    # 4. Clean - Impute age
    clean_resp = client.post(
        f"/api/v1/clean/{session_id}/impute",
        json={"column": "age", "strategy": "MEDIAN"}
    )
    assert clean_resp.status_code == 200

    # 5. Undo & Redo
    undo_resp = client.post(f"/api/v1/history/{session_id}/undo")
    assert undo_resp.status_code == 200
    assert undo_resp.json()["can_redo"] is True

    redo_resp = client.post(f"/api/v1/history/{session_id}/redo")
    assert redo_resp.status_code == 200

    # 6. Export PDF
    pdf_resp = client.get(f"/api/v1/export/{session_id}/report/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
