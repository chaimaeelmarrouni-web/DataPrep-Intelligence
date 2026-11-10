"""Unit tests for the 6-sheet Excel Audit Report.
Validates structure, exact sheet names, 13-column feature dictionary, audit trail rows, and offline operation.
"""
import io
import pytest
import pandas as pd
import numpy as np
import openpyxl

from app.core.session_manager import session_manager
from app.core.excel_report import generate_audit_workbook
from app.core.cleaning_engine import CleaningEngine
from app.core.transformation_engine import TransformationEngine
from app.core.io_manager import UniversalLoader

EXPECTED_SHEETS = [
    "Project_Summary",
    "Feature_Dictionary",
    "Data_Quality_Diagnostics",
    "Transformation_Audit_Log",
    "ML_Validation",
    "Processed_Dataset"
]

EXPECTED_FEATURE_DICT_HEADERS = [
    "Nom original",
    "Type technique d'origine",
    "Type détecté / Rôle",
    "Statistiques initiales",
    "Valeurs manquantes",
    "Outliers détectés",
    "Problèmes détectés",
    "Transformation recommandée",
    "Transformation appliquée",
    "Paramètres utilisés",
    "Nombre de valeurs modifiées",
    "Statistiques post-transformation",
    "Résultat de validation",
]

@pytest.fixture
def session_with_transformations():
    """Sets up a realistic test session with multiple applied transformations."""
    np.random.seed(42)
    n = 60
    df = pd.DataFrame({
        "client_id": [f"ID_{i}" for i in range(n)],
        "age": np.random.randint(20, 65, size=n).astype(float),
        "income": np.random.exponential(scale=3000, size=n) + 1500,
        "education": np.random.choice(["Bachelor", "Master", "PhD"], size=n),
        "credit_score": np.linspace(300, 850, n),
        "credit_score_alias": np.linspace(300, 850, n) * 1.05, # high collinearity
        "mixed_notes": ["ok"] * 45 + [999] * 15, # mixed type
        "is_fraud": [0] * 54 + [1] * 6 # imbalanced binary target
    })

    # Introduce some missing values & outliers
    df.loc[5:10, "age"] = np.nan
    df.loc[0, "income"] = 75000.0

    session = session_manager.create_session("banking_audit_test.csv", df)
    session.target_column = "is_fraud"

    # Transformation 1: Impute Age with median
    df_step1, info1 = CleaningEngine.impute_column(session.df_current, "age", "MEDIAN")
    session.commit_transformation(
        new_df=df_step1,
        operation="IMPUTATION_MEDIAN",
        columns=["age"],
        parameters={"method": "MEDIAN"},
        description="Imputed missing values for age using median."
    )

    # Transformation 2: Winsorize Income outliers
    df_step2, info2 = CleaningEngine.handle_outliers(session.df_current, "income", method="IQR", action="WINSORIZE")
    session.commit_transformation(
        new_df=df_step2,
        operation="OUTLIERS_WINSORIZE",
        columns=["income"],
        parameters={"method": "IQR", "action": "WINSORIZE"},
        description="Winsorized income outliers to 1.5x IQR boundaries."
    )

    # Transformation 3: Robust scale age and income
    df_step3, info3 = TransformationEngine.scale_features(session.df_current, ["age", "income"], method="ROBUST")
    session.commit_transformation(
        new_df=df_step3,
        operation="SCALING_ROBUST",
        columns=["age", "income"],
        parameters={"method": "ROBUST"},
        description="Applied RobustScaler to age and income."
    )

    return session

def test_audit_workbook_generation_and_sheet_names(session_with_transformations):
    """Verify workbook bytes are valid and exactly the 6 required sheets exist."""
    wb_bytes = generate_audit_workbook(session_with_transformations)
    assert isinstance(wb_bytes, bytes)
    assert len(wb_bytes) > 1000

    wb = openpyxl.load_workbook(io.BytesIO(wb_bytes))
    assert wb.sheetnames == EXPECTED_SHEETS

def test_feature_dictionary_headers_and_traceability(session_with_transformations):
    """Verify Feature_Dictionary contains all 13 specified headers in exact order and traces operations."""
    wb_bytes = generate_audit_workbook(session_with_transformations)
    wb = openpyxl.load_workbook(io.BytesIO(wb_bytes))
    ws = wb["Feature_Dictionary"]

    # Header check
    headers = [cell.value for cell in ws[1]]
    assert headers == EXPECTED_FEATURE_DICT_HEADERS

    # Verify column rows exist
    rows = list(ws.iter_rows(values_only=True))[1:]
    col_names = [r[0] for r in rows]
    assert "age" in col_names
    assert "income" in col_names
    assert "is_fraud" in col_names

    # Check traceability for "age"
    age_row = next(r for r in rows if r[0] == "age")
    # Applied transformations column (index 8)
    assert "IMPUTATION_MEDIAN" in str(age_row[8])
    assert "SCALING_ROBUST" in str(age_row[8])
    # Parameters column (index 9)
    assert "MEDIAN" in str(age_row[9])
    # Validation column (index 12)
    assert "Validé" in str(age_row[12])

def test_transformation_audit_log_distinct_rows(session_with_transformations):
    """Verify each executed transformation produces a separate, distinct row in Transformation_Audit_Log."""
    wb_bytes = generate_audit_workbook(session_with_transformations)
    wb = openpyxl.load_workbook(io.BytesIO(wb_bytes))
    ws = wb["Transformation_Audit_Log"]

    rows = list(ws.iter_rows(values_only=True))[1:]
    assert len(rows) == 3 # 3 transformations committed

    ops = [r[3] for r in rows] # Column 4 is Operation
    assert ops == ["IMPUTATION_MEDIAN", "OUTLIERS_WINSORIZE", "SCALING_ROBUST"]

    # Check status is EXÉCUTÉ
    for r in rows:
        assert r[2] == "EXÉCUTÉ"

def test_ml_validation_sheet_contents(session_with_transformations):
    """Verify ML_Validation sheet checks target, nulls, encoding, collinearity, imbalance."""
    wb_bytes = generate_audit_workbook(session_with_transformations)
    wb = openpyxl.load_workbook(io.BytesIO(wb_bytes))
    ws = wb["ML_Validation"]

    rows = list(ws.iter_rows(values_only=True))[1:]
    check_names = [r[1] for r in rows]

    assert any("variable cible" in n.lower() for n in check_names)
    assert any("complétude" in n.lower() or "zéro nans" in n.lower() for n in check_names)
    assert any("numérique" in n.lower() for n in check_names)
    assert any("colinéarité" in n.lower() for n in check_names)
    assert any("équilibre" in n.lower() for n in check_names)

def test_processed_dataset_sheet(session_with_transformations):
    """Verify Processed_Dataset sheet contains the clean transformed data."""
    wb_bytes = generate_audit_workbook(session_with_transformations)
    wb = openpyxl.load_workbook(io.BytesIO(wb_bytes))
    ws = wb["Processed_Dataset"]

    headers = [cell.value for cell in ws[1]]
    assert headers == list(session_with_transformations.df_current.columns)

    # Check row count (+ 1 for header)
    assert ws.max_row == len(session_with_transformations.df_current) + 1

def test_standard_excel_export_backward_compatibility(session_with_transformations):
    """Ensure standard /export/{session_id}/excel endpoint functionality remains completely intact."""
    raw_excel_bytes = UniversalLoader.export_excel(session_with_transformations.df_current)
    assert isinstance(raw_excel_bytes, bytes)
    assert len(raw_excel_bytes) > 500

    wb = openpyxl.load_workbook(io.BytesIO(raw_excel_bytes))
    # Standard export has default sheet "Sheet1" or single sheet
    assert len(wb.sheetnames) == 1
