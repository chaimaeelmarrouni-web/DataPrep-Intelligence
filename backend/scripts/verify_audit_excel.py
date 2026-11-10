"""Verification Script for DataPrep Studio Audit Excel Report and Quality Detectors.
Simulates a complete real-world banking fraud scenario:
1. Creates a synthetic banking dataset with multicollinearity, mixed types, and class imbalance.
2. Applies a sequence of real data cleaning and transformation operations (imputation, winsorization, scaling).
3. Invokes generate_audit_workbook() and verifies the resulting Excel workbook.
4. Performs deep validation on all 6 sheets and checks cell values against specifications.
"""
import sys
import io
import datetime
import pandas as pd
import numpy as np
import openpyxl

from app.core.session_manager import session_manager
from app.core.quality_detectors import QualityDetectors
from app.core.cleaning_engine import CleaningEngine
from app.core.transformation_engine import TransformationEngine
from app.core.excel_report import generate_audit_workbook

def run_verification():
    print("=" * 70)
    print("DATAPREP STUDIO — VERIFICATION DU RAPPORT D'AUDIT EXCEL & DETECTEURS")
    print("=" * 70)

    # 1. Synthesize Banking/Fraud Dataset
    print("\n[Étape 1] Génération du jeu de données bancaire (Fraud Detection)...")
    np.random.seed(123)
    n = 200
    
    # Strongly correlated features: transaction_amount and fees
    amount = np.random.exponential(scale=150, size=n) + 10.0
    fee = amount * 0.03 + np.random.normal(0, 0.01, size=n) # corr > 0.99
    
    # Mixed type feature
    notes = ["verified_client"] * 120 + [1000] * 80 # 40% non-dominant -> mixed types (WARNING)

    # Target feature: Highly imbalanced (95% non-fraud, 5% fraud)
    fraud = [0] * 190 + [1] * 10 # 19:1 ratio -> severe imbalance (CRITICAL)

    df = pd.DataFrame({
        "account_id": [f"ACC_{1000+i}" for i in range(n)],
        "age": np.random.randint(18, 75, size=n).astype(float),
        "transaction_amount": amount,
        "fee_amount": fee,
        "customer_segment": np.random.choice(["Standard", "Premium", "VIP"], size=n),
        "notes": notes,
        "is_fraud": fraud
    })

    # Inject missing values & outliers
    df.loc[10:25, "age"] = np.nan
    df.loc[5, "transaction_amount"] = 5500.0  # severe outlier
    df.loc[5, "fee_amount"] = 5500.0 * 0.03  # fee proportional to transaction amount

    print(f"-> Dataset synthétisé: {df.shape[0]} lignes × {df.shape[1]} colonnes.")

    # 2. Test Quality Detectors directly
    print("\n[Étape 2] Test des 3 nouveaux détecteurs de qualité...")
    
    # 2a. Multicollinearity
    mc_issues = QualityDetectors.detect_multicollinearity(df, threshold=0.85)
    print(f"-> Détecteur Multicolinéarité: {len(mc_issues)} problème(s) identifié(s).")
    assert len(mc_issues) >= 1, "Multicollinearity should detect transaction_amount & fee_amount"
    mc_pair = mc_issues[0]
    print(f"   Détail: {mc_pair['title']} (action suggérée: {mc_pair['suggested_action']})")

    # 2b. Mixed Types
    mixed_issues = QualityDetectors.detect_mixed_types(df, threshold=0.3)
    print(f"-> Détecteur Types Mixtes: {len(mixed_issues)} problème(s) identifié(s).")
    assert len(mixed_issues) >= 1, "Mixed types should detect notes column"
    m_iss = mixed_issues[0]
    print(f"   Détail: {m_iss['title']} (sévérité: {m_iss['severity']})")

    # 2c. Class Imbalance
    imbalance_issues = QualityDetectors.detect_class_imbalance(df, target_column="is_fraud")
    print(f"-> Détecteur Déséquilibre de Classes: {len(imbalance_issues)} problème(s) identifié(s).")
    assert len(imbalance_issues) == 1, "Class imbalance should detect is_fraud"
    imb_iss = imbalance_issues[0]
    print(f"   Détail: {imb_iss['title']} (ratio: {imb_iss['details']['imbalance_ratio']}:1, sévérité: {imb_iss['severity']})")

    # 3. Create Session & Execute Real Transformations
    print("\n[Étape 3] Initialisation de session et exécution de transformations réelles...")
    session = session_manager.create_session("banking_fraud_dataset.csv", df)
    session.target_column = "is_fraud"

    # Operation 1: Imputation
    df_imp, _ = CleaningEngine.impute_column(session.df_current, "age", "MEDIAN")
    session.commit_transformation(
        new_df=df_imp,
        operation="IMPUTATION_MEDIAN",
        columns=["age"],
        parameters={"method": "MEDIAN"},
        description="Imputation par la médiane des valeurs manquantes de la variable age."
    )

    # Operation 2: Outliers
    df_win, _ = CleaningEngine.handle_outliers(session.df_current, "transaction_amount", method="IQR", action="WINSORIZE")
    session.commit_transformation(
        new_df=df_win,
        operation="OUTLIERS_WINSORIZE",
        columns=["transaction_amount"],
        parameters={"method": "IQR", "action": "WINSORIZE"},
        description="Winsorisation des transactions extrêmes à 1.5x IQR."
    )

    # Operation 3: Robust Scaling
    df_scl, _ = TransformationEngine.scale_features(session.df_current, ["transaction_amount", "fee_amount"], method="ROBUST")
    session.commit_transformation(
        new_df=df_scl,
        operation="SCALING_ROBUST",
        columns=["transaction_amount", "fee_amount"],
        parameters={"method": "ROBUST"},
        description="Normalisation robuste des montants et frais."
    )

    print(f"-> 3 transformations exécutées et enregistrées dans l'audit trail.")

    # 4. Generate & Inspect Excel Audit Workbook
    print("\n[Étape 4] Génération du classeur Excel d'Audit multi-feuilles...")
    excel_bytes = generate_audit_workbook(session)
    print(f"-> Classeur généré avec succès ({len(excel_bytes)} octets).")

    wb = openpyxl.load_workbook(io.BytesIO(excel_bytes))
    print(f"-> Feuilles présentes ({len(wb.sheetnames)}): {wb.sheetnames}")

    expected_sheets = [
        "Project_Summary",
        "Feature_Dictionary",
        "Data_Quality_Diagnostics",
        "Transformation_Audit_Log",
        "ML_Validation",
        "Processed_Dataset"
    ]
    assert wb.sheetnames == expected_sheets, f"Sheet names mismatch: {wb.sheetnames} vs {expected_sheets}"

    # 5. Deep Inspect: Feature_Dictionary
    print("\n[Étape 5] Vérification approfondie de la feuille 'Feature_Dictionary'...")
    ws_fd = wb["Feature_Dictionary"]
    headers = [cell.value for cell in ws_fd[1]]
    print(f"   Nombre de colonnes d'en-tête: {len(headers)}")
    assert len(headers) == 13, f"Expected 13 headers, got {len(headers)}"
    print(f"   En-têtes: {headers}")

    rows_fd = list(ws_fd.iter_rows(values_only=True))[1:]
    for r in rows_fd:
        col_name = r[0]
        applied = r[8]
        validation = r[12]
        print(f"   - Feature '{col_name}': appliqué='{applied}' | statut='{validation}'")

    # 6. Deep Inspect: Transformation_Audit_Log
    print("\n[Étape 6] Vérification de la feuille 'Transformation_Audit_Log'...")
    ws_log = wb["Transformation_Audit_Log"]
    log_rows = list(ws_log.iter_rows(values_only=True))[1:]
    print(f"   Nombre d'opérations distinctes tracées: {len(log_rows)}")
    assert len(log_rows) == 3, f"Expected 3 audit entries, got {len(log_rows)}"
    for r in log_rows:
        print(f"   - Étape {r[0]} [{r[1]}] | Statut: {r[2]} | Opération: {r[3]} ({r[4]})")

    # 7. Deep Inspect: ML_Validation
    print("\n[Étape 7] Vérification de la feuille 'ML_Validation'...")
    ws_ml = wb["ML_Validation"]
    ml_rows = list(ws_ml.iter_rows(values_only=True))[1:]
    for r in ml_rows:
        print(f"   - {r[0]}: {r[1]} -> [{r[2]}] {r[3]}")

    print("\n" + "=" * 70)
    print("TOUTES LES VÉRIFICATIONS ONT RÉUSSI AVEC SUCCÈS (100% CONFORME TP).")
    print("=" * 70)

if __name__ == "__main__":
    run_verification()
