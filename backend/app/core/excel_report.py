"""Professional Multi-Sheet Excel Audit Workbook Generator for DataPrep Studio.
Implements the 6 required sheets:
1. Project_Summary
2. Feature_Dictionary (13-column academic TP specification)
3. Data_Quality_Diagnostics
4. Transformation_Audit_Log
5. ML_Validation
6. Processed_Dataset
"""
import io
import datetime
from typing import Dict, Any, List
import pandas as pd
import numpy as np

from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

from app.core.session_manager import SessionState
from app.core.quality_detectors import QualityDetectors
from app.core.profiling_engine import ProfilingEngine
from app.core.semantic_classifier import SemanticClassifier, SemanticType
from app.core.recommendation_engine import RecommendationEngine


# Styling Constants
NAVY_HEADER_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=13, bold=True, color="1F4E79")
SUBTITLE_FONT = Font(name="Calibri", size=11, bold=True, color="2C3E50")
BOLD_FONT = Font(name="Calibri", size=10, bold=True)
REGULAR_FONT = Font(name="Calibri", size=10)
ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
ALIGN_WRAP = Alignment(horizontal="left", vertical="center", wrap_text=True)

THIN_SIDE = Side(border_style="thin", color="D9D9D9")
BORDER_ALL = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)

SEVERITY_FILLS = {
    "CRITICAL": PatternFill(start_color="FADBD8", end_color="FADBD8", fill_type="solid"),
    "WARNING": PatternFill(start_color="FCF3CF", end_color="FCF3CF", fill_type="solid"),
    "INFO": PatternFill(start_color="E8F8F5", end_color="E8F8F5", fill_type="solid"),
}

STATUS_FILLS = {
    "CONFORME": PatternFill(start_color="D4EFDF", end_color="D4EFDF", fill_type="solid"),
    "VALIDÉ": PatternFill(start_color="D4EFDF", end_color="D4EFDF", fill_type="solid"),
    "ATTENTION": PatternFill(start_color="FCF3CF", end_color="FCF3CF", fill_type="solid"),
    "BLOQUANT": PatternFill(start_color="FADBD8", end_color="FADBD8", fill_type="solid"),
    "EXÉCUTÉ": PatternFill(start_color="D4EFDF", end_color="D4EFDF", fill_type="solid"),
}


def _auto_width(ws, max_width: int = 50):
    """Adjust column widths based on content with an upper limit to prevent overflow."""
    for column_cells in ws.iter_cols():
        max_len = 0
        for cell in column_cells:
            val = str(cell.value) if cell.value is not None else ""
            lines = val.split("\n")
            line_max = max(len(l) for l in lines) if lines else 0
            if line_max > max_len:
                max_len = line_max
        adjusted_width = min(max(max_len + 3, 12), max_width)
        ws.column_dimensions[get_column_letter(column_cells[0].column)].width = adjusted_width


def _apply_header_style(ws, row_idx: int, num_cols: int):
    """Apply standard navy header styling across a row."""
    for col_idx in range(1, num_cols + 1):
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.fill = NAVY_HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = ALIGN_CENTER
        cell.border = BORDER_ALL
    ws.row_dimensions[row_idx].height = 28


def generate_audit_workbook(session: SessionState) -> bytes:
    """
    Generates a professional 6-sheet Excel audit workbook for DataPrep Studio:
    1. Project_Summary
    2. Feature_Dictionary (13-column academic TP specification)
    3. Data_Quality_Diagnostics
    4. Transformation_Audit_Log
    5. ML_Validation
    6. Processed_Dataset
    """
    wb = Workbook()

    df_raw = session.df_raw
    df_current = session.df_current

    # Classifications and profiling
    try:
        raw_classifs = SemanticClassifier.classify_dataset(df_raw)
    except Exception:
        raw_classifs = {}

    current_overrides = session.semantic_overrides or {}
    for col, stype in current_overrides.items():
        if col in raw_classifs:
            raw_classifs[col]["semantic_type"] = stype

    try:
        current_profile = ProfilingEngine.generate_full_profile(df_current, overrides=current_overrides)
        health_score = current_profile.get("summary", {}).get("health", {}).get("score", 75)
    except Exception:
        health_score = 75

    # Run quality detectors on current dataset
    try:
        quality_res = QualityDetectors.detect_issues(
            df=df_current,
            classifications=raw_classifs,
            target_column=session.target_column
        )
    except Exception:
        quality_res = {"summary": {"total_issues": 0, "critical_count": 0, "warning_count": 0, "info_count": 0}, "issues": []}

    # Recommendations on raw dataset
    try:
        recommendations = RecommendationEngine.generate_all_recommendations(df_raw, raw_classifs)
    except Exception:
        recommendations = {}

    # -------------------------------------------------------------
    # 1. Project_Summary Sheet
    # -------------------------------------------------------------
    ws_summary = wb.active
    ws_summary.title = "Project_Summary"
    ws_summary.views.sheetView[0].showGridLines = True

    # Title Banner
    ws_summary.cell(row=2, column=2, value="DataPrep Studio — Rapport d'Audit & Gouvernance des Données").font = TITLE_FONT
    ws_summary.cell(row=3, column=2, value=f"Généré le {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}").font = REGULAR_FONT

    metadata_sections = [
        ("MÉTADONNÉES DU PROJET", [
            ("Fichier source", session.filename),
            ("Identifiant de session", session.session_id),
            ("Date de chargement", session.created_at),
            ("Statut du workflow", "Nettoyage & Préparation ML"),
        ]),
        ("VOLUMÉTRIE & ÉVOLUTION", [
            ("Lignes initiales (Brut)", df_raw.shape[0]),
            ("Colonnes initiales (Brut)", df_raw.shape[1]),
            ("Lignes actuelles (Nettoyé)", df_current.shape[0]),
            ("Colonnes actuelles (Nettoyé)", df_current.shape[1]),
            ("Variation nette de lignes", df_current.shape[0] - df_raw.shape[0]),
            ("Transformations appliquées", len(session.audit_log)),
        ]),
        ("CADRE MACHINE LEARNING", [
            ("Variable Cible (Target)", session.target_column or "Non définie"),
            ("Type de Tâche ML", session.ml_meta.get("problem_type") or ("Classification" if session.target_column else "Non configuré")),
            ("Jeux Train/Test générés", "Oui (Partition active)" if session.ml_split_data else "Non"),
        ]),
        ("SCORE DE QUALITÉ & ANOMALIES", [
            ("Score de Santé Global (Health Score)", f"{health_score} / 100"),
            ("Total des anomalies détectées", quality_res["summary"]["total_issues"]),
            ("Anomalies Critiques", quality_res["summary"]["critical_count"]),
            ("Avertissements", quality_res["summary"]["warning_count"]),
            ("Informations d'optimisation", quality_res["summary"]["info_count"]),
        ])
    ]

    current_row = 5
    for sec_title, items in metadata_sections:
        ws_summary.cell(row=current_row, column=2, value=sec_title).font = SUBTITLE_FONT
        current_row += 1
        for label, val in items:
            c_lbl = ws_summary.cell(row=current_row, column=2, value=label)
            c_val = ws_summary.cell(row=current_row, column=3, value=val)
            c_lbl.font = BOLD_FONT
            c_val.font = REGULAR_FONT
            c_lbl.border = BORDER_ALL
            c_val.border = BORDER_ALL
            current_row += 1
        current_row += 1

    _auto_width(ws_summary)

    # -------------------------------------------------------------
    # 2. Feature_Dictionary Sheet (13 exact specified columns)
    # -------------------------------------------------------------
    ws_feat = wb.create_sheet(title="Feature_Dictionary")
    ws_feat.views.sheetView[0].showGridLines = True
    ws_feat.freeze_panes = "A2"

    feat_headers = [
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
    ws_feat.append(feat_headers)
    _apply_header_style(ws_feat, 1, len(feat_headers))

    # Calculate raw issues to populate original problem detections
    try:
        raw_issues_res = QualityDetectors.detect_issues(df_raw, raw_classifs, target_column=session.target_column)
        raw_col_issues: Dict[str, List[str]] = {}
        for iss in raw_issues_res.get("issues", []):
            c = iss.get("column")
            if c:
                for col_name in [p.strip() for p in c.split(",")]:
                    raw_col_issues.setdefault(col_name, []).append(iss.get("title", ""))
    except Exception:
        raw_col_issues = {}

    all_columns = list(df_raw.columns)
    for col in df_current.columns:
        if col not in all_columns:
            all_columns.append(col)

    for col in all_columns:
        in_raw = col in df_raw.columns
        in_current = col in df_current.columns

        # 1. Nom original
        orig_name = col

        # 2. Type technique d'origine
        orig_tech_type = str(df_raw[col].dtype) if in_raw else "N/A (Généré)"

        # 3. Type détecté / Rôle
        sem_role = raw_classifs.get(col, {}).get("semantic_type", "UNKNOWN")

        # 4. Statistiques initiales
        if in_raw:
            s_raw = df_raw[col].dropna()
            if pd.api.types.is_numeric_dtype(df_raw[col]) and not pd.api.types.is_bool_dtype(df_raw[col]) and len(s_raw) > 0:
                init_stats = f"Moy={s_raw.mean():.2f}, Éc-type={s_raw.std():.2f}, Min={s_raw.min():.2f}, Max={s_raw.max():.2f}"
            else:
                top_v = s_raw.mode().iloc[0] if not s_raw.mode().empty else "N/A"
                init_stats = f"Uniques={s_raw.nunique()}, Mode='{str(top_v)[:20]}'"
        else:
            init_stats = "N/A"

        # 5. Valeurs manquantes
        if in_raw:
            n_miss = int(df_raw[col].isna().sum())
            pct_miss = (n_miss / len(df_raw)) * 100 if len(df_raw) > 0 else 0
            missing_str = f"{n_miss} ({pct_miss:.1f}%)"
        else:
            missing_str = "0 (0.0%)"

        # 6. Outliers détectés
        if in_raw and pd.api.types.is_numeric_dtype(df_raw[col]) and not pd.api.types.is_bool_dtype(df_raw[col]):
            s_num = df_raw[col].dropna()
            if len(s_num) > 15:
                q25, q75 = s_num.quantile(0.25), s_num.quantile(0.75)
                iqr = q75 - q25
                if iqr > 0:
                    outl_count = int(((s_num < q25 - 1.5 * iqr) | (s_num > q75 + 1.5 * iqr)).sum())
                    outliers_str = f"{outl_count} ({(outl_count / len(s_num)) * 100:.1f}%)"
                else:
                    outliers_str = "0 (0.0%)"
            else:
                outliers_str = "0 (0.0%)"
        else:
            outliers_str = "N/A (Non numérique)"

        # 7. Problèmes détectés
        detected_probs = "; ".join(raw_col_issues.get(col, [])) or "Aucun problème majeur"

        # 8. Transformation recommandée
        rec = recommendations.get(col, {})
        cleaning_rec = rec.get("cleaning_recommendation", {})
        trans_rec = rec.get("transformation_recommendation", {})
        rec_parts = []
        if cleaning_rec and cleaning_rec.get("action") not in [None, "NONE", "NO_ACTION"]:
            rec_parts.append(f"{cleaning_rec.get('action')}: {cleaning_rec.get('description', '')}")
        if trans_rec and trans_rec.get("action") not in [None, "NONE", "NO_ACTION"]:
            rec_parts.append(f"{trans_rec.get('action')}: {trans_rec.get('description', '')}")
        rec_str = " | ".join(rec_parts) if rec_parts else "Conserver sans altération"

        # 9. Transformation appliquée & 10. Paramètres utilisés
        applied_ops = []
        param_entries = []
        for entry in session.audit_log:
            if col in entry.columns:
                applied_ops.append(entry.operation)
                param_entries.append(f"{entry.operation}: {entry.parameters}")

        applied_str = "; ".join(applied_ops) if applied_ops else "Aucune"
        params_str = "; ".join(param_entries) if param_entries else "N/A"

        # 11. Nombre de valeurs modifiées
        if not in_current:
            mod_count_str = f"Toutes ({len(df_raw)} supprimées)"
        elif in_raw:
            # Compare non-null values changed or imputed
            s_raw_all = df_raw[col]
            s_cur_all = df_current[col]
            if len(s_raw_all) == len(s_cur_all):
                imputed = int((s_raw_all.isna() & s_cur_all.notna()).sum())
                val_diff = int((s_raw_all.notna() & s_cur_all.notna() & (s_raw_all != s_cur_all)).sum())
                total_mod = imputed + val_diff
                mod_count_str = str(total_mod)
            else:
                mod_count_str = "Aligné sur taille filtrée"
        else:
            mod_count_str = f"{len(df_current)} (Nouvelle feature)"

        # 12. Statistiques post-transformation
        if in_current:
            s_cur = df_current[col].dropna()
            cur_miss = int(df_current[col].isna().sum())
            if pd.api.types.is_numeric_dtype(df_current[col]) and not pd.api.types.is_bool_dtype(df_current[col]) and len(s_cur) > 0:
                post_stats = f"Moy={s_cur.mean():.2f}, Éc-type={s_cur.std():.2f}, Min={s_cur.min():.2f}, Max={s_cur.max():.2f}, Nans={cur_miss}"
            else:
                cur_top = s_cur.mode().iloc[0] if not s_cur.mode().empty else "N/A"
                post_stats = f"Uniques={s_cur.nunique()}, Mode='{str(cur_top)[:20]}', Nans={cur_miss}"
        else:
            post_stats = "Colonne exclue / supprimée"

        # 13. Résultat de validation
        if not in_current:
            validation_str = "Exclue"
        elif df_current[col].isna().sum() == 0:
            validation_str = "Validé (Conforme)"
        else:
            validation_str = f"Avertissement ({df_current[col].isna().sum()} nans)"

        row_vals = [
            orig_name,
            orig_tech_type,
            sem_role,
            init_stats,
            missing_str,
            outliers_str,
            detected_probs,
            rec_str,
            applied_str,
            params_str,
            mod_count_str,
            post_stats,
            validation_str
        ]
        ws_feat.append(row_vals)
        r_idx = ws_feat.max_row
        for c_idx in range(1, len(row_vals) + 1):
            cell = ws_feat.cell(row=r_idx, column=c_idx)
            cell.font = REGULAR_FONT
            cell.border = BORDER_ALL
            cell.alignment = ALIGN_WRAP if c_idx in [4, 7, 8, 9, 10, 12] else ALIGN_CENTER

    _auto_width(ws_feat, max_width=45)

    # -------------------------------------------------------------
    # 3. Data_Quality_Diagnostics Sheet
    # -------------------------------------------------------------
    ws_qual = wb.create_sheet(title="Data_Quality_Diagnostics")
    ws_qual.views.sheetView[0].showGridLines = True
    ws_qual.freeze_panes = "A2"

    qual_headers = [
        "Sévérité",
        "Catégorie",
        "Colonne / Feature",
        "Titre de l'anomalie",
        "Description détaillée",
        "Action recommandée",
        "Impact (%)",
    ]
    ws_qual.append(qual_headers)
    _apply_header_style(ws_qual, 1, len(qual_headers))

    issues_list = quality_res.get("issues", [])
    if not issues_list:
        ws_qual.append(["INFO", "Général", "Dataset", "Aucune anomalie critique", "Le dataset actuel satisfait tous les seuils de qualité.", "AUCUNE", "0.0%"])
        r_idx = ws_qual.max_row
        for c_idx in range(1, len(qual_headers) + 1):
            cell = ws_qual.cell(row=r_idx, column=c_idx)
            cell.font = REGULAR_FONT
            cell.border = BORDER_ALL
            cell.alignment = ALIGN_CENTER
    else:
        for iss in issues_list:
            sev = iss.get("severity", "INFO")
            cat = iss.get("category", "")
            col_target = iss.get("column") or "Dataset complet"
            title = iss.get("title", "")
            desc = iss.get("description", "")
            action = iss.get("suggested_action", "")
            impact_pct = f"{iss.get('affected_pct', 0.0):.1f}%"

            ws_qual.append([sev, cat, col_target, title, desc, action, impact_pct])
            r_idx = ws_qual.max_row

            sev_cell = ws_qual.cell(row=r_idx, column=1)
            sev_cell.fill = SEVERITY_FILLS.get(sev, SEVERITY_FILLS["INFO"])
            sev_cell.font = BOLD_FONT

            for c_idx in range(1, len(qual_headers) + 1):
                cell = ws_qual.cell(row=r_idx, column=c_idx)
                cell.border = BORDER_ALL
                if c_idx not in [1]:
                    cell.font = REGULAR_FONT
                cell.alignment = ALIGN_WRAP if c_idx in [4, 5] else ALIGN_CENTER

    _auto_width(ws_qual, max_width=50)

    # -------------------------------------------------------------
    # 4. Transformation_Audit_Log Sheet
    # -------------------------------------------------------------
    ws_audit = wb.create_sheet(title="Transformation_Audit_Log")
    ws_audit.views.sheetView[0].showGridLines = True
    ws_audit.freeze_panes = "A2"

    audit_headers = [
        "ID Étape",
        "Horodatage",
        "Statut",
        "Opération",
        "Features ciblées",
        "Description de l'action",
        "Paramètres d'exécution",
        "Lignes avant",
        "Colonnes avant",
        "Lignes après",
        "Colonnes après",
        "Évolution dimensionnelle",
    ]
    ws_audit.append(audit_headers)
    _apply_header_style(ws_audit, 1, len(audit_headers))

    if not session.audit_log:
        ws_audit.append([
            "-",
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "EN ATTENTE",
            "Initialisation",
            "Toutes",
            "Dataset brut importé sans transformation appliquée pour le moment.",
            "{}",
            df_raw.shape[0],
            df_raw.shape[1],
            df_current.shape[0],
            df_current.shape[1],
            "0 variation",
        ])
        r_idx = ws_audit.max_row
        for c_idx in range(1, len(audit_headers) + 1):
            cell = ws_audit.cell(row=r_idx, column=c_idx)
            cell.font = REGULAR_FONT
            cell.border = BORDER_ALL
            cell.alignment = ALIGN_CENTER
    else:
        for entry in session.audit_log:
            cols_str = ", ".join(entry.columns) if hasattr(entry, "columns") else ""
            params_str = str(entry.parameters) if hasattr(entry, "parameters") else "{}"
            delta_rows = entry.rows_after - entry.rows_before
            delta_cols = entry.cols_after - entry.cols_before
            dim_str = f"ΔL: {delta_rows:+d}, ΔC: {delta_cols:+d}"
            entry_status = getattr(entry, "status", "EXÉCUTÉ")

            ws_audit.append([
                getattr(entry, "id", "-"),
                getattr(entry, "timestamp", ""),
                entry_status,
                getattr(entry, "operation", ""),
                cols_str,
                getattr(entry, "description", ""),
                params_str,
                getattr(entry, "rows_before", 0),
                getattr(entry, "cols_before", 0),
                getattr(entry, "rows_after", 0),
                getattr(entry, "cols_after", 0),
                dim_str,
            ])
            r_idx = ws_audit.max_row
            status_cell = ws_audit.cell(row=r_idx, column=3)
            status_cell.fill = STATUS_FILLS.get(entry_status, STATUS_FILLS["EXÉCUTÉ"])
            status_cell.font = BOLD_FONT

            for c_idx in range(1, len(audit_headers) + 1):
                cell = ws_audit.cell(row=r_idx, column=c_idx)
                cell.border = BORDER_ALL
                if c_idx != 3:
                    cell.font = REGULAR_FONT
                cell.alignment = ALIGN_WRAP if c_idx in [5, 6, 7] else ALIGN_CENTER

    _auto_width(ws_audit, max_width=45)

    # -------------------------------------------------------------
    # 5. ML_Validation Sheet
    # -------------------------------------------------------------
    ws_ml = wb.create_sheet(title="ML_Validation")
    ws_ml.views.sheetView[0].showGridLines = True
    ws_ml.freeze_panes = "A2"

    ml_headers = [
        "ID Contrôle",
        "Critère de Validation ML",
        "Statut",
        "Valeur Observée",
        "Diagnostic & Recommandation",
    ]
    ws_ml.append(ml_headers)
    _apply_header_style(ws_ml, 1, len(ml_headers))

    # Perform automated ML readiness checks
    # Check 1: Target variable definition
    target_set = bool(session.target_column and session.target_column in df_current.columns)
    c1_stat = "CONFORME" if target_set else "ATTENTION"
    c1_val = session.target_column if target_set else "Aucune cible configurée"
    c1_diag = "Variable cible identifiée pour l'apprentissage supervisé." if target_set else "Définir une variable cible avant de lancer un modèle supervisé."

    # Check 2: Missing values absence
    total_nulls = int(df_current.isna().sum().sum())
    c2_stat = "CONFORME" if total_nulls == 0 else "BLOQUANT"
    c2_val = f"{total_nulls} valeurs manquantes"
    c2_diag = "Aucune valeur manquante restante dans le dataset." if total_nulls == 0 else "Les algorithmes ML scikit-learn échoueront s'il subsiste des NaNs. Appliquer une imputation."

    # Check 3: Encoding of non-numeric features (excluding target)
    explanatory_cols = [c for c in df_current.columns if c != session.target_column]
    non_num_cols = [c for c in explanatory_cols if not pd.api.types.is_numeric_dtype(df_current[c])]
    c3_stat = "CONFORME" if len(non_num_cols) == 0 else "BLOQUANT"
    c3_val = "100% features numériques" if len(non_num_cols) == 0 else f"{len(non_num_cols)} colonnes catégorielles/texte"
    c3_diag = "Toutes les variables explicatives sont au format numérique." if len(non_num_cols) == 0 else f"Colonnes à encoder: {', '.join(non_num_cols[:4])}. Utiliser One-Hot ou Ordinal Encoding."

    # Check 4: Multicollinearity check on current post-transformation features
    raw_mc_issues = QualityDetectors.detect_multicollinearity(df_raw, raw_classifs, target_column=session.target_column, threshold=0.85)
    cur_mc_issues = QualityDetectors.detect_multicollinearity(df_current, raw_classifs, target_column=session.target_column, threshold=0.85)

    if len(cur_mc_issues) > 0:
        c4_stat = "ATTENTION"
        c4_val = f"{len(cur_mc_issues)} paires corrélées résiduelles (r >= 0.85)"
        c4_diag = f"Paires colinéaires actives: {', '.join([iss['column'] for iss in cur_mc_issues[:3]])}. Risque de variance d'estimation pour modèles linéaires."
    elif len(raw_mc_issues) > 0:
        c4_stat = "CONFORME"
        c4_val = "Aucune forte colinéarité résiduelle (|r| < 0.85)"
        c4_diag = f"Colinéarité initiale neutralisée ou abaissée sous le seuil lors des étapes de nettoyage/filtrage."
    else:
        c4_stat = "CONFORME"
        c4_val = "Aucune forte colinéarité (|r| < 0.85)"
        c4_diag = "Faible redondance linéaire entre features explicatives."

    # Check 5: Class balance check (if classification)
    imbalance_issues = QualityDetectors.detect_class_imbalance(df_current, target_column=session.target_column, classifications=raw_classifs)
    if not target_set:
        c5_stat, c5_val, c5_diag = "INFO", "N/A", "Cible non configurée."
    elif len(imbalance_issues) > 0:
        c5_stat = "ATTENTION"
        c5_val = imbalance_issues[0].get("title", "Déséquilibre détecté")
        c5_diag = "Déséquilibre de classe significatif. Configurer class_weight='balanced', SMOTE ou métriques PR-AUC/F1."
    else:
        c5_stat, c5_val, c5_diag = "CONFORME", "Distribution équilibrée", "Pas de déséquilibre critique constaté sur la cible."

    # Check 6: Train/Test split status
    split_ready = bool(session.ml_split_data and "X_train" in session.ml_split_data)
    c6_stat = "CONFORME" if split_ready else "ATTENTION"
    c6_val = f"Partition active ({session.ml_split_data['X_train'].shape[0]} train, {session.ml_split_data['X_test'].shape[0]} test)" if split_ready else "Dataset non encore partitionné"
    c6_diag = "Jeux Train/Test prêts pour la validation croisée et l'évaluation." if split_ready else "Générer la partition Train/Test depuis l'onglet Machine Learning."

    ml_checks = [
        ("ML-01", "Définition de la variable cible", c1_stat, c1_val, c1_diag),
        ("ML-02", "Complétude des données (Zéro NaNs)", c2_stat, c2_val, c2_diag),
        ("ML-03", "Encodage numérique des variables explicatives", c3_stat, c3_val, c3_diag),
        ("ML-04", "Indépendance des prédicteurs (Colinéarité)", c4_stat, c4_val, c4_diag),
        ("ML-05", "Équilibre des classes de la cible", c5_stat, c5_val, c5_diag),
        ("ML-06", "Partitionnement Train / Test", c6_stat, c6_val, c6_diag),
    ]

    for chk_id, name, stat, val_obs, diag in ml_checks:
        ws_ml.append([chk_id, name, stat, val_obs, diag])
        r_idx = ws_ml.max_row

        stat_cell = ws_ml.cell(row=r_idx, column=3)
        stat_cell.fill = STATUS_FILLS.get(stat, STATUS_FILLS["ATTENTION"])
        stat_cell.font = BOLD_FONT

        for c_idx in range(1, len(ml_headers) + 1):
            cell = ws_ml.cell(row=r_idx, column=c_idx)
            cell.border = BORDER_ALL
            if c_idx != 3:
                cell.font = REGULAR_FONT
            cell.alignment = ALIGN_WRAP if c_idx == 5 else ALIGN_CENTER

    _auto_width(ws_ml, max_width=50)

    # -------------------------------------------------------------
    # 6. Processed_Dataset Sheet
    # -------------------------------------------------------------
    ws_data = wb.create_sheet(title="Processed_Dataset")
    ws_data.views.sheetView[0].showGridLines = True
    ws_data.freeze_panes = "A2"

    dataset_headers = list(df_current.columns)
    ws_data.append(dataset_headers)
    _apply_header_style(ws_data, 1, len(dataset_headers))

    # Cap export to 10,000 rows to maintain responsive workbook sizes
    MAX_ROWS_DATASET = 10000
    export_slice = df_current.iloc[:MAX_ROWS_DATASET]

    for row_vals in export_slice.itertuples(index=False):
        cleaned_row = []
        for v in row_vals:
            if pd.isna(v):
                cleaned_row.append("")
            elif isinstance(v, (np.integer, int)):
                cleaned_row.append(int(v))
            elif isinstance(v, (np.floating, float)):
                cleaned_row.append(round(float(v), 4))
            else:
                cleaned_row.append(str(v))
        ws_data.append(cleaned_row)

    _auto_width(ws_data, max_width=30)

    # Stream output
    stream = io.BytesIO()
    wb.save(stream)
    return stream.getvalue()
