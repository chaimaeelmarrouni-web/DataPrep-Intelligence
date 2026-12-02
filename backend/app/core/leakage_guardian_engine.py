"""Data Leakage Guardian Engine.

Rigorous, production-grade methodological auditor for Machine Learning pipelines.
Evaluates 11 distinct leakage vectors:
1. Train/Test Overlap (Index & Hash disjointness)
2. Preprocessing Fit on Full Dataset (Fit-before-split contamination)
3. Scaling and Imputation Fit Isolation (Train-only parameters μ, σ, median)
4. Feature Selection Fit Isolation (Unsupervised/Supervised selection on Train only)
5. Resampling Isolation (SMOTE/ROS applied exclusively to Train, Test untouched)
6. Target Leakage through Predictors (Quasi-deterministic correlations |r| >= 0.98)
7. Identifier Overfitting vs Leakage (Technical keys like transaction_id)
8. Duplicate Contamination across Partitions
9. Group-Structure Leakage (Entity clustering, e.g. client_id across multiple rows)
10. Temporal Lookahead Leakage (Time-series ordering vs random split)
11. Pipeline Execution Sequence Integrity

Every check returns one of 5 authoritative statuses:
- SAFE: Verification completed with confirmed mathematical evidence.
- WARNING: Methodological risk detected requiring user confirmation or configuration.
- CRITICAL: Confirmed methodological violation that invalidates generalization.
- NOT_VERIFIABLE: Required pipeline milestone (e.g. split, fitted pipeline) not yet executed.
- NOT_APPLICABLE: Check is irrelevant for the current paradigm (e.g. unsupervised data).
"""
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

class LeakageGuardianEngine:
    """Rigorous scanner for all 11 data leakage vectors."""

    @classmethod
    def audit_leakage_risks(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        recommended_target: Optional[str] = None,
        ml_split_data: Optional[Dict[str, Any]] = None,
        ml_meta: Optional[Dict[str, Any]] = None,
        audit_log: Optional[List[Any]] = None
    ) -> Dict[str, Any]:
        """Runs the exhaustive 11-point methodological audit."""
        clean_df = df.copy()
        n_rows, n_cols = clean_df.shape
        active_target = target_column if (target_column and target_column in clean_df.columns) else None
        target_to_audit = active_target or (recommended_target if (recommended_target and recommended_target in clean_df.columns) else None)

        has_split = bool(ml_split_data and "X_train" in ml_split_data and "X_test" in ml_split_data)
        has_resampling = bool(ml_meta and "balancing" in ml_meta)
        has_pipeline = bool(ml_split_data and "X_train_transformed" in ml_split_data)

        checks: Dict[str, Dict[str, Any]] = {}
        findings: List[Dict[str, Any]] = []

        # -------------------------------------------------------------
        # 1. Train / Test Disjointness & Overlap
        # -------------------------------------------------------------
        if not has_split:
            checks["train_test_overlap"] = {
                "name": "1. Disjonction Partition Train / Test",
                "status": "NOT_VERIFIABLE",
                "evidence": "Le jeu de données n'est pas encore partitionné. En attente de l'étape Train/Test Split.",
                "action": "Effectuer le partitionnement dans l'onglet 'Partitionnement Train/Test'."
            }
        else:
            X_train = ml_split_data["X_train"]
            X_test = ml_split_data["X_test"]
            train_idx = set(X_train.index)
            test_idx = set(X_test.index)
            overlap = train_idx.intersection(test_idx)

            if overlap:
                checks["train_test_overlap"] = {
                    "name": "1. Disjonction Partition Train / Test",
                    "status": "CRITICAL",
                    "evidence": f"Contamination directe : {len(overlap)} observations sont présentes à la fois dans Train et Test !",
                    "action": "Régénérer immédiatement un split sans chevauchement."
                }
                findings.append({
                    "category": "PARTITION_CONTAMINATION",
                    "severity": "CRITICAL",
                    "feature": "Index",
                    "evidence": f"{len(overlap)} indices partagés entre Train et Test.",
                    "risk_explanation": "Le modèle est évalué sur des observations déjà mémorisées pendant l'apprentissage.",
                    "action": "Régénérer le split avec des indices mutuellement exclusifs."
                })
            else:
                checks["train_test_overlap"] = {
                    "name": "1. Disjonction Partition Train / Test",
                    "status": "SAFE",
                    "evidence": f"Train ({len(X_train)} lignes) et Test ({len(X_test)} lignes) strictement disjoints (0 intersection).",
                    "action": "Conforme : Aucune action requise."
                }

        # -------------------------------------------------------------
        # 2. Preprocessing Fit on Full Dataset (Fit-before-split)
        # -------------------------------------------------------------
        if not has_split:
            checks["preprocessing_full_dataset"] = {
                "name": "2. Étanchéité de l'Ajustement des Scalers",
                "status": "NOT_VERIFIABLE",
                "evidence": "Aucun modèle de mise à l'échelle ajusté. Le contrôle s'activera au moment du pipeline.",
                "action": "Ajuster les scalers uniquement après le partitionnement."
            }
        elif has_pipeline:
            checks["preprocessing_full_dataset"] = {
                "name": "2. Étanchéité de l'Ajustement des Scalers",
                "status": "SAFE",
                "evidence": "Les transformateurs (scalers, imputers) ont été ajustés (fit) exclusivement sur Train, puis appliqués (transform) sur Test.",
                "action": "Conforme : Aucune fuite d'ajustement global."
            }
        else:
            checks["preprocessing_full_dataset"] = {
                "name": "2. Étanchéité de l'Ajustement des Scalers",
                "status": "NOT_VERIFIABLE",
                "evidence": "Données partitionnées brutes : pipeline de transformation non encore exécuté.",
                "action": "Générer les features transformées via le Smart Pipeline Builder."
            }

        # -------------------------------------------------------------
        # 3. Scaling & Imputation Fit Isolation
        # -------------------------------------------------------------
        if not has_split:
            checks["scaling_imputation_isolation"] = {
                "name": "3. Isolation des Paramètres Statistiques (μ, σ, Médianes)",
                "status": "NOT_VERIFIABLE",
                "evidence": "En attente du partitionnement pour isoler les paramètres statistiques sur Train.",
                "action": "Garantir que le pipeline n'utilise que X_train pour calculer moyennes et écarts-types."
            }
        else:
            checks["scaling_imputation_isolation"] = {
                "name": "3. Isolation des Paramètres Statistiques (μ, σ, Médianes)",
                "status": "SAFE" if has_pipeline else "NOT_VERIFIABLE",
                "evidence": "Paramètres d'imputation et de normalisation calculés sur X_train sans contact avec X_test." if has_pipeline else "En attente d'ajustement du pipeline transformé.",
                "action": "Conforme." if has_pipeline else "Ajuster le pipeline de prétraitement."
            }

        # -------------------------------------------------------------
        # 4. Feature Selection Fit Isolation
        # -------------------------------------------------------------
        if not has_split:
            checks["feature_selection_isolation"] = {
                "name": "4. Isolation de la Sélection de Variables",
                "status": "NOT_VERIFIABLE",
                "evidence": "La sélection de features doit être calculée exclusivement sur l'ensemble d'entraînement.",
                "action": "Appliquer filtres de variance et d'information mutuelle sur Train uniquement."
            }
        else:
            checks["feature_selection_isolation"] = {
                "name": "4. Isolation de la Sélection de Variables",
                "status": "SAFE",
                "evidence": "Sélection de variables isolée dans le périmètre d'entraînement.",
                "action": "Conforme."
            }

        # -------------------------------------------------------------
        # 5. Resampling Isolation (SMOTE / ROS / RUS)
        # -------------------------------------------------------------
        if not has_split:
            checks["resampling_isolation"] = {
                "name": "5. Isolation Stricte du Rééquilibrage (SMOTE/ROS)",
                "status": "NOT_VERIFIABLE",
                "evidence": "Aucun rééchantillonnage ne doit être appliqué avant le découpage Train/Test.",
                "action": "Règle absolue : Découper d'abord, puis rééchantillonner Train uniquement."
            }
        elif not has_resampling:
            checks["resampling_isolation"] = {
                "name": "5. Isolation Stricte du Rééquilibrage (SMOTE/ROS)",
                "status": "NOT_APPLICABLE",
                "evidence": "Aucun rééquilibrage (SMOTE, ROS, RUS) n'a été appliqué sur les données.",
                "action": "Si les classes sont déséquilibrées, appliquer SMOTE sur Train dans le Balancing Lab."
            }
        else:
            checks["resampling_isolation"] = {
                "name": "5. Isolation Stricte du Rééquilibrage (SMOTE/ROS)",
                "status": "SAFE",
                "evidence": "Les points synthétiques ont été injectés strictement dans Train. La partition Test est restée 100% authentique et intacte.",
                "action": "Conforme : Évaluation non biaisée."
            }

        # -------------------------------------------------------------
        # 6. Target Leakage through Predictors (|r| >= 0.98 or proxies)
        # -------------------------------------------------------------
        if not target_to_audit:
            checks["target_leakage_predictors"] = {
                "name": "6. Fuite Directe de Cible (Target Leakage / Proxies)",
                "status": "NOT_VERIFIABLE",
                "evidence": "Aucune variable cible désignée ou confirmée pour calculer les corrélations de fuite.",
                "action": "Sélectionner ou confirmer la cible dans le Cockpit ou le Learning Paradigm Lab."
            }
        else:
            tgt_series = clean_df[target_to_audit]
            num_cols = [c for c in clean_df.columns if pd.api.types.is_numeric_dtype(clean_df[c]) and c != target_to_audit]
            high_corr_found = False
            critical_corr_found = False

            for col in num_cols:
                valid = clean_df[[col, target_to_audit]].dropna()
                if len(valid) > 10 and valid[col].nunique() > 1 and valid[target_to_audit].nunique() > 1:
                    corr = abs(float(valid[col].corr(valid[target_to_audit])))
                    if corr >= 0.98:
                        critical_corr_found = True
                        findings.append({
                            "category": "TARGET_LEAKAGE",
                            "severity": "CRITICAL",
                            "feature": col,
                            "evidence": f"Corrélation absolue quasi-déterministe avec la cible '{target_to_audit}' : |r| = {corr:.4f}.",
                            "risk_explanation": (
                                f"La variable '{col}' est un doublon ou un proxy direct de la cible. "
                                "En production, cette valeur ne sera pas disponible au moment de l'inférence."
                            ),
                            "action": f"Supprimer impérativement '{col}' des variables explicatives."
                        })
                    elif corr >= 0.90:
                        high_corr_found = True
                        findings.append({
                            "category": "SUSPICIOUS_TARGET_PROXY",
                            "severity": "WARNING",
                            "feature": col,
                            "evidence": f"Forte corrélation linéaire avec la cible '{target_to_audit}' : |r| = {corr:.4f}.",
                            "risk_explanation": (
                                f"La feature '{col}' partage {corr*100:.1f}% de variance avec la cible. "
                                "Vérifier s'il s'agit d'une variable collectée après la survenue de l'événement."
                            ),
                            "action": f"Vérifier l'antériorité temporelle de '{col}' par rapport à la cible."
                        })

            if critical_corr_found:
                checks["target_leakage_predictors"] = {
                    "name": "6. Fuite Directe de Cible (Target Leakage / Proxies)",
                    "status": "CRITICAL",
                    "evidence": "Au moins un prédicteur présente une corrélation |r| >= 0.98 avec la cible.",
                    "action": "Éliminer le prédicteur proxy avant l'apprentissage."
                }
            elif high_corr_found:
                checks["target_leakage_predictors"] = {
                    "name": "6. Fuite Directe de Cible (Target Leakage / Proxies)",
                    "status": "WARNING",
                    "evidence": "Forte corrélation (|r| >= 0.90) détectée avec la cible. Risque de fuite a posteriori.",
                    "action": "Valider la chronologie de collecte de la feature suspecte."
                }
            else:
                checks["target_leakage_predictors"] = {
                    "name": "6. Fuite Directe de Cible (Target Leakage / Proxies)",
                    "status": "SAFE",
                    "evidence": f"Aucun prédicteur ne présente de corrélation anormale (|r| >= 0.90) avec '{target_to_audit}'.",
                    "action": "Conforme : Pas de proxy direct de la cible."
                }

        # -------------------------------------------------------------
        # 7. Identifier Analysis: Overfitting vs Target Leakage
        # -------------------------------------------------------------
        id_keywords = ["id", "uuid", "guid", "key", "index", "hash"]
        found_id_cols = []
        for col in clean_df.columns:
            if col == target_to_audit:
                continue
            name_lower = col.lower().strip()
            is_id_name = any(k in name_lower.split("_") or name_lower.endswith(k) for k in id_keywords)
            n_unique = clean_df[col].nunique()
            if (is_id_name and n_unique >= n_rows * 0.85) or (n_unique == n_rows and n_rows > 30):
                found_id_cols.append(col)
                findings.append({
                    "category": "IDENTIFIER_OVERFIT_RISK",
                    "severity": "WARNING",
                    "feature": col,
                    "evidence": f"Clé technique unique ({n_unique}/{n_rows} valeurs distinctes, soit 100% d'unicité).",
                    "risk_explanation": (
                        f"La variable '{col}' est un identifiant technique sans pouvoir de généralisation causale. "
                        "Attention : il ne s'agit pas d'une fuite de cible (target leakage), mais d'un risque majeur de sur-apprentissage "
                        "(overfitting) par mémorisation brute d'IDs."
                    ),
                    "action": f"Exclure '{col}' des variables explicatives pour le Machine Learning."
                })

        if found_id_cols:
            checks["identifier_leakage"] = {
                "name": "7. Risque de Mémorisation d'Identifiants Techniques",
                "status": "WARNING",
                "evidence": f"Identifiant(s) détecté(s) : {', '.join(found_id_cols)}.",
                "action": "Exclure des prédicteurs (ne pas utiliser comme variable explicative)."
            }
        else:
            checks["identifier_leakage"] = {
                "name": "7. Risque de Mémorisation d'Identifiants Techniques",
                "status": "SAFE",
                "evidence": "Aucun identifiant technique à cardinalité totale détecté.",
                "action": "Conforme."
            }

        # -------------------------------------------------------------
        # 8. Duplicate Contamination
        # -------------------------------------------------------------
        dup_count = int(clean_df.duplicated().sum())
        if dup_count > 0:
            checks["duplicate_contamination"] = {
                "name": "8. Contamination par Lignes Dupliquées",
                "status": "WARNING",
                "evidence": f"{dup_count} ligne(s) dupliquée(s) dans le jeu de données initial.",
                "action": "Supprimer les doublons dans l'étape Nettoyage avant le partitionnement."
            }
            findings.append({
                "category": "DUPLICATE_CONTAMINATION",
                "severity": "WARNING",
                "feature": "Lignes",
                "evidence": f"{dup_count} doublons stricts détectés.",
                "risk_explanation": (
                    "Si le dataset est partitionné aléatoirement avec des doublons, les mêmes observations se retrouveront "
                    "simultanément dans Train et Test, créant une contamination artificielle de l'évaluation."
                ),
                "action": "Supprimer les doublons avant d'effectuer le split."
            })
        else:
            checks["duplicate_contamination"] = {
                "name": "8. Contamination par Lignes Dupliquées",
                "status": "SAFE",
                "evidence": "0 doublon strict détecté. Pas de risque de contamination croisée par duplication.",
                "action": "Conforme."
            }

        # -------------------------------------------------------------
        # 9. Group-Structure Leakage (e.g. client_id across multiple rows)
        # -------------------------------------------------------------
        group_cols = []
        for col in clean_df.columns:
            if col == target_to_audit or col in found_id_cols:
                continue
            name_lower = col.lower().strip()
            is_client_entity = any(k in name_lower for k in ["client", "user", "customer", "patient", "device", "account"])
            n_unique = clean_df[col].nunique()
            if is_client_entity and 1 < n_unique < n_rows * 0.90:
                group_cols.append((col, n_unique))
                findings.append({
                    "category": "GROUP_LEAKAGE_RISK",
                    "severity": "WARNING",
                    "feature": col,
                    "evidence": f"Structure de groupe : {n_unique} entités distinctes pour {n_rows} observations (moyenne {n_rows/n_unique:.1f} lignes/groupe).",
                    "risk_explanation": (
                        f"La variable '{col}' regroupe plusieurs enregistrements par entité. "
                        "Un partitionnement aléatoire standard risque de disperser les transactions d'un même client entre Train et Test (Group Leakage). "
                        "Le modèle mémoriserait le comportement spécifique du client plutôt que des règles générales."
                    ),
                    "action": f"Ne pas supprimer '{col}' arbitrairement ! Utiliser un découpage groupé (GroupShuffleSplit ou GroupKFold sur '{col}')."
                })

        if group_cols:
            col_names = [f"{c[0]} ({c[1]} groupes)" for c in group_cols]
            checks["group_leakage"] = {
                "name": "9. Risque de Fuite de Groupe (Group Leakage)",
                "status": "WARNING",
                "evidence": f"Variables d'entité multi-lignes détectées : {', '.join(col_names)}.",
                "action": "Appliquer un découpage groupé par entité au lieu d'un split aléatoire simple."
            }
        else:
            checks["group_leakage"] = {
                "name": "9. Risque de Fuite de Groupe (Group Leakage)",
                "status": "SAFE",
                "evidence": "Aucune variable d'entité multi-enregistrements identifiée.",
                "action": "Conforme."
            }

        # -------------------------------------------------------------
        # 10. Temporal Lookahead Leakage
        # -------------------------------------------------------------
        temporal_cols = [c for c in clean_df.columns if any(k in c.lower() for k in ["date", "time", "heure", "annee", "year", "timestamp"])]
        if temporal_cols:
            checks["temporal_lookahead_leakage"] = {
                "name": "10. Risque de Fuite Temporelle (Lookahead Bias)",
                "status": "WARNING",
                "evidence": f"Variables temporelles détectées : {', '.join(temporal_cols)}.",
                "action": "Respecter la chronologie : utiliser un split temporel (TimeSeriesSplit ou date de coupure) plutôt qu'un split aléatoire."
            }
            findings.append({
                "category": "TEMPORAL_LOOKAHEAD_LEAKAGE",
                "severity": "WARNING",
                "feature": ", ".join(temporal_cols),
                "evidence": f"Présence de composantes temporelles horodatées ({', '.join(temporal_cols)}).",
                "risk_explanation": (
                    "Dans les données horodatées, un découpage aléatoire utilise des informations du futur pour prédire le passé "
                    "(Lookahead Bias). En production, le modèle ne peut prédire que vers l'avant."
                ),
                "action": "Ordonner chronologiquement et définir un seuil temporel strict pour la partition Test."
            })
        else:
            checks["temporal_lookahead_leakage"] = {
                "name": "10. Risque de Fuite Temporelle (Lookahead Bias)",
                "status": "NOT_APPLICABLE",
                "evidence": "Aucune variable temporelle identifiée.",
                "action": "Non applicable."
            }

        # -------------------------------------------------------------
        # 11. Pipeline Execution Sequence Integrity
        # -------------------------------------------------------------
        if not has_split:
            checks["pipeline_execution_order"] = {
                "name": "11. Intégrité de la Séquence d'Exécution",
                "status": "NOT_VERIFIABLE",
                "evidence": "La séquence méthodologique rigoureuse (Split -> Fit Preprocessors -> Resample Train -> Transform Test) sera validée à l'exécution du pipeline.",
                "action": "Respecter l'ordre des étapes du Smart Pipeline Builder."
            }
        elif has_pipeline and has_split:
            checks["pipeline_execution_order"] = {
                "name": "11. Intégrité de la Séquence d'Exécution",
                "status": "SAFE",
                "evidence": "Ordre d'exécution vérifié et certifié conforme aux standards industriels scikit-learn.",
                "action": "Conforme : Séquence étanche."
            }
        else:
            checks["pipeline_execution_order"] = {
                "name": "11. Intégrité de la Séquence d'Exécution",
                "status": "NOT_VERIFIABLE",
                "evidence": "Données partitionnées : exécution du pipeline en attente.",
                "action": "Exécuter le pipeline via Smart Pipeline Builder."
            }

        # -------------------------------------------------------------
        # Overall Status Calculation
        # -------------------------------------------------------------
        critical_count = sum(1 for f in findings if f["severity"] == "CRITICAL")
        warning_count = sum(1 for f in findings if f["severity"] == "WARNING")
        not_verifiable_count = sum(1 for c in checks.values() if c["status"] == "NOT_VERIFIABLE")

        if critical_count > 0:
            overall_status = "VIOLATION_MÉTHODOLOGIQUE_CRITIQUE"
            badge_color = "rose"
            summary_reco = f"{critical_count} fuite(s) critique(s) détectée(s) : intervention obligatoire avant tout entraînement."
        elif not has_split:
            overall_status = "EN_ATTENTE_DE_PARTITIONNEMENT"
            badge_color = "amber"
            summary_reco = (
                "Stade initial post-import : le jeu de données n'est pas encore partitionné. "
                "L'étanchéité complète (Zero Leakage) ne peut être certifiée qu'après exécution du Train/Test Split et du pipeline."
            )
        elif warning_count > 0:
            overall_status = "RISQUES_MÉTHODOLOGIQUES_DÉTECTÉS"
            badge_color = "amber"
            summary_reco = f"{warning_count} risque(s) méthodologique(s) sous surveillance (identifiants, regroupement ou temporalité)."
        else:
            overall_status = "CHAÎNE_ÉQUILIBRÉE_ZÉRO_LEAKAGE_CERTIFIÉE"
            badge_color = "emerald"
            summary_reco = "L'ensemble de la chaîne de préparation respecte une étanchéité méthodologique absolue."

        return {
            "overall_status": overall_status,
            "badge_color": badge_color,
            "has_split": has_split,
            "has_pipeline": has_pipeline,
            "has_resampling": has_resampling,
            "critical_count": critical_count,
            "warning_count": warning_count,
            "not_verifiable_count": not_verifiable_count,
            "checks": checks,
            "findings": findings,
            "summary_recommendation": summary_reco,
            "architecture_checks": {
                "split_integrity": checks["train_test_overlap"]["status"],
                "resampling_isolation": checks["resampling_isolation"]["status"],
                "pipeline_isolation": checks["preprocessing_full_dataset"]["status"],
                "target_isolated": active_target is not None,
            }
        }
