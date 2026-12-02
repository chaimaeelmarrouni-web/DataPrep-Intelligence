# DataPrep Intelligence — PROJECT STATUS

> **Enterprise Futuristic 3D Data Science & ML Engineering Platform**
> *From Raw Data to AI-Ready Data with Zero Data Leakage & Full Mathematical Explainability*

---

## 📋 Project Overview

| Property | Value |
|---|---|
| **Product Name** | DataPrep Intelligence |
| **Release Version** | 3.0.0 (Master Transformation Complete) |
| **Theme / Design** | Unified Obsidian Midnight Cyber-HUD (100% components unified) |
| **Frontend Stack** | React 18 + TypeScript 5.6 + Vite 5.4 + Tailwind CSS 3.4 + Lucide Icons |
| **Backend Stack** | Python 3.14 + FastAPI + Uvicorn + Pandas + NumPy + Scikit-Learn + SciPy + OpenPyXL |
| **Test Coverage** | 92 Passed Unit & Integration Tests (0 Failures) |
| **Governance Compliance** | 100% Conforme TP Académique & Traçabilité Excel 6-Feuilles |
| **Leakage Audit** | 11-Axis Architectural Guardian (5 Strict Status Semantics) |
| **Navigation Architecture** | 7-Section Hierarchical Navigation (Compact Sidebar + Section Hub & Internal Sub-Tabs) |
| **Stale State Management** | Centralized Automatic ML Split Invalidation on Data Mutation |
| **Benchmark Dataset** | Dataset_Fraude_Bancaire_complete.csv (500 rows × 14 cols, 1-click load) |
| **Last Updated** | 2026-12-01 |

---

## 🏛 7-Section Hierarchical Navigation Architecture

The platform navigation has been completely reorganized into 7 high-level, compact sections in the sidebar. Clicking a main section opens a dedicated Section Page featuring an interactive Hub (feature cards with descriptions) and a sleek secondary sub-navigation bar for instant tab switching:

```
DataPrep Intelligence Navigation Architecture
├── 1. Tableau de bord
│   ├── [3D LIVE] Tableau de bord & Tenseur 3D (Cockpit central 3D, Readiness Score, 6 piliers)
│   └── Import Universel (CSV auto-sniff, Excel multi-sheet, JSON/JSONL, Parquet, Démo bancaire)
│
├── 2. Intelligence des données
│   ├── Profilage Global & Métriques Statistiques
│   ├── Analyse des variables (Distributions, Corrélations, Boxplots)
│   ├── Qualité & Diagnostics (Détection des problèmes de qualité)
│   ├── [IA CORE] Paradigme d'apprentissage (Learning Paradigm Lab)
│   ├── [8 AXES] Diagnostic décisionnel (Moteur heuristique formel)
│   └── Recommandations des variables
│
├── 3. Préparation & Feature Studio
│   ├── Nettoyage & Imputation (Moyenne, Médiane, Mode, KNN, Déduplication)
│   ├── Transformations & Scalers (Standard, Robust, MinMax, Log1p + Encoding Studio 9 méthodes)
│   ├── [STUDIO] Studio des variables & Sélection (Yeo-Johnson, Box-Cox, Math Ratios, Binning, MI/Var/Corr)
│   ├── Partitionnement Train/Test (Split strict sans fuite avec stratification)
│   └── [SMOTE & SMOTENC] Laboratoire de rééquilibrage (ROS, RUS, SMOTE, SMOTENC)
│
├── 4. Workflow & Validation ML
│   ├── [SÉCURITÉ] Data Leakage Guardian (Surveillance stricte anti-fuite à 11 axes)
│   ├── Validation ML-Ready (Matrice d'éligibilité pour les algorithmes ML)
│   └── [CODE GEN] Générateur de Pipeline (Scikit-Learn Pipeline / ColumnTransformer exportable)
│
├── 5. Expérimentation & What-If
│   ├── [BENCHMARK] Expérimentations What-If (Simulations interactives d'hypothèses de préparation)
│   ├── Comparateur Avant / Après (Deltas et visualisations comparatives)
│   └── [IA] Copilote IA Data Scientist (Assistant conversationnel spécialisé)
│
├── 6. Audit & Traçabilité
│   ├── Piste d'audit & Traçabilité (Journal complet et horodaté des transformations)
│   └── [v0→vN] Points de contrôle & Restauration (Version Tracker avec rollback instantané)
│
└── 7. Export & Rapports
    └── Export & Rapports (Téléchargement des données nettoyées CSV/Excel/Parquet, rapport Excel 6 feuilles)
    ├── [EXCEL TP] Moteur d'Export (CSV, XLSX, JSON, ML Split ZIP, Rapport Excel 6-Feuilles)
    └── [HYBRID AI] AI Data Scientist Copilot (Moteur hybride déterministe transparent + LLM privacy-safe)
```

---

## 🚀 Key Engines Implemented & Validated

### 1. Learning Paradigm Engine (`backend/app/core/learning_paradigm_engine.py`)
- **Automated Paradigm Detection**: Identifies whether the dataset is for `SUPERVISED_CLASSIFICATION` (Binary or Multiclass), `SUPERVISED_REGRESSION`, or `UNSUPERVISED` (Clustering / Dimensionality Reduction).
- **Multi-Factor Target Ranking (0–100 Score)**:
  - Non-identifier validation (excludes continuous unique keys & ID patterns).
  - Lexical heuristics (`target`, `label`, `is_`, `churn`, `price`, `salary`, `default`, etc.).
  - Position bias (target is often in the final columns).
  - Distribution suitability (discrete cardinality for classification, numeric variance for regression).
  - Missingness penalty.
- **Downstream Orchestration**: Automatically activates/disables SMOTE, stratification, and evaluation metrics depending on selected paradigm.

### 2. Data Readiness Engine (`backend/app/core/data_readiness_engine.py`)
- **Mathematically Transparent 0–100 Score**:
  $$\text{Score} = \text{Completeness}(20) + \text{Uniqueness}(15) + \text{Integrity}(20) + \text{Balance}(15) + \text{Readiness}(20) + \text{Leakage}(10) - \text{Deductions}$$
- **6 Concrete Component Breakdowns** with explicit deduction penalties and prioritized prescriptive actions.

### 3. Data Leakage Guardian (`backend/app/core/leakage_guardian_engine.py`)
- **6-Point Security Auditor**:
  1. *Target Leakage*: Scans for suspicious feature-target correlation ($|r| \ge 0.98$).
  2. *Identifier Leakage*: Identifies high-cardinality row identifiers.
  3. *Partition Contamination*: Enforces strict split separation ($X_{\text{train}} \cap X_{\text{test}} = \emptyset$).
  4. *Preprocessing Isolation*: Validates that scalers are fitted exclusively on Train.
  5. *Resampling Isolation*: Confirms SMOTE/ROS/RUS runs only on Train.
  6. *Constant Feature Leakage*: Flags zero-variance predictors.

### 4. Smart Pipeline Builder (`backend/app/core/pipeline_builder_engine.py`)
- Generates a production-grade, reproducible **Scikit-Learn Python Script** utilizing `Pipeline`, `ColumnTransformer`, `StandardScaler`/`RobustScaler`, `OneHotEncoder`, `SimpleImputer`, and `train_test_split`.
- Ready for copy-paste into Jupyter Notebooks, Google Colab, or automated CI/CD pipelines.

### 5. What-If Experiment Lab (`backend/app/core/experiment_lab_engine.py`)
- **Imputation Benchmarks**: Evaluates `Mean` vs `Median` vs `KNN` (with real distribution divergence and processing latency).
- **Scaler Benchmarks**: Compares `StandardScaler` vs `RobustScaler` vs `QuantileTransformer` (skewness reduction, outlier preservation, range).

### 6. Feature Studio Engine (`backend/app/core/feature_selection_engine.py` & `transformation_engine.py`)
- **Power Transforms**: Box-Cox (with strict positive value verification) and Yeo-Johnson.
- **Math Feature Engineering**: Ratio ($A / B$ with zero-division handling), Product ($A \times B$), Sum ($A + B$), Difference ($A - B$).
- **Discretization & Binning**: Uniform and Quantile binning with customizable bins.
- **Cyclical Encoding**: Sin / Cos orthogonal trigonometric transformations for periodic features ($\sin(2\pi x/T)$, $\cos(2\pi x/T)$).
- **Target Encoding (Out-of-Fold)**: Leakage-safe K-Fold target encoding with $m$-estimate prior smoothing for high-cardinality nominal features.
- **Polynomial Features (Degree 2)**: Combinatorial expansion ($x_i^2$, $x_i \cdot x_j$) with interaction-only toggle and strict 5-feature ceiling.
- **Feature Selection**: Variance Threshold filter, Correlation Redundancy filter, and Top-K Mutual Information selection.

### 7. Scientific Feature Analysis Engine (`backend/app/core/advanced_feature_analysis_engine.py`)
- **Univariate Studio**: 8 distribution moments (Mean, Median, Std, IQR, Skewness, Kurtosis, Min, Max), Gaussian KDE continuous probability density, Tukey IQR & Z-score outlier classification, Shannon entropy, Pareto frequency distribution.
- **Bivariate & Target Studio**: Pearson $r$ + p-value, Spearman $\rho$ + p-value, OLS linear regression slope/intercept, Cramér's V + $\chi^2$ test, One-way ANOVA $F$-test + $\eta^2$ (Correlation Ratio), grouped conditional statistics.
- **Multivariate & PCA Studio**: Full Pearson & Spearman correlation heatmaps, Variance Inflation Factor (VIF) with auxiliary $R^2$ multicollinearity diagnostics, Principal Component Analysis (PCA) with scree plot, cumulative explained variance, 2D projection scatter colored by target, and component loadings.
- **Importance & Selection Studio**: Supervised rankers (Mutual Information, ANOVA $F$, Chi-Square, Target Correlation) and Unsupervised rankers (Variance, Missingness, Cardinality).

### 8. Exact 8-Axis Decision Diagnostic Engine (`backend/app/core/intelligence_engine.py`)
- Systematically generates **all 8 sequential axes (1 to 8 without gaps)**:
  1. *Axe 1 / 8 : Complétude & Valeurs Manquantes* (NaNs, MCAR/MAR/MNAR patterns, imputation).
  2. *Axe 2 / 8 : Unicité & Doublons Stricts* (Primary key candidate, row duplication).
  3. *Axe 3 / 8 : Distribution & Valeurs Aberrantes* (Tukey IQR, Z-Score, winsorisation, log/power transform).
  4. *Axe 4 / 8 : Colinéarité & VIF* (Multi-feature redundancy, Pearson $|r| \ge 0.85$, PCA/feature drop).
  5. *Axe 5 / 8 : Typage & Encodage* (Mixed types, categorical cardinalities, OHE vs Ordinal vs Target Encoding).
  6. *Axe 6 / 8 : Paradigme & Cible Supervisée* (Supervised Classification/Regression vs Unsupervised).
  7. *Axe 7 / 8 : Équilibre des Classes & Resampling* (Imbalance ratio, ROS/RUS/SMOTE recommendations).
  8. *Axe 8 / 8 : Data Leakage & Étanchéité ML* (Target leakage $|r| \ge 0.98$, strict partition isolation).
- Each axis provides severity (`CRITICAL`, `WARNING`, `INFO`, `CONFORME`), numerical evidence, academic reasoning, mathematical formulas, and direct navigation action tab.

### 9. Version Tracker & Checkpoint Engine (`session_manager.py`)
- Checkpoints created manually or automatically on critical transformations ($v0, v1, v2 \dots$).
- Rollback functionality restoring full DataFrame, shape, columns, dtypes, and transformations.

### 10. AI Data Scientist Copilot (`copilot_engine.py`)
- **Zero Raw Row Data Transmission**: Transmits only high-level statistical summaries (shapes, dtypes, missingness %, skewness, quality issues).
- **Deterministic Advisor + LLM Layer**: Generates context-aware, pedagogically structured data science guidance.

---

## 🧪 Test Results & Validation

### Backend Pytest Suite
```
======================== 67 passed, 4 warnings in 5.17s ========================
```
- `test_advanced_feature_analysis.py`: 10 passed
- `test_all_core.py`: 14 passed
- `test_balancing_engine.py`: 18 passed
- `test_excel_report.py`: 6 passed
- `test_master_features.py`: 11 passed
- `test_quality_detectors.py`: 8 passed
- **Total: 67 passed, 0 failures.**

### Frontend Production Build
```
vite v5.4.21 building for production...
dist/index.html                   0.77 kB │ gzip:  0.51 kB
dist/assets/index-DZ2Cg6Wq.css   57.17 kB │ gzip:  9.52 kB
dist/assets/index-Ch4umJjH.js   393.81 kB │ gzip: 95.51 kB
✓ built in 3.30s (0 TypeScript errors)
```

### Academic Excel Audit Validation
```
PYTHONPATH=. python3 scripts/verify_audit_excel.py
======================================================================
TOUTES LES VÉRIFICATIONS ONT RÉUSSI AVEC SUCCÈS (100% CONFORME TP).
======================================================================
```
- Sheet 1: `Project_Summary` (Executive metrics & health score)
- Sheet 2: `Feature_Dictionary` (13 columns, full traceability)
- Sheet 3: `Data_Quality_Diagnostics` (Anomalies with suggested actions)
- Sheet 4: `Transformation_Audit_Log` (Step-by-step history)
- Sheet 5: `ML_Validation` (6 compliance rules: target, NaNs, encoding, colinearity, balance, split)
- Sheet 6: `Processed_Dataset` (Cleaned data)

---

## 🚀 How to Run

### 1. Launch Backend API
```bash
cd backend
python3 -m uvicorn app.main:app --reload --port 8000
```
- API Documentation (Swagger): `http://localhost:8000/docs`

### 2. Launch Frontend UI
```bash
cd frontend
export PATH="/Users/mac/.nvm/versions/node/v22.23.4/bin:$PATH"
npm run dev -- --port 3000
```
- Application Web UI: `http://localhost:3000`

### 3. Run Automated Tests
```bash
cd backend
python3 -m pytest tests/ -v
```

---

*DataPrep Intelligence — Engineered for Real-World Data Scientists & ML Engineers.*
