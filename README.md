# DataPrep Studio — Plateforme Intelligente de Data Profiling, Cleaning, Transformation & ML Preparation

**DataPrep Studio** est une plateforme SaaS complète et professionnelle pour la préparation de données tabulaires destinées au Machine Learning supervisé.

---

## 🌟 Architecture & Technologies

- **Backend :** Python 3.14, FastAPI, Pandas, NumPy, Scikit-learn, SciPy, Pydantic v2, OpenPyXL, Jinja2, ReportLab 5.1.
- **Frontend :** React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons, Graphiques SVG interactifs (Histogramme, KDE, Boxplot, Barres de fréquences, Heatmap de corrélation de Pearson).
- **Architecture unifiée :** L'application est servie de façon unifiée sur le port `8000` (FastAPI sert à la fois les routes REST `/api/v1` et le Single-Page App React compilé). Le mode développement indépendant avec hot-reload Vite est également disponible.

---

## 🚀 Lancement Rapide

Pour démarrer l'application immédiatement :

```bash
cd /Users/mac/.gemini/antigravity/scratch/data-cleaning-assistant
./start.sh
```

Puis ouvrez votre navigateur web sur : **[http://localhost:8000](http://localhost:8000)**

---

## 🛠️ Les 14 Modules Implémentés

1. **Import & Détection Universelle :** Supporte CSV (détection automatique encodage et séparateur), Excel (.xlsx, .xls), JSON (records, split, imbriqués avec auto-aplatissement) et JSONL / NDJSON.
2. **Profilage Global & Score de Qualité (0-100) :** Santé globale du dataset, volumétrie, doublons, taux de complétude, mémoire.
3. **Analyse Détaillée par Feature :** Statistiques descriptives complètes, asymétrie (skewness), aplatissement (kurtosis), IQR, histogrammes, boxplots interactifs et matrice de corrélation.
4. **Classification Sémantique des Variables :** Détection automatique (numérique continue/discrète, catégorielle nominale/ordinale, binaire, date, ID, texte, constante) avec possibilité de modification manuelle par l'utilisateur.
5. **Détection Avancée des Problèmes de Qualité :** Alertes par niveau de criticité (Critical, Warning, Info).
6. **Moteur de Recommandations Statistiques Explicables :** Recommandation argumentée pour chaque feature selon ses caractéristiques statistiques avec explications mathématiques et alternatives.
7. **Module Interactif de Nettoyage :** Suppression des doublons, suppression de colonnes/lignes, imputation univariée (moyenne, médiane, mode, valeur fixe, modalité explicite), imputation multivariée **KNN Imputer**, et traitement des outliers (winsorisation, filtrage, marquage).
8. **Transformations & Scalers :** Normalisation (StandardScaler, MinMaxScaler, RobustScaler), transformation `log1p` pour distributions étalées à droite, One-Hot Encoding (avec option `drop_first`), Ordinal Encoding et extraction des composantes temporelles.
9. **Préparation Supervisée au Machine Learning (Zero Data Leakage) :** Sélection de la variable cible $y$, déduction automatique du type de problème (Classification Binaire, Multiclasse, Régression), split Train/Test avec stratification sans fuite de données.
10. **Comparateur Avant / Après :** Mesure exacte de l'évolution des dimensions et de la qualité.
11. **Journal d'Audit & Historique :** Traçabilité exhaustive de chaque transformation avec possibilité d'**Annuler (Undo)** et **Rétablir (Redo)**.
12. **Check-up de Validation Finale :** Matrice de conformité pour vérifier que le dataset est "ML-Ready".
13. **Moteur d'Export Multi-format :** Téléchargement en CSV, Excel (.xlsx), JSON, et archive ZIP du split ($X_{\text{train}}, X_{\text{test}}, y_{\text{train}}, y_{\text{test}}$).
14. **Générateur de Rapports Professionnels :** Génération de rapports exécutifs au format **HTML** et **PDF** (via ReportLab) décrivant en détail l'ensemble des transformations appliquées.

---

## 🧪 Tests Unitaires et Intégration

Pour exécuter la suite de tests avec pytest :

```bash
cd /Users/mac/.gemini/antigravity/scratch/data-cleaning-assistant/backend
PYTHONPATH=. /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 -m pytest tests/ -v
```
