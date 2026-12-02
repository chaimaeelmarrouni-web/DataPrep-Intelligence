# DataPrep Intelligence

### An Intelligent Data Preparation Platform for Machine Learning

DataPrep Intelligence is a web-based platform designed to make tabular data preparation more structured, explainable, and reliable before training Machine Learning models.

It brings essential data preparation workflows together in one interface, from dataset exploration and quality analysis to feature engineering, encoding, data balancing, leakage prevention, and ML-readiness validation.

The application is designed to work with **different user-provided datasets**, not only the included banking fraud example.

---

## Key Features

### 1. Data Import & Profiling
- Import CSV, Excel, JSON, and JSONL / NDJSON datasets.
- Automatic encoding and delimiter detection for CSV files.
- Dataset overview: rows, columns, data types, missing values, and duplicates.
- Statistical profiling and feature-level analysis.
- Interactive visualizations and correlation analysis.

### 2. Data Quality & Intelligence
- Semantic classification of variables.
- Detection of missing values, duplicates, outliers, and other data quality issues.
- Dataset quality indicators and explainable recommendations.
- Data readiness diagnostics.

### 3. Data Cleaning
- Missing-value handling using statistical strategies.
- KNN imputation.
- Duplicate removal.
- Row and column management.
- Outlier treatment, including filtering, marking, and winsorization.

### 4. Feature Engineering & Transformation
- Numerical transformations and scaling.
- StandardScaler, MinMaxScaler, and RobustScaler.
- Logarithmic transformations.
- Feature selection and analysis.
- Power transformations, including Yeo-Johnson and Box-Cox.
- Temporal feature extraction.

### 5. Encoding Studio
Multiple categorical encoding techniques:
- One-Hot Encoding
- Ordinal Encoding
- Binary Encoding
- Frequency / Count Encoding
- Target / Mean Encoding
- Hashing Encoding
- Rare Label Encoding
- Leave-One-Out Encoding
- Label Encoding

### 6. Machine Learning Preparation
- Target variable selection.
- Automatic learning-paradigm detection.
- Classification and regression preparation.
- Train/Test splitting.
- Dataset validation before model training.

### 7. Data Balancing
- Random Over-Sampling
- Random Under-Sampling
- SMOTE
- SMOTENC
- Training-data balancing workflows designed to avoid test-set leakage.

### 8. Data Leakage Guardian
Tools and checks designed to help identify potential data leakage risks during the preparation process.

### 9. Experiments & Workflow Management
- What-If experiments.
- Pipeline generation.
- Dataset version tracking.
- Transformation history and audit trail.
- Undo / Redo workflow support.

### 10. Reports & Export
- Export prepared datasets in supported formats.
- Export training and testing data.
- Generate preparation reports in HTML and PDF.
- Excel reporting.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Backend | Python, FastAPI, Pydantic |
| Data Processing | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn |
| Frontend | React 18, TypeScript |
| Build Tool | Vite |
| Styling | Tailwind CSS |
| Testing | Pytest |

---

## Architecture

DataPrep Intelligence uses a separated frontend/backend architecture:

- **Frontend:** React and TypeScript provide the interactive user interface.
- **Backend:** FastAPI exposes REST API endpoints.
- **Data layer:** Python-based processing engines handle profiling, cleaning, transformation, encoding, balancing, and validation.

In production mode, FastAPI serves the compiled React application alongside the API.

```text
DataPrep Intelligence
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── App.tsx
│   │   ├── api.ts
│   │   └── types.ts
│   └── package.json
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   └── main.py
│   ├── tests/
│   └── requirements.txt
│
├── start.sh
└── README.md
```

---

## Installation & Setup

### Prerequisites

- Python 3.14
- Node.js 22
- npm

These versions were used for the project's latest local validation.

### 1. Clone the repository

```bash
git clone https://github.com/chaimaeelmarrouni-web/DataPrep-Intelligence.git

cd DataPrep-Intelligence
```

### 2. Create and activate a Python virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install backend dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r backend/requirements.txt
```

### 4. Install frontend dependencies

```bash
cd frontend

npm ci
```

### 5. Build the frontend

```bash
npm run build
```

Return to the project root:

```bash
cd ..
```

### 6. Start the application

```bash
./start.sh
```

Open the application in your browser:

**http://localhost:8000**

---

## Development Mode

For frontend development with Vite hot reload, run the backend and frontend separately.

**Terminal 1 — Backend**

```bash
cd backend

PYTHONPATH=. python -m uvicorn app.main:app --reload --port 8000
```

**Terminal 2 — Frontend**

```bash
cd frontend

npm run dev -- --port 3000
```

Open:

**http://localhost:3000**

The Vite development server proxies API requests to the backend.

---

## API Documentation

When the backend is running, interactive API documentation is available at:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health check: http://localhost:8000/api/health

API routes are organized under the `/api/v1` prefix.

---

## Running Tests

Activate the project's virtual environment, then run:

```bash
cd backend

PYTHONPATH=. python -m pytest tests/ -v
```

The latest local validation completed with **92 passing tests**.

The frontend production build was also successfully validated using:

```bash
cd frontend

npm run build
```

---

## Sample Dataset

The repository includes a banking fraud dataset used for testing and demonstrating data preparation workflows.

It is an example dataset, not a limitation: the platform is designed to support other compatible tabular datasets uploaded by users.

---

## Project Goals

DataPrep Intelligence was developed to explore how data preparation workflows can become more accessible, transparent, and explainable.

The project focuses on:
- Understanding data before applying transformations.
- Making preparation decisions easier to inspect.
- Reducing common data preparation mistakes.
- Encouraging leakage-aware Machine Learning workflows.
- Bringing multiple preparation tools into one application.

---

## Author

Developed by **Chaimae El Marrouni**

Artificial Intelligence Student | Data Science & Machine Learning

GitHub: https://github.com/chaimaeelmarrouni-web

---

*DataPrep Intelligence — From raw data to ML-ready datasets.*