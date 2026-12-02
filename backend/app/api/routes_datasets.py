"""Dataset management routes: Upload, preview, metadata, and reset."""
from fastapi import APIRouter, UploadFile, File, HTTPException
import pandas as pd
from app.core.io_manager import UniversalLoader
from app.core.session_manager import session_manager
from app.config import MAX_UPLOAD_SIZE_BYTES

router = APIRouter(prefix="/datasets", tags=["Datasets"])

@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    sheet_name: str = None
):
    """Uploads a dataset file in CSV, Excel, or JSON format and initializes a new session."""
    content = await file.read()
    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="File size exceeds maximum allowed size (150 MB).")

    try:
        df, meta = UniversalLoader.load_dataset(content, file.filename, sheet_name=sheet_name)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")

    session = session_manager.create_session(file.filename, df)
    
    return {
        "session_id": session.session_id,
        "filename": session.filename,
        "created_at": session.created_at,
        "metadata": meta,
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
    }

@router.get("/{session_id}/preview")
async def get_dataset_preview(session_id: str, n_rows: int = 15):
    """Retrieves preview data (head rows) of the current working dataset."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    df = session.df_current
    preview_rows = df.head(n_rows).fillna("").to_dict(orient="records")

    return {
        "session_id": session_id,
        "filename": session.filename,
        "shape": list(df.shape),
        "raw_shape": list(session.df_raw.shape),
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "preview": preview_rows,
        "has_split": bool(session.ml_split_data and "X_train" in session.ml_split_data),
        "target_column": session.target_column,
    }

@router.post("/{session_id}/reset")
async def reset_dataset(session_id: str):
    """Resets the dataset to its raw original state."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    session.reset_to_raw()
    return {
        "message": "Dataset successfully reset to raw original state.",
        "shape": list(session.df_current.shape),
    }

@router.post("/sample/banking-fraud")
async def load_sample_banking_fraud():
    """Loads the official banking fraud benchmark dataset (Dataset_Fraude_Bancaire_complete.csv)."""
    import os
    csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "storage", "Dataset_Fraude_Bancaire_complete.csv")
    if not os.path.exists(csv_path):
        from scripts.generate_fraud_dataset import generate_fraud_dataset
        df = generate_fraud_dataset(500)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    session = session_manager.create_session("Dataset_Fraude_Bancaire_complete.csv", df)
    return {
        "session_id": session.session_id,
        "filename": session.filename,
        "created_at": session.created_at,
        "metadata": {"source": "official_sample_benchmark", "description": "Détection de fraude bancaire tabulaire multivariable"},
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
    }
