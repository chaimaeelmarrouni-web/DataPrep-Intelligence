"""Export and Reporting routes for CSV, Excel, JSON, ML Splits, HTML and PDF Reports."""
import io
import zipfile
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import StreamingResponse
from app.core.session_manager import session_manager
from app.core.io_manager import UniversalLoader
from app.core.profiling_engine import ProfilingEngine
from app.core.validation_engine import ValidationEngine
from app.core.report_engine import ReportEngine
from app.core.quality_detectors import QualityDetectors
from app.core.excel_report import generate_audit_workbook

router = APIRouter(prefix="/export", tags=["Export & Reports"])

@router.get("/{session_id}/csv")
async def export_csv(session_id: str):
    """Downloads the current transformed dataset as a CSV file."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    csv_bytes = UniversalLoader.export_csv(session.df_current)
    base_name = session.filename.rsplit(".", 1)[0]
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={base_name}_cleaned.csv"}
    )

@router.get("/{session_id}/excel")
async def export_excel(session_id: str):
    """Downloads the current transformed dataset as an Excel (.xlsx) file."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    xlsx_bytes = UniversalLoader.export_excel(session.df_current)
    base_name = session.filename.rsplit(".", 1)[0]
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={base_name}_cleaned.xlsx"}
    )

@router.get("/{session_id}/json")
async def export_json(session_id: str):
    """Downloads the current transformed dataset as a JSON file."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    json_bytes = UniversalLoader.export_json(session.df_current)
    base_name = session.filename.rsplit(".", 1)[0]
    return Response(
        content=json_bytes,
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={base_name}_cleaned.json"}
    )

@router.get("/{session_id}/ml-split-zip")
async def export_ml_split_zip(session_id: str):
    """Downloads a ZIP archive containing X_train.csv, X_test.csv, y_train.csv, y_test.csv."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if not session.ml_split_data:
        raise HTTPException(status_code=400, detail="ML split has not been created yet.")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in session.ml_split_data.items():
            csv_str = data.to_csv(index=False)
            zf.writestr(f"{name}.csv", csv_str)

    base_name = session.filename.rsplit(".", 1)[0]
    return Response(
        content=zip_buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={base_name}_ml_split.zip"}
    )

@router.get("/{session_id}/report/html")
async def export_html_report(session_id: str):
    """Generates and downloads an exhaustive HTML summary report of all pre-processing."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    health = ProfilingEngine.calculate_health_score(session.df_current)
    validation = ValidationEngine.validate_ml_readiness(session.df_current, target_column=session.target_column)

    html_content = ReportEngine.generate_html_report(
        dataset_name=session.filename,
        raw_shape=list(session.df_raw.shape),
        current_shape=list(session.df_current.shape),
        health=health,
        audit_log=[e.to_dict() for e in session.audit_log],
        validation=validation,
    )
    base_name = session.filename.rsplit(".", 1)[0]
    return Response(
        content=html_content.encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={base_name}_report.html"}
    )

@router.get("/{session_id}/report/pdf")
async def export_pdf_report(session_id: str):
    """Generates and downloads a multi-page PDF summary report generated via ReportLab."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    health = ProfilingEngine.calculate_health_score(session.df_current)
    validation = ValidationEngine.validate_ml_readiness(session.df_current, target_column=session.target_column)

    pdf_bytes = ReportEngine.generate_pdf_report(
        dataset_name=session.filename,
        raw_shape=list(session.df_raw.shape),
        current_shape=list(session.df_current.shape),
        health=health,
        audit_log=[e.to_dict() for e in session.audit_log],
        validation=validation,
    )
    base_name = session.filename.rsplit(".", 1)[0]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={base_name}_report.pdf"}
    )

@router.get("/{session_id}/audit-excel")
async def export_audit_excel(session_id: str):
    """Generates a multi-sheet Excel audit workbook with detailed transformation logs.

    Includes 6 sheets:
    1. Project_Summary
    2. Feature_Dictionary (13-column TP specification)
    3. Data_Quality_Diagnostics
    4. Transformation_Audit_Log
    5. ML_Validation
    6. Processed_Dataset
    """
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    # Ensure quality issues are detected (if not already run elsewhere)
    # This call is idempotent; detectors read from df_current.
    _ = QualityDetectors.detect_issues(session.df_current)

    wb_bytes = generate_audit_workbook(session)
    base_name = session.filename.rsplit(".", 1)[0]
    return Response(
        content=wb_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={base_name}_audit.xlsx"}
    )
