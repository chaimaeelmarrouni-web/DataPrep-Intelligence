"""Session History, Undo/Redo, and Audit Trail routes."""
from fastapi import APIRouter, HTTPException
from app.core.session_manager import session_manager

router = APIRouter(prefix="/history", tags=["History & Audit"])

@router.get("/{session_id}/audit-trail")
async def get_audit_trail(session_id: str):
    """Retrieves full chronological log of transformations with parameters and dimensions."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    return {
        "session_id": session_id,
        "total_operations": len(session.audit_log),
        "can_undo": len(session.history_undo) > 0,
        "can_redo": len(session.history_redo) > 0,
        "audit_log": [e.to_dict() for e in session.audit_log]
    }

@router.post("/{session_id}/undo")
async def undo_transformation(session_id: str):
    """Reverts dataset to previous state before the last applied transformation."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    success = session.undo()
    if not success:
        raise HTTPException(status_code=400, detail="No remaining actions to undo.")

    return {
        "message": "Last transformation undone.",
        "shape": list(session.df_current.shape),
        "can_undo": len(session.history_undo) > 0,
        "can_redo": len(session.history_redo) > 0,
    }

@router.post("/{session_id}/redo")
async def redo_transformation(session_id: str):
    """Re-applies the previously undone transformation."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    success = session.redo()
    if not success:
        raise HTTPException(status_code=400, detail="No remaining actions to redo.")

    return {
        "message": "Transformation redone.",
        "shape": list(session.df_current.shape),
        "can_undo": len(session.history_undo) > 0,
        "can_redo": len(session.history_redo) > 0,
    }

@router.get("/{session_id}/before-after")
async def get_before_after_comparison(session_id: str):
    """Compares metrics between raw initial dataset and current transformed dataset."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    raw = session.df_raw
    cur = session.df_current

    raw_missing = int(raw.isna().sum().sum())
    cur_missing = int(cur.isna().sum().sum())
    raw_dups = int(raw.duplicated().sum())
    cur_dups = int(cur.duplicated().sum())

    return {
        "raw": {
            "rows": len(raw),
            "columns": len(raw.columns),
            "missing_cells": raw_missing,
            "duplicate_rows": raw_dups,
            "memory_kb": round(float(raw.memory_usage(deep=True).sum() / 1024), 2),
        },
        "current": {
            "rows": len(cur),
            "columns": len(cur.columns),
            "missing_cells": cur_missing,
            "duplicate_rows": cur_dups,
            "memory_kb": round(float(cur.memory_usage(deep=True).sum() / 1024), 2),
        },
        "delta": {
            "rows_diff": len(cur) - len(raw),
            "columns_diff": len(cur.columns) - len(raw.columns),
            "missing_diff": cur_missing - raw_missing,
            "dups_diff": cur_dups - raw_dups,
        }
    }
