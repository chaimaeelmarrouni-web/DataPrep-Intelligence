"""Session and state management with Undo/Redo and Audit Trail."""
import uuid
import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
from app.config import MAX_HISTORY_STATES

class TransformationEntry:
    """Represents a single atomic transformation in the audit log."""
    def __init__(
        self,
        operation: str,
        columns: List[str],
        parameters: Dict[str, Any],
        description: str,
        rows_before: int,
        cols_before: int,
        rows_after: int,
        cols_after: int,
        status: str = "EXÉCUTÉ",
    ):
        self.id = str(uuid.uuid4())[:8]
        self.timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.operation = operation
        self.columns = columns
        self.parameters = parameters
        self.description = description
        self.rows_before = rows_before
        self.cols_before = cols_before
        self.rows_after = rows_after
        self.cols_after = cols_after
        self.status = status

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "status": self.status,
            "operation": self.operation,
            "columns": self.columns,
            "parameters": self.parameters,
            "description": self.description,
            "rows_before": self.rows_before,
            "cols_before": self.cols_before,
            "rows_after": self.rows_after,
            "cols_after": self.cols_after,
        }

class SessionState:
    """Encapsulates dataset history, active data, and ML splits for one user session."""
    def __init__(self, session_id: str, original_filename: str, df: pd.DataFrame):
        self.session_id = session_id
        self.filename = original_filename
        self.created_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Original and current state
        self.df_raw: pd.DataFrame = df.copy(deep=True)
        self.df_current: pd.DataFrame = df.copy(deep=True)
        
        # History stacks: snapshots of df_current
        self.history_undo: List[pd.DataFrame] = []
        self.history_redo: List[pd.DataFrame] = []
        
        # Transformation audit log
        self.audit_log: List[TransformationEntry] = []
        
        # Semantic column overrides {col_name: semantic_type_str}
        self.semantic_overrides: Dict[str, str] = {}
        
        # ML preparation state
        self.target_column: Optional[str] = None
        self.ml_split_data: Optional[Dict[str, pd.DataFrame]] = None # {"X_train": ..., "X_test": ..., "y_train": ..., "y_test": ...}
        self.ml_meta: Dict[str, Any] = {}

    def commit_transformation(
        self,
        new_df: pd.DataFrame,
        operation: str,
        columns: List[str],
        parameters: Dict[str, Any],
        description: str,
        status: str = "EXÉCUTÉ"
    ):
        """Pushes current state onto undo stack and updates df_current."""
        # Save snapshot
        self.history_undo.append(self.df_current.copy(deep=True))
        if len(self.history_undo) > MAX_HISTORY_STATES:
            self.history_undo.pop(0)
            
        # Clear redo stack upon new transformation
        self.history_redo.clear()
        
        # Audit entry
        entry = TransformationEntry(
            operation=operation,
            columns=columns,
            parameters=parameters,
            description=description,
            rows_before=self.df_current.shape[0],
            cols_before=self.df_current.shape[1],
            rows_after=new_df.shape[0],
            cols_after=new_df.shape[1],
            status=status,
        )
        self.audit_log.append(entry)
        
        # Apply change
        self.df_current = new_df.copy(deep=True)

    def log_event(
        self,
        operation: str,
        columns: List[str],
        parameters: Dict[str, Any],
        description: str,
        status: str
    ):
        """Records an event in the audit trail without modifying df_current (e.g. SKIPPED, RECOMMANDÉ, ÉCHOUÉ)."""
        entry = TransformationEntry(
            operation=operation,
            columns=columns,
            parameters=parameters,
            description=description,
            rows_before=self.df_current.shape[0],
            cols_before=self.df_current.shape[1],
            rows_after=self.df_current.shape[0],
            cols_after=self.df_current.shape[1],
            status=status,
        )
        self.audit_log.append(entry)

    def undo(self) -> bool:
        """Rolls back to the previous DataFrame state."""
        if not self.history_undo:
            return False
        
        self.history_redo.append(self.df_current.copy(deep=True))
        self.df_current = self.history_undo.pop()
        
        # Mark rollback in audit log if possible
        if self.audit_log:
            last = self.audit_log.pop()
            # Optionally note the undo
        return True

    def redo(self) -> bool:
        """Restores previously undone DataFrame state."""
        if not self.history_redo:
            return False
            
        self.history_undo.append(self.df_current.copy(deep=True))
        self.df_current = self.history_redo.pop()
        return True

    def reset_to_raw(self):
        """Resets the dataset to the original imported data."""
        self.history_undo.append(self.df_current.copy(deep=True))
        self.history_redo.clear()
        self.df_current = self.df_raw.copy(deep=True)
        self.audit_log.append(
            TransformationEntry(
                operation="RESET_RAW",
                columns=[],
                parameters={},
                description="Reset to raw original dataset",
                rows_before=self.df_current.shape[0],
                cols_before=self.df_current.shape[1],
                rows_after=self.df_raw.shape[0],
                cols_after=self.df_raw.shape[1],
            )
        )

# Global in-memory session manager
class SessionManager:
    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}

    def create_session(self, filename: str, df: pd.DataFrame) -> SessionState:
        session_id = str(uuid.uuid4())
        session = SessionState(session_id, filename, df)
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[SessionState]:
        return self._sessions.get(session_id)

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

# Singleton instance
session_manager = SessionManager()
