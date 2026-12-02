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
        
        # Learning Paradigm state
        self.learning_paradigm: Dict[str, Any] = {
            "paradigm": None,
            "subtask": None,
            "target_column": None,
            "confidence": 0.0,
            "user_confirmed": False,
        }

        # Dataset Versioning & Experiment Tracker
        self.dataset_versions: List[Dict[str, Any]] = [
            {
                "version": "v0",
                "label": "Original Raw Import",
                "timestamp": self.created_at,
                "rows": df.shape[0],
                "cols": df.shape[1],
                "operations_count": 0,
                "df_snapshot": df.copy(deep=True),
            }
        ]

    def invalidate_ml_state(self, reason: str = "Jeu de données modifié"):
        """Invalidates ML split data and downstream preprocessors/resampling when df_current changes."""
        if self.ml_split_data is not None:
            self.ml_split_data = None
            self.ml_meta["has_split"] = False
            self.ml_meta["split_invalidated"] = True
            self.ml_meta["last_split_invalidated_reason"] = reason
            # Clear downstream artifacts in ml_meta such as balancing/resampling/pipeline
            for key in ["balancing", "resampled_info", "preprocessor", "pipeline_steps", "split_config"]:
                self.ml_meta.pop(key, None)
            self.log_event(
                operation="INVALIDATE_ML_SPLIT",
                columns=[],
                parameters={"reason": reason},
                description=f"Invalidation automatique des partitions ML (X_train/X_test) : {reason}.",
                status="AVERTISSEMENT"
            )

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
        
        # Invalidate any ML split data because data rows/columns have changed
        self.invalidate_ml_state(reason=f"Mutation des données ({operation}: {description})")
        
        # Check target column persistence
        if self.target_column and self.target_column not in new_df.columns:
            lost_target = self.target_column
            self.target_column = None
            if self.learning_paradigm.get("target_column") == lost_target:
                self.learning_paradigm["target_column"] = None
                self.learning_paradigm["user_confirmed"] = False
            self.log_event(
                operation="TARGET_COLUMN_DROPPED",
                columns=[lost_target],
                parameters={},
                description=f"La colonne cible '{lost_target}' a été supprimée ou renommée ; configuration cible réinitialisée.",
                status="AVERTISSEMENT"
            )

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
        
        self.invalidate_ml_state(reason="Annulation (Undo) de la dernière opération")
        self.history_redo.append(self.df_current.copy(deep=True))
        self.df_current = self.history_undo.pop()
        
        # Mark rollback in audit log if possible
        if self.audit_log:
            self.audit_log.pop()
        return True

    def redo(self) -> bool:
        """Restores previously undone DataFrame state."""
        if not self.history_redo:
            return False
            
        self.invalidate_ml_state(reason="Rétablissement (Redo) de l'opération")
        self.history_undo.append(self.df_current.copy(deep=True))
        self.df_current = self.history_redo.pop()
        return True

    def create_checkpoint(self, label: str) -> Dict[str, Any]:
        """Creates an explicit version checkpoint of the current dataset."""
        v_idx = len(self.dataset_versions)
        version_id = f"v{v_idx}"
        v_entry = {
            "version": version_id,
            "label": label,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rows": self.df_current.shape[0],
            "cols": self.df_current.shape[1],
            "operations_count": len(self.audit_log),
            "df_snapshot": self.df_current.copy(deep=True),
        }
        self.dataset_versions.append(v_entry)
        return {
            "version": version_id,
            "label": label,
            "timestamp": v_entry["timestamp"],
            "rows": v_entry["rows"],
            "cols": v_entry["cols"],
            "operations_count": v_entry["operations_count"],
        }

    def restore_checkpoint(self, version_id: str) -> bool:
        """Restores the dataset state to a previously saved checkpoint version."""
        for v in self.dataset_versions:
            if v["version"] == version_id:
                self.invalidate_ml_state(reason=f"Restauration du point de contrôle {version_id} ('{v['label']}')")
                self.history_undo.append(self.df_current.copy(deep=True))
                self.df_current = v["df_snapshot"].copy(deep=True)
                self.log_event(
                    operation="RESTORE_VERSION",
                    columns=[],
                    parameters={"restored_version": version_id, "label": v["label"]},
                    description=f"Restauration du jeu de données vers la version {version_id} ('{v['label']}').",
                    status="EXÉCUTÉ"
                )
                return True
        return False

    def get_version_history(self) -> List[Dict[str, Any]]:
        """Returns JSON-serializable list of versions without DataFrame objects."""
        return [
            {
                "version": v["version"],
                "label": v["label"],
                "timestamp": v["timestamp"],
                "rows": v["rows"],
                "cols": v["cols"],
                "operations_count": v["operations_count"],
            }
            for v in self.dataset_versions
        ]

    def reset_to_raw(self):
        """Resets the dataset to the original imported data."""
        self.invalidate_ml_state(reason="Réinitialisation aux données brutes originales")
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
