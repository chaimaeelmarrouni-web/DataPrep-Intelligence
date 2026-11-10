"""Configuration settings for DataPrep Studio backend."""
import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BASE_DIR.parent
STORAGE_DIR = PROJECT_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Application constants
MAX_UPLOAD_SIZE_MB = 150
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

SUPPORTED_EXTENSIONS = {
    ".csv": "csv",
    ".xlsx": "excel",
    ".xls": "excel",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
}

# Max session snapshot history for undo/redo
MAX_HISTORY_STATES = 25
