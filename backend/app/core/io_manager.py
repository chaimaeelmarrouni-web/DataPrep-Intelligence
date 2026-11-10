"""Universal Data Loader and Exporter supporting CSV, Excel (xlsx, xls), and JSON/JSONL."""
import io
import json
import csv
import pandas as pd
from typing import Tuple, Dict, Any, Optional, List

try:
    import charset_normalizer
except ImportError:
    charset_normalizer = None

class UniversalLoader:
    """Robust multi-format dataset loader."""

    @staticmethod
    def detect_encoding(raw_bytes: bytes) -> str:
        """Detect file encoding using charset_normalizer with UTF-8 fallback."""
        sample = raw_bytes[:100000]
        if charset_normalizer:
            try:
                results = charset_normalizer.from_bytes(sample)
                best = results.best()
                if best and best.encoding:
                    enc_lower = best.encoding.lower()
                    if "ascii" in enc_lower or "utf-8" in enc_lower:
                        return "utf-8"
                    if "iso-8859" in enc_lower or "latin" in enc_lower:
                        return "latin-1"
                    if "windows-1252" in enc_lower or "cp1252" in enc_lower:
                        return "cp1252"
                    return best.encoding
            except Exception:
                pass
        return "utf-8"

    @staticmethod
    def detect_delimiter(sample_text: str) -> str:
        """Detect CSV delimiter from comma, semicolon, tab, pipe."""
        delimiters = [',', ';', '\t', '|']
        lines = [line.strip() for line in sample_text.splitlines() if line.strip()][:10]
        if not lines:
            return ','
        
        # Try csv.Sniffer
        try:
            sniffer = csv.Sniffer()
            dialect = sniffer.sniff('\n'.join(lines), delimiters=";,|\t")
            if dialect.delimiter in delimiters:
                return dialect.delimiter
        except Exception:
            pass

        best_delim = ','
        max_score = -1
        for d in delimiters:
            counts = [line.count(d) for line in lines]
            if counts and min(counts) > 0 and len(set(counts)) == 1:
                return d
            if counts:
                avg = sum(counts) / len(counts)
                if avg > max_score:
                    max_score = avg
                    best_delim = d
        return best_delim

    @classmethod
    def load_csv(cls, file_content: bytes, filename: str = "dataset.csv") -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load CSV with automatic encoding, separator, and header handling."""
        if not file_content or len(file_content.strip()) == 0:
            raise ValueError("The provided CSV file is empty.")

        encoding = cls.detect_encoding(file_content)
        
        # Try primary encoding, fallback to latin-1
        try:
            sample_text = file_content[:32768].decode(encoding, errors='replace')
        except Exception:
            encoding = 'latin-1'
            sample_text = file_content[:32768].decode(encoding, errors='replace')

        delimiter = cls.detect_delimiter(sample_text)
        
        try:
            df = pd.read_csv(
                io.BytesIO(file_content),
                encoding=encoding,
                sep=delimiter,
                engine='python',
                on_bad_lines='skip',
            )
        except Exception as e:
            # Fallback attempt with default C engine
            try:
                df = pd.read_csv(
                    io.BytesIO(file_content),
                    encoding=encoding,
                    sep=delimiter,
                    on_bad_lines='skip'
                )
            except Exception as e2:
                raise ValueError(f"Failed to parse CSV file: {str(e2)}")

        if df.empty:
            raise ValueError("CSV parsed successfully but contains no data rows.")

        df = cls._sanitize_columns(df)
        metadata = {
            "format": "csv",
            "filename": filename,
            "encoding": encoding,
            "delimiter": delimiter,
            "rows": len(df),
            "columns": len(df.columns),
        }
        return df, metadata

    @classmethod
    def load_excel(cls, file_content: bytes, filename: str = "dataset.xlsx", sheet_name: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load Excel (.xlsx, .xls) file."""
        if not file_content or len(file_content) == 0:
            raise ValueError("The provided Excel file is empty.")

        try:
            excel_file = pd.ExcelFile(io.BytesIO(file_content))
            sheet_names = excel_file.sheet_names
            target_sheet = sheet_name if (sheet_name and sheet_name in sheet_names) else sheet_names[0]
            df = pd.read_excel(excel_file, sheet_name=target_sheet)
        except Exception as e:
            raise ValueError(f"Failed to parse Excel file: {str(e)}")

        if df.empty:
            raise ValueError(f"Excel sheet '{target_sheet}' contains no data rows.")

        df = cls._sanitize_columns(df)
        metadata = {
            "format": "excel",
            "filename": filename,
            "sheet_name": target_sheet,
            "available_sheets": sheet_names,
            "rows": len(df),
            "columns": len(df.columns),
        }
        return df, metadata

    @classmethod
    def load_json(cls, file_content: bytes, filename: str = "dataset.json") -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load JSON or JSON Lines / NDJSON file with automatic structure handling."""
        if not file_content or len(file_content.strip()) == 0:
            raise ValueError("The provided JSON file is empty.")

        text = file_content.decode('utf-8', errors='replace').strip()
        
        # Check if JSONL / NDJSON
        first_line = text.splitlines()[0].strip() if text.splitlines() else ""
        if text.startswith("{") and "\n{" in text and not text.startswith("["):
            try:
                records = [json.loads(line) for line in text.splitlines() if line.strip()]
                df = pd.json_normalize(records)
                metadata = {"format": "jsonl", "filename": filename, "rows": len(df), "columns": len(df.columns)}
                return cls._sanitize_columns(df), metadata
            except Exception:
                pass

        try:
            parsed = json.loads(text)
        except Exception as e:
            raise ValueError(f"Invalid JSON format: {str(e)}")

        if isinstance(parsed, list):
            if not parsed:
                raise ValueError("JSON list is empty.")
            df = pd.json_normalize(parsed)
        elif isinstance(parsed, dict):
            # Check for keys like 'data', 'records', 'items'
            common_keys = ['data', 'records', 'items', 'rows', 'results']
            extracted = False
            for k in common_keys:
                if k in parsed and isinstance(parsed[k], list) and parsed[k]:
                    df = pd.json_normalize(parsed[k])
                    extracted = True
                    break
            if not extracted:
                # Direct dictionary (orient='index' or 'columns')
                try:
                    df = pd.DataFrame.from_dict(parsed, orient='columns')
                except Exception:
                    df = pd.DataFrame.from_dict(parsed, orient='index')
        else:
            raise ValueError("JSON must contain an array of objects or an object.")

        if df.empty:
            raise ValueError("JSON parsed successfully but contains no data rows.")

        df = cls._sanitize_columns(df)
        metadata = {"format": "json", "filename": filename, "rows": len(df), "columns": len(df.columns)}
        return df, metadata

    @classmethod
    def load_dataset(cls, file_content: bytes, filename: str, sheet_name: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Universal entrypoint: inspects filename extension and invokes appropriate loader."""
        ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext in [".csv", ".txt"]:
            return cls.load_csv(file_content, filename)
        elif ext in [".xlsx", ".xls"]:
            return cls.load_excel(file_content, filename, sheet_name=sheet_name)
        elif ext in [".json", ".jsonl", ".ndjson"]:
            return cls.load_json(file_content, filename)
        else:
            # Try CSV first, then JSON
            try:
                return cls.load_csv(file_content, filename)
            except Exception:
                return cls.load_json(file_content, filename)

    @staticmethod
    def _sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Sanitizes column names: strips whitespace, deduplicates, and converts to string."""
        cols = [str(c).strip() if str(c).strip() else f"unnamed_{i}" for i, c in enumerate(df.columns)]
        seen = {}
        unique_cols = []
        for c in cols:
            if c in seen:
                seen[c] += 1
                unique_cols.append(f"{c}_{seen[c]}")
            else:
                seen[c] = 0
                unique_cols.append(c)
        df.columns = unique_cols
        return df

    @staticmethod
    def export_csv(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False).encode('utf-8')

    @staticmethod
    def export_excel(df: pd.DataFrame, sheet_name: str = "Cleaned_Data") -> bytes:
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name=sheet_name)
        return output.getvalue()

    @staticmethod
    def export_json(df: pd.DataFrame, orient: str = "records") -> bytes:
        return df.to_json(orient=orient, indent=2).encode('utf-8')
