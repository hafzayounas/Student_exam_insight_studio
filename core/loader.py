import os
import pandas as pd
from core.base import BaseHandler


class DataLoader(BaseHandler):
    """Loads and validates a CSV file."""

    def __init__(self, required_columns=None):
        super().__init__("DataLoader")
        self.required_columns = required_columns or []

    def load(self, path):
        try:
            # 1. Extension check
            if not str(path).lower().endswith(".csv"):
                raise ValueError("Only .csv files are allowed")

            # 2. File exists?
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")

            # 3. Load the file
            df = pd.read_csv(path)

            # 4. Empty check
            self.validate_dataframe(df)

            # 5. Required columns check
            missing = [c for c in self.required_columns if c not in df.columns]
            if missing:
                raise ValueError(f"Required columns missing: {missing}")

            self.log_info(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
            return df

        except pd.errors.EmptyDataError:
            self.log_error("File is completely empty")
            raise ValueError("CSV file is empty")
        except Exception as e:
            self.log_error(str(e))
            raise