import logging
import pandas as pd


class BaseHandler:
    """Parent class: provides logging and basic validation."""

    def __init__(self, name="BaseHandler"):
        self.name = name
        self.logger = logging.getLogger(name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

    def log_info(self, message):
        self.logger.info(message)

    def log_error(self, message):
        self.logger.error(message)

    def validate_dataframe(self, df):
        """Check that df is a DataFrame and is not empty."""
        if not isinstance(df, pd.DataFrame):
            self.log_error("Input is not a DataFrame")
            raise TypeError("Input must be a pandas DataFrame")
        if df.empty:
            self.log_error("DataFrame is empty")
            raise ValueError("DataFrame is empty")
        return True