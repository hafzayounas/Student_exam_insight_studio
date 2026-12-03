import pandas as pd
from core.base import BaseHandler   # parent class (gives us logging + validation)


# Analyzer INHERITS from BaseHandler, so it can use log_info() and validate_dataframe()
class Analyzer(BaseHandler):
    """Finds statistics, correlations and outliers in the data."""

    def __init__(self, target="Exam_Score"):
        super().__init__("Analyzer")   # call the parent class setup
        self.target = target           # the column we want to predict

    # ---------- 1. Descriptive statistics ----------
    def describe(self, df):
        try:
            self.validate_dataframe(df)          # check data is not empty
            result = df.describe().T             # mean, std, min, max etc. of every column
            self.log_info("Statistics calculated")
            return result
        except Exception as e:
            self.log_error(f"describe failed: {e}")   # write the error in the log
            raise

    # ---------- 2. Correlation with Exam_Score ----------
    def correlation_with_target(self, df):
        try:
            self.validate_dataframe(df)
            corr = df.corr()[self.target]        # how strongly each column is related to the score
            corr = corr.drop(self.target)        # remove score's correlation with itself (always 1)
            self.log_info("Correlation calculated")
            return corr.sort_values(ascending=False)   # strongest first
        except Exception as e:
            self.log_error(f"correlation failed: {e}")
            raise

    # ---------- 3. Full correlation table (used for the heatmap) ----------
    def correlation_matrix(self, df):
        self.validate_dataframe(df)
        return df.corr()

    # ---------- 4. Outliers using the IQR method ----------
    def outlier_report(self, df):
        try:
            self.validate_dataframe(df)
            rows = []
            for col in df.columns:                       # go through every column one by one
                q1 = df[col].quantile(0.25)              # 25% value
                q3 = df[col].quantile(0.75)              # 75% value
                iqr = q3 - q1                            # the middle range
                low = q1 - 1.5 * iqr                     # anything below this is an outlier
                high = q3 + 1.5 * iqr                    # anything above this is an outlier
                count = int(((df[col] < low) | (df[col] > high)).sum())   # count outliers
                rows.append({"column": col, "lower": low, "upper": high, "outliers": count})
            self.log_info("Outlier report created")
            return pd.DataFrame(rows)
        except Exception as e:
            self.log_error(f"outlier report failed: {e}")
            raise
