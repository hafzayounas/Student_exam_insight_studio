import pandas as pd
from sklearn.preprocessing import StandardScaler
from core.base import BaseHandler

UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

LOW_MED_HIGH = {"low": 0, "medium": 1, "high": 2}
ORDINAL = {
    "Parental_Involvement": LOW_MED_HIGH,
    "Access_to_Resources": LOW_MED_HIGH,
    "Motivation_Level": LOW_MED_HIGH,
    "Family_Income": LOW_MED_HIGH,
    "Teacher_Quality": LOW_MED_HIGH,
    "Peer_Influence": {"negative": 0, "neutral": 1, "positive": 2},
    "Parental_Education_Level": {"high school": 0, "college": 1, "postgraduate": 2},
    "Distance_from_Home": {"near": 0, "moderate": 1, "far": 2},
}
BINARY = {
    "Extracurricular_Activities": {"no": 0, "yes": 1},
    "Internet_Access": {"no": 0, "yes": 1},
    "Learning_Disabilities": {"no": 0, "yes": 1},
    "School_Type": {"public": 0, "private": 1},
    "Gender": {"female": 0, "male": 1},
}


class Cleaner(BaseHandler):
    """Cleans the data: duplicates, words, missing values, outliers, encoding."""

    def __init__(self, target="Exam_Score"):
        super().__init__("Cleaner")
        self.target = target
        self.scaler = StandardScaler()

    def clean(self, df):
        try:
            self.validate_dataframe(df)
            before = len(df)
            df = df.copy()
            df.columns = df.columns.str.strip()

            df = self.strip_text(df)
            df = self.remove_duplicates(df)
            df = self.words_to_numbers(df)
            df = self.drop_missing_target(df)
            df = df[df["Exam_Score"] <= 100].reset_index(drop=True)   # remove impossible scores above 100
            df = self.fill_missing(df)
            df = self.cap_outliers(df)
            df = self.encode(df)

            self.log_info(f"Rows before: {before}, after: {len(df)}")
            return df
        except Exception as e:
            self.log_error(f"Cleaning failed: {e}")
            raise

    def strip_text(self, df):
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()
        return df

    def remove_duplicates(self, df):
        n = df.duplicated().sum()
        self.log_info(f"Duplicates removed: {n}")
        return df.drop_duplicates().reset_index(drop=True)

    def _word_to_int(self, value):
        """'twenty-three' -> 23. Returns None if it is not a number word."""
        if not isinstance(value, str):
            return None
        parts = value.strip().lower().replace("-", " ").split()
        if not parts:
            return None
        total = 0
        for p in parts:
            if p in UNITS:
                total += UNITS[p]
            elif p in TENS:
                total += TENS[p]
            elif p == "hundred":
                total = max(total, 1) * 100
            else:
                return None
        return total

    def words_to_numbers(self, df):
        for col in df.select_dtypes(include="object").columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            from_words = pd.to_numeric(df[col].map(self._word_to_int), errors="coerce")
            combined = numeric.fillna(from_words)
            # Convert only if the column is really a numeric column
            if combined.notna().sum() >= 0.8 * df[col].notna().sum():
                df[col] = combined
                self.log_info(f"Converted to numeric: {col}")
        return df

    def drop_missing_target(self, df):
        if self.target in df.columns:
            n = df[self.target].isna().sum()
            self.log_info(f"Rows dropped (missing target): {n}")
            df = df.dropna(subset=[self.target]).reset_index(drop=True)
        return df

    def fill_missing(self, df):
        for col in df.columns:
            if df[col].isna().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode()[0])
                self.log_info(f"Filled missing values: {col}")
        return df

    def cap_outliers(self, df):
        for col in df.select_dtypes(include="number").columns:
            if col == self.target:
                continue
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return df

    def encode(self, df):
        # Ordinal columns (Low/Medium/High -> 0/1/2)
        for col, mapping in ORDINAL.items():
            if col in df.columns:
                df[col] = df[col].str.lower().map(mapping)
        # Binary columns (Yes/No -> 1/0)
        for col, mapping in BINARY.items():
            if col in df.columns:
                df[col] = df[col].str.lower().map(mapping)
        # Any other text column -> one-hot
        text_cols = df.select_dtypes(include="object").columns.tolist()
        if text_cols:
            df = pd.get_dummies(df, columns=text_cols, dtype=int)
        return df

    def scale(self, train_df, test_df=None):
        """The scaler is fit on the training data only (no data leakage)."""
        cols = [c for c in train_df.select_dtypes(include="number").columns
                if c != self.target]
        train_df = train_df.copy()
        train_df[cols] = self.scaler.fit_transform(train_df[cols])
        if test_df is not None:
            test_df = test_df.copy()
            test_df[cols] = self.scaler.transform(test_df[cols])
        return train_df, test_df
  