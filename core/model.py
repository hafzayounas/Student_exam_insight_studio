import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split    # splits data into train and test
from sklearn.linear_model import LinearRegression       # the ML model
from sklearn.preprocessing import StandardScaler        # puts all columns on the same scale
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from core.base import BaseHandler


# ModelTrainer also INHERITS from BaseHandler (logging + validation)
class ModelTrainer(BaseHandler):
    """Trains a Linear Regression model and predicts the exam score."""

    def __init__(self, target="Exam_Score"):
        super().__init__("ModelTrainer")
        self.target = target                 # the column we want to predict
        self.model = LinearRegression()      # the model (empty for now)
        self.scaler = StandardScaler()       # the scaler (empty for now)
        self.features = []                   # names of the input columns
        self.means = None                    # average of each input column

    # ---------- 1. Train the model ----------
    def train(self, df):
        try:
            self.validate_dataframe(df)                  # check data is not empty

            X = df.drop(columns=[self.target])           # X = inputs (all columns except score)
            y = df[self.target]                          # y = the answer we want to predict
            self.features = list(X.columns)              # remember the input column names
            self.means = X.mean()                        # remember averages (used for prediction)

            # 80% data for training, 20% for testing
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42)

            # scaler learns ONLY from training data (so no data leakage)
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)       # test data only gets transformed

            self.model.fit(X_train, y_train)             # the model learns from training data
            predictions = self.model.predict(X_test)     # predict scores for unseen test data

            # measure how good the predictions are (float() makes the numbers clean)
            metrics = {
                "MAE": float(mean_absolute_error(y_test, predictions)),            # average error in marks
                "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),   # error, big mistakes count more
                "R2": float(r2_score(y_test, predictions)),                        # 1.0 = perfect, 0 = useless
            }
            self.log_info(f"Model trained. Metrics: {metrics}")
            return metrics
        except Exception as e:
            self.log_error(f"training failed: {e}")
            raise

    # ---------- 2. Predict the score of ONE student ----------
    def predict_one(self, values):
        """values = dictionary, e.g. {"Attendance": 90, "Hours_Studied": 25}"""
        try:
            row = self.means.copy()                      # start with average values
            for name, value in values.items():
                row[name] = value                        # replace with what the user entered
            row = pd.DataFrame([row], columns=self.features)   # make it one-row table
            row = self.scaler.transform(row)             # scale it the same way as training data
            score = self.model.predict(row)[0]           # predict
            return float(min(score, 100))                # score can never be above 100
        except Exception as e:
            self.log_error(f"prediction failed: {e}")
            raise
