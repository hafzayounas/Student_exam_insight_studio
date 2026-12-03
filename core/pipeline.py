import os
from core.base import BaseHandler
from core.loader import DataLoader
from core.cleaning import Cleaner
from core.analysis import Analyzer
from core.model import ModelTrainer


# Pipeline USES the other 4 classes inside it (this is called composition)
class Pipeline(BaseHandler):
    """Runs the whole project in order: load -> clean -> analyze -> train -> save."""

    def __init__(self):
        super().__init__("Pipeline")
        # columns that MUST be in the file, otherwise the loader rejects it
        self.loader = DataLoader(required_columns=["Exam_Score", "Attendance", "Hours_Studied"])
        self.cleaner = Cleaner()
        self.analyzer = Analyzer()
        self.trainer = ModelTrainer()

    def run(self, path, save=True):
        try:
            raw = self.loader.load(path)                       # step 1: load and validate the file
            cleaned = self.cleaner.clean(raw)                  # step 2: clean the data

            stats = self.analyzer.describe(cleaned)            # step 3: statistics
            corr = self.analyzer.correlation_with_target(cleaned)   # correlation with score
            corr_matrix = self.analyzer.correlation_matrix(cleaned) # full table for heatmap
            outliers = self.analyzer.outlier_report(cleaned)   # outliers

            metrics = self.trainer.train(cleaned)              # step 4: train model, get MAE/RMSE/R2

            # a short text report (the frontend uses it for the download button)
            report = (
                "STUDENT EXAM SCORE REPORT\n"
                f"Rows before cleaning: {len(raw)}\n"
                f"Rows after cleaning: {len(cleaned)}\n"
                f"Missing values left: {int(cleaned.isna().sum().sum())}\n"
                f"Duplicates left: {int(cleaned.duplicated().sum())}\n"
                f"MAE: {metrics['MAE']:.3f}\n"
                f"RMSE: {metrics['RMSE']:.3f}\n"
                f"R2: {metrics['R2']:.3f}\n"
                "Top factors (correlation with Exam_Score):\n"
                f"{corr.head(5).to_string()}\n"
            )

            if save:                                           # step 5: save the output files
                os.makedirs("reports", exist_ok=True)          # make the folder if it is missing
                cleaned.to_csv("reports/cleaned_output.csv", index=False)
                with open("reports/report.txt", "w") as f:
                    f.write(report)
                self.log_info("Output files saved in reports folder")

            # give everything back in one dictionary (the frontend will use this)
            return {
                "raw": raw, "cleaned": cleaned, "stats": stats, "corr": corr,
                "corr_matrix": corr_matrix, "outliers": outliers,
                "metrics": metrics, "model": self.trainer, "report": report,
            }
        except Exception as e:
            self.log_error(f"pipeline failed: {e}")
            raise


# simple function so the frontend can call it in one line
def run_pipeline(path, save=True):
    return Pipeline().run(path, save)
