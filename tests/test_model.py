import pandas as pd
from core.model import ModelTrainer
from core.pipeline import run_pipeline

RAW_FILE = "data/StudentPerformanceFactors_Lab14_Dirty.csv"


# Test 1: the model must return all 3 metrics and they must be good enough
def test_model_returns_metrics():
    data = pd.read_csv("data/cleaned.csv")      # cleaned data from Member 1
    trainer = ModelTrainer()
    metrics = trainer.train(data)               # train and get the metrics

    assert "R2" in metrics and "MAE" in metrics and "RMSE" in metrics   # all 3 are present
    assert metrics["R2"] >= 0.60                # project goal: R2 of 0.60 or more
    assert metrics["MAE"] < 2.5                 # project goal: MAE under 2.5 marks


# Test 2: the pipeline must give back everything the frontend needs
def test_pipeline_output():
    result = run_pipeline(RAW_FILE, save=False)         # save=False so no files are written

    for key in ["raw", "cleaned", "stats", "corr", "outliers", "metrics", "model", "report"]:
        assert key in result                            # every key must exist

    assert result["cleaned"].isna().sum().sum() == 0    # no missing values left
    assert result["cleaned"].duplicated().sum() == 0    # no duplicates left


# Test 3: a prediction must be a number between 0 and 100
def test_prediction_in_range():
    result = run_pipeline(RAW_FILE, save=False)
    score = result["model"].predict_one({"Attendance": 95, "Hours_Studied": 25})

    assert 0 <= score <= 100
