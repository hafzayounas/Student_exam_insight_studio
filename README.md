# Student Exam Score Insight Studio

A data analytics and score-prediction app built for **Lab 14 - AI Mini Project**
(Programming for Artificial Intelligence, Department of Robotics and AI, Fatima Jinnah Women University).

The app cleans a real student-performance dataset, shows statistics and charts,
trains a Linear Regression model, and predicts a student's exam score.

## Group members

| Name | Roll no. | Part |
|------|----------|------|
| Hafza Younas | FA25B2-RAI-023 | Frontend (app.py, charts), GitHub, README, requirements |
| Shaiza Bibi | FA25B2-RAI-053 | Analysis model pipeline test |
| Areeba Taj | FA25B2-RAI-086 | data layer,loader and cleaning test |

## Dataset

- **Name:** Student Performance Factors
- **Author:** Lai Nguyen (lainguyn123)
- **URL:** https://www.kaggle.com/datasets/lainguyn123/student-performancefactors
- **Licence:** as shown on the Kaggle page (write the exact licence name here)
- **Size:** 6,608 rows x 20 columns. Target: `Exam_Score` (regression).
- **Problems fixed:** missing values, 1 duplicate, numbers written as words in `Hours_Studied`,
  1 impossible score (101), and outliers.

## Project structure

    student_exam_insight_studio/
        app.py            frontend (Streamlit) - only calls the backend
        charts.py         Matplotlib chart functions
        core/             backend modules
            loader.py  cleaning.py  analysis.py  model.py  pipeline.py
        data/             the dataset
        tests/            pytest tests
        reports/          final report and screenshots
        requirements.txt
        README.md

## How to run

1. Install Python 3.10 or newer.
2. Open a terminal in the project folder.
3. (Recommended) create a virtual environment:

        python -m venv venv
        venv\Scripts\activate

4. Install the libraries:

        pip install -r requirements.txt

5. Start the app:

        streamlit run app.py

6. Your browser opens at http://localhost:8501

## How to run the tests

    python -m pytest

## App features

- Load the default dataset or upload your own CSV
- Cleaning report (rows before/after, missing values, duplicates, outliers)
- 5 Matplotlib charts: histogram, scatter, bar, box plot, heatmap
- Interactive controls: dropdowns, sliders, checkbox
- Model results (MAE, RMSE, R2) and a score predictor
- Download buttons for the cleaned CSV and a summary report

## Tools used

Python 3, NumPy, Pandas, Matplotlib, Scikit-learn (library only), Streamlit, Git and GitHub.

## Declaration of AI / online help

(Write the truth here. Example:) We used an AI assistant (Claude) to explain Streamlit and to help
draft the frontend and the README. Every member read and understands the code they submitted.
List any other websites or tools used.

## Work division

See the table above. Each member also made commits in the GitHub history.
