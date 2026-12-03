# app.py  -  FRONTEND (Streamlit)
# Rule: this file only SHOWS things and CALLS the backend in core/.
# All cleaning / analysis / model work happens in core/.
#
# Lines marked  "# CHANGE"  must match the real names in your teammates' files.
# (Run discover.py to see those names.)

import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import charts                              # our chart functions (charts.py)
from core.loader import DataLoader         # CHANGE if the class name differs
from core.cleaning import Cleaner          # CHANGE
from core.analysis import Analyzer         # CHANGE
from core.model import ModelTrainer        # CHANGE

DEFAULT_CSV = "data/StudentPerformanceFactors_Lab14_Dirty.csv"   # CHANGE to the real file name in data/
TARGET = "Exam_Score"

st.set_page_config(page_title="Student Exam Score Insight Studio", layout="wide")


# =====================================================================
# BRIDGE: the ONLY place that talks to the backend.
# If a teammate renames something, you fix it here and nowhere else.
# =====================================================================
def save_upload(uploaded_file):
    """Save the uploaded CSV into data/ so the backend loader can read it from a path."""
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", "uploaded.csv")
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


@st.cache_data
def load_data(path):
    return DataLoader().load(path)                      # CHANGE


@st.cache_data
def clean_data(raw_df):
    cleaner = Cleaner()
    clean_df = cleaner.clean(raw_df)                    # CHANGE (must return READABLE, un-scaled data)
    return clean_df


@st.cache_data
def run_stats(clean_df):
    analyzer = Analyzer()
    describe_df = analyzer.describe(clean_df)
    corr_df = analyzer.correlation_matrix(clean_df)
    outlier_df = analyzer.outlier_report(clean_df)                  # CHANGE
    return describe_df, corr_df, outlier_df


@st.cache_resource
def train_model(clean_df):
    trainer = ModelTrainer()                            # CHANGE
    metrics = trainer.train(clean_df)                   # CHANGE: should give {"MAE":..,"RMSE":..,"R2":..}
    return trainer, metrics


LOW_MED_HIGH = {"low": 0, "medium": 1, "high": 2}
WORD_TO_NUMBER = {
    "Parental_Involvement": LOW_MED_HIGH,
    "Access_to_Resources": LOW_MED_HIGH,
    "Motivation_Level": LOW_MED_HIGH,
    "Teacher_Quality": LOW_MED_HIGH,
}


def predict_score(trainer, inputs):
    numeric_inputs = {}
    for name, value in inputs.items():
        if name in WORD_TO_NUMBER:
            value = WORD_TO_NUMBER[name][str(value).strip().lower()]
        numeric_inputs[name] = value
    return trainer.predict_one(numeric_inputs)

def show(fig):
    """Show a Matplotlib figure in Streamlit, then free memory."""
    st.pyplot(fig)
    plt.close(fig)


# =====================================================================
# SIDEBAR  (F2 + F4: data source, checkbox)
# =====================================================================
st.title("Student Exam Score Insight Studio")
st.caption("Clean the data, explore charts, and predict a student's exam score.")

st.sidebar.title("Controls")
source = st.sidebar.radio("Data source", ["Default dataset", "Upload my CSV"])

path = DEFAULT_CSV
if source == "Upload my CSV":
    uploaded = st.sidebar.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is None:
        st.info("Please upload a CSV file, or switch to the default dataset.")
        st.stop()
    path = save_upload(uploaded)

show_cleaned = st.sidebar.checkbox("Show cleaned data (untick = raw data)", value=True)
rows_to_show = st.sidebar.slider("Rows to show in the table", 5, 100, 20)

# Run the backend (errors are shown nicely instead of a red crash screen)
try:
    raw_df = load_data(path)
    clean_df = clean_data(raw_df)
    describe_df, corr_df, outlier_df = run_stats(clean_df)
    with st.spinner("Training the model..."):
        trainer, metrics = train_model(clean_df)
except Exception as error:
    st.error(f"Sorry, this file could not be processed: {error}")
    st.stop()

# =====================================================================
# TABS
# =====================================================================
tab_data, tab_clean, tab_charts, tab_model, tab_download = st.tabs(
    ["Data", "Cleaning report", "Charts", "Model & prediction", "Download"]
)

# ---------------- Tab 1: Data ----------------
with tab_data:
    st.header("Dataset preview")
    table = clean_df if show_cleaned else raw_df
    st.write(f"Showing **{'cleaned' if show_cleaned else 'raw'}** data: "
             f"{table.shape[0]} rows x {table.shape[1]} columns")
    st.dataframe(table.head(rows_to_show))
    st.subheader("Descriptive statistics")
    st.dataframe(describe_df)

# ---------------- Tab 2: Cleaning report ----------------
with tab_clean:
    st.header("Cleaning report")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows before", raw_df.shape[0])
    c2.metric("Rows after", clean_df.shape[0])
    c3.metric("Missing values after", int(clean_df.isna().sum().sum()))
    c4.metric("Duplicates after", int(clean_df.duplicated().sum()))
    st.subheader("Outlier report (IQR method)")
    st.dataframe(outlier_df)

# ---------------- Tab 3: Charts (F3 + F4) ----------------
with tab_charts:
    st.header("Charts")
    low, high = st.slider("Exam score range", 0, 100, (0, 100))
    plot_df = clean_df[(clean_df[TARGET] >= low) & (clean_df[TARGET] <= high)]
    st.write(f"{len(plot_df)} students in this score range.")

    numeric_cols = [c for c in plot_df.select_dtypes("number").columns if c != TARGET]
    category_cols = list(plot_df.select_dtypes(exclude="number").columns)

    left, right = st.columns(2)
    with left:
        show(charts.histogram(plot_df, TARGET))
    with right:
        x_col = st.selectbox("Column for the scatter plot", numeric_cols,
                             index=numeric_cols.index("Attendance") if "Attendance" in numeric_cols else 0)
        show(charts.scatter(plot_df, x_col, TARGET))

    left, right = st.columns(2)
    with left:
        if category_cols:
            cat_col = st.selectbox("Category for the bar chart", category_cols)
            show(charts.bar_average(plot_df, cat_col, TARGET))
        else:
            st.info("No text columns found in the cleaned data, so the bar chart is skipped.")
    with right:
        box_col = st.selectbox("Column for the box plot", numeric_cols + [TARGET])
        show(charts.boxplot(plot_df, box_col))

    show(charts.heatmap(corr_df))

# ---------------- Tab 4: Model and prediction (F5) ----------------
with tab_model:
    st.header("Model results")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (average mistake, marks)", f"{metrics['MAE']:.2f}")     # CHANGE keys if different
    m2.metric("RMSE", f"{metrics['RMSE']:.2f}")
    m3.metric("R2 (1.0 = perfect)", f"{metrics['R2']:.2f}")
    st.caption("Goal from our proposal: R2 of 0.60 or more and MAE under 2.5 marks.")

    st.header("Predict an exam score")
    a, b = st.columns(2)
    with a:
        hours = st.slider("Hours studied per week", 1, 44, 20)
        attendance = st.slider("Attendance (%)", 60, 100, 80)
        sleep = st.slider("Sleep hours per night", 4, 10, 7)
        previous = st.slider("Previous score", 50, 100, 75)
        tutoring = st.slider("Tutoring sessions per month", 0, 8, 1)
        physical = st.slider("Physical activity (hours per week)", 0, 6, 3)
    with b:
        def options(column):
            return sorted(raw_df[column].dropna().unique())

        involvement = st.selectbox("Parental involvement", options("Parental_Involvement"))
        motivation = st.selectbox("Motivation level", options("Motivation_Level"))
        resources = st.selectbox("Access to resources", options("Access_to_Resources"))
        teacher = st.selectbox("Teacher quality", options("Teacher_Quality"))

    if st.button("Predict exam score"):
        inputs = {
            "Hours_Studied": hours, "Attendance": attendance, "Sleep_Hours": sleep,
            "Previous_Scores": previous, "Tutoring_Sessions": tutoring,
            "Physical_Activity": physical, "Parental_Involvement": involvement,
            "Motivation_Level": motivation, "Access_to_Resources": resources,
            "Teacher_Quality": teacher,
        }
        try:
            score = predict_score(trainer, inputs)
            st.success(f"Predicted exam score: {score:.1f} / 100  "
                       f"(typical error about +/- {metrics['MAE']:.1f} marks)")
        except Exception as error:
            st.error(f"Prediction failed: {error}")

# ---------------- Tab 5: Download (F6) ----------------
with tab_download:
    st.header("Download")
    st.download_button("Download cleaned data (CSV)",
                       clean_df.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_data.csv", mime="text/csv")

    summary = [
        "STUDENT EXAM SCORE INSIGHT STUDIO - SUMMARY REPORT",
        f"Rows before cleaning: {raw_df.shape[0]}",
        f"Rows after cleaning: {clean_df.shape[0]}",
        f"Missing values after cleaning: {int(clean_df.isna().sum().sum())}",
        f"Duplicates after cleaning: {int(clean_df.duplicated().sum())}",
        f"MAE: {metrics['MAE']:.3f}",
        f"RMSE: {metrics['RMSE']:.3f}",
        f"R2: {metrics['R2']:.3f}",
    ]
    st.download_button("Download summary report (TXT)", "\n".join(summary),
                       file_name="summary_report.txt", mime="text/plain")
