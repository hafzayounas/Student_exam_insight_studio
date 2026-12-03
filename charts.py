# charts.py  -  Matplotlib chart functions used by app.py
# Every function RETURNS a figure. Every chart has a title, axis labels and a legend.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def histogram(df, target="Exam_Score"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df[target], bins=20, color="#4C78A8", edgecolor="white", label="Students")
    mean = df[target].mean()
    ax.axvline(mean, color="red", linestyle="--", label=f"Mean = {mean:.1f}")
    ax.set_title("Distribution of Exam Scores")
    ax.set_xlabel("Exam score")
    ax.set_ylabel("Number of students")
    ax.legend()
    fig.tight_layout()
    return fig


def scatter(df, x_col, target="Exam_Score"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df[x_col], df[target], alpha=0.35, color="#54A24B", label="Students")
    if df[x_col].nunique() > 1:
        slope, intercept = np.polyfit(df[x_col], df[target], 1)
        xs = np.linspace(df[x_col].min(), df[x_col].max(), 50)
        ax.plot(xs, slope * xs + intercept, color="red", label="Trend line")
    ax.set_title(f"{x_col} vs {target}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(target)
    ax.legend()
    fig.tight_layout()
    return fig


def bar_average(df, category_col, target="Exam_Score"):
    averages = df.groupby(category_col)[target].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(averages.index.astype(str), averages.values, color="#F58518",
           label=f"Average {target}")
    ax.set_title(f"Average {target} by {category_col}")
    ax.set_xlabel(category_col)
    ax.set_ylabel(f"Average {target}")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def boxplot(df, column):
    fig, ax = plt.subplots(figsize=(6, 4))
    bp = ax.boxplot(df[column].dropna(), patch_artist=True)
    bp["boxes"][0].set_facecolor("#B279A2")
    ax.set_xticklabels([column])
    ax.set_title(f"Box plot of {column} (dots = outliers)")
    ax.set_xlabel("Column")
    ax.set_ylabel("Value")
    ax.legend([bp["medians"][0]], ["Median"])
    fig.tight_layout()
    return fig


def heatmap(corr):
    if isinstance(corr, pd.Series):          # in case the backend gives only correlation with the target
        corr = corr.to_frame()
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    ax.set_title("Correlation heatmap")
    ax.set_xlabel("Features")
    ax.set_ylabel("Features")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Correlation (legend: -1 blue ... +1 red)")
    fig.tight_layout()
    return fig
