"""Shared settings: load the data once, with readable column names."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
CHARTS = ROOT / "charts"
RESULTS = ROOT / "results"
CHARTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b9b8b2"
INK, MUTED = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#d5d4cf",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e7e3", "axes.axisbelow": True,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]  # newest first, all 2005


def load():
    """Read the raw UCI file and rename its columns."""
    names = {"ID": "id", "LIMIT_BAL": "credit_limit", "SEX": "sex",
             "EDUCATION": "education", "MARRIAGE": "marriage", "AGE": "age",
             "default.payment.next.month": "defaulted"}
    for month, raw in zip(MONTHS, ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        names[raw] = f"status_{month}"
    for i, month in enumerate(MONTHS, start=1):
        names[f"BILL_AMT{i}"] = f"bill_{month}"
        names[f"PAY_AMT{i}"] = f"paid_{month}"
    return pd.read_csv(ROOT / "data" / "credit_card_default.csv").rename(columns=names)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=160)
    plt.close(fig)
