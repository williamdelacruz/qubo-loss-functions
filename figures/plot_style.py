"""Shared paths, data readers and figure export conventions."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.calibration import read_coefficients

ROOT = Path(__file__).resolve().parents[1]

def settings():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

def rows(name):
    with (ROOT / "results/csv" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

def coefficients():
    return read_coefficients(ROOT / "results/csv/polynomial_coefficients.csv")

def save(fig, name):
    out = ROOT / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / (name + ".pdf"), facecolor="white")
    fig.savefig(out / (name + ".png"), dpi=settings()["figures"]["png_dpi"], facecolor="white")
    plt.close(fig)
