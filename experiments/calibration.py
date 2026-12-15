"""Generate the polynomial coefficients used by the paper from least squares.

Run from the repository root: python -m experiments.calibration
"""
import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from src.encodings import as_fraction
from src.losses import zero_one

ROOT = Path(__file__).resolve().parents[1]


def calibrate(config):
    """Return rounded decimal strings, indexed by polynomial degree."""
    spec = config["polynomial_calibration"]
    lower, upper = map(as_fraction, spec["margin_interval"])
    points = spec["number_of_points"]
    decimals = spec["coefficient_decimal_places"]
    if points < 2 or lower >= upper:
        raise ValueError("invalid calibration grid")
    # Construct exact grid positions before conversion, preserving the m=0 convention.
    margins = [lower + (upper - lower) * i / (points - 1) for i in range(points)]
    x = np.array([float(m) for m in margins])
    target = np.array([zero_one(m) for m in margins], dtype=float)
    result = {}
    for degree in spec["degrees"]:
        if degree == 3:
            design = np.vander(x, degree + 1, increasing=True)
            values, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        elif degree == 6:
            leading = as_fraction(spec["sixth_degree_leading_coefficient"])
            design = np.vander(x, degree, increasing=True)
            values, _, rank, _ = np.linalg.lstsq(design, target - float(leading) * x**degree, rcond=None)
            values = np.append(values, float(leading))
        else:
            raise ValueError(f"unsupported polynomial degree: {degree}")
        if rank != design.shape[1]:
            raise ValueError("rank-deficient calibration")
        result[degree] = tuple(f"{value:.{decimals}f}" for value in values)
    return result


def write_coefficients(path, coefficients):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["degree", "coefficient_index", "coefficient_decimal"])
        for degree, values in sorted(coefficients.items()):
            writer.writerows((degree, i, value) for i, value in enumerate(values))


def read_coefficients(path):
    """Read the generated decimals as exact rational coefficients."""
    grouped = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            degree, i = int(row["degree"]), int(row["coefficient_index"])
            values = grouped.setdefault(degree, {})
            if i in values:
                raise ValueError("duplicate coefficient")
            values[i] = Fraction(row["coefficient_decimal"])
    result = {}
    for degree, values in grouped.items():
        if set(values) != set(range(degree + 1)):
            raise ValueError("incomplete polynomial")
        result[degree] = tuple(values[i] for i in range(degree + 1))
    return result


def run(config, output):
    coefficients = calibrate(config)
    write_coefficients(output, coefficients)
    return read_coefficients(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/csv/polynomial_coefficients.csv")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run(config, args.output)
    print(f"Generated {args.output}")


if __name__ == "__main__":
    main()
