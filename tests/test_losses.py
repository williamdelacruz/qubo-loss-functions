"""Test scalar losses, calibration, and reference objectives independently of QUBOs."""
import copy
import csv
import json
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp

from experiments.calibration import calibrate, run
from src.encodings import individual_encoding
from src.losses import (bce_probability, bce_score, bce_taylor_rational,
                        hinge_objective, mae_objective, original_loss,
                        q_loss, q_variational_objective, reference_loss,
                        squared_hinge_objective, zero_one)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text())
REFERENCE = ROOT / "tests/reference"


class LossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Generate coefficients without accessing reference data.
        with tempfile.TemporaryDirectory() as directory:
            cls.coefficients = run(CONFIG, Path(directory) / "coefficients.csv")

    def test_calibration(self):
        with (REFERENCE / "polynomial_least_squares_calibration.csv").open(newline="") as stream:
            expected = {(int(r["degree"]), int(r["coefficient_index"])):
                        F(r["published_exact_decimal"]) for r in csv.DictReader(stream)}
        actual = {(degree, i): coefficient for degree, values in self.coefficients.items()
                  for i, coefficient in enumerate(values)}
        self.assertEqual(actual, expected)

    def test_calibration_sensitivity(self):
        changed = copy.deepcopy(CONFIG)
        changed["polynomial_calibration"]["sixth_degree_leading_coefficient"] = "0.02"
        new = calibrate(changed)
        self.assertEqual(F(new[6][-1]), F(1, 50))
        self.assertNotEqual(tuple(map(F, new[6][:-1])), self.coefficients[6][:-1])
        self.assertEqual(tuple(map(F, new[3])), self.coefficients[3])

    def test_reference_objectives(self):
        q = F(CONFIG["individual_losses"]["q"])
        degrees = {"cubic": 3, "sixth-degree": 6}
        with (REFERENCE / "individual_all_1680_recomputed.csv").open(newline="") as stream:
            fixture = list(csv.DictReader(stream))
        with mp.workdps(60):
            for row in fixture:
                loss, bits, x = row["loss"], int(row["K"]), F(row["arg_value"])
                label = int(row["label"]) if row["label"] else None
                with self.subTest(loss=loss, K=bits, M=row["M"], x=x, label=label):
                    options = {"label": label, "q": q,
                               "t_values": individual_encoding(CONFIG, "q_t", bits).values(),
                               "coefficients": self.coefficients.get(degrees.get(loss))}
                    original = original_loss(loss, x, label=label, q=q)
                    reference = reference_loss(loss, x, **options)
                    if loss == "BCE":
                        self.assertLess(abs(original - mp.mpf(row["original_loss_value"])), mp.mpf("1e-14"))
                        exact_part = F(row["encoded_reference_value"].removeprefix("log(2) + "))
                        self.assertEqual(bce_taylor_rational(x, label), exact_part)
                        self.assertLess(abs(abs(original-reference) - mp.mpf(row["abs_approximation_error"])), mp.mpf("1e-14"))
                    else:
                        self.assertEqual(original, F(row["original_loss_value"]))
                        self.assertEqual(reference, F(row["encoded_reference_value"]))
                        self.assertEqual(abs(reference-original), F(row["abs_approximation_error"]))

    def test_boundary_conventions(self):
        self.assertEqual(zero_one(0), 1)
        self.assertEqual(zero_one(F(1, 100)), 0)
        self.assertEqual(q_loss(1, F(-1, 2)), 0)
        self.assertEqual(q_variational_objective(1, 1, F(-1, 2), 0), 0)
        with mp.workdps(60):
            for label in (0, 1):
                for score in (-4, 0, 4):
                    probability = 1 / (1 + mp.exp(-score))
                    self.assertLess(abs(bce_probability(probability, label) - bce_score(score, label)), mp.mpf("1e-55"))

    def test_feasible_auxiliary_objectives(self):
        penalty = CONFIG["reference_penalty"]
        for bits in CONFIG["individual_losses"]["binary_precisions"]:
            for x in individual_encoding(CONFIG, "margin", bits).values():
                u, v = max(0, -x), max(0, x)
                self.assertEqual(mae_objective(x, u, v, penalty), abs(x))
                g = 1 - x
                xi, surplus = max(0, g), max(0, -g)
                for t in individual_encoding(CONFIG, "hinge_t", bits).values():
                    self.assertEqual(hinge_objective(x, xi, surplus, t, penalty), max(0, g))
                self.assertEqual(squared_hinge_objective(x, xi, surplus, penalty), max(0, g)**2)
