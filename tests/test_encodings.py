"""Compare exact encodings with reference data."""
import csv
import json
import unittest
from fractions import Fraction as F
from pathlib import Path

from src.encodings import (BinaryEncoding, common_parameter_values,
                           individual_encoding, parameter_encoding,
                           training_auxiliary_encoding)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text())
REFERENCE = ROOT / "tests/reference"


def rows(name):
    with (REFERENCE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class EncodingTests(unittest.TestCase):
    def check_row(self, encoding, row):
        i = int(row["index"])
        expected = F(row["value_exact"])
        self.assertEqual(encoding.bits, int(row["bits"]))
        self.assertEqual(encoding.offset, F(row["offset"]))
        self.assertEqual(encoding.step, F(row["step"]))
        self.assertEqual(encoding.value(i), expected)
        self.assertEqual(encoding.decode(encoding.bits_at(i)), expected)
        self.assertEqual(encoding.index_of(expected), i)

    def test_individual_grids(self):
        fixture = rows("individual_encoding_grids.csv")
        expected_keys = set()
        for bits in CONFIG["individual_losses"]["binary_precisions"]:
            for quantity in CONFIG["individual_losses"]["encodings"]:
                encoding = individual_encoding(CONFIG, quantity, bits)
                expected_keys.update((bits, quantity, i) for i in range(encoding.size))
        actual_keys = {(int(r["K"]), r["quantity"], int(r["index"])) for r in fixture}
        self.assertEqual(len(actual_keys), len(fixture))
        self.assertEqual(actual_keys, expected_keys)
        for row in fixture:
            with self.subTest(K=row["K"], quantity=row["quantity"], index=row["index"]):
                encoding = individual_encoding(CONFIG, row["quantity"], int(row["K"]))
                self.check_row(encoding, row)
                if row["quantity"] == "q_t":
                    self.assertEqual(int(F(row["value_exact"]) < 1),
                                     1 - encoding.bits_at(int(row["index"]))[-1])

    def test_training_grids(self):
        fixture = rows("training_encoding_grids.csv")
        expected_keys = set()
        for spec in CONFIG["training"]["parameter_encodings"]:
            name = spec["name"]
            parameter = parameter_encoding(CONFIG, name)
            expected_keys.update((name, "parameter", "", i) for i in range(parameter.size))
            for loss in CONFIG["penalized_losses"]:
                aux = training_auxiliary_encoding(CONFIG, loss, parameter.bits)
                expected_keys.update((name, "nonnegative_auxiliary", loss, i) for i in range(aux.size))
        actual_keys = {(r["design"], r["quantity"], r["loss"], int(r["index"])) for r in fixture}
        self.assertEqual(len(actual_keys), len(fixture))
        self.assertEqual(actual_keys, expected_keys)
        for row in fixture:
            with self.subTest(design=row["design"], quantity=row["quantity"], index=row["index"]):
                parameter = parameter_encoding(CONFIG, row["design"])
                encoding = (parameter if row["quantity"] == "parameter" else
                            training_auxiliary_encoding(CONFIG, row["loss"], parameter.bits))
                self.check_row(encoding, row)

    def test_common_intervals(self):
        for coarse, fine in CONFIG["training"]["common_interval_comparisons"]:
            first, second = parameter_encoding(CONFIG, coarse), parameter_encoding(CONFIG, fine)
            common = common_parameter_values(first, second)
            self.assertTrue(set(first.values()) <= set(common))
            self.assertEqual(len(common)**2, 225)
            self.assertEqual(first.size**2, 64)

    def test_invalid_encoding(self):
        encoding = BinaryEncoding(2, 0, "1/4")
        for value in (-1, 4):
            with self.assertRaises(ValueError):
                encoding.value(value)
        with self.assertRaises(ValueError):
            encoding.index_of(F(1, 3))
        with self.assertRaises(ValueError):
            encoding.decode((1, 2))
        with self.assertRaises(ValueError):
            BinaryEncoding(0, 0, 1)
        with self.assertRaises(ValueError):
            BinaryEncoding(2, 0, 0)

    def test_datasets(self):
        actual = set()
        for task, spec in CONFIG["training"]["tasks"].items():
            with (ROOT / spec["dataset"]).open(newline="") as stream:
                for row in csv.DictReader(stream):
                    actual.add((task, row["split"], int(row["index"]), F(row["x"]), F(row["y"])))
        fixture = rows("datasets_exact.csv")
        expected = {(r["task"], r["split"], int(r["index"]), F(r["x_exact"]), F(r["y_exact"])) for r in fixture}
        self.assertEqual(len(actual), len(fixture))
        self.assertEqual(actual, expected)
