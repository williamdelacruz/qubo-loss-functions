"""Regression tests of the generated individual experiment files.

Run the experiments in a temporary directory; fixtures are read only here.
"""
import csv
import json
import tempfile
import unittest
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp

from experiments import calibration, fidelity, resources

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'tests/reference'
CONFIG = json.loads((ROOT / 'config.json').read_text())


def records(path, keys):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    indexed = {tuple(row[key] if row[key] != '---' else '' for key in keys): row for row in rows}
    if len(indexed) != len(rows):
        raise AssertionError(f'Duplicate keys in {path}')
    return indexed


class IndividualExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.output = Path(directory.name)
        cls.coefficients = calibration.run(CONFIG, cls.output / 'csv/polynomial_coefficients.csv')
        fidelity.run(CONFIG, cls.coefficients, cls.output)
        resources.run(CONFIG, cls.coefficients, cls.output)

    def compare_csv(self, actual, expected, keys):
        left = records(self.output / 'csv' / actual, keys)
        right = records(REFERENCE / expected, keys)
        self.assertEqual(set(left), set(right))
        return [(left[key], right[key]) for key in left]

    def test_pointwise_energies_and_errors(self):
        pairs = self.compare_csv('individual_fidelity.csv', 'individual_all_1680_recomputed.csv',
                                 ('loss', 'K', 'M', 'label', 'arg_index'))
        with mp.workdps(60):
            for actual, expected in pairs:
                with self.subTest(case=tuple(actual[k] for k in ('loss','K','M','label','arg_index'))):
                    self.assertEqual(F(actual['arg_value']), F(expected['arg_value']))
                    if actual['loss'] == 'BCE':
                        for key in ('encoded_reference_value', 'min_qubo_energy'):
                            self.assertEqual(actual[key], expected[key])
                        for key in ('original_loss_value', 'abs_approximation_error'):
                            self.assertLessEqual(abs(mp.mpf(actual[key])-mp.mpf(expected[key])), mp.mpf('1e-14'))
                        self.assertEqual(F(actual['abs_fidelity_error']), 0)
                    else:
                        for key in ('original_loss_value', 'encoded_reference_value', 'min_qubo_energy', 'abs_approximation_error'):
                            self.assertEqual(F(actual[key]), F(expected[key]))
                        self.assertEqual(F(actual['abs_fidelity_error']),
                                         abs(F(expected['min_qubo_energy'])-F(expected['encoded_reference_value'])))

    def test_summary_errors(self):
        pairs = self.compare_csv('individual_penalty_fidelity.csv', 'individual_penalty_fidelity.csv', ('loss','K','M'))
        for actual, expected in pairs:
            self.assertEqual(F(actual['max_abs_error_exact']), F(expected['max_abs_error_exact']))
        pairs = self.compare_csv('individual_approximation_fidelity.csv', 'individual_approximation_fidelity.csv', ('loss','K'))
        for actual, expected in pairs:
            self.assertEqual(F(actual['QUBO_encoded_error']), F(expected['QUBO_encoded_error']))
            for key in ('max_approx_error', 'RMSE'):
                if expected[key]:
                    self.assertAlmostEqual(float(actual[key]), float(expected[key]), places=14)
                else:
                    self.assertEqual(actual[key], '')

    def test_resources_and_coefficient_export(self):
        pairs = self.compare_csv('individual_resources.csv', 'individual_resources_all_45.csv', ('loss','K','M','label'))
        for actual, expected in pairs:
            for key in ('bits_argument','bits_loss_specific','bits_product','bits','interactions',
                        'min_abs_exact','max_abs_exact','ratio_exact','lambda_R_exact'):
                self.assertEqual(F(actual[key]) if actual[key] else None,
                                 F(expected[key]) if expected[key] else None)
            self.assertLessEqual(abs(F(actual['density_exact'])-F(expected['density'])), F(1,2*10**9))
            self.assertAlmostEqual(float(actual['log2_ratio']), float(expected['log2_ratio']), places=12)
        def indexed(path):
            rows = json.loads(path.read_text())
            return {(r['loss'], r['K'], r['M'], int(r['label']) if r['label'] not in ('', None) else None): r for r in rows}
        name = 'individual_qubo_coefficients_exact.json'
        left, right = indexed(self.output / 'qubo' / name), indexed(REFERENCE / name)
        self.assertEqual(set(left), set(right))
        for key, row in left.items():
            expected = right[key]
            for field in ('n_bits', 'products', 'constant_addend', 'lambda_R_exact'):
                self.assertEqual(row[field], expected[field])
            self.assertEqual(F(row['constant_rational']), F(expected['constant_rational']))
            self.assertEqual({tuple(t['indices']): F(t['coefficient_exact']) for t in row['terms']},
                             {tuple(t['indices']): F(t['coefficient_exact']) for t in expected['terms']})

    def test_minimization_methods_and_counts(self):
        profiles = records(self.output / 'csv/individual_resources.csv', ('loss','K','M','label'))
        points = records(self.output / 'csv/individual_fidelity.csv', ('loss','K','M','label','arg_index'))
        for key, row in points.items():
            profile = profiles[key[:4]]
            free = int(profile['bits'])-int(profile['bits_argument'])
            products = int(profile['bits_product'])
            if not free:
                method, count = 'direct', 0
            elif products > CONFIG['verification']['polynomial_exhaustive_auxiliary_bit_limit']:
                method, count = 'Rosenberg equivalence', 0
            elif products:
                method, count = 'exhaustive and Rosenberg equivalence', 2**free
            else:
                method, count = 'exhaustive', 2**free
            self.assertEqual((row['minimization_method'], int(row['auxiliary_assignments_enumerated'])), (method, count))

    def test_configuration_sensitivity(self):
        # A changed penalty and grid should produce changed minima and row counts.
        config = deepcopy(CONFIG)
        config['individual_losses']['losses'] = ['squared-hinge']
        config['individual_losses']['binary_precisions'] = [3]
        config['constraint_penalties'] = [1, 100]
        with tempfile.TemporaryDirectory() as directory:
            points, summaries, _ = fidelity.run(config, self.coefficients, directory)
            self.assertEqual(len(points), 2 * 2**3)
            self.assertGreater(summaries[0]['max_abs_error_exact'], 0)
            self.assertEqual(summaries[1]['max_abs_error_exact'], 0)


if __name__ == '__main__':
    unittest.main()
