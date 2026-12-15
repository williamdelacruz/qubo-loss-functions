"""Exact coefficient regressions and independent scalar checks of QUBO construction."""
import csv
import json
import math
import tempfile
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import mpmath as mp

from experiments.calibration import run
from src import losses
from src.encodings import individual_encoding, parameter_encoding, training_auxiliary_encoding
from src.qubo import BinaryPolynomial, QUBO, affine_polynomial, build_individual_qubo, build_training_qubo

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'config.json').read_text())
REFERENCE = ROOT / 'tests/reference'


def generated_coefficients():
    with tempfile.TemporaryDirectory() as directory:
        return run(CONFIG, Path(directory) / 'coefficients.csv')


def assignments(n):
    return product((0, 1), repeat=n)


class QUBOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coefficients = generated_coefficients()

    def assert_coefficients(self, qubo, row):
        expected = {tuple(term['indices']): F(term['coefficient_exact']) for term in row['terms']}
        actual = {key: coefficient for key, coefficient in qubo.polynomial.terms.items() if key}
        self.assertEqual(qubo.n_bits, row['n_bits'])
        self.assertEqual(qubo.constant_rational, F(row['constant_rational']))
        self.assertEqual(actual, expected)

    def assert_metrics(self, qubo, row):
        actual = qubo.metrics()
        for key in ('bits', 'interactions'):
            self.assertEqual(actual[key], int(row[key]))
        for key in ('min_abs_exact', 'max_abs_exact', 'ratio_exact'):
            self.assertEqual(actual[key], F(row[key]))
        # Reference densities are rounded to nine decimal places.
        self.assertLessEqual(abs(actual['density'] - F(row['density'])), F(1, 2 * 10**9))
        self.assertAlmostEqual(actual['log2_ratio'], float(row['log2_ratio']), places=12)

    def test_polynomial_algebra(self):
        x, y = BinaryPolynomial.bit(0), BinaryPolynomial.bit(1)
        self.assertEqual((x*x - x).terms, {})
        self.assertEqual((x*y + y*x).terms, {(0, 1): F(2)})
        self.assertEqual(BinaryPolynomial({(1, 0): 3, (0, 1, 1): -3}).terms, {})
        p = (F(1, 3) + x - 2*y)**3
        for a, b in assignments(2):
            self.assertEqual(p.evaluate((a, b)), (F(1, 3) + a - 2*b)**3)
            self.assertEqual(p.restrict({0: a}).evaluate((a,b)), p.evaluate((a,b)))
        self.assertEqual(QUBO(BinaryPolynomial.constant(5), 3).metrics()['bits'], 3)
        self.assertEqual(QUBO(BinaryPolynomial.constant(5), 3).metrics()['interactions'], 0)
        self.assertEqual(QUBO(BinaryPolynomial(), 0).minimum_rational(), 0)
        with self.assertRaises(ValueError):
            QUBO(x*y*BinaryPolynomial.bit(2), 3)

    def test_individual_coefficients_and_resources(self):
        rows = json.loads((REFERENCE / 'individual_qubo_coefficients_exact.json').read_text())
        with (REFERENCE / 'individual_resources_all_45.csv').open(newline='') as stream:
            resources = {(r['loss'], int(r['K']), r['M'], r['label']): r for r in csv.DictReader(stream)}
        seen = set()
        # Enumerate configurations from the experimental inputs, not the fixtures.
        references = {(r['loss'], r['K'], r['M'], r['label']): r for r in rows}
        for bits in CONFIG['individual_losses']['binary_precisions']:
            for loss in CONFIG['individual_losses']['losses']:
                penalties = CONFIG['constraint_penalties'] if loss in CONFIG['penalized_losses'] else [None]
                labels = CONFIG['individual_losses']['BCE_labels'] if loss == 'BCE' else [None]
                for penalty, label in product(penalties, labels):
                    key = (loss, bits, penalty, '' if label is None else str(label))
                    with self.subTest(key=key):
                        row = references[key]
                        f = build_individual_qubo(CONFIG, loss, bits, penalty=penalty, label=label,
                                                  coefficients=self.coefficients)
                        self.assert_coefficients(f.qubo, row)
                        self.assertEqual(f.qubo.log2_constant, row['constant_addend'] == 'log(2)')
                        self.assertEqual(list(map(list, f.quadratization.products)) if f.quadratization else [], row['products'])
                        self.assertEqual(f.quadratization.penalty if f.quadratization else None,
                                         F(row['lambda_R_exact']) if row['lambda_R_exact'] else None)
                        r = resources[(loss, bits, '' if penalty is None else str(penalty), key[3])]
                        self.assert_metrics(f.qubo, r)
                        self.assertEqual(f.argument_bits, int(r['bits_argument']))
                        self.assertEqual(f.loss_specific_bits, int(r['bits_loss_specific']))
                        self.assertEqual(f.product_bits, int(r['bits_product']))
                        seen.add(key)
        self.assertEqual(seen, set(references))
        self.assertEqual(len(seen), len(resources))

    def test_training_coefficients_and_resources(self):
        rows = json.loads((REFERENCE / 'training_qubo_coefficients_exact.json').read_text())
        references = {(r['design'], r['loss'], r['M']): r for r in rows}
        with (REFERENCE / 'training_resource_profiles.csv').open(newline='') as stream:
            resources = {(r['design'], r['loss'], r['M']): r for r in csv.DictReader(stream)}
        seen = set()
        for task in CONFIG['training']['tasks'].values():
            with (ROOT / task['dataset']).open(newline='') as stream:
                observations = [(F(r['x']), F(r['y'])) for r in csv.DictReader(stream) if r['split'] == 'train']
            for design in CONFIG['training']['parameter_encodings']:
                name = design['name']
                for loss in task['losses']:
                    penalties = ([None] if loss not in CONFIG['penalized_losses'] else
                                 CONFIG['constraint_penalties'] if name == CONFIG['training']['penalty_sensitivity_encoding'] else
                                 [CONFIG['reference_penalty']])
                    for penalty in penalties:
                        key = name, loss, penalty
                        with self.subTest(key=key):
                            q = build_training_qubo(CONFIG, loss, name, observations, penalty=penalty)
                            self.assert_coefficients(q, references[key])
                            self.assert_metrics(q, resources[(name, loss, '' if penalty is None else str(penalty))])
                            seen.add(key)
        self.assertEqual(seen, set(references))

    def test_direct_energies(self):
        # All input assignments for unpenalized quadratic losses, both BCE labels.
        with mp.workdps(60):
            for k in CONFIG['individual_losses']['binary_precisions']:
                r = individual_encoding(CONFIG, 'residual', k)
                s = individual_encoding(CONFIG, 'BCE_score', k)
                mse = build_individual_qubo(CONFIG, 'MSE', k).qubo
                for i in range(r.size):
                    self.assertEqual(mse.energy(r.bits_at(i)), r.value(i)**2)
                for label in CONFIG['individual_losses']['BCE_labels']:
                    bce = build_individual_qubo(CONFIG, 'BCE', k, label=label).qubo
                    for i in range(s.size):
                        self.assertEqual(bce.rational_energy(s.bits_at(i)), losses.bce_taylor_rational(s.value(i), label))
                        self.assertLess(abs(bce.energy(s.bits_at(i)) - losses.bce_taylor(s.value(i), label)), mp.mpf('1e-55'))
                q = F(CONFIG['individual_losses']['q'])
                t = individual_encoding(CONFIG, 'q_t', k)
                margin = individual_encoding(CONFIG, 'margin', k)
                model = build_individual_qubo(CONFIG, 'q-loss', k).qubo
                for i in range(margin.size):
                    for j in range(t.size):
                        self.assertEqual(model.rational_energy(margin.bits_at(i) + t.bits_at(j)),
                                         (margin.value(i)-t.value(j))**2 + (1-q)**2 * int(t.value(j)<1))

    def test_penalized_energy_and_exhaustive_minimum_small_grid(self):
        # Compare the constructed polynomial to an independent scalar formula
        # at every assignment on a small grid, not just feasible auxiliaries.
        k = 2
        enc = individual_encoding(CONFIG, 'residual', k)
        aux = individual_encoding(CONFIG, 'nonnegative_auxiliary', k)
        t = individual_encoding(CONFIG, 'hinge_t', k)
        for loss in CONFIG['penalized_losses']:
            for penalty in CONFIG['constraint_penalties']:
                q = build_individual_qubo(CONFIG, loss, k, penalty=penalty).qubo
                for i in range(enc.size):
                    x = enc.value(i)
                    expected = []
                    for j, l in product(range(aux.size), repeat=2):
                        u, v = aux.value(j), aux.value(l)
                        for a in range(t.size) if loss == 'hinge' else [None]:
                            bits = enc.bits_at(i) + aux.bits_at(j) + aux.bits_at(l)
                            if loss == 'MAE':
                                energy = u + v + penalty*(v-u-x)**2
                            elif loss == 'squared-hinge':
                                energy = u**2 + penalty*(x+u-1-v)**2
                            else:
                                s = t.value(a)
                                bits += t.bits_at(a)
                                energy = u - (1-x-u+v)*s + penalty*(1-x-u+v)**2
                            self.assertEqual(q.rational_energy(bits), energy)
                            expected.append(energy)
                    self.assertEqual(q.minimum_rational(dict(enumerate(enc.bits_at(i)))), min(expected))

    def test_training_energy_with_separate_auxiliaries(self):
        # Direct scalar evaluation for arbitrary (including infeasible) local
        # assignments, to check the mean and the separation of observation bits.
        design = CONFIG['training']['penalty_sensitivity_encoding']
        enc = parameter_encoding(CONFIG, design)
        w_bits, b_bits = enc.bits_at(2), enc.bits_at(5)
        w, b = enc.decode(w_bits), enc.decode(b_bits)
        penalty = CONFIG['constraint_penalties'][0]
        for task in CONFIG['training']['tasks'].values():
            with (ROOT / task['dataset']).open(newline='') as stream:
                observations = [(F(r['x']), F(r['y'])) for r in csv.DictReader(stream) if r['split'] == 'train']
            for loss in task['losses']:
                model = build_training_qubo(CONFIG, loss, design, observations, penalty=penalty if loss != 'MSE' else None)
                assignment, expected = w_bits + b_bits, F(0)
                for i, (x, y) in enumerate(observations):
                    z = w*x+b
                    if loss == 'MSE':
                        expected += (z-y)**2
                        continue
                    aux = training_auxiliary_encoding(CONFIG, loss, enc.bits)
                    u, v = aux.value(i), aux.value(i+1)
                    assignment += aux.bits_at(i) + aux.bits_at(i+1)
                    if loss == 'MAE':
                        expected += u+v+penalty*(v-u-(z-y))**2
                    elif loss == 'squared-hinge':
                        expected += u*u+penalty*(y*z+u-1-v)**2
                    else:
                        t = -(i % 2)
                        assignment += (i % 2,)
                        e = 1-y*z-u+v
                        expected += u-e*t+penalty*e*e
                self.assertEqual(model.rational_energy(assignment), expected/len(observations))

    def test_construction_sensitivity(self):
        # The builder follows the supplied coefficients and penalty, not the fixtures.
        c = {degree: tuple(values) for degree, values in self.coefficients.items()}
        c[3] = (c[3][0]+1,) + c[3][1:]
        old = build_individual_qubo(CONFIG, 'cubic', 4, coefficients=self.coefficients)
        new = build_individual_qubo(CONFIG, 'cubic', 4, coefficients=c)
        self.assertEqual(new.quadratization.penalty, old.quadratization.penalty)
        self.assertEqual(new.qubo.constant_rational-old.qubo.constant_rational, 1)
        self.assertEqual({k:v for k,v in old.qubo.polynomial.terms.items() if k},
                         {k:v for k,v in new.qubo.polynomial.terms.items() if k})
        a = build_individual_qubo(CONFIG, 'MAE', 4, penalty=1).qubo
        b = build_individual_qubo(CONFIG, 'MAE', 4, penalty=10).qubo
        self.assertNotEqual(a.polynomial.terms, b.polynomial.terms)


if __name__ == '__main__':
    unittest.main()
