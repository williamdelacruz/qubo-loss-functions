"""Independent exhaustive checks of the Rosenberg equivalence and penalty bound."""
import json
import unittest
from fractions import Fraction as F
from itertools import product
from math import lcm
from pathlib import Path

from src.qubo import BinaryPolynomial, build_individual_qubo
from src.quadratization import quadratize, rosenberg_penalty
from test_qubo import generated_coefficients

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'config.json').read_text())


class QuadratizationTests(unittest.TestCase):
    def test_penalty_truth_table(self):
        for x, y, a in product((0, 1), repeat=3):
            p = rosenberg_penalty(x, y, a)
            self.assertTrue(p == 0 if a == x*y else p >= 1)

    def test_registration_reuse_and_cancellation(self):
        p = BinaryPolynomial({(): 1000, (0,1,2): -5, (0,1,3): 2, (0,1,2,3): F(3,7)})
        reduction = quadratize(p, 4)
        self.assertEqual(reduction.products, ((0,1,4), (2,3,5)))
        self.assertEqual(reduction.penalty, 1+5+2+F(3,7))
        for bits in product((0,1), repeat=4):
            full = reduction.consistent_assignment(bits)
            self.assertEqual(reduction.qubo.rational_energy(full), p.evaluate(bits))
            self.assertEqual(reduction.qubo.minimum_rational(dict(enumerate(bits))), p.evaluate(bits))
        # Already-quadratic objectives introduce no product variables or penalties.
        simple = BinaryPolynomial({(0,1): -1, (): 3})
        result = quadratize(simple, 3)
        self.assertEqual(result.products, ())
        self.assertIsNone(result.penalty)
        self.assertEqual(result.qubo.polynomial.terms, simple.terms)
        self.assertEqual(result.qubo.n_bits, 3)

    def test_polynomial_equivalence(self):
        coefficients = generated_coefficients()
        limit = CONFIG['verification']['polynomial_exhaustive_auxiliary_bit_limit']
        for k in CONFIG['individual_losses']['binary_precisions']:
            for loss in ('cubic', 'sixth-degree'):
                with self.subTest(loss=loss, K=k):
                    f = build_individual_qubo(CONFIG, loss, k, coefficients=coefficients)
                    r = f.quadratization
                    self.assertEqual(r.penalty, 1+sum(abs(v) for key,v in f.original_polynomial.terms.items() if key))
                    for index in range(2**k):
                        bits = tuple((index >> i) & 1 for i in range(k))
                        expected = f.original_polynomial.evaluate(bits)
                        self.assertEqual(f.qubo.rational_energy(r.consistent_assignment(bits)), expected)
                        if f.product_bits <= limit:
                            fixed = dict(enumerate(bits))
                            self.assertEqual(f.qubo.minimum_rational(fixed), expected)
                            # Independently enumerate and check the stronger bound for
                            # every inconsistent assignment, using exact integer energies.
                            reduced = f.qubo.polynomial.restrict(fixed)
                            denom = lcm(expected.denominator, *(v.denominator for v in reduced.terms.values()))
                            masks = [(sum(1 << (i-k) for i in key), int(v*denom)) for key,v in reduced.terms.items()]
                            consistent = sum(bit << i for i, bit in enumerate(r.consistent_assignment(bits)[k:]))
                            bound = int((expected+1)*denom)
                            for state in range(2**f.product_bits):
                                energy = sum(v for mask,v in masks if state & mask == mask)
                                if state == consistent:
                                    self.assertEqual(energy, int(expected*denom))
                                else:
                                    self.assertGreaterEqual(energy, bound)


if __name__ == '__main__':
    unittest.main()
