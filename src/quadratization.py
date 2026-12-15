"""Deterministic Rosenberg product substitution (Appendix B.1 and B.2)."""
from dataclasses import dataclass
from fractions import Fraction

from src.qubo import BinaryPolynomial, QUBO


@dataclass(frozen=True)
class Quadratization:
    qubo: QUBO
    original_bits: int
    products: tuple
    penalty: Fraction | None

    def consistent_assignment(self, original_assignment):
        """Assign product bits in registration order, including nested products."""
        bits = list(original_assignment)
        if len(bits) != self.original_bits or any(bit not in (0, 1) for bit in bits):
            raise ValueError("invalid original binary assignment")
        for x, y, a in self.products:
            if a != len(bits):
                raise ValueError("invalid product registration order")
            bits.append(bits[x] * bits[y])
        return tuple(bits)


def rosenberg_penalty(x, y, a):
    """Zero exactly when a = xy, at least one otherwise (binary variables)."""
    return x * y - 2 * x * a - 2 * y * a + 3 * a


def quadratize(polynomial, n_bits):
    """Process original monomials by ascending degree, then lexicographically.

    Original bit indices precede product indices; each new product gets the
    next index. Reuse previously registered pairs. Combine terms exactly and
    add one penalty per registered product; retain all registered variables.
    """
    if not isinstance(n_bits, int) or n_bits < 0 or any(
            i >= n_bits for key in polynomial.terms for i in key):
        raise ValueError("invalid original bit count")
    registry = {}
    products = []
    reduced = BinaryPolynomial()
    for key, coefficient in sorted(polynomial.terms.items(), key=lambda item: (len(item[0]), item[0])):
        factors = list(key)
        while len(factors) > 2:
            factors.sort()  # all original indices are smaller than product indices
            pair = tuple(factors[:2])
            if pair not in registry:
                auxiliary = n_bits + len(products)
                registry[pair] = auxiliary
                products.append((*pair, auxiliary))
            factors = factors[2:] + [registry[pair]]
        reduced += BinaryPolynomial({tuple(factors): coefficient})
    penalty = None
    if products:
        # Uniform sufficient bound; the original constant cancels in the proof.
        penalty = 1 + sum(abs(c) for key, c in polynomial.terms.items() if key)
        for x, y, a in products:
            reduced += penalty * rosenberg_penalty(*(BinaryPolynomial.bit(i) for i in (x, y, a)))
    return Quadratization(QUBO(reduced, n_bits + len(products)), n_bits,
                          tuple(products), penalty)
