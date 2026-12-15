"""Exact binary polynomial algebra and QUBO construction (Sections 2 and 4).

A monomial is a sorted tuple of distinct zero-based bit indices. The empty
monomial is the constant. Quadratic coefficients occur once, for i < j.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import log2, lcm

import mpmath as mp

from src.encodings import (as_fraction, individual_encoding, parameter_encoding,
                           training_auxiliary_encoding)
from src import losses


class BinaryPolynomial:
    """Multilinear polynomial with exact rational coefficients (d_i**2 = d_i)."""

    def __init__(self, terms=None):
        self.terms = {}
        for indices, coefficient in (terms or {}).items():
            key = tuple(sorted(set(indices)))
            if any(not isinstance(i, int) or i < 0 for i in key):
                raise ValueError("bit indices must be nonnegative integers")
            self.terms[key] = self.terms.get(key, Fraction(0)) + as_fraction(coefficient)
        self.terms = {key: value for key, value in self.terms.items() if value}

    @classmethod
    def constant(cls, value):
        return cls({(): value})

    @classmethod
    def bit(cls, index):
        return cls({(index,): 1})

    @property
    def degree(self):
        return max(map(len, self.terms), default=0)

    @staticmethod
    def _coerce(value):
        return value if isinstance(value, BinaryPolynomial) else BinaryPolynomial.constant(value)

    def __add__(self, other):
        terms = self.terms.copy()
        for indices, coefficient in self._coerce(other).terms.items():
            terms[indices] = terms.get(indices, Fraction(0)) + coefficient
        return BinaryPolynomial(terms)

    __radd__ = __add__

    def __neg__(self):
        return BinaryPolynomial({key: -value for key, value in self.terms.items()})

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __rsub__(self, other):
        return self._coerce(other) + (-self)

    def __mul__(self, other):
        terms = {}
        for left, a in self.terms.items():
            for right, b in self._coerce(other).terms.items():
                key = tuple(sorted(set(left) | set(right)))
                terms[key] = terms.get(key, Fraction(0)) + a * b
        return BinaryPolynomial(terms)

    __rmul__ = __mul__

    def __pow__(self, exponent):
        if not isinstance(exponent, int) or exponent < 0:
            raise ValueError("expected a nonnegative integer exponent")
        result = BinaryPolynomial.constant(1)
        for _ in range(exponent):
            result = result * self
        return result

    def evaluate(self, bits):
        """Evaluate on binary values indexed by their original bit indices."""
        if any(bit not in (0, 1) for bit in bits):
            raise ValueError("expected binary values")
        return sum((c for key, c in self.terms.items()
                    if all(bits[i] for i in key)), Fraction(0))

    def restrict(self, fixed):
        """Substitute fixed binary variables, retaining the other bit indices."""
        if any(bit not in (0, 1) for bit in fixed.values()):
            raise ValueError("expected binary values")
        terms = {}
        for key, coefficient in self.terms.items():
            if any(i in fixed and fixed[i] == 0 for i in key):
                continue
            remaining = tuple(i for i in key if i not in fixed)
            terms[remaining] = terms.get(remaining, Fraction(0)) + coefficient
        return BinaryPolynomial(terms)


def affine_polynomial(encoding, start=0):
    """Expand an affine encoding into consecutive symbolic binary variables."""
    return BinaryPolynomial.constant(encoding.offset) + sum(
        (weight * BinaryPolynomial.bit(start + i)
         for i, weight in enumerate(encoding.weights)), BinaryPolynomial())


@dataclass(frozen=True)
class QUBO:
    """Upper-triangular QUBO with explicit logical bit count and constant.

    BCE has a separate exact symbolic addend log(2). All stored polynomial
    coefficients, including its rational constant, are Fractions.
    """
    polynomial: BinaryPolynomial
    n_bits: int
    log2_constant: bool = False

    def __post_init__(self):
        if not isinstance(self.n_bits, int) or self.n_bits < 0:
            raise ValueError("invalid logical bit count")
        if self.polynomial.degree > 2:
            raise ValueError("QUBO cannot contain higher-order terms")
        if any(i >= self.n_bits for key in self.polynomial.terms for i in key):
            raise ValueError("monomial index outside logical bit range")

    @property
    def constant_rational(self):
        return self.polynomial.terms.get((), Fraction(0))

    def rational_energy(self, bits):
        if len(bits) != self.n_bits:
            raise ValueError("one assignment per logical bit is required")
        return self.polynomial.evaluate(bits)

    def energy(self, bits):
        value = self.rational_energy(bits)
        if self.log2_constant:
            return mp.log(2) + mp.mpf(value.numerator) / value.denominator
        return value

    def minimum_rational(self, fixed=None):
        """Exhaustively minimize the stored QUBO after fixing any given bits.

        Scale rational coefficients to integers exactly, so enumeration does
        not introduce rounding. Intended for small remaining binary domains.
        The BCE log(2) addend is independent of the assignment.
        """
        fixed = {} if fixed is None else fixed
        if any(not 0 <= i < self.n_bits for i in fixed):
            raise ValueError("fixed index outside logical bit range")
        reduced = self.polynomial.restrict(fixed)
        free = {i: j for j, i in enumerate(i for i in range(self.n_bits) if i not in fixed)}
        denominator = lcm(*(c.denominator for c in reduced.terms.values()))
        terms = [(sum(1 << free[i] for i in key), int(c * denominator))
                 for key, c in reduced.terms.items()]
        minimum = min(sum(c for mask, c in terms if state & mask == mask)
                      for state in range(1 << len(free)))
        return Fraction(minimum, denominator)

    def metrics(self):
        """Appendix B.3.1: exact structural metrics, no constant or rescaling."""
        edges = sum(len(key) == 2 for key in self.polynomial.terms)
        magnitudes = [abs(c) for key, c in self.polynomial.terms.items() if key]
        minimum = min(magnitudes, default=None)
        maximum = max(magnitudes, default=None)
        ratio = maximum / minimum if minimum is not None else None
        return {"bits": self.n_bits, "interactions": edges,
                "density": Fraction(2 * edges, self.n_bits * (self.n_bits - 1))
                if self.n_bits > 1 else Fraction(0),
                "min_abs_exact": minimum, "max_abs_exact": maximum,
                "ratio_exact": ratio, "log2_ratio": log2(ratio) if ratio is not None else None}


def local_loss_polynomial(loss, argument, start, auxiliary=None, hinge_t=None, penalty=None):
    """Expand one MSE or penalized loss; return polynomial and next free index.

    For squared-hinge the first block represents xi and the second u; for
    MAE and hinge they represent u and v. Each observation gets its own blocks.
    """
    if loss == "MSE":
        return losses.mse(argument), start
    if auxiliary is None or penalty is None or as_fraction(penalty) <= 0:
        raise ValueError("penalized loss requires an auxiliary encoding and positive penalty")
    penalty = as_fraction(penalty)
    first = affine_polynomial(auxiliary, start)
    second = affine_polynomial(auxiliary, start + auxiliary.bits)
    next_bit = start + 2 * auxiliary.bits
    if loss == "MAE":
        return losses.mae_objective(argument, first, second, penalty), next_bit
    if loss == "squared-hinge":
        return losses.squared_hinge_objective(argument, first, second, penalty), next_bit
    if loss == "hinge":
        if hinge_t is None:
            raise ValueError("hinge requires the encoding of t")
        t = affine_polynomial(hinge_t, next_bit)
        return losses.hinge_objective(argument, first, second, t, penalty), next_bit + hinge_t.bits
    raise ValueError(f"unsupported local loss: {loss}")


@dataclass(frozen=True)
class IndividualFormulation:
    qubo: QUBO
    original_polynomial: BinaryPolynomial
    argument_bits: int
    loss_specific_bits: int
    quadratization: object = None

    @property
    def product_bits(self):
        return self.qubo.n_bits - self.argument_bits - self.loss_specific_bits


def build_individual_qubo(config, loss, bits, *, penalty=None, label=None, coefficients=None):
    """Build one individual loss QUBO from configuration and generated coefficients.

    For polynomial losses, coefficients are supplied as a degree -> sequence
    mapping from calibration. No reference data are accessed here.
    """
    if loss not in config["individual_losses"]["losses"]:
        raise ValueError(f"unknown individual loss: {loss}")
    quantity = ("residual" if loss in ("MSE", "MAE") else
                "BCE_score" if loss == "BCE" else "margin")
    encoding = individual_encoding(config, quantity, bits)
    argument = affine_polynomial(encoding)
    n_bits = encoding.bits
    if loss == "BCE":
        polynomial = losses.bce_taylor_rational(argument, label)
    elif loss == "q-loss":
        q = as_fraction(config["individual_losses"]["q"])
        t_encoding = individual_encoding(config, "q_t", bits)
        # The MSB equals zero exactly on the t < 1 half of this encoding.
        if any((value < 1) != (i < t_encoding.size // 2)
               for i, value in enumerate(t_encoding.values())):
            raise ValueError("q-loss encoding does not support the MSB threshold identity")
        t = affine_polynomial(t_encoding, n_bits)
        n_bits += t_encoding.bits
        polynomial = losses.q_variational_objective(argument, t, q,
                                                     1 - BinaryPolynomial.bit(n_bits - 1))
    elif loss in ("cubic", "sixth-degree"):
        degree = 3 if loss == "cubic" else 6
        if coefficients is None or len(coefficients[degree]) != degree + 1:
            raise ValueError("generated polynomial coefficients are required")
        polynomial = losses.polynomial(argument, tuple(map(as_fraction, coefficients[degree])))
        from src.quadratization import quadratize
        reduction = quadratize(polynomial, n_bits)
        return IndividualFormulation(reduction.qubo, polynomial, encoding.bits, 0, reduction)
    else:
        polynomial, n_bits = local_loss_polynomial(
            loss, argument, n_bits,
            auxiliary=individual_encoding(config, "nonnegative_auxiliary", bits),
            hinge_t=individual_encoding(config, "hinge_t", bits), penalty=penalty)
    return IndividualFormulation(QUBO(polynomial, n_bits, loss == "BCE"),
                                 polynomial, encoding.bits, n_bits - encoding.bits)


def build_training_qubo(config, loss, encoding_name, observations, *, penalty=None):
    """Construct mean empirical-risk QUBO with shared w,b and disjoint auxiliaries.

    Observations are (x, y) pairs, including duplicates, from the training split.
    This implements the unregularized linear models in Appendix B.4.
    """
    if as_fraction(config["training"]["regularization"]) != 0:
        raise ValueError("only the unregularized objectives in the paper are supported")
    if not any(loss in spec["losses"] for spec in config["training"]["tasks"].values()):
        raise ValueError(f"unsupported training loss: {loss}")
    observations = tuple((as_fraction(x), as_fraction(y)) for x, y in observations)
    if not observations:
        raise ValueError("training dataset must not be empty")
    encoding = parameter_encoding(config, encoding_name)
    w = affine_polynomial(encoding)
    b = affine_polynomial(encoding, encoding.bits)
    n_bits = 2 * encoding.bits
    auxiliary = (None if loss == "MSE" else
                 training_auxiliary_encoding(config, loss, encoding.bits))
    hinge_t = individual_encoding(config, "hinge_t", encoding.bits)
    polynomial = BinaryPolynomial()
    for x, y in observations:
        prediction = x * w + b
        argument = prediction - y if loss in ("MSE", "MAE") else y * prediction
        local, n_bits = local_loss_polynomial(loss, argument, n_bits,
                                              auxiliary, hinge_t, penalty)
        polynomial += local
    return QUBO(polynomial * Fraction(1, len(observations)), n_bits)
