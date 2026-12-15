"""Original losses and encoded reference objectives (Section 2.3).

The penalized expressions accept scalars or symbolic binary polynomials.
Their evaluation is not a substitute for constructing or minimizing a QUBO.
"""
import mpmath as mp
from fractions import Fraction


def mse(residual):
    return residual**2


def mae(residual):
    return abs(residual)


def hinge(margin):
    return max(0, 1 - margin)


def squared_hinge(margin):
    return hinge(margin)**2


def q_loss(margin, q):
    if q > 0:
        raise ValueError("q must be nonpositive")
    return min((1 - q)**2, squared_hinge(margin))


def zero_one(margin):
    return int(margin <= 0)


def _mp_number(value):
    if isinstance(value, Fraction):
        return mp.mpf(value.numerator) / value.denominator
    return mp.mpf(value)


def _check_label(label):
    if label not in (0, 1):
        raise ValueError("BCE label must be 0 or 1")


def bce_probability(probability, label):
    """BCE on probabilities strictly between zero and one."""
    _check_label(label)
    z = _mp_number(probability)
    if not 0 < z < 1:
        raise ValueError("probability must lie in (0, 1)")
    return -mp.log(z) if label == 1 else -mp.log1p(-z)


def bce_score(score, label):
    """Original BCE at sigmoid(score), evaluated stably in score space."""
    _check_label(label)
    signed_score = (1 - 2 * label) * _mp_number(score)
    return max(0, signed_score) + mp.log1p(mp.exp(-abs(signed_score)))


def bce_taylor_rational(score, label):
    """Exact non-logarithmic part; the additive log(2) is handled separately."""
    _check_label(label)
    return (Fraction(1, 2) - label) * score + Fraction(1, 8) * score**2


def bce_taylor(score, label):
    return mp.log(2) + _mp_number(bce_taylor_rational(score, label))


def polynomial(margin, coefficients):
    """Evaluate coefficients in ascending degree order, using Horner's rule."""
    if not coefficients:
        raise ValueError("at least one coefficient is required")
    result = 0
    for coefficient in reversed(coefficients):
        result = result * margin + coefficient
    return result


def mae_objective(residual, u, v, penalty):
    return u + v + penalty * (v - u - residual)**2


def hinge_objective(margin, u, v, t, penalty):
    return (margin - 1) * t + u * (t + 1) - v * t + penalty * (1 - margin - u + v)**2


def squared_hinge_objective(margin, xi, u, penalty):
    return xi**2 + penalty * (margin + xi - 1 - u)**2


def q_variational_objective(margin, t, q, indicator):
    """Indicator is I(t < 1), or its exact binary representation 1 - d_K."""
    return (margin - t)**2 + (1 - q)**2 * indicator


def q_reference(margin, q, t_values):
    if q > 0:
        raise ValueError("q must be nonpositive")
    return min(q_variational_objective(margin, t, q, int(t < 1)) for t in t_values)


def original_loss(loss, argument, *, label=None, q=None):
    """For polynomial surrogates, the original loss is the 0--1 loss."""
    if loss == "q-loss":
        return q_loss(argument, q)
    if loss == "BCE":
        return bce_score(argument, label)
    functions = {"MSE": mse, "MAE": mae, "hinge": hinge,
                 "squared-hinge": squared_hinge, "cubic": zero_one,
                 "sixth-degree": zero_one}
    return functions[loss](argument)


def reference_loss(loss, argument, *, label=None, q=None, t_values=None, coefficients=None):
    """Encoded reference objective, distinct from the minimized QUBO energy."""
    if loss == "q-loss":
        return q_reference(argument, q, t_values)
    if loss == "BCE":
        return bce_taylor(argument, label)
    if loss in ("cubic", "sixth-degree"):
        return polynomial(argument, coefficients)
    return original_loss(loss, argument, label=label, q=q)
