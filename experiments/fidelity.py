"""Evaluate individual loss QUBOs (Methods and Appendix B.3.2)."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import mpmath as mp

from experiments.resources import individual_cases, write_csv, arguments
from src import losses
from src.encodings import as_fraction, individual_encoding

# Decimal precision for transcendental quantities.
DECIMAL_PRECISION = 60


def mp_number(value):
    if isinstance(value, Fraction):
        return mp.mpf(value.numerator) / value.denominator
    return mp.mpf(value)


def decimal(value):
    return mp.nstr(mp_number(value), DECIMAL_PRECISION)


def minimum_energy(formulation, argument_bits, exhaustive_limit):
    """Return rational minimum, method and number of enumerated auxiliary states.

    For large Rosenberg reductions, the sufficient bound certifies minimality
    of the consistent product assignment at fixed original bits.
    """
    qubo = formulation.qubo
    reduction = formulation.quadratization
    fixed = dict(enumerate(argument_bits))
    free_bits = qubo.n_bits - len(argument_bits)
    if not free_bits:
        return qubo.rational_energy(argument_bits), 'direct', 0
    if reduction is not None:
        required = 1 + sum(abs(c) for key, c in formulation.original_polynomial.terms.items() if key)
        if reduction.penalty is None or reduction.penalty < required:
            raise ValueError('Rosenberg penalty does not satisfy the sufficient bound')
        consistent = reduction.consistent_assignment(argument_bits)
        energy = qubo.rational_energy(consistent)
        if energy != formulation.original_polynomial.evaluate(argument_bits):
            raise ArithmeticError('consistent QUBO energy differs from PUBO')
        if formulation.product_bits > exhaustive_limit:
            return energy, 'Rosenberg equivalence', 0
        minimum = qubo.minimum_rational(fixed)
        if minimum != energy:
            raise ArithmeticError('exhaustive minimum differs from certified energy')
        return minimum, 'exhaustive and Rosenberg equivalence', 2**free_bits
    return qubo.minimum_rational(fixed), 'exhaustive', 2**free_bits


def evaluate_case(config, coefficients, case, formulation):
    """Yield a pointwise record and its exact or extended-precision errors."""
    loss, k, label = case['loss'], case['K'], case['label']
    quantity = 'residual' if loss in ('MSE', 'MAE') else 'BCE_score' if loss == 'BCE' else 'margin'
    encoding = individual_encoding(config, quantity, k)
    q = as_fraction(config['individual_losses']['q'])
    t_values = individual_encoding(config, 'q_t', k).values() if loss == 'q-loss' else None
    polynomial = coefficients[3 if loss == 'cubic' else 6] if loss in ('cubic', 'sixth-degree') else None
    limit = config['verification']['polynomial_exhaustive_auxiliary_bit_limit']
    for i, argument in enumerate(encoding.values()):
        original = losses.original_loss(loss, argument, label=label, q=q)
        reference = losses.reference_loss(loss, argument, label=label, q=q,
                                          t_values=t_values, coefficients=polynomial)
        energy, method, enumerated = minimum_energy(formulation, encoding.bits_at(i), limit)
        approximation = abs(reference - original)
        if loss == 'BCE':
            # Compare rational parts exactly: the common log(2) cancels.
            reference_rational = losses.bce_taylor_rational(argument, label)
            fidelity = abs(energy - reference_rational)
            original_text = decimal(original)
            reference_text = f'log(2) + {reference_rational}'
            energy_text = f'log(2) + {energy}'
            approximation_text = decimal(approximation)
        else:
            fidelity = abs(energy - reference)
            original_text, reference_text, energy_text = map(str, (original, reference, energy))
            approximation_text = str(approximation)
        row = {**case, 'arg_index': i, 'arg_value': argument,
               'original_loss_value': original_text, 'encoded_reference_value': reference_text,
               'min_qubo_energy': energy_text, 'abs_approximation_error': approximation_text,
               'abs_fidelity_error': fidelity, 'constant_addend': 'log(2)' if loss == 'BCE' else '0',
               'min_qubo_rational': energy, 'minimization_method': method,
               'auxiliary_assignments_enumerated': enumerated}
        yield row, fidelity, approximation


def run(config, coefficients, output_dir):
    """Generate pointwise and summarized individual-loss CSVs from QUBOs."""
    output_dir = Path(output_dir) / 'csv'
    points, penalty_rows = [], []
    approximation_groups = defaultdict(list)
    with mp.workdps(DECIMAL_PRECISION):
        for case, formulation in individual_cases(config, coefficients):
            errors = []
            for row, fidelity, approximation in evaluate_case(config, coefficients, case, formulation):
                points.append(row)
                errors.append((fidelity, approximation))
            loss, k, penalty = case['loss'], case['K'], case['M']
            if loss == 'MSE' or loss in config['penalized_losses']:
                maximum = max(fidelity for fidelity, _ in errors)
                penalty_rows.append({'loss': loss, 'K': k, 'M': penalty,
                                     'max_abs_error_exact': maximum, 'max_abs_error': decimal(maximum)})
            else:
                # Both BCE labels contribute to the same maxima.
                approximation_groups[loss, k].extend(errors)
        approximation_rows = []
        for (loss, k), errors in approximation_groups.items():
            maximum = max(error for _, error in errors)
            rmse = None
            if loss in ('cubic', 'sixth-degree'):
                mean_square = sum(error**2 for _, error in errors) / len(errors)
                rmse = decimal(mp.sqrt(mp_number(mean_square)))
            approximation_rows.append({'loss': loss, 'K': k,
                                       'QUBO_encoded_error': max(fidelity for fidelity, _ in errors),
                                       'max_approx_error': decimal(maximum), 'RMSE': rmse,
                                       'max_approx_error_exact': maximum if isinstance(maximum, Fraction) else None})
    write_csv(output_dir / 'individual_fidelity.csv', points)
    write_csv(output_dir / 'individual_penalty_fidelity.csv', penalty_rows,
              ['loss', 'K', 'M', 'max_abs_error_exact', 'max_abs_error'])
    write_csv(output_dir / 'individual_approximation_fidelity.csv', approximation_rows,
              ['loss', 'K', 'QUBO_encoded_error', 'max_approx_error', 'RMSE', 'max_approx_error_exact'])
    return points, penalty_rows, approximation_rows


def main():
    points, penalties, approximations = run(*arguments(__doc__))
    print(f'Generated {len(points)} pointwise evaluations, {len(penalties)} penalty profiles, '
          f'and {len(approximations)} approximation profiles')


if __name__ == '__main__':
    main()
