"""Exact training experiments (Methods and Appendix B.4.2)."""
import argparse
import csv
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import lcm
from pathlib import Path

from experiments.calibration import ROOT
from experiments.resources import write_csv
from src import losses
from src.encodings import parameter_encoding, training_auxiliary_encoding, individual_encoding
from src.qubo import BinaryPolynomial, build_training_qubo


def read_dataset(path):
    """Read exact observations, preserving repetitions and order."""
    splits = {'train': [], 'test': []}
    with Path(path).open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            splits[row['split']].append((F(row['x']), F(row['y'])))
    if not all(splits.values()):
        raise ValueError('both splits must be nonempty')
    return splits


def training_cases(config, root):
    spec = config['training']
    for encoding in spec['parameter_encodings']:
        for task in spec['tasks'].values():
            data = read_dataset(Path(root) / task['dataset'])
            for loss in task['losses']:
                if loss not in config['penalized_losses']:
                    penalties = [None]
                elif encoding['name'] == spec['penalty_sensitivity_encoding']:
                    penalties = list(dict.fromkeys([*config['constraint_penalties'], config['reference_penalty']]))
                else:
                    penalties = [config['reference_penalty']]
                for penalty in penalties:
                    yield {'design': encoding['name'], 'loss': loss, 'M': penalty}, data


def direct_risk(loss, w, b, observations):
    return sum(losses.original_loss(loss, w*x+b-y if loss in ('MSE', 'MAE')
                                    else y*(w*x+b)) for x, y in observations) / len(observations)


def canonical_masks(auxiliary, hinge_t=None):
    """Smallest pair for each difference of two identical nonnegative grids.

    At fixed difference (and t for hinge), this minimizes the loss term
    without changing the penalty. Both hinge t values are considered.
    """
    if auxiliary.offset != 0 or auxiliary.step <= 0:
        raise ValueError('difference reduction requires nonnegative zero-offset grids')
    size, bits = auxiliary.size, auxiliary.bits
    return tuple(max(d, 0) | (max(-d, 0) << bits) | (t << (2*bits))
                 for d in range(1-size, size)
                 for t in range(hinge_t.size if hinge_t else 1))


@lru_cache(maxsize=8192)
def block_minimum(terms, masks):
    """Evaluate actual restricted QUBO coefficients using exact integers."""
    denominator = lcm(*(c.denominator for _, c in terms))
    scaled = tuple((mask, int(c*denominator)) for mask, c in terms)
    return F(min(sum(c for mask, c in scaled if state & mask == mask)
                 for state in masks), denominator)


def observation_blocks(qubo, parameter_bits, block_size, n_observations):
    """Separate parameter-only terms and disjoint observation-local terms.

    Local indices are renumbered after the shared parameter bits.
    Cross-observation interactions invalidate this reduction.
    """
    if qubo.n_bits != parameter_bits + block_size*n_observations:
        raise ValueError('unexpected training QUBO bit layout')
    shared, blocks = {}, [{} for _ in range(n_observations)]
    for key, coefficient in qubo.polynomial.terms.items():
        local = [i for i in key if i >= parameter_bits]
        if not local:
            shared[key] = coefficient
            continue
        owners = {(i-parameter_bits)//block_size for i in local}
        if len(owners) != 1:
            raise ValueError('cross-observation auxiliary interaction')
        owner = owners.pop()
        indices = tuple(i if i < parameter_bits else i-owner*block_size for i in key)
        blocks[owner][indices] = coefficient
    return BinaryPolynomial(shared), tuple(BinaryPolynomial(block) for block in blocks)


def minimized_models(config, case, qubo, observations):
    """Enumerate all parameter pairs and minimize the constructed QUBO."""
    loss = case['loss']
    encoding = parameter_encoding(config, case['design'])
    parameter_bits = 2*encoding.bits
    if loss == 'MSE':
        if qubo.n_bits != parameter_bits:
            raise ValueError('MSE should have no auxiliary bits')
        for i, j in product(range(encoding.size), repeat=2):
            w, b = encoding.value(i), encoding.value(j)
            yield w, b, direct_risk(loss, w, b, observations), qubo.rational_energy(encoding.bits_at(i)+encoding.bits_at(j))
        return
    auxiliary = training_auxiliary_encoding(config, loss, encoding.bits)
    t = individual_encoding(config, 'hinge_t', encoding.bits) if loss == 'hinge' else None
    if t is not None and set(t.values()) != {-1, 0}:
        raise ValueError('hinge requires t in {-1, 0}')
    block_size = 2*auxiliary.bits + (t.bits if t else 0)
    shared, blocks = observation_blocks(qubo, parameter_bits, block_size, len(observations))
    masks = canonical_masks(auxiliary, t)
    for i, j in product(range(encoding.size), repeat=2):
        w, b = encoding.value(i), encoding.value(j)
        bits = encoding.bits_at(i)+encoding.bits_at(j)
        fixed = dict(enumerate(bits))
        energy = shared.evaluate(bits)
        for block in blocks:
            restricted = block.restrict(fixed)
            terms = tuple(sorted((sum(1 << (k-parameter_bits) for k in key), c)
                                 for key, c in restricted.terms.items()))
            energy += block_minimum(terms, masks)
        # The constructed coefficients already include division by N.
        yield w, b, direct_risk(loss, w, b, observations), energy


def optimum(points, field):
    minimum = min(row[field] for row in points)
    pairs = sorted((row['w_exact'], row['b_exact']) for row in points if row[field] == minimum)
    return minimum, pairs


def diagnostic(case, split, w, b, observations):
    regression = case['loss'] in ('MSE', 'MAE')
    residuals = [w*x+b-y for x, y in observations]
    errors = None if regression else sum(y*(w*x+b) <= 0 for x, y in observations)
    return {**case, 'split': split, 'w_exact': w, 'b_exact': b, 'n': len(observations),
            'mse_exact': sum(r*r for r in residuals)/len(observations) if regression else None,
            'mae_exact': sum(abs(r) for r in residuals)/len(observations) if regression else None,
            'classification_errors': errors,
            'classification_error_rate_exact': F(errors, len(observations)) if errors is not None else None}


def common_comparisons(config, cases):
    common, argmins = [], []
    for task in config['training']['tasks'].values():
        for loss in task['losses']:
            penalty = config['reference_penalty'] if loss in config['penalized_losses'] else None
            for coarse, fine in config['training']['common_interval_comparisons']:
                a,b = parameter_encoding(config, coarse), parameter_encoding(config, fine)
                lower, upper = max(a.bounds[0], b.bounds[0]), min(a.bounds[1], b.bounds[1])
                label = f'[{lower},{upper}]'
                entries, grids = [], []
                for design, encoding in [(coarse,a),(fine,b)]:
                    selected = [row for row in cases[(design,loss,penalty)]
                                if all(lower <= row[k] <= upper for k in ('w_exact','b_exact'))]
                    if any(row['discrepancy_exact'] for row in selected):
                        raise ArithmeticError('common interval requires verified reference fidelity')
                    risk, pairs = optimum(selected, 'direct_risk_exact')
                    entries.append((risk,pairs,len(selected)))
                    grids.append({(r['w_exact'],r['b_exact']) for r in selected})
                    argmins.extend({'loss':loss,'common_interval':label,'parameter_bits':encoding.bits,
                                    'min_risk_exact':risk,'w_exact':w,'b_exact':v} for w,v in pairs)
                if not grids[0] <= grids[1]:
                    raise ValueError('common comparison requires nested grids')
                (r1,s1,n1),(r2,s2,n2) = entries
                common.append({'loss':loss,'common_interval':label,'coarse_design':coarse,'fine_design':fine,
                               'min_3bit_exact':r1,'min_4bit_exact':r2,'optimal_models_3bit':len(s1),
                               'optimal_models_4bit':len(s2),'delta_4_minus_3_exact':r2-r1,
                               'models_3bit':n1,'models_4bit':n2})
    return common, argmins


def run(config, output_dir, root=ROOT):
    """Generate all training data, summaries and explicit QUBO coefficients."""
    block_minimum.cache_clear()
    output_dir = Path(output_dir)
    models, summaries, argmins, penalties, diagnostics, resources, qubos = [], [], [], [], [], [], []
    cases = {}
    for case, data in training_cases(config, root):
        loss, design, penalty = case['loss'], case['design'], case['M']
        encoding = parameter_encoding(config, design)
        qubo = build_training_qubo(config, loss, design, data['train'], penalty=penalty)
        points = [{**case, 'parameter_bits': encoding.bits, 'offset': encoding.offset, 'step': encoding.step,
                   'w_exact': w, 'b_exact': b, 'direct_risk_exact': direct, 'qubo_risk_exact': energy,
                   'discrepancy_exact': energy-direct}
                  for w,b,direct,energy in minimized_models(config, case, qubo, data['train'])]
        cases[(design, loss, penalty)] = points
        models.extend(points)
        md, ad = optimum(points, 'direct_risk_exact')
        mq, aq = optimum(points, 'qubo_risk_exact')
        under = sum(row['discrepancy_exact'] < 0 for row in points)
        over = sum(row['discrepancy_exact'] > 0 for row in points)
        error = max(abs(row['discrepancy_exact']) for row in points)
        summaries.append({**case, 'models': len(points), 'min_direct_exact': md, 'min_qubo_exact': mq,
                          'n_direct_argmin': len(ad), 'n_qubo_argmin': len(aq), 'same_complete_argmin_set': ad == aq,
                          'maximum_abs_error_exact': error, 'discrepant_models': under+over, 'under': under, 'over': over})
        for objective, risk, pairs in [('direct', md, ad), ('qubo', mq, aq)]:
            argmins.extend({**case, 'objective': objective, 'min_risk_exact': risk, 'w_exact': w, 'b_exact': b}
                           for w,b in pairs)
        if design == config['training']['penalty_sensitivity_encoding'] and penalty is not None:
            penalties.append({'loss': loss, 'M': penalty, 'max_abs_error_exact': error,
                              'min_direct_exact': md, 'min_qubo_exact': mq, 'signed_min_gap_exact': mq-md,
                              'same_complete_argmin_set': ad == aq, 'discrepant_models': under+over,
                              'under': under, 'over': over,
                              'direct_optimal_pairs': json.dumps([[str(w), str(b)] for w,b in ad]),
                              'qubo_optimal_pairs': json.dumps([[str(w), str(b)] for w,b in aq])})
        for split, observations in data.items():
            diagnostics.append(diagnostic(case, split, *ad[0], observations))
        metrics = qubo.metrics()
        resources.append({**case, 'model_parameter_bits': 2*encoding.bits,
                          'auxiliary_bits': qubo.n_bits-2*encoding.bits, **metrics,
                          'density_exact': metrics['density'], 'density': float(metrics['density'])})
        qubos.append({**case, 'n_bits': qubo.n_bits, 'constant_rational': str(qubo.constant_rational),
                      'terms': [{'indices': key, 'coefficient_exact': str(c)}
                                for key,c in sorted(qubo.polynomial.terms.items()) if key]})
    common, common_argmins = common_comparisons(config, cases)
    outputs = {'training_all_models_exact': models, 'training_objective_verification': summaries,
               'training_complete_argmin_sets':argmins, 'training_penalty_sensitivity':penalties,
               'training_predictive_diagnostics':diagnostics, 'training_resource_profiles':resources,
               'training_common_intervals':common, 'training_common_interval_argmin_sets':common_argmins}
    for name, rows in outputs.items():
        if rows:
            write_csv(output_dir/'csv'/f'{name}.csv', rows)
    path = output_dir/'qubo/training_qubo_coefficients_exact.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(qubos, indent=2)+'\n', encoding='utf-8')
    block_minimum.cache_clear()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    results = run(json.loads(args.config.read_text(encoding='utf-8')), args.output_dir, args.config.parent)
    print(f"Generated {len(results['training_all_models_exact'])} model evaluations and "
          f"{len(results['training_resource_profiles'])} training QUBOs")


if __name__ == '__main__':
    main()
