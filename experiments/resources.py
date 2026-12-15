"""Export individual QUBO coefficients and logical resource profiles."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

from experiments.calibration import ROOT, read_coefficients
from src.qubo import build_individual_qubo


def individual_cases(config, coefficients):
    """Yield configured cases and their QUBOs, in experiment order."""
    spec = config['individual_losses']
    for k in spec['binary_precisions']:
        for loss in spec['losses']:
            penalties = config['constraint_penalties'] if loss in config['penalized_losses'] else [None]
            labels = spec['BCE_labels'] if loss == 'BCE' else [None]
            for penalty, label in product(penalties, labels):
                case = {'loss': loss, 'K': k, 'M': penalty, 'label': label}
                yield case, build_individual_qubo(config, loss, k, penalty=penalty,
                                                  label=label, coefficients=coefficients)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resource_record(case, formulation):
    metrics = formulation.qubo.metrics()
    reduction = formulation.quadratization
    return {**case, 'bits_argument': formulation.argument_bits,
            'bits_loss_specific': formulation.loss_specific_bits,
            'bits_product': formulation.product_bits,
            'bits': metrics['bits'], 'interactions': metrics['interactions'],
            'density': float(metrics['density']), 'density_exact': metrics['density'],
            'min_abs_exact': metrics['min_abs_exact'], 'max_abs_exact': metrics['max_abs_exact'],
            'ratio_exact': metrics['ratio_exact'], 'log2_ratio': metrics['log2_ratio'],
            'lambda_R_exact': reduction.penalty if reduction else None}


def coefficient_record(case, formulation):
    """Serialize upper-triangular QUBO coefficients without rounding."""
    qubo = formulation.qubo
    reduction = formulation.quadratization
    return {**case, 'constant_addend': 'log(2)' if qubo.log2_constant else '0',
            'products': reduction.products if reduction else [],
            'lambda_R_exact': str(reduction.penalty) if reduction and reduction.penalty is not None else None,
            'n_bits': qubo.n_bits, 'constant_rational': str(qubo.constant_rational),
            'terms': [{'indices': indices, 'coefficient_exact': str(coefficient)}
                      for indices, coefficient in sorted(qubo.polynomial.terms.items()) if indices]}


def run(config, coefficients, output_dir):
    output_dir = Path(output_dir)
    rows, qubos = [], []
    for case, formulation in individual_cases(config, coefficients):
        rows.append(resource_record(case, formulation))
        qubos.append(coefficient_record(case, formulation))
    write_csv(output_dir / 'csv/individual_resources.csv', rows)
    path = output_dir / 'qubo/individual_qubo_coefficients_exact.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(qubos, indent=2) + '\n', encoding='utf-8')
    return rows


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--coefficients', type=Path, default=ROOT / 'results/csv/polynomial_coefficients.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    return json.loads(args.config.read_text(encoding='utf-8')), read_coefficients(args.coefficients), args.output_dir


def main():
    rows = run(*arguments(__doc__))
    print(f'Generated {len(rows)} individual QUBOs and resource profiles')


if __name__ == '__main__':
    main()
