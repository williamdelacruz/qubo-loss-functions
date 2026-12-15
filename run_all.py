"""Reproduce all scientific results, tables, figures, and regression tests.

Run from any directory: python /path/to/qubo-loss-functions/run_all.py
Use --skip-tests to regenerate outputs without the independent test fixtures.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def execute(*arguments):
    print('\n>', sys.executable, *arguments, flush=True)
    subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-tests', action='store_true', help='Generate outputs without running regression tests')
    args = parser.parse_args()
    for module in ('calibration', 'resources', 'fidelity', 'training'):
        execute('-m', f'experiments.{module}')
    execute('-m', 'tables.generate_tables')
    for number in (1, 3, 4, 5, 6, 7):
        execute('-m', f'figures.figure_{number:02d}')
    if not args.skip_tests:
        execute('-m', 'unittest', 'discover', '-s', 'tests', '-v')
    print('\nReproduction complete. Outputs are in results/.', flush=True)


if __name__ == '__main__':
    main()
