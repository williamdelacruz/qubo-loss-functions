# Reproducibility notes

[Back to the README](../README.md)

## Reproduce the results

### Requirements

- Python 3.13.5 (tested version) and the pinned NumPy, mpmath, and Matplotlib dependencies in [requirements.txt](../requirements.txt).

From the repository root, create and activate a virtual environment.

**macOS / Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the Python dependencies with the environment active:

```sh
python -m pip install -r requirements.txt
```

### Run the complete pipeline

```sh
python run_all.py
```

This calibrates the polynomials, constructs and evaluates the QUBOs, generates the tables and figures, and runs the automated tests. All outputs are written to `results/`. Delete that directory before execution if you want to regenerate everything from the original inputs.

To generate results without running the tests:

```sh
python run_all.py --skip-tests
```

Result generation uses the configuration and datasets, not the reference data used by tests.

## Run individual components

From the repository root, generate calibration before the individual experiments:

```sh
python -m experiments.calibration
python -m experiments.resources
python -m experiments.fidelity
python -m experiments.training
```

Once the relevant outputs exist, regenerate the tables or an individual figure:

```sh
python -m tables.generate_tables
python -m figures.figure_07
```

The available figure modules are listed in the [results map](results.md). The experiment modules provide `--help` for their command-line options.

## Numerical conventions and scope

- Binary encodings and rational coefficients use exact fractions. Polynomial coefficients are fitted by NumPy, stored to 12 decimal places, and read back as exact fractions. Transcendental quantities and logarithms require numerical evaluation.
- QUBO indices are zero-based; each linear or quadratic term occurs once in the JSON exports, with a separate rational constant and, for BCE, a symbolic `log(2)` addend. Structural metrics exclude constants and count exactly nonzero interactions; isolated logical bits are retained.
- Individual evaluations minimize over auxiliary variables. Polynomial reductions use deterministic Rosenberg quadratization, with exhaustive product-bit checks within the configured limit and certified consistent assignments for larger cases.
- Training evaluates all representable parameter pairs of the unregularized linear model `z = w*x + b`. Exact observation-level auxiliary minimization avoids enumerating the full training QUBO. Common-interval comparisons filter previously evaluated models.
- Continuous visualization grids differ from the binary grids used to calculate errors. Numerical table cells, model parameters, and figure annotations are derived from calculations, not manually transcribed results.

This is reproduction code for the article, not a general-purpose QUBO framework. Some configuration fields (`regression_target`, `margin_class_label`, `model_parameters`) document fixed conventions. Table layouts and plot scales are paper-specific; a different experimental design may require reviewing presentation settings.

## Verification

After generating the results, run the full suite or the separate mathematical checks:

```sh
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_independent.py' -v
```

The tests compare numerical outputs with reference data and check the mathematical formulations independently. Reference data in [tests/reference/](../tests/reference/) are used only for testing. The verification includes rational least-squares calibration, scalar objective evaluation, local auxiliary minimization, and QUBO resource calculations.

The reference configuration generates 1,680 individual evaluations, 2,944 training evaluations, 67 QUBOs, nine tables, and six figures. The test suite contains 41 tests.
