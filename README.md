# QUBO Loss Functions for Quantum Annealing

A comparative study of machine learning loss functions represented as quadratic unconstrained binary optimization (QUBO) problems.

![Loss formulations for QUBO-based learning](docs/loss_functions_overview.png)

This repository provides the source code, data and results of a study on QUBO formulations of loss functions. It compares their mathematical fidelity, approximation errors and logical resource requirements, and examines how binary encodings and constraint penalties affect discrete training optima.

## Highlights

- Loss formulations and discrete training experiments.
- Explicit QUBO construction using exact rational coefficients.
- Reproducible numerical results, tables and figures.
- Independent mathematical checks and automated tests.
- Classical computation only; no quantum hardware or external solver required.

## Quick start

Use Python 3.13 (tested with 3.13.5). From the repository root, create and activate a virtual environment.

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

With the environment active, install the dependencies and run:

```sh
python -m pip install -r requirements.txt
python run_all.py
```

All scientific outputs are written to `results/`. The complete run also executes the verification suite. To generate outputs without tests, use `python run_all.py --skip-tests`.

## Structure

| Folder | Contents |
| --- | --- |
| [`src/`](src/) | Loss functions, binary encodings and QUBO construction |
| [`data/`](data/) | Original datasets |
| [`experiments/`](experiments/) | Numerical experiments |
| [`figures/`](figures/) and [`tables/`](tables/) | Output generators |
| [`results/`](results/) | Generated scientific results |
| [`tests/`](tests/) | Verification suite |
| [`docs/`](docs/) | Additional documentation |

## Explore the results

- [Numerical results](results/csv/)
- [Exact QUBO coefficients](results/qubo/)
- [Figures (PDF and PNG)](results/figures/)
- [LaTeX tables](results/tables/)

For details on the generated files and their sources, see the [results map](docs/results.md). For numerical conventions, individual commands and verification, see [reproducibility notes](docs/reproducibility.md).


## License

This project is released under the [MIT License](LICENSE).
