# Results and data

[Back to the README](../README.md)

## Inputs and implementation

[config.json](../config.json) specifies the experimental conditions. The [regression](../data/regression.csv) and [classification](../data/classification.csv) datasets use the columns `split`, `index`, `x`, and `y`. Each contains six training and four test observations. Repeated observations retain their original indices. Test data are not used to select models.

The scientific modules are [losses.py](../src/losses.py), [encodings.py](../src/encodings.py), [qubo.py](../src/qubo.py), and [quadratization.py](../src/quadratization.py). Experiments use these modules; table and figure generators consume their outputs or evaluate the mathematical functions for continuous profiles.

## Results corresponding to the article

Table files are complete LaTeX environments. Figures are supplied as vector PDFs and 600 dpi PNGs. The figure generators are linked below. CSV inputs below are in `results/csv/` unless otherwise indicated.

| Article element | Generated output | Source of numerical values |
| --- | --- | --- |
| Table 1 — Polynomial coefficients | [LaTeX](../results/tables/table_01.tex) | `polynomial_coefficients.csv` |
| Table 2 — Fidelity | [LaTeX](../results/tables/table_02.tex) | `individual_penalty_fidelity.csv` |
| Table 3 — Approximation errors | [LaTeX](../results/tables/table_03.tex) | `individual_approximation_fidelity.csv` |
| Table 4 — Training optima and resources | [LaTeX](../results/tables/table_04.tex) | `training_complete_argmin_sets.csv`, `training_resource_profiles.csv` |
| Table 5 — Penalty sensitivity | [LaTeX](../results/tables/table_05.tex) | `training_penalty_sensitivity.csv`, `training_all_models_exact.csv` |
| Table 6 — Encoding sensitivity | [LaTeX](../results/tables/table_06.tex) | `training_common_intervals.csv` |
| Table A1 — Binary encodings | [LaTeX](../results/tables/table_A1.tex) | `config.json` |
| Table B2 — Datasets | [LaTeX](../results/tables/table_B2.tex) | `data/*.csv` |
| Table B3 — Coefficient ranges | [LaTeX](../results/tables/table_B3.tex) | `individual_resources.csv` |
| [Figure 1 — Loss functions](../figures/figure_01.py) | [PDF](../results/figures/figure_loss_functions_overview_4x2_compact.pdf) · [PNG](../results/figures/figure_loss_functions_overview_4x2_compact.png) | Loss functions and generated polynomial coefficients |
| [Figure 3 — Squared-hinge fidelity](../figures/figure_03.py) | [PDF](../results/figures/figure1_squared_hinge_fidelity_K4_color.pdf) · [PNG](../results/figures/figure1_squared_hinge_fidelity_K4_color.png) | `individual_fidelity.csv` and original loss |
| [Figure 4 — Polynomial approximations](../figures/figure_04.py) | [PDF](../results/figures/figure2_polynomial_vs_zero_one_color.pdf) · [PNG](../results/figures/figure2_polynomial_vs_zero_one_color.png) | Generated coefficients and 0–1 loss |
| [Figure 5 — Logical resources](../figures/figure_05.py) | [PDF](../results/figures/figure_logical_resource_trends_K456.pdf) · [PNG](../results/figures/figure_logical_resource_trends_K456.png) | `individual_resources.csv` |
| [Figure 6 — Coefficient dynamic range](../figures/figure_06.py) | [PDF](../results/figures/figure_dynamic_range_coefficients.pdf) · [PNG](../results/figures/figure_dynamic_range_coefficients.png) | `individual_resources.csv` |
| [Figure 7 — Training models](../figures/figure_07.py) | [PDF](../results/figures/training_models.pdf) · [PNG](../results/figures/training_models.png) | Original datasets and `training_complete_argmin_sets.csv` |

The [pointwise individual results](../results/csv/individual_fidelity.csv) distinguish original losses, encoded references, minimized QUBO energies, and both types of errors. The [training results](../results/csv/training_all_models_exact.csv) record every evaluated parameter pair and its direct and QUBO risks. The [complete minimizing sets](../results/csv/training_complete_argmin_sets.csv) retain all ties. Additional files in [results/csv/](../results/csv/) contain objective summaries, minimizers on common intervals, and supplementary train/test diagnostics for the lexicographically smallest direct minimizer.

Exact coefficient exports are available for the [individual QUBOs](../results/qubo/individual_qubo_coefficients_exact.json) and [training QUBOs](../results/qubo/training_qubo_coefficients_exact.json).
