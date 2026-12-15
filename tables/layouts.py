"""Article table layouts and captions (no computed table cells)."""

HEADERS = [
    r"""\begin{table}[htbp]
\centering
\caption{Coefficients $\alpha_k$ and $\beta_k$ of the cubic and sixth-degree polynomials defined in Eq.~\eqref{eq:polynomial-losses}, obtained by least-squares calibration against the 0--1 loss. The leading coefficient of the sixth-degree polynomial is fixed at $\omega=0.01$. Coefficients are rounded to six decimal places for presentation only; QUBO calculations use the calibrated coefficients stored with 12 decimal places.}
\label{tab:polynomial-coefficients}
\small
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}crr@{}}
\toprule
$k$ & Cubic loss ($\alpha_k$) & Sixth-degree loss ($\beta_k$) \\
\midrule
""",
    r"""\begin{table}[t]
\centering
\caption{Maximum absolute fidelity error $\varepsilon_\ell^{\max}$ for the MSE, MAE, hinge, and squared-hinge QUBOs at binary precisions $K=4,5,6$. The constraint penalties $M=1,10,100$ apply to MAE, hinge, and squared-hinge.}
\label{tab:individual-loss-fidelity}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lllll@{}}
\toprule
Loss & $K$ & $M=1$ & $M=10$ & $M=100$ \\
\midrule
""",
    r"""\begin{table*}[t]
\centering
\caption{Maximum absolute fidelity error $\varepsilon_\ell^{\max}$ with respect to the encoded reference objectives and maximum absolute error $\Delta_\ell^{\max}(K)$ relative to the original losses for binary precisions $K=4,5,6$. RMSE is additionally reported for the polynomial approximations to the 0--1 loss.}
\label{tab:loss-approximation-fidelity}
\small
\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}lllll@{}}
\toprule
Loss & $K$ & \shortstack[l]{Fidelity error\\$\varepsilon_\ell^{\max}$} & \shortstack[l]{Approx. error\\$\Delta_\ell^{\max}(K)$} & RMSE \\
\midrule
""",
    r"""\begin{table*}[t]
\centering
\caption{Empirical optima, logical resources, and coefficient dynamic ranges of the training QUBOs, using $M=100$ for MAE, hinge, and squared-hinge. Empirical optima and coefficient measures ($B_Q$ and $R_Q$) correspond to the original encoding with three bits per parameter. Logical bit counts, quadratic interactions, and graph densities are reported for encodings with three and four bits per parameter and lower bound $-1$. Logical bits are given as parameter$+$auxiliary counts, and graph density is $\rho=|E_G|/\binom{|V_G|}{2}$.}
\label{tab:training-baseline-resources}
\small
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.5}
\begin{tabular}{@{}lccccrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{3-bit optimum}
 & \multicolumn{2}{c}{Logical bits}
 & \multicolumn{2}{c}{Interactions}
 & \multicolumn{2}{c}{Density $\rho$}
 & \multicolumn{2}{c}{3-bit coefficients} \\
\cmidrule(lr){2-3}
\cmidrule(lr){4-5}
\cmidrule(lr){6-7}
\cmidrule(lr){8-9}
\cmidrule(lr){10-11}
Loss & $\min J$ & $(w^*,b^*)$
 & 3-bit & 4-bit
 & 3-bit & 4-bit
 & 3-bit & 4-bit
 & $B_Q$ & $R_Q$ \\
\midrule
""",
    r"""\begin{table*}[t]
\centering
\caption{Penalty sensitivity of the training QUBOs under the original three-bit encoding. The maximum absolute objective error is evaluated over all @BASELINE_MODELS@ parameter configurations. The signed gap is $\Delta^\ast=E_Q^\ast-J^\ast$, where $E_Q^\ast$ and $J^\ast$ are the minimum QUBO energy after minimization over auxiliary variables and the minimum direct empirical risk, respectively. The unique QUBO minimizing pair is $(w_Q^\ast,b_Q^\ast)$, and $J(w_Q^\ast,b_Q^\ast)$ is its direct empirical risk. The direct optima are given in Table~\ref{tab:training-baseline-resources}. Checkmarks and crosses indicate whether the complete minimizing sets agree. MSE requires no constraint penalty.}
\label{tab:training-penalty-sensitivity}
\small
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.35}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Loss & $M$ &
\shortstack{Max. abs.\\error} &
\shortstack{Min. gap\\$\Delta^\ast$} &
\shortstack{QUBO optimum\\$(w_Q^\ast,b_Q^\ast)$} &
\shortstack{Direct risk at\\QUBO optimum\\$J(w_Q^\ast,b_Q^\ast)$} &
\shortstack{Complete argmin\\preserved?} \\
\midrule
""",
    r"""\begin{table*}[t]
\centering
\caption{Minimum empirical risk and number of optimal models under changes in binary precision and parameter intervals. Each common interval contains @COARSE_MODELS@ models with three bits per parameter (step $@COARSE_STEP@$) and @FINE_MODELS@ models with four bits per parameter (step $@FINE_STEP@$), with the coarser grid nested in the finer grid. The four-bit models are selected from previously verified QUBO evaluations without constructing new constrained QUBOs. Boldface indicates a strict decrease in minimum risk under refinement. Native encoding intervals are defined in Appendix~\ref{app:learning-data-encodings}.}
\label{tab:training-encoding-sensitivity}
\small
\setlength{\tabcolsep}{4.5pt}
\renewcommand{\arraystretch}{1.3}
\begin{tabular}{@{}llcccc@{}}
\toprule
& & \multicolumn{2}{c}{Minimum $J$} &
\multicolumn{2}{c}{Optimal models} \\
\cmidrule(lr){3-4}
\cmidrule(lr){5-6}
Loss & \shortstack[l]{Common\\interval} & 3-bit & 4-bit & 3-bit & 4-bit \\
\midrule
""",
    r"""\begin{table}[htbp]
\centering
\caption{Parameters of the affine binary encodings used to evaluate individual loss functions: offset $x_0$, signed discretization step $s_x$, and encoding domain. All quantities use $K\in\{4,5,6\}$ bits, except for the single-bit hinge variable.}
\label{tab:loss-encoding-parameters}
\small
\begin{tabular}{llll}
\toprule
Quantity & $x_0$ & $s_x$ & Domain \\
\midrule
""",
    r"""\begin{table*}[t]
\centering
\caption{Datasets used in the linear regression and binary classification experiments. Each dataset contains @TRAIN_COUNT@ training and @TEST_COUNT@ test observations $(x,y)$, where $x$ is the input and $y$ is the regression target or binary class label.}
\label{tab:learning-datasets}
\small
\begin{tabular}{llll}
\toprule
Set & Index & Regression $(x,y)$ & Classification $(x,y)$ \\
\midrule
""",
    r"""\begin{table*}[t]
\centering
\caption{Minimum and maximum absolute nonzero QUBO coefficients (Min./Max.) and quadratization penalties $\lambda_R$ for each evaluated configuration.}
\label{tab:loss-qubo-coefficient-ranges}
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{@{}lllll@{}}
\toprule
Loss & Setting &
\shortstack[l]{$K=4$\\Min./Max.} &
\shortstack[l]{$K=5$\\Min./Max.} &
\shortstack[l]{$K=6$\\Min./Max.} \\
\midrule
""",
]
