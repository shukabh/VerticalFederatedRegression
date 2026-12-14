# One release or two: the noise ratio sigma_2 / sigma_1 (2026-12-14)

`ratio_proposition.md`: when one-release SSP is more accurate than the two-stage protocol, as a function of the public
ratio rho = sigma_2 / sigma_1. Rigorous: the threshold comparison (crossing rho*_gamma = q / (s(a+q) - a), 1.766 at
p = 11), monotonicity of the downward bias of lambda_min in the noise scale, the ordering of the mean selected ridges
(one release smaller for every G below rho = 1/s = 1.155, larger above rho*_gamma) and a concentration bound;
ridge off, the one-release mechanism error is s^2 = 0.75 times smaller. First order: the ridge-on risk comparison.
Numerical check on the 29 datasets (fold 0, eps = 1): the first-order sign matches all 12 significant verdicts,
Spearman 0.94. The PoPETs paper states these results as Appendix E, Section S12. Scripts: `setup_info.py`,
`per_dataset.py`, `brackets.py`, `table.py` (run from a scratch directory; paths may need adjusting).
