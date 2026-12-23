# Can Causal Deep Neural Networks Replace a Research Design? An RCT vs. RDD Test

Minghan Chiang · December 2021, revised December 2026

## 1. Question

Farrell, Liang and Misra (2021) show how deep neural networks can estimate average treatment effects without assuming a functional form. Their application uses a very large randomized dataset. This exercise asks two questions about the more common research setting, where samples are small and identification may come from a design rather than from randomization:

1. Does the causal DNN still recover the treatment effect in a small randomized experiment?
2. Can it recover a treatment effect identified by a regression discontinuity if it is given the data but not the design? And if the design is handed to it, does it then recover the effect?

The estimator is the [`causal_nets`](https://github.com/PopovicMilica/causal_nets) implementation. It fits the outcome and treatment-effect functions with a neural network and averages the doubly robust scores ψ₁ − ψ₀ to get the ATE. Its identifying assumptions are **unconfoundedness** (treatment is as good as random given X) and **overlap** (every x has a positive probability of both treatment and control).

## 2. Designs and data

**RCT.** Duflo, Dupas and Kremer (2011) randomly assigned 121 Kenyan primary schools to tracking (grouping first graders by prior achievement). Outcome: standardized total test score, short term and long term. Controls: girl, baseline percentile, age, contract teacher (their Table 2, column 2). Both assumptions hold by design.

**Fuzzy RDD.** Hinnerich and Pettersson-Lidbom (2014) study Swedish local governments in 1919–1938. Above a population of 1,500 a local government had to use representative democracy; below it, it could choose direct democracy (town meetings). The instrument is Z = 1[population in t−1 < 1,500]; the treatment D is direct democracy; the outcome is log welfare spending per capita. Compliance is one-sided, so the IV estimate is a treatment-on-the-treated effect at the cutoff. Their headline estimate (Table III, bandwidth 20, with 22 pre-treatment covariates and year fixed effects) is **−0.574**, with a first stage of 0.161.

Choosing direct democracy is not random, and Z is a deterministic function of the running variable W (population minus 1,500). So unconfoundedness fails for D, and overlap fails for Z whenever W is among the controls.

## 3. Estimators

All causal-DNN fits use the eight network specifications below, standardized inputs, a fixed seed, and an 80/20 train/validation split (stratified on treatment in the RDD).

| Model | Hidden layers | Optimizer |
|---|---|---|
| M1 | [60, 30] | Adam |
| M2 | [30, 30, 30] | Adam |
| M3 | [60, 30, 30] | Adam |
| M4 | [100, 100] | Adam |
| M5 | [30, 30] | Adam |
| M6 | [40, 20] | Adam |
| M7 | [60, 30] | RMSprop |
| M8 | [60, 30] | Gradient descent |

`causal_nets` by default (`estimate_ps=False`) uses a constant propensity score, the sample share treated, which amounts to assuming random assignment. `ps=True` estimates the propensity score with a second network.

For the RDD, two families of models are compared:

- **No RD structure (full sample).** Treat direct democracy as unconfounded given the controls (the cutoff indicator, W, W × Z, the 22 covariates and year dummies): OLS, the causal DNN for all eight specifications, the causal DNN with `ps=True`, and the causal DNN with unstandardized inputs.
- **RD structure (window of ±20 around the cutoff, ±60 as a robustness check).**
  - (a) 2SLS with W and W × Z as controls: the paper's local linear estimator.
  - (b) 2SLS without W: treats Z as randomly assigned inside the window (local randomization).
  - (c) DNN Wald without W: causal DNN for Z → Y divided by causal DNN for Z → D, same controls as (b). Here both of the estimator's assumptions hold under local randomization.
  - (c′) DNN Wald with W: same as (c) but given the same information as (a). Overlap fails by construction.

**Inference.** Standard errors are clustered as in each paper: by school (RCT), and two-way by local government and running variable (RDD). For the causal DNN they are computed from the clustered variance of the doubly robust scores. For the DNN Wald estimate they come from the delta method, with the Anderson–Rubin confidence set as a check that stays valid if the first stage is weak. The 2021 version used iid standard errors; they are reported alongside for comparison.

## 4. Results

### 4.1 RCT: the causal DNN recovers the experimental estimate

![RCT results](docs/figures/rct_forest.png)

Short term:

<!-- table:rct_short_term -->
| Model | Hidden layers | Optimizer | Estimate | 95% CI | SE | SE (iid, as in 2021) |
|---|---|---|---|---|---|---|
| OLS |  |  | 0.175 | [0.025, 0.325] | 0.077 | — |
| M1 | [60, 30] | Adam | 0.175 | [0.027, 0.323] | 0.076 | 0.024 |
| M2 | [30, 30, 30] | Adam | 0.174 | [0.026, 0.322] | 0.076 | 0.024 |
| M3 | [60, 30, 30] | Adam | 0.172 | [0.024, 0.320] | 0.076 | 0.024 |
| M4 | [100, 100] | Adam | 0.172 | [0.024, 0.321] | 0.076 | 0.024 |
| M5 | [30, 30] | Adam | 0.171 | [0.022, 0.320] | 0.076 | 0.024 |
| M6 | [40, 20] | Adam | 0.174 | [0.026, 0.322] | 0.076 | 0.024 |
| M7 | [60, 30] | RMSprop | 0.176 | [0.028, 0.324] | 0.076 | 0.024 |
| M8 | [60, 30] | GradientDescent | 0.173 | [0.025, 0.322] | 0.076 | 0.024 |
<!-- /table -->

Long term:

<!-- table:rct_long_term -->
| Model | Hidden layers | Optimizer | Estimate | 95% CI | SE | SE (iid, as in 2021) |
|---|---|---|---|---|---|---|
| OLS |  |  | 0.178 | [0.037, 0.319] | 0.072 | — |
| M1 | [60, 30] | Adam | 0.174 | [0.034, 0.314] | 0.071 | 0.025 |
| M2 | [30, 30, 30] | Adam | 0.173 | [0.034, 0.313] | 0.071 | 0.025 |
| M3 | [60, 30, 30] | Adam | 0.173 | [0.034, 0.313] | 0.071 | 0.025 |
| M4 | [100, 100] | Adam | 0.175 | [0.035, 0.314] | 0.071 | 0.025 |
| M5 | [30, 30] | Adam | 0.174 | [0.034, 0.314] | 0.071 | 0.025 |
| M6 | [40, 20] | Adam | 0.175 | [0.035, 0.315] | 0.071 | 0.025 |
| M7 | [60, 30] | RMSprop | 0.175 | [0.035, 0.315] | 0.071 | 0.025 |
| M8 | [60, 30] | GradientDescent | 0.174 | [0.034, 0.313] | 0.071 | 0.025 |
<!-- /table -->

Every specification lands within 0.005 of OLS in both periods. Clustered standard errors are about three times the iid ones, so the 2021 confidence intervals were too narrow, although every effect is still significant.

### 4.2 RDD without the design: precise and wrong

![RDD results](docs/figures/rdd_comparison.png)

Direct democracy → log welfare spending, full sample:

<!-- table:rdd_direct_democracy_on_spending -->
| Model | Hidden layers | Optimizer | Estimate | 95% CI | SE | SE (iid, as in 2021) |
|---|---|---|---|---|---|---|
| OLS |  |  | -0.058 | [-0.108, -0.007] | 0.026 | — |
| M1 | [60, 30] | Adam | -0.094 | [-0.116, -0.073] | 0.011 | 0.004 |
| M2 | [30, 30, 30] | Adam | -0.081 | [-0.103, -0.059] | 0.011 | 0.004 |
| M3 | [60, 30, 30] | Adam | -0.065 | [-0.087, -0.043] | 0.011 | 0.004 |
| M4 | [100, 100] | Adam | -0.103 | [-0.124, -0.082] | 0.011 | 0.004 |
| M5 | [30, 30] | Adam | -0.161 | [-0.183, -0.139] | 0.011 | 0.004 |
| M6 | [40, 20] | Adam | -0.070 | [-0.092, -0.048] | 0.011 | 0.004 |
| M7 | [60, 30] | RMSprop | -0.087 | [-0.109, -0.065] | 0.011 | 0.004 |
| M8 | [60, 30] | GradientDescent | -0.075 | [-0.100, -0.050] | 0.013 | 0.005 |
| ps=True | [60, 30] | Adam | -0.113 | [-0.181, -0.046] | 0.034 | 0.017 |
| unstandardized | [60, 30] | Adam | 129.800 | [91.823, 167.776] | 19.376 | 4.317 |
<!-- /table -->

With standardized inputs, all eight specifications fall between −0.161 and −0.065 (about −15% to −6%), against −0.058 for OLS and −0.574 (about −44%) for the paper's IV. In this specification every interval excludes −0.574: without the cutoff, both the linear and the DNN estimators pick up a selection-biased comparison. Estimating the propensity score (`ps=True`) does not change this, because the selection runs through unobservables.

The DNN estimates are not interchangeable with OLS or with each other, however. Only three of the eight intervals (M3, M6, M8) contain the OLS estimate, M5 (−0.161) excludes the whole OLS interval, and 7 of the 28 pairs of specifications have non-overlapping intervals. Changing the architecture moves the estimate by more than its own confidence interval allows: the intervals capture sampling uncertainty but not the uncertainty from choosing a network.

The full-sample "first stage" (cutoff → direct democracy) shows the overlap problem directly. Because Z is fixed by W, the network has to extrapolate, and the estimate depends on the architecture: specifications range from 0.453 to 0.804, and 19 of the 28 pairs of specifications have non-overlapping confidence intervals.

<!-- table:rdd_first_stage -->
| Model | Hidden layers | Optimizer | Estimate | 95% CI | SE | SE (iid, as in 2021) |
|---|---|---|---|---|---|---|
| OLS |  |  | 0.652 | [0.612, 0.692] | 0.020 | — |
| M1 | [60, 30] | Adam | 0.623 | [0.586, 0.659] | 0.019 | 0.004 |
| M2 | [30, 30, 30] | Adam | 0.567 | [0.539, 0.596] | 0.015 | 0.003 |
| M3 | [60, 30, 30] | Adam | 0.602 | [0.580, 0.625] | 0.012 | 0.003 |
| M4 | [100, 100] | Adam | 0.760 | [0.737, 0.784] | 0.012 | 0.003 |
| M5 | [30, 30] | Adam | 0.804 | [0.779, 0.829] | 0.013 | 0.003 |
| M6 | [40, 20] | Adam | 0.453 | [0.416, 0.489] | 0.018 | 0.004 |
| M7 | [60, 30] | RMSprop | 0.558 | [0.527, 0.589] | 0.016 | 0.003 |
| M8 | [60, 30] | GradientDescent | 0.765 | [0.749, 0.782] | 0.008 | 0.002 |
| ps=True | [60, 30] | Adam | 0.585 | [0.505, 0.665] | 0.041 | 0.036 |
| unstandardized | [60, 30] | Adam | -60.057 | [-74.150, -45.965] | 7.190 | 1.600 |
<!-- /table -->

Without standardized inputs the estimates explode (−60.1 for the first stage, +129.8 for spending). The implausible magnitudes in the 2021 version of this report came mostly from this scaling issue, not from the identification problem.

### 4.3 RDD with the design: only the paper's specification recovers the effect

<!-- table:rdd_with_structure -->
| Model | Window | Estimate | 95% CI | Anderson-Rubin 95% set | Reduced form | First stage | First-stage t |
|---|---|---|---|---|---|---|---|
| a: 2SLS with running variable | ±20 | -0.574 | [-1.024, -0.123] | — | -0.092 | 0.161 | 4.2 |
| b: 2SLS without running variable | ±20 | -0.382 | [-0.599, -0.165] | — | -0.080 | 0.209 | 5.8 |
| c: DNN Wald without running variable | ±20 | -0.080 | [-0.320, 0.159] | [-0.346, 0.146] | -0.017 | 0.210 | 9.1 |
| c': DNN Wald with running variable | ±20 | 1.703 | [0.956, 2.450] | [1.167, 3.102] | 0.195 | 0.114 | 3.9 |
| a: 2SLS with running variable | ±60 | -0.604 | [-1.008, -0.199] | — | -0.101 | 0.167 | 4.4 |
| b: 2SLS without running variable | ±60 | -0.226 | [-0.374, -0.078] | — | -0.062 | 0.274 | 9.3 |
| c: DNN Wald without running variable | ±60 | -0.143 | [-0.271, -0.016] | [-0.278, -0.019] | -0.039 | 0.271 | 12.0 |
| c': DNN Wald with running variable | ±60 | 0.338 | [0.103, 0.572] | [0.105, 0.590] | 0.066 | 0.196 | 8.0 |
<!-- /table -->

- **(a) reproduces the paper exactly** (−0.574, standard error 0.230; −0.604 at ±60), which validates the data and code.
- **(c′) fails.** Given the same information as (a), the DNN Wald estimate is +1.703 at ±20, with the wrong sign. RD identifies the effect from the limit at the cutoff, using functional form to extrapolate only to the boundary. The DNN averages μ₁(x) − μ₀(x) over the whole window, so for every unit it must extrapolate to the side of the cutoff where it has no data. Overlap is not a technicality here: it is exactly what an RD design does without.
- **(c) is closer but attenuated.** With W left out, both assumptions hold, and the DNN first stage matches the linear one (0.210 vs. 0.209). The DNN reduced form, however, is much smaller (−0.017 vs. −0.080), so the Wald estimate is −0.080 against −0.382 for (b). The confidence intervals of (b) and (c) still overlap in both windows, so the gap is suggestive rather than conclusive.
- **(a) vs. (b):** dropping W moves the linear estimate from −0.574 to −0.382 (±20) and to −0.226 (±60), so outcomes trend in W within the window. Local randomization is a stronger assumption than continuity here, and it costs something even for the linear estimator.

Why the DNN reduced form shrinks is not established here. One hypothesis, untested: with 520 observations, 104 of them held out for early stopping, a reduced-form effect of about 15% of the outcome's standard deviation in the window is hard for the network to separate from noise, and early stopping favors a flatter fit.

Other specifications from the 2021 version (no covariates). Without the cutoff as an instrument, the estimates depend heavily on the controls and the sample: OLS ranges from −0.058 (full sample, all covariates) to −0.506 (±20 window, only Z and W), and the last one happens to land close to −0.574 although nothing in that specification identifies the effect.

<!-- table:rdd_other_specs -->
| Specification | Model | Estimate | 95% CI |
|---|---|---|---|
| fewer controls | OLS | -0.350 | [-0.410, -0.291] |
| fewer controls | DNN [60, 30] · Adam | -0.377 | [-0.413, -0.341] |
| around cutoff (|zeropop| <= 20) | OLS | -0.506 | [-0.738, -0.273] |
| around cutoff (|zeropop| <= 20) | DNN [60, 30] · Adam | -0.319 | [-0.550, -0.087] |
<!-- /table -->

## 5. Conclusions

1. **When the design identifies the effect, the causal DNN works.** In the RCT, network architecture and optimizer make no practical difference.
2. **The causal DNN cannot discover identification that is not in its assumptions.** Given observational data with a discontinuity in it, its estimates are not reliable: in the main specification it is as biased as OLS, its point estimate depends on the network architecture and on the choice of controls, and its tight confidence intervals give no warning of any of this.
3. **Its assumptions are incompatible with an RD design.** Handing it the running variable violates overlap and produces the wrong sign. Removing the running variable satisfies its assumptions but relies on local randomization, and in this small window the estimate is still far from the linear benchmark.
4. **Practical checks matter as much as the estimator.** Unscaled inputs alone produced estimates off by orders of magnitude, and iid standard errors understated uncertainty about threefold.

## 6. Changes from the 2021 version

- Fixed the random seed (results are now reproducible) and standardized the network inputs.
- Short-term RCT outcome changed from the literacy score to the total score, the outcome behind the OLS benchmark it was compared with.
- Fixed a missing CI assignment that made Table 3, model 1 report the previous model's interval.
- Standard errors are now clustered as in the original papers.
- The RDD section adds the OLS benchmark, `ps=True`, and the four estimators that use the cutoff, (a), (b), (c) and (c′). The 2021 "fuzzy RDD" step was not an IV estimate: it treated direct democracy as unconfounded.

## References

- Duflo, E., Dupas, P., & Kremer, M. (2011). Peer Effects, Teacher Incentives, and the Impact of Tracking: Evidence from a Randomized Evaluation in Kenya. *American Economic Review*, 101(5), 1739–1774.
- Farrell, M. H., Liang, T., & Misra, S. (2021). Deep Neural Networks for Estimation and Inference. *Econometrica*, 89(1), 181–213.
- Hinnerich, B. T., & Pettersson-Lidbom, P. (2014). Democracy, Redistribution, and Political Participation: Evidence from Sweden 1919–1938. *Econometrica*, 82(3), 961–993.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust Inference with Multiway Clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249.
- Cattaneo, M. D., Frandsen, B. R., & Titiunik, R. (2015). Randomization Inference in the Regression Discontinuity Design. *Journal of Causal Inference*, 3(1), 1–24.
