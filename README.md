# Can Causal Deep Neural Networks Replace a Research Design?

Causal deep neural networks ([Farrell, Liang & Misra, 2021](https://doi.org/10.3982/ECTA16901)) estimate treatment effects without assuming a functional form, but they still rely on unconfoundedness and overlap. This project tests what that means in practice by re-estimating two published studies with the [`causal_nets`](https://github.com/PopovicMilica/causal_nets) estimator:

| Design | Study | What it tests |
|---|---|---|
| Randomized controlled trial | Duflo, Dupas & Kremer (2011), school tracking in Kenya | Small sample, assumptions hold by design |
| Fuzzy regression discontinuity | Hinnerich & Pettersson-Lidbom (2014), direct vs. representative democracy in Sweden | Treatment is chosen by local governments below the cutoff; the instrument is a deterministic function of the running variable |

## Key findings

- **RCT:** all 8 network architecture / optimizer combinations land within 0.005 of the OLS estimate (0.175 short term, 0.178 long term).
- **RDD without the design:** in the main specification, OLS (−0.058) and every causal DNN specification (−0.065 to −0.161, depending on the architecture) exclude the paper's IV estimate of −0.574. Without the cutoff, the estimates also shift a lot with the choice of controls and sample, so they are not a reliable guide.
- **RDD with the design:** the paper's specification (2SLS controlling for the running variable) reproduces its estimate exactly. The DNN version of the same Wald estimator gets the wrong sign (+1.70) when given the running variable, because RD identification works precisely where overlap fails. Without the running variable it is attenuated (−0.08 vs. −0.38 for the linear equivalent).
- **Takeaway:** a flexible estimator does not substitute for a research design, and it can return a precise wrong answer without any warning.

![RDD comparison](docs/figures/rdd_comparison.png)

Full write-up with all tables: **[REPORT.md](REPORT.md)**

## Reproduce

```bash
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put kenya.csv and direct.csv in data/ (see data/README.md)
python simulation.py      # about 2.5 hours on a 2-core CPU; or run parts: rct first_stage spending other_specs rd_structure
python make_report.py     # redraws the figures and refills the tables in REPORT.md from results/
```

Results are deterministic given the fixed seed and the pinned package versions.

## Repository structure

```
├── simulation.py      # all estimations; writes results/*.csv
├── make_report.py     # figures and REPORT.md tables from results/
├── REPORT.md          # write-up
├── results/           # estimates behind every number in REPORT.md
├── docs/figures/
└── data/README.md     # where to download the replication data
```
