# Datasets

Six public tabular benchmarks, as preprocessed copies (one CSV per dataset). `code/data.py`
loads each file, codes the protected attributes (1 = privileged) and makes the stratified
70/30 split (seed = split number).

| File | Dataset | Original source | Licence of the original |
|---|---|---|---|
| `adult-clean.csv` | Adult (Census Income) | UCI Machine Learning Repository | CC BY 4.0 |
| `GermanData.csv` | Statlog (German Credit) | UCI Machine Learning Repository | CC BY 4.0 |
| `bank.csv` | Bank Marketing | UCI Machine Learning Repository | CC BY 4.0 |
| `default_of_credit_card_clients.csv` | Default of Credit Card Clients | UCI Machine Learning Repository | CC BY 4.0 |
| `compas-scores-two-years_clean.csv` | COMPAS recidivism | ProPublica, COMPAS analysis | see ProPublica's terms |
| `law_school_clean.csv` | LSAC National Longitudinal Bar Passage Study | as distributed in fairness benchmarks | see the original study's terms |

The German, Bank and Default copies come from the Fair-SMOTE replication package
(Apache-2.0). The Adult, COMPAS and Law School copies come from an earlier benchmark
project; their row counts match the usual preprocessing (45,222; 5,278; 20,798 rows).
