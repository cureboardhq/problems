# Make a blood age clock hold in another lab

A clock that reads age from blood DNA methylation can look excellent on people from the cohort it was
trained on, then drift on people measured by another lab, with other machines, habits and health.
This problem measures that drift: what you learn from one cohort has to work on another.

**Task.** Train on all 656 people of the Hannum cohort, predict the age of the 464 people of the
Cardiogenics cohort.

**Data.** Both open on NCBI GEO, Illumina 450k array, whole blood.
- Training: [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279), 656 adults aged 19 to 101.
- Test: [GSE50660](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE50660), 464 adults aged 38 to 67,
  never, former and current smokers.
`prepare.py` keeps the CpGs present in both, in the same order.

**Metric.** Mean absolute error of the predicted age, in years, on the 464 test people. Lower is better.

**What to write.** `solution.py`, the same function as in `methylation-age`:

```python
def predict(X_train, y_train, X_test, probes):
    """X_*: float32 arrays, people x CpGs (present in both cohorts), beta values, NaN when missing.
    y_train: ages in years. Return one predicted age per row of X_test."""
```

You may use `X_test` without its ages (normalising both cohorts together is fair). The test ages are
public at the source: code that reads them, or tuning on them, is refused at review.

**Baseline.** `submissions/cureboard-baseline`, the same recipe as `methylation-age`. Compare both
scores to see what the change of lab costs.
