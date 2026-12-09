# Read a person's age from their blood DNA methylation

Some places on our DNA gain or lose a chemical tag (a methyl group) as we age, steadily enough that
a model can read a person's age from a blood sample. These models are called epigenetic clocks.
When a clock says someone is older than they are, it may be a sign of faster ageing: that is why
the error of a clock on people it has never seen matters.

**Task.** Train on 525 people, predict the age of the 131 others.

**Data.** [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279), the Hannum
cohort: whole blood of 656 adults aged 19 to 101, Illumina 450k array, 473,034 CpG sites per
person. Open on NCBI GEO. [Cureboard page](https://cureboard.org/datasets/hannum-blood-methylation-cohort-gse40279-450k-dna-methylation-profiles-from-656),
with the findings published on these data.

**Split.** `split.csv`, frozen: people sorted by age, one in five drawn for the test set with a
fixed seed, so both sets cover the whole age range.

**Metric.** Mean absolute error of the predicted age, in years, on the test set. Lower is better.
RMSE and Pearson r are shown too.

**What to write.** `solution.py` with:

```python
def predict(X_train, y_train, X_test, probes):
    """X_*: float32 arrays, people x 473,034 CpGs, beta values in [0, 1], NaN when missing.
    y_train: ages in years. probes: list of CpG ids (column names).
    Return one predicted age per row of X_test."""
```

**Baseline.** `submissions/cureboard-baseline`: elastic net on the 20,000 CpGs most correlated
with age. Its `NOTES.md` lists ideas nobody has tried yet.

**Going further.** Other open blood methylation cohorts on Cureboard (GSE55763, GSE50660,
GSE87571) are natural next problems: does a clock trained here hold on people measured elsewhere?
