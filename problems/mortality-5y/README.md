# Predict who dies within five years, from an ordinary check-up

Every two years the United States examines a fresh sample of the country: a questionnaire, a physical
examination, a standard blood panel. The health statistics office then links those people to the
national death index. So for tens of thousands of adults we know what a routine check-up measured,
and whether they were alive five years later. This is the plain version of the question the ageing
clocks try to answer: how much of a person's near future is readable in the ordinary numbers?

**Task.** Train on 21,893 adults measured between 2005 and 2014, predict which of 5,473 others had
died within five years of their examination.

**Kind.** Beat: beat the best score on the board.

**Data.** [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) with the
[NCHS linked mortality public-use files](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm),
the 2019 release. [Cureboard page of the mortality files](https://cureboard.org/datasets/nhanes-public-use-linked-mortality-files-death-status-and-cause-through-2019). Nothing about the cause of death is given. Please cite NCHS.

`python problems/mortality-5y/prepare.py data/mortality-5y` downloads the data from its official
source and builds the arrays the scorer uses: age, sex, income, education, body measures, blood
pressure, smoking, race and ethnicity, then the whole standard laboratory panel of the survey,
biochemistry and blood count, as measured in every cycle.

**Metric.** Area under the ROC curve on the test adults, higher is better.

**What to write.** `solution.py` with one function. It returns one score per adult.

```python
def predict(X_train, y_train, X_test, features):
    # X_*: adults x columns, NaN when a measurement is missing; features names them
    # y_train: 1 died within five years of the examination, 0 alive at five years
    return scores  # one per adult, higher = more likely to have died
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py mortality-5y <your-github-handle>-<short-name>`.

**Going further.** Age alone is a strong predictor: report what it scores on its own, and read every
other number as what it adds to age. The survey carries sampling weights, which the arrays do not, so
a score here is for this sample and not for the country. About one adult in twenty dies within the
five years, so look at the top of the ranking, not only at the area under the curve.
