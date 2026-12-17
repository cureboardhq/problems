# Predict five-year death in people measured years later

A model trained on one era of a survey is scored on the next: other people, examined years later, with
laboratory methods, machines and reference ranges that moved in between. Nothing about the task
changes, only the sample and the measurement. This is the honest test of a risk score built on
routine measurements, and the reason many published scores shrink when somebody else runs them.

**Task.** Train on the 16,517 adults examined in 2005-2010, predict five-year death in the 10,849
adults examined in 2011-2014.

**Kind.** Transfer: take a method that works on one dataset to another.

**Data.** [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) with the
[NCHS linked mortality public-use files](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm),
the 2019 release. [Cureboard page of the mortality files](https://cureboard.org/datasets/nhanes-public-use-linked-mortality-files-death-status-and-cause-through-2019). Columns are built exactly as in
[mortality-5y](https://cureboard.org/problems/mortality-5y), so a model written for one runs on the
other. Please cite NCHS.

`python problems/mortality-5y-transfer/prepare.py data/mortality-5y-transfer` downloads the data from
its official source and builds the arrays the scorer uses.

**Metric.** Area under the ROC curve on the 2011-2014 adults, higher is better.

**What to write.** `solution.py` with one function. It returns one score per adult.

```python
def predict(X_train, y_train, X_test, features):
    # X_train: the 2005-2010 cycles, X_test: the 2011-2014 cycles
    # X_*: adults x columns, NaN when a measurement is missing; features names them
    # y_train: 1 died within five years of the examination, 0 alive at five years
    return scores  # one per adult, higher = more likely to have died
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py mortality-5y-transfer <your-github-handle>-<short-name>`.

**Going further.** Compare your score here with the same method on mortality-5y, where training and
test people come from the same years: the gap is what the change of era costs. Anything that compares
a laboratory value with a threshold learned on the old cycles is exposed to that drift; a model built
on ranks inside each cycle, or on ratios between values, holds better.
