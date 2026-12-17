# Predict survival from a tumour's mutations, in any cancer

When a tumour is sequenced in the clinic, what comes back is a list of mutated genes from a fixed
panel, not the whole genome. MSK-IMPACT published that list for about ten thousand tumours of 58
cancer types, with how long each patient lived afterwards. The question is how much of the outcome is
written in the panel: which mutated genes shorten survival, beyond what the cancer type already says.

**Task.** Train on 6,060 patients whose tumour was sequenced on a 410-gene panel, rank 1,514 others
by risk of dying. The score is the share of pairs of patients the model puts in the right order.

**Kind.** Beat: beat the best score on the board.

**Data.** [MSK-IMPACT 2017](https://www.cbioportal.org/study/summary?id=msk_impact_2017), open on
cBioPortal. [Cureboard page](https://cureboard.org/datasets/msk-impact-clinical-sequencing-cohort-nat-med-2017-targeted-sequencing-of-10-945). Please cite Zehir et al., Nature Medicine 2017; cBioPortal (Cerami et al. 2012, Gao et
al. 2013).

`python problems/mutation-survival/prepare.py data/mutation-survival` downloads the data from its
official source and builds the arrays the scorer uses: mutations per gene, the ones that stop the
protein, the copy number call per gene, the tumour mutational burden, the cancer type, the sex, the
smoking history, and whether the piece sequenced was the primary tumour or a metastasis.

**Metric.** Concordance index on the test patients, higher is better.

**What to write.** `solution.py` with one function. It returns one risk score per patient.

```python
def predict(X_train, y_train, X_test, features):
    # X_*: patients x columns, "clinical:...", then "mut:<gene>", "trunc:<gene>", "cna:<gene>"
    # y_train: patients x 2: months followed since the sample, 1 died or 0 alive at last news
    return risk  # one per patient, higher = shorter survival
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py mutation-survival <your-github-handle>-<short-name>`.

**Going further.** The follow-up starts at the day the sample was taken, not at diagnosis, and a
sample is often taken when the disease moves: the cancer type and the primary-or-metastasis column
carry a lot of the signal by themselves. Fit those alone first, then ask what the genes add. The age
of the patients is not published, so nobody here has it.
