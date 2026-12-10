# Predict breast cancer survival from the tumour's genes

Two tumours that look alike under the microscope can behave very differently. METABRIC measured the activity of every gene in about 2,000 breast tumours and followed the women for many years. Can the genes tell more than size, grade and lymph nodes already do? The score is the share of pairs of women the model puts in the right order.

**Task.** Train on 1,584 women with breast cancer, rank 396 others by risk of dying, from clinical data and tumour gene expression.

**Kind.** Beat: beat the best score on the board.

**Data.** [METABRIC](https://www.cbioportal.org/study/summary?id=brca_metabric), open on cBioPortal. [Cureboard page](https://cureboard.org/datasets/metabric-normalised-tumour-gene-expression-for-the-997-tumour-discovery-set). Please cite: Curtis et al., Nature 2012; Pereira et al., Nature Communications 2016; cBioPortal (Cerami et al. 2012, Gao et al. 2013).

`python problems/breast-cancer-survival/prepare.py data/breast-cancer-survival` downloads the data from its official source and
builds the arrays the scorer uses:

Download METABRIC (breast cancer, about 1,900 women followed up to 30 years; cBioPortal copy) and
build the arrays.

X_*.npy: float32, patients x (clinical columns + gene expression). Clinical columns come first, named
"clinical:<column>" in features.txt (categories are one column per value, 0 or 1); then one column per
gene ("gene:<symbol>"), the tumour's mRNA expression (Illumina microarray, log intensity). NaN when
missing. y_*.npy: float32, patients x 2: months of follow-up, and 1 if the patient died (overall
survival) or 0 if still alive at the last follow-up (censored). Split (split.csv, frozen): 20% of the
deaths and 20% of the others drawn once.

**Metric.** Concordance index on the test set, higher is better. 

**What to write.** `solution.py` with one function. It returns one risk score per row of `X_test`, higher = shorter survival.

```python
def predict(X_train, y_train, X_test, features):
    # X_*: patients x (clinical columns, then one column per gene), NaN when missing
    # features: names, "clinical:..." then "gene:<symbol>"
    # y_train: patients x 2: months followed, 1 died or 0 alive at last news
    return risk  # one per patient, higher = shorter survival
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py breast-cancer-survival <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Clinical columns alone already rank well. The question worth a paper: how much do the genes add on top?
