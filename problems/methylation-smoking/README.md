# Tell from a blood sample who has smoked

Tobacco leaves marks on DNA in blood cells, and some stay for years after the last cigarette. A test that reads them would measure exposure better than a questionnaire, where people forget or round down. Former smokers are the hard part: their marks fade, and they count as smokers here.

**Task.** Train on 371 people, tell which of 93 others smoke or used to, from their blood DNA methylation.

**Kind.** Beat: beat the best score on the board.

**Data.** [Cardiogenics cohort (GSE50660)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE50660), open on NCBI GEO. [Cureboard page](https://cureboard.org/datasets/cardiogenics-smoking-blood-methylation-gse50660-450k-profiles-of-464-never). Please cite: Tsaprouni et al., Cigarette smoking reduces DNA methylation levels at multiple genomic loci but the effect is partially reversible upon cessation, Epigenetics 2014.

`python problems/methylation-smoking/prepare.py data/methylation-smoking` downloads the data from its official source and
builds the arrays the scorer uses:

Download GSE50660 (Cardiogenics, blood DNA methylation of 464 people) from NCBI GEO and build the arrays.

X_*.npy: float32, people x CpG sites (beta values in [0, 1], NaN when missing). y_*.npy: 1 if the
person smokes or used to smoke, 0 if they never smoked. probes.txt: the CpG ids. Split (split.csv,
frozen): 20% of the never smokers, 20% of the former and 20% of the current smokers, drawn once.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, probes):
    # X_*: people x CpG sites, beta values in [0, 1], NaN when missing
    # y_train: 1 smokes or used to, 0 never smoked
    return scores  # one per row of X_test, higher = more likely a smoker
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py methylation-smoking <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Which CpG sites carry the signal, and do they stay after quitting? A short list that works is a finding worth writing up.
