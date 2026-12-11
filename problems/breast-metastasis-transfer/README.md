# Predict breast cancer spread in another cohort

Many women with a small breast cancer that has not reached the lymph nodes are cured by surgery alone, and chemotherapy would only add harm. Gene expression signatures were built to tell those women apart from the ones whose cancer will come back elsewhere in the body. The real test of such a signature is another cohort, from other hospitals, run in another laboratory: here you fit on 200 women from one German hospital and are scored on 198 women collected across Europe, nobody treated after surgery on either side.

**Task.** Train on the 200 women of the Mainz cohort, rank the 198 women of the TRANSBIG cohort by their risk of a distant metastasis.

**Kind.** Transfer: train on one source, score on another.

**Data.** [Mainz (GSE11121) for training, TRANSBIG (GSE7390) for testing](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE7390), both cohorts are open on NCBI GEO and free to download; cite the two papers. Please cite: Schmidt et al., The humoral immune system has a key prognostic impact in node-negative breast cancer, Cancer Research 2008 (GSE11121); Desmedt et al., Strong time dependence of the 76-gene prognostic signature for node-negative breast cancer patients in the TRANSBIG multicenter independent validation series, Clinical Cancer Research 2007 (GSE7390).

`python problems/breast-metastasis-transfer/prepare.py data/breast-metastasis-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Train: the Mainz cohort (GSE11121, 200 women). Test: the TRANSBIG cohort (GSE7390, 198 women,
several European hospitals). Both are lymph-node-negative breast cancers treated by surgery alone, on
the same Affymetrix array (GPL96), summarised with MAS5 as published; the two cohorts were scaled to
different target intensities, which is part of the problem. X_*.npy: float32, women x probe sets, the
expression value of the series matrix, in the same probe order on both sides. features.txt: the probe
set ids. y_*.npy: float32, women x 2: months until a distant metastasis or until the last follow-up,
and 1 if a distant metastasis happened (0 means censored). TRANSBIG publishes those times in days;
they are divided by 30.44 here so both cohorts are in months. ids_*.txt: the GEO sample ids.

**Metric.** Harrell's concordance index on the test cohort, higher is better: among pairs of women whose order is known, how often the model ranks the one whose cancer spread first as the riskier.

**What to write.** `solution.py` with one function. It returns one risk score per row of `X_test`, higher = the cancer spreads sooner.

```python
def predict(X_train, y_train, X_test, probes):
    # X_train: Mainz cohort, X_test: TRANSBIG cohort
    # X_*: women x 22,283 probe sets, MAS5 values as published
    # y_train: months to a distant metastasis or to last follow-up, and the event
    return risk  # one per woman, higher = metastasis sooner
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py breast-metastasis-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The two cohorts were scaled to different target intensities, so anything that compares raw values across them will drift: normalise each array on its own, or rank the genes within each woman, before you fit.
