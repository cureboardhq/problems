# Name the cancer from the tumour's gene activity

Every cell of the body reads the same genome but switches on a different part of it, and a tumour
keeps much of the signature of the tissue it grew from. The Cancer Genome Atlas measured the activity
of 20,530 genes in about ten thousand tumours of 33 kinds. Can a model name the organ, and the exact
kind of cancer, from those numbers alone? It matters for the patients whose cancer is found as a
metastasis with no known primary: the tissue of origin decides the treatment.

**Task.** Train on 7,721 tumours of 33 cancer types, name the type of 1,930 others from the
activity of 20,530 genes.

**Kind.** Beat: beat the best score on the board.

**Data.** [TCGA pan-cancer gene expression](https://xenabrowser.net/datapages/?host=https://tcga.xenahubs.net),
the per-cohort "HiSeqV2" matrices published by UCSC Xena, log2(normalised count + 1). [Cureboard page](https://cureboard.org/datasets/tcga-gene-expression-by-rna-seq-ucsc-xena-one-matrix-of-20-530-genes-per-cancer). Only tumour
samples are kept, one per patient. Please cite the TCGA Research Network and Goldman et al., Nature
Biotechnology 2020 (UCSC Xena).

`python problems/pan-cancer-type/prepare.py data/pan-cancer-type` downloads the data from its official
source and builds the arrays the scorer uses. It needs about 4 GB of memory and 2 GB of disk.

**Metric.** Macro F1 on the test tumours, higher is better: the F1 of each of the 33 types, averaged
with the same weight, so the 30 bile duct tumours count as much as the 1,000 breast tumours.

**What to write.** `solution.py` with one function. It returns one score per class for each tumour.

```python
def predict(X_train, y_train, X_test, genes):
    # X_*: tumours x 20,530 genes, log2(normalised count + 1), NaN when missing
    # genes: the gene symbols, in column order
    # y_train: the index of the cancer type in the classes list of problem.json
    return scores  # tumours x 33, the highest is the answer
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py pan-cancer-type <your-github-handle>-<short-name>`.

**Going further.** Accuracy is easy here and macro F1 is not: the score turns on the rare types and on
the pairs that no amount of gene activity separates cleanly, colon against rectum, the two lung
cancers, the three kidney cancers. Look at where the mistakes are before adding capacity.
