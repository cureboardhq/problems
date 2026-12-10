# Recognise colon cancer tissue on slides from new patients

Pathologists read cancer on stained slides under the microscope. Models score almost perfectly on tiles cut from the slides they learned from, then lose ground on slides gathered apart: the stain, the cut and the scan all vary. The test set here is the authors' own separate set, from patients the model has never seen.

**Task.** Train on 100,000 tissue tiles, classify 7,180 tiles from 50 other patients, gathered apart, into 9 tissue types.

**Kind.** Transfer: train on one source, score on another.

**Data.** [NCT-CRC-HE-100K and CRC-VAL-HE-7K (PathMNIST, 64 x 64 pixels)](https://zenodo.org/records/10519652), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/nct-crc-he-100k-and-crc-val-he-7k-107-180-colorectal-cancer-tissue-tiles-in-nine). Please cite: Kather et al., Predicting survival from colorectal cancer histology slides using deep learning, PLOS Medicine 2019; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/pathology-transfer/prepare.py data/pathology-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Download PathMNIST (MedMNIST+, 64 x 64 pixels) and build the arrays.

Tiles of colorectal cancer slides stained with H&E, 9 tissue classes (Kather et al., 2019). Train:
NCT-CRC-HE-100K (about 100,000 tiles from 86 slides, the official train and validation sets together).
Test: CRC-VAL-HE-7K (7,180 tiles from 50 other patients, gathered apart). X_*.npy: uint8, tiles x 64 x 64 x 3 (RGB).
y_*.npy: class 0 adipose, 1 background, 2 debris, 3 lymphocytes, 4 mucus, 5 smooth muscle,
6 normal colon mucosa, 7 cancer-associated stroma, 8 colorectal adenocarcinoma epithelium.

**Metric.** Accuracy on the test set, higher is better. Macro F1 and Cohen's kappa are shown too.

**Published score.** 0.91: ResNet-18 in the MedMNIST v2 paper (28 x 28 pixels).

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of classes), one score per class; the highest is the prediction.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: tiles x 64 x 64 x 3, RGB, uint8
    # y_train: 0 fat, 1 background, 2 debris, 3 lymphocytes, 4 mucus, 5 smooth muscle,
    #          6 normal mucosa, 7 stroma, 8 tumour epithelium
    return scores  # tiles x 9, the highest is the predicted tissue
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py pathology-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Stain normalisation and colour augmentation are the classic answers to slides that vary. Do they hold here?
