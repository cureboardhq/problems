# Tell a malignant breast tumour on ultrasound

Ultrasound is cheap, safe and common for checking a lump in the breast, but reading it well takes experience. A second reader that flags likely cancers could help where specialists are few. The set is small, which makes it a test of how much a model can learn from little data.

**Task.** Train on 624 breast ultrasound images, rank 156 others by how likely they show a malignant tumour.

**Kind.** Beat: beat the best score on the board.

**Data.** [BUSI breast ultrasound (BreastMNIST, 128 x 128 pixels)](https://zenodo.org/records/10519652), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/medmnist-v2-and-medmnist-18-small-standardised-medical-image-classification). Please cite: Al-Dhabyani et al., Dataset of breast ultrasound images, Data in Brief 2020; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/breast-ultrasound/prepare.py data/breast-ultrasound` downloads the data from its official source and
builds the arrays the scorer uses:

Download BreastMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Breast ultrasound images (BUSI, Cairo). Train: the official train and validation sets (624 images).
Test: the official test set (156 images). X_*.npy: uint8, images x 128 x 128 (grey levels).
y_*.npy: 1 malignant tumour, 0 normal or benign (MedMNIST codes malignant as 0: flipped here so
that 1 is the finding to detect).

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**Published score.** 0.90: best AUROC in the MedMNIST v2 paper (ResNet-18, 28 x 28 pixels).

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info):
    # X_*: images x 128 x 128, grey levels, uint8
    # y_train: 1 malignant, 0 normal or benign
    return scores  # one per image, higher = more likely malignant
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py breast-ultrasound <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Augmentation and pre-trained networks are the usual way to stretch 624 images.
