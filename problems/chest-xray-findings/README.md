# Read 14 findings on an adult chest X-ray

The chest X-ray is the most common imaging test in the world, and reading the backlog takes radiologists hours a day. The NIH released 112,120 of them with 14 findings mined from the reports. The labels are noisy (they come from text, not a second reading), which makes this a test of learning from imperfect labels. Patients in the test set never appear in training.

**Task.** Train on 89,687 chest X-rays, tell which of 14 findings the report mentions for 22,433 X-rays of other patients.

**Kind.** Beat: beat the best score on the board.

**Data.** [NIH ChestX-ray14 (ChestMNIST, 128 x 128 pixels)](https://zenodo.org/records/10519652), CC BY 4.0 (MedMNIST); the NIH released the X-rays with no restriction on use. [Cureboard page](https://cureboard.org/datasets/nih-chestx-ray14-112-120-frontal-chest-x-rays-from-30-805-patients-with-14-text). Please cite: Wang et al., ChestX-ray8, CVPR 2017; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/chest-xray-findings/prepare.py data/chest-xray-findings` downloads the data from its official source and
builds the arrays the scorer uses:

Download ChestMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Frontal chest X-rays of the NIH Clinical Center (ChestX-ray14, Wang et al., 2017), 14 findings mined from
the radiology reports. The split is the official NIH one, by patient: no person is in both sets.
Train: the official train and validation sets (89,687 X-rays). Test: the official test set (22,433
X-rays). X_*.npy: uint8, X-rays x 128 x 128 (grey levels). y_*.npy: X-rays x 14, 1 if the finding is
reported: atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, pneumothorax,
consolidation, edema, emphysema, fibrosis, pleural thickening, hernia.

**Metric.** Mean AUROC over the 14 findings on the test set, higher is better. Mean AUPRC is shown too.

**Published score.** 0.78: best mean AUROC in the MedMNIST v2 paper (Google AutoML Vision, 28 x 28 pixels; ResNet-18 at 224 x 224 pixels: 0.773).

**What to write.** `solution.py` with one function. It returns one score per finding for each row of `X_test` (an array X-rays x 14), higher = more likely present.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: X-rays x 128 x 128, grey levels, uint8
    # y_train: X-rays x 14, 1 if the report mentions the finding (order in the README)
    return scores  # X-rays x 14, higher = more likely present
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py chest-xray-findings <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** A network pre-trained on images, fine-tuned at 128 pixels, is the obvious step. Several findings are rare (hernia: about 0.2%): watch them in cross-validation.
