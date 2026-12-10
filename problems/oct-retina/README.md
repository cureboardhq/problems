# Read retinal disease on an OCT scan

Optical coherence tomography (OCT) shows the layers of the retina in cross-section. It is how eye doctors catch wet age-related macular degeneration and diabetic macular oedema, two leading causes of blindness that injections can slow if they are caught in time. Clinics take millions of these scans; a reliable first sort would help get urgent cases seen sooner.

**Task.** Train on 108,309 retinal OCT scans, sort 1,000 scans of other patients into neovascular AMD, diabetic macular oedema, drusen or normal.

**Kind.** Beat: beat the best score on the board.

**Data.** [Kermany retinal OCT, version 3 (OCTMNIST, 128 x 128 pixels)](https://zenodo.org/records/10519652), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/kermany-oct-and-chest-x-ray-dataset-version-3-labelled-retinal-oct-scans). Please cite: Kermany et al., Identifying medical diagnoses and treatable diseases by image-based deep learning, Cell 2018; Yang et al., MedMNIST v2, Scientific Data 2023. Note: version 2 of this set had test patients also in training (Tampu et al., Scientific Data 2022); version 3, used here, has no shared patient ids between train and test by that check.

`python problems/oct-retina/prepare.py data/oct-retina` downloads the data from its official source and
builds the arrays the scorer uses:

Download OCTMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Retinal optical coherence tomography (OCT) scans from the Kermany et al. set (version 3), four
classes. Train: the official train and validation sets (108,309 scans). Test: the official test set
(1,000 scans, 250 per class, from patients kept apart by the source). X_*.npy: uint8,
scans x 128 x 128 (grey levels). y_*.npy: 0 choroidal neovascularisation (CNV), 1 diabetic macular
oedema (DME), 2 drusen, 3 normal.

**Metric.** Accuracy on the test set (250 scans per class), higher is better. Macro F1 and Cohen's kappa are shown too.

**Published score.** 0.776: best accuracy in the MedMNIST v2 paper (ResNet-50, 224 x 224 pixels).

**What to write.** `solution.py` with one function. It returns one score per class for each row of `X_test` (an array scans x 4); the highest is the predicted class.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: scans x 128 x 128, grey levels, uint8
    # y_train: 0 CNV, 1 DME, 2 drusen, 3 normal
    return scores  # scans x 4, the highest is the predicted class
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py oct-retina <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The training set is unbalanced (many CNV scans, few drusen) while the test set is balanced: reweighting matters as much as the model.
