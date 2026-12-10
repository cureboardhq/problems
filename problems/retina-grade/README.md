# Grade diabetic eye disease from a retina photo

Diabetes slowly damages the small vessels of the eye, and caught early, blindness can be prevented. Screening means grading millions of photos. This set is small and the grades close to each other are hard to tell apart, which is why the score counts a grade off by one as a small error and off by three as a big one.

**Task.** Train on 1,200 retina photos, grade 400 others from 0 (none) to 4 (proliferative).

**Kind.** Beat: beat the best score on the board.

**Data.** [DeepDRiD (RetinaMNIST, 128 x 128 pixels)](https://zenodo.org/records/10519652), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/medmnist-v2-and-medmnist-18-small-standardised-medical-image-classification). Please cite: Liu et al., DeepDRiD: diabetic retinopathy, grading and image quality estimation challenge, Patterns 2022; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/retina-grade/prepare.py data/retina-grade` downloads the data from its official source and
builds the arrays the scorer uses:

Download RetinaMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Retina photographs from the DeepDRiD challenge graded for diabetic retinopathy, 0 (none) to 4
(proliferative). Train: the official train and validation sets (1,200 photos). Test: the official
test set (400 photos). X_*.npy: uint8, photos x 128 x 128 x 3 (RGB). y_*.npy: grade 0 to 4.

**Metric.** Quadratic weighted kappa on the test set, higher is better. Accuracy and macro F1 are shown too.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of classes), one score per class; the highest is the prediction.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: photos x 128 x 128 x 3, RGB, uint8
    # y_train: grade 0 (none) to 4 (proliferative)
    return scores  # photos x 5, the highest is the predicted grade
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py retina-grade <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** With 1,200 photos, a network pre-trained on other images will likely beat anything trained from scratch.
