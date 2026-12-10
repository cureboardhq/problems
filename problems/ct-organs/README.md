# Name the organ on an abdominal CT slice

Before a computer can measure a liver or flag a kidney lesion on a CT scan, it has to know which organ it is looking at. Each slice here is cropped around one organ of the abdomen or chest. The scans come from several hospitals, and the patients in the test set never appear in training.

**Task.** Train on 41,052 CT slices from 131 scans, name the organ in 17,778 slices from 70 other scans, among 11.

**Kind.** Beat: beat the best score on the board.

**Data.** [LiTS abdominal CT, organ crops (OrganAMNIST, 128 x 128 pixels)](https://zenodo.org/records/10519652), CC BY 4.0 for the MedMNIST version; the original LiTS scans are CC BY-NC-SA 4.0 (non-commercial use, which fits Cureboard). [Cureboard page](https://cureboard.org/datasets/lits-201-contrast-ct-scans-of-the-abdomen-from-seven-centres-with-liver). Please cite: Bilic et al., The Liver Tumor Segmentation Benchmark (LiTS), Medical Image Analysis 2023; Xu et al., Efficient multiple organ localization in CT image using 3D region proposal network, IEEE TMI 2019; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/ct-organs/prepare.py data/ct-organs` downloads the data from its official source and
builds the arrays the scorer uses:

Download OrganAMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Axial slices of abdominal CT scans (LiTS, Bilic et al.), cropped around one of 11 organs. Train: the
official train and validation sets (41,052 slices from 131 CT scans). Test: the official test set
(17,778 slices from 70 other CT scans): no scan is in both sets. X_*.npy: uint8, slices x 128 x 128
(grey levels, abdominal window). y_*.npy: 0 bladder, 1 left femur, 2 right femur, 3 heart, 4 left
kidney, 5 right kidney, 6 liver, 7 left lung, 8 right lung, 9 pancreas, 10 spleen.

**Metric.** Accuracy on the test set, higher is better. Macro F1 and Cohen's kappa are shown too.

**Published score.** 0.951: best accuracy in the MedMNIST v2 paper (ResNet-18, 224 x 224 pixels).

**What to write.** `solution.py` with one function. It returns one score per organ for each row of `X_test` (an array slices x 11); the highest is the predicted organ.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: slices x 128 x 128, grey levels, uint8
    # y_train: 0 bladder, 1 left femur, 2 right femur, 3 heart, 4 left kidney, 5 right kidney,
    #          6 liver, 7 left lung, 8 right lung, 9 pancreas, 10 spleen
    return scores  # slices x 11, the highest is the predicted organ
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py ct-organs <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Left and right are the hard part (femurs, kidneys, lungs): never flip the images left-right as augmentation here. The pancreas is the smallest and the most often missed.
