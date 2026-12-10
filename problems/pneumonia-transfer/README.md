# Spot pneumonia in children with a model trained on adults

Big labelled X-ray sets mostly come from adults in rich countries, while pneumonia kills most among young children elsewhere. Can a model trained on one hospital's adults read another continent's children? The training labels are findings mined from US radiology reports; the test labels come from Chinese paediatric radiologists. No image from the test hospital is seen in training.

**Task.** Train on 112,120 chest X-rays from a US hospital, rank 5,856 X-rays of young children from a hospital in China by how likely they show pneumonia.

**Kind.** Transfer: train on one source, score on another.

**Data.** [NIH ChestX-ray14 (ChestMNIST) and Kermany paediatric chest X-rays (PneumoniaMNIST), 128 x 128 pixels](https://zenodo.org/records/10519652), CC BY 4.0. Cureboard pages: [ChestX-ray14](https://cureboard.org/datasets/nih-chestx-ray14-112-120-frontal-chest-x-rays-from-30-805-patients-with-14-text), [Kermany](https://cureboard.org/datasets/kermany-oct-and-chest-x-ray-dataset-version-3-labelled-retinal-oct-scans). Please cite: Wang et al., ChestX-ray8, CVPR 2017; Kermany et al., Identifying medical diagnoses and treatable diseases by image-based deep learning, Cell 2018; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/pneumonia-transfer/prepare.py data/pneumonia-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Download ChestMNIST and PneumoniaMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Train: every frontal chest X-ray of NIH ChestX-ray14 (112,120 X-rays of 30,805 adults and children
in one US hospital, Wang et al., 2017), with the 14 findings mined from the reports. Test: every chest
X-ray of the Kermany set (5,856 children aged one to five, Guangzhou Women and Children's Medical
Center, China), never seen in training. X_*.npy: uint8, X-rays x 128 x 128 (grey levels).
y_train.npy: X-rays x 14 (0 or 1), the NIH findings in this order: atelectasis, cardiomegaly,
effusion, infiltration, mass, nodule, pneumonia, pneumothorax, consolidation, edema, emphysema,
fibrosis, pleural thickening, hernia. y_test.npy: 1 pneumonia, 0 normal.

**Metric.** AUROC on the 5,856 children's X-rays, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely pneumonia. You may use all 14 training findings (consolidation and infiltration look like pneumonia too), but never the test images' labels.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: X-rays x 128 x 128, grey levels, uint8 (train: NIH adults, test: children in China)
    # y_train: X-rays x 14 NIH findings (0 or 1), column 6 = pneumonia
    return scores  # one per test X-ray, higher = more likely pneumonia
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py pneumonia-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Using the test images without their labels (normalising intensities, unsupervised domain adaptation) is allowed and is the heart of the problem. Which NIH findings carry over best?
