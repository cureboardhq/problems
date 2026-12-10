"""Baseline: Morgan fingerprints (radius 2, 2048 bits) and one random forest per toxicity test,
trained on the molecules that were tested."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(smiles):
    out = np.zeros((len(smiles), 2048), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(s))
        if mol is not None:
            out[i] = GEN.GetFingerprintAsNumPy(mol)
    return out


def predict(X_train, y_train, X_test, tasks):
    Ftr, Fte = fingerprints(X_train), fingerprints(X_test)
    pred = np.zeros((len(X_test), y_train.shape[1]))
    for j in range(y_train.shape[1]):
        seen = ~np.isnan(y_train[:, j])
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=1, class_weight="balanced_subsample", n_jobs=-1, random_state=0)
        model.fit(Ftr[seen], y_train[seen, j])
        pred[:, j] = model.predict_proba(Fte)[:, 1]
    return pred
