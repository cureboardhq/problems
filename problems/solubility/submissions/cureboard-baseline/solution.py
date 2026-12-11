"""Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(smiles):
    out = np.zeros((len(smiles), 2048), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(s))
        if mol is not None:
            out[i] = GEN.GetFingerprintAsNumPy(mol)
    return out


def predict(X_train, y_train, X_test, features):
    model = RandomForestRegressor(n_estimators=500, min_samples_leaf=1, n_jobs=-1, random_state=0)
    model.fit(fingerprints(X_train), y_train)
    return model.predict(fingerprints(X_test))
