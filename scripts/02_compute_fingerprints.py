import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def build_morgan_dataset(df, active_cutoff=100.0, inactive_cutoff=500.0, radius=3, n_bits=2048):
    values = pd.to_numeric(df["Standard Value"], errors="coerce")
    valid = df.loc[values.notna()].copy()
    values = values.loc[valid.index]

    actives = valid.loc[values <= active_cutoff].copy().reset_index(drop=True)
    inactives = valid.loc[values >= inactive_cutoff].copy().reset_index(drop=True)

    actives["label"] = 1
    inactives["label"] = 0
    model_df = pd.concat([actives, inactives], ignore_index=True)

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    def _fps(smiles_col):
        arr = np.zeros((len(smiles_col), n_bits), dtype=np.uint8)
        for i, smi in enumerate(smiles_col):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None:
                arr[i] = fp_gen.GetFingerprintAsNumPy(mol)
        return arr

    X_act = _fps(actives["Smiles"])
    X_inact = _fps(inactives["Smiles"])

    X = np.vstack([X_act, X_inact])
    y = np.concatenate([
        np.ones(len(X_act), dtype=np.int64),
        np.zeros(len(X_inact), dtype=np.int64),
    ])

    keep_mask = X.min(axis=0) != X.max(axis=0)
    X_clean = X[:, keep_mask]

    return X_clean, y, model_df, keep_mask
