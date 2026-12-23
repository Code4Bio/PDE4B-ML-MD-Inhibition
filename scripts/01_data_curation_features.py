import math
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors


def curate_compounds(tsv_path: Path, out_csv: Path | None = None) -> pd.DataFrame:
    """Clean bioactivity TSV data, apply physicochemical filters, and compute pIC50."""
    df = pd.read_csv(tsv_path, sep="\t")

    # Coerce Standard Value to numeric so non-numeric entries do not break sorting
    df["Standard Value"] = pd.to_numeric(df["Standard Value"], errors="coerce")
    df = df.dropna(subset=["Smiles", "Standard Value"]).copy()
    df = df[df["Standard Value"] > 0]
    df = df.sort_values(by="Standard Value", ascending=True)

    # Keep the first record per unique SMILES string
    clean_data = df.drop_duplicates(subset=["Smiles"], keep="first").reset_index(drop=True)

    # Compute H-bond donor and acceptor counts from RDKit molecules
    mols = [Chem.MolFromSmiles(str(smiles)) for smiles in clean_data["Smiles"]]
    clean_data["H_Donors"] = [Descriptors.NumHDonors(mol) if mol else np.nan for mol in mols]
    clean_data["H_Acceptors"] = [Descriptors.NumHAcceptors(mol) if mol else np.nan for mol in mols]
    clean_data = clean_data.dropna(subset=["H_Donors", "H_Acceptors"]).copy()

    # Apply molecular property filters
    property_mask = (
        (clean_data["Molecular Weight"] <= 800)
        & (clean_data["AlogP"] < 5.5)
        & (clean_data["H_Donors"] <= 5)
        & (clean_data["H_Acceptors"] < 10)
    )
    lipinski_compounds = clean_data[property_mask].copy()

    # Exclude named compounds if a Molecule Name column is present
    if "Molecule Name" in lipinski_compounds.columns:
        lipinski_compounds = lipinski_compounds[lipinski_compounds["Molecule Name"].isna()].copy()

    # Convert nM potency values to pIC50
    lipinski_compounds["pIC50"] = lipinski_compounds["Standard Value"].apply(
        lambda val: -math.log10(val * 1e-9)
    )
    lipinski_compounds = lipinski_compounds.reset_index(drop=True)

    print(f"Unique compounds before filtering: {len(clean_data)}")
    print(f"Compounds after filtering: {len(lipinski_compounds)}")

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        lipinski_compounds.to_csv(out_csv, index=False)

    return lipinski_compounds


if __name__ == "__main__":
    output_path = Path("data/processed/lipinski_compounds.csv")
    curated_df = curate_compounds(Path("pdbe4.tsv"), out_csv=output_path)
    # Pass `curated_df` directly to the next stage (e.g., build_morgan_dataset)
