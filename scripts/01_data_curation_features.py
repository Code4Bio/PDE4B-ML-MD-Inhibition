import argparse
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")


def configure_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "axes.linewidth": 1.0,
        "axes.grid": False,
    })


def load_and_clean_data(tsv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t")
    df["Standard Value"] = pd.to_numeric(df["Standard Value"], errors="coerce")
    df = df.dropna(subset=["Smiles", "Standard Value"]).copy()
    df = df[df["Standard Value"] > 0].sort_values(by="Standard Value", ascending=True)
    df = df.drop_duplicates(subset=["Smiles"], keep="first").reset_index(drop=True)
    return df


def add_hbond_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    mols = [Chem.MolFromSmiles(s) for s in df["Smiles"]]
    df = df.copy()
    df["H_Donors"] = [Descriptors.NumHDonors(m) if m else np.nan for m in mols]
    df["H_Acceptors"] = [Descriptors.NumHAcceptors(m) if m else np.nan for m in mols]
    return df.dropna(subset=["H_Donors", "H_Acceptors"]).reset_index(drop=True)


def filter_and_label(df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        (df["Molecular Weight"] <= 800)
        & (df["AlogP"] < 5.5)
        & (df["H_Donors"] <= 5)
        & (df["H_Acceptors"] < 10)
    )
    filtered = df[mask].copy()
    if "Molecule Name" in filtered.columns:
        filtered = filtered[filtered["Molecule Name"].isna()].copy()

    filtered["pIC50"] = filtered["Standard Value"].apply(lambda x: -math.log10(x * 1e-9))

    actives = filtered[filtered["Standard Value"] <= 100.0].copy()
    actives["label"] = 1

    inactives = filtered[filtered["Standard Value"] >= 500.0].copy()
    inactives["label"] = 0

    return pd.concat([actives, inactives], ignore_index=True)


def plot_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    configure_publication_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("Molecular Weight", "Molecular Weight (g/mol)", 15, "molweight.png"),
        ("AlogP", "ALogP", 20, "alogp_distribution.png"),
        ("H_Donors", "Number of Donors", 15, "hdonors.png"),
        ("H_Acceptors", "Number of Acceptors", 15, "hacceptors.png"),
    ]
    for col, xlabel, bins, fname in specs:
        if col not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.hist(df[col].dropna(), bins=bins, color="gray", edgecolor="black", linewidth=1.0)
        ax.set_xlabel(xlabel, fontsize=24)
        ax.set_ylabel("Number of Molecules", fontsize=24)
        ax.tick_params(axis="both", labelsize=20)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
            spine.set_color("black")
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)


def save_molecule_grid(smiles_list: list[str], out_path: Path, n_max: int = 8) -> None:
    mols = [Chem.MolFromSmiles(s) for s in smiles_list[:n_max] if Chem.MolFromSmiles(s) is not None]
    if not mols:
        return
    drawer = rdMolDraw2D.MolDraw2DCairo(1200, 600, 300, 300)
    drawer.drawOptions().clearBackground = True
    drawer.DrawMolecules(mols)
    drawer.FinishDrawing()
    drawer.WriteDrawingText(str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate PDE4B dataset, label actives/inactives, and generate plots.")
    parser.add_argument("--input", required=True, type=Path, help="Path to input TSV file (e.g., pdbe4.tsv).")
    parser.add_argument("--out-csv", default=Path("data/processed/modelcompounds.csv"), type=Path)
    parser.add_argument("--fig-dir", default=Path("results/figures"), type=Path)
    args = parser.parse_args()

    cleaned = load_and_clean_data(args.input)
    with_hbonds = add_hbond_descriptors(cleaned)
    plot_distributions(with_hbonds, args.fig_dir)

    model_df = filter_and_label(with_hbonds)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(args.out_csv, index=False)

    actives_smi = model_df[model_df["label"] == 1]["Smiles"].tolist()
    inactives_smi = model_df[model_df["label"] == 0]["Smiles"].tolist()
    save_molecule_grid(actives_smi, args.fig_dir / "active_compounds.png")
    save_molecule_grid(inactives_smi, args.fig_dir / "inactive_compounds.png")

    print(f"Saved {len(model_df)} labeled compounds to {args.out_csv}")


if __name__ == "__main__":
    main()
