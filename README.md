# PDE4B-ML-MD-Inhibition
Consensus machine learning, virtual screening, molecular docking, and MD/MM-GBSA workflow for PDE4B inhibitors in COPD
Code, curated datasets, and analysis scripts supporting our study on **PDE4B small-molecule inhibitors for chronic obstructive pulmonary disease (COPD)** using a consensus machine learning, virtual screening, molecular docking, and molecular dynamics (MD) workflow.

## Overview
- **Bioactivity Curation & ML:** Curated PDE4B dataset ($n = 1,071$; $\text{IC}_{50} \le 100\text{ nM}$ active vs. $\ge 500\text{ nM}$ inactive) and independent external validation set (ChEMBL-35, $n = 866$), represented with Morgan fingerprints (radius 3, pruned from 2,048 to 2,030 features) and evaluated across **SVC**, **ExtraTrees**, **XGBoost**, and **LightGBM**.
- **Consensus Virtual Screening:** Screening of **249,565** ZINC compounds using consensus voting ($\ge 3/4$ active votes and mean probability $> 0.65$), yielding **1,043** consensus candidates (**1,013** advancing after OMEGA filtering/conformer preparation).
- **Structure-Based & MD Evaluation:** AutoDock Vina docking, 1 ns post-docking MD + `gmx_MMPBSA` (`igb = 5`), ADME/toxicity filtering, and three independent **100 ns** GROMACS (v2024.3) replica MD simulations with **ProLIF** interaction profiling for top candidates (**LIG597**, **LIG124**, **LIG657**) alongside **roflumilast**.

## Repository Structure
- `data/` — Curated datasets, screening outputs, and summary tables.
- `scripts/` — Reproducible Python scripts for feature engineering, model training/evaluation, consensus screening, and post-MD analysis.
- `md_workflows/` — Automation scripts and parameter templates for GROMACS, `gmx_MMPBSA`, and ProLIF.

## Installation
```bash
git clone [https://github.com/code4bio/PDE4B-ML-MD-Inhibition.git](https://github.com/code4bio/PDE4B-ML-MD-Inhibition.git)
cd PDE4B-ML-MD-Inhibition
pip install -r requirements.txt
