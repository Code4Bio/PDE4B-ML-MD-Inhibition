# Screening Results

Summary tables and outputs from downstream virtual screening, structure-based prioritization, and molecular dynamics (MD) evaluation for PDE4B inhibitors:

- **Consensus ML Screening:** Candidates selected from the ZINC chemical library using multi-model voting ($\ge 3/4$ active votes across SVC, ExtraTrees, XGBoost, and LightGBM with mean probability $> 0.65$) and conformer/filter preparation.
- **Docking & MM/GBSA Prioritization:** AutoDock Vina docking scores, initial 1 ns MD `gmx_MMPBSA` (`igb = 5`) binding free energy estimates, ADME/toxicity filtering, and 100 ns replica MD `gmx_MMPBSA` summaries for top candidates (**LIG597**, **LIG124**, **LIG657**) and **roflumilast**.
- **Interaction Profiling:** Residue-level contact frequencies and pocket/subpocket (`Q`, `M`, `S`) summaries across the 100 ns MD trajectories.
