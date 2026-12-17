# Research Quality Audit — Phase 8 Verification

**Audit Date:** December 16, 2026  
**Scope:** `research_papers/Paper_1_Supervised/`, `research_papers/Paper_2_Unsupervised/`, `research_papers/Research_Evidence/`

---

## 1. Quality Checklist

| Criterion | Status | Verification Evidence |
| :--- | :---: | :--- |
| **No Fabricated References or DOIs** | **PASS** | All 18 citations in Paper 1 and 16 citations in Paper 2 were verified via live web search against IEEE, ACM, NeurIPS, ICML, IJCAI, JAIR, JASA, Nature Machine Intelligence, PLOS ONE, Elsevier, and DiVA. |
| **No Invented Experimental Results** | **PASS** | Phase 4–8 metrics (`N=15,000`, `177` frauds, `PR-AUC 0.9623`, `F1 90.91%`, MAD/SVD recall) match `reports/phase4..8*.md`; Stage 7/8 & disagreement metrics match `results/stage7/`, `results/stage8/`, and `validation.csv`; Unsupervised Lab benchmark (`N=5,000`) was executed directly. |
| **Missing Experiments Flagged Honestly** | **PASS** | `Isolation Forest` (host Windows Application Control DLL block), `Deep Autoencoders`, and `K-Means` are explicitly listed as pending experiments in `missing_experiments.md` and Paper 2 Section 14. |
| **No Unsupported Real-World Claims** | **PASS** | Both papers state that all corpora are synthetic (`DATASET_AUTHENTICITY_AUDIT.md`) and require external validation on live NPCI/bank telemetry before production claims. |
| **No Contradictions Across Papers** | **PASS** | Legacy `upi_transactions.csv` (`100k` / `15k` test) and `synthetic_2026` (`200k` / `30k` val / `34k` Stage 8) are clearly separated and labeled. |
| **Citation-to-Reference Match** | **PASS** | Paper 1 cites `[1]`–`[18]` matching `Paper_1_Supervised/references.bib`; Paper 2 cites `[1]`–`[16]` matching `Paper_2_Unsupervised/references.bib`. |
| **Zero Modification to Code/Models/Data** | **PASS** | Only files inside `research_papers/` were created; no application code, datasets, or trained models were altered. |
| **Peer-Review Status** | **NOT PEER-REVIEWED** | Both manuscripts are complete draft submissions prepared for external peer review. |
