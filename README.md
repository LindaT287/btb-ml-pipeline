# btb-ml-pipeline

Machine learning pipeline for identifying gene signatures of **blood–tumour barrier (BTB)
disruption** in brain tumours, from public single-cell RNA-seq data.

## The question

Brain blood vessels are sealed by tight junctions — the blood–brain barrier — which also
keeps chemotherapy out. Inside a tumour that barrier changes, becoming leaky in some places
and intact in others. This pipeline asks:

> **How do blood vessel cells change inside a brain tumour, and which genes mark the barrier
> breaking down?**

## Data

[GSE162631](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE162631) — single-cell
RNA-seq of endothelial cells from human glioblastoma and peritumoural brain
(Xie et al., *JCI Insight* 2021).

Four patients, each with paired tumour and peritumoural samples:

| Patient | Peritumoural | Tumour |
|---|---|---|
| R1 | 10,690 cells | 21,631 |
| R2 | 11,883 | 15,094 |
| R3 | 15,426 | 13,657 |
| R4 | 16,750 | 15,148 |

120,279 cells, 33,538 genes. The paired design means models can be validated by holding out
whole patients, rather than splitting cells at random.

All data here is public. No unpublished laboratory data is in this repository.

## Approach

1. **Preprocess** — QC, filtering, normalisation, PCA, clustering (scanpy)
2. **Identify endothelial cells** by marker genes (`PECAM1`, `CLDN5`, `FLT1`, `VWF`)
3. **Classify** tumour vs peritumoural endothelial cells — dummy baseline, k-NN,
   logistic regression, linear and RBF SVM
4. **Evaluate** honestly — split by patient, cross-validate, report AUC and F1 against
   the baseline
5. **Interpret** — read model weights for a candidate BTB gene signature

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py GSE162631
```

## Layout

```
notebooks/   analysis, run in order
src/btb/     reusable functions
scripts/     data download
results/     figures and metrics
data/        downloaded data (not tracked)
```

## Status

In progress. Preprocessing first.

## Author

Linda Mazengia — Duke University
