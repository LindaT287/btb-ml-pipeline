"""Preprocess GSE162631: raw counts in, labelled endothelial cells out.

Run it:
    python scripts/run_preprocess.py

Figures land in results/figures/. Nothing here needs a notebook.
"""
import sys, time
from pathlib import Path

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # no window needed
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- settings
ROOT      = Path(__file__).resolve().parent.parent
DATA_DIR  = ROOT / "data/GSE162631/raw_counts_matrix"
FIGS      = ROOT / "results/figures"; FIGS.mkdir(parents=True, exist_ok=True)

SAMPLES   = ["R1_N","R1_T","R2_N","R2_T","R3_N","R3_T","R4_N","R4_T"]
SUBSAMPLE = None          # None to keep all

MIN_GENES, MAX_GENES, MAX_MT_PCT, MIN_CELLS = 200, 6000, 15, 3
MT_PREFIX = "MT-"
N_HVG, N_PCS, N_NEIGHBORS, RESOLUTION = 2000, 50, 15, 1.0
WEAK = 0.25          # a cluster whose best score is under this is left unassigned

MARKERS = {
    "endothelial": ["PECAM1", "CLDN5", "FLT1", "VWF", "CD34"],
    "mural":       ["PDGFRB", "RGS5", "ACTA2", "NOTCH3"],
    "astrocyte":   ["GFAP", "AQP4", "SLC1A2"],
    "immune":      ["PTPRC", "CD68", "CX3CR1"],
    "oligo":       ["MBP", "PLP1", "MOG"],
    "tumour":      ["EGFR", "SOX2", "OLIG2"],
}

t0 = time.time()
def step(msg):
    print(f"\n[{time.time()-t0:5.0f}s] {msg}", flush=True)

sc.settings.verbosity = 1
sc.settings.figdir = FIGS

# --------------------------------------------------------------- 1. load
def load_sample(name):
    path = DATA_DIR / name
    if not (path / "features.tsv.gz").exists():
        a   = sc.read_mtx(path / "matrix.mtx.gz").T
        var = pd.read_csv(path / "genes.tsv.gz", sep="\t", header=None)
        obs = pd.read_csv(path / "barcodes.tsv.gz", sep="\t", header=None)
        a.var_names = var[1].values
        a.var["gene_ids"] = var[0].values
        a.obs_names = obs[0].values
    else:
        a = sc.read_10x_mtx(path, var_names="gene_symbols")
    a.var_names_make_unique()
    a.obs["patient"]   = name.split("_")[0]
    a.obs["condition"] = "tumour" if name.endswith("_T") else "normal"
    return a

step(f"loading {len(SAMPLES)} samples")
adatas = {}
for s in SAMPLES:
    adatas[s] = load_sample(s)
    print(f"    {s}: {adatas[s].n_obs:,} cells x {adatas[s].n_vars:,} genes", flush=True)

adata = sc.concat(adatas.values(), label="batch", keys=SAMPLES, index_unique="-")
adata.obs["patient"]   = adata.obs["patient"].astype("category")
adata.obs["condition"] = adata.obs["condition"].astype("category")

if SUBSAMPLE and adata.n_obs > SUBSAMPLE:
    sc.pp.subsample(adata, n_obs=SUBSAMPLE, random_state=0)
    print(f"    subsampled to {adata.n_obs:,} cells", flush=True)

print(f"\n{pd.crosstab(adata.obs['patient'], adata.obs['condition'])}", flush=True)

# ------------------------------------------------------------- 2. QC
step("quality control")
adata.var["mt"] = adata.var_names.str.startswith(MT_PREFIX)
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
print(adata.obs[["n_genes_by_counts", "total_counts", "pct_counts_mt"]].describe().round(1), flush=True)

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].hist(adata.obs["n_genes_by_counts"], bins=80); ax[0].set_xlabel("genes per cell")
ax[1].hist(adata.obs["total_counts"], bins=80); ax[1].set_xlabel("total counts"); ax[1].set_yscale("log")
ax[2].hist(adata.obs["pct_counts_mt"], bins=80); ax[2].set_xlabel("mitochondrial %")
for a in ax: a.set_ylabel("cells")
plt.tight_layout(); plt.savefig(FIGS / "01_qc_histograms.png", dpi=120); plt.close()

fig, a = plt.subplots(figsize=(6, 5))
a.scatter(adata.obs["n_genes_by_counts"], adata.obs["pct_counts_mt"], s=2, alpha=.25)
a.axvline(MIN_GENES, color="crimson", ls="--"); a.axvline(MAX_GENES, color="crimson", ls="--")
a.axhline(MAX_MT_PCT, color="crimson", ls="--")
a.set_xlabel("genes detected"); a.set_ylabel("mitochondrial %")
a.set_title("red lines = the current cutoffs")
plt.tight_layout(); plt.savefig(FIGS / "02_qc_thresholds.png", dpi=120); plt.close()
print("    wrote 01_qc_histograms.png and 02_qc_thresholds.png", flush=True)

# ------------------------------------------------------------- 3. filter
step("filtering")
before = adata.n_obs
sc.pp.filter_cells(adata, min_genes=MIN_GENES)
sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
adata = adata[adata.obs.n_genes_by_counts < MAX_GENES].copy()
adata = adata[adata.obs.pct_counts_mt < MAX_MT_PCT].copy()
print(f"    {before:,} cells -> {adata.n_obs:,} kept ({adata.n_obs/before:.0%})", flush=True)

# --------------------------------------------------- 4-5. normalise, HVG
step("normalise, log, highly variable genes, scale")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata
sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG)
adata = adata[:, adata.var.highly_variable].copy()
sc.pp.scale(adata, max_value=10)

# ------------------------------------------------ 6. PCA, neighbours, UMAP
step("PCA, neighbours, UMAP, clustering")
sc.tl.pca(adata, n_comps=N_PCS, svd_solver="arpack")

vr = adata.uns["pca"]["variance_ratio"]
fig, a = plt.subplots(figsize=(6, 4))
a.plot(range(1, len(vr) + 1), vr * 100, "o-", ms=3)
a.set_xlabel("principal component"); a.set_ylabel("% of variance explained")
a.set_title("where the elbow falls = how many PCs carry real structure")
plt.tight_layout(); plt.savefig(FIGS / "03_pca_variance.png", dpi=120); plt.close()
print(f"    top 10 PCs explain {vr[:10].sum()*100:.1f}% of variance, "
      f"all {N_PCS} explain {vr.sum()*100:.1f}%", flush=True)
sc.pp.neighbors(adata, n_neighbors=N_NEIGHBORS, n_pcs=N_PCS)
sc.tl.umap(adata)
sc.tl.leiden(adata, resolution=RESOLUTION, flavor="igraph", n_iterations=2, directed=False)
print(f"    {adata.obs['leiden'].nunique()} clusters", flush=True)
print(adata.obs["leiden"].value_counts().sort_index().to_string(), flush=True)

sc.pl.umap(adata, color=["leiden", "condition"], wspace=.3, show=False, save="_03_overview.png")

# ------------------------------------------------------- 7. marker scores
step("scoring clusters against marker genes")
present = {ct: [g for g in gs if g in adata.raw.var_names] for ct, gs in MARKERS.items()}
for ct, gs in present.items():
    missing = set(MARKERS[ct]) - set(gs)
    if missing:
        print(f"    not in dataset - {ct}: {sorted(missing)}", flush=True)

# score_genes compares each marker set against a control set of genes matched
# for expression level. A plain mean would hand the win to whichever set
# happens to contain the loudest genes - here the immune markers, which are
# very highly expressed in microglia-rich brain tissue.
for ct, gs in present.items():
    if gs:
        sc.tl.score_genes(adata, gene_list=gs, score_name=f"score_{ct}", use_raw=True)

score_cols = [f"score_{ct}" for ct in present if present[ct]]
scores = adata.obs[score_cols].copy()
type_cols = [c.replace("score_", "") for c in score_cols]
scores.columns = type_cols
scores["leiden"] = adata.obs["leiden"].values
per_cluster = scores.groupby("leiden", observed=True).mean().round(2)
per_cluster["best match"] = per_cluster[type_cols].idxmax(axis=1)

# idxmax always crowns a winner. A cluster whose best score is near zero has not
# matched anything - calling it the least-bad type would be a guess, so it is
# left unassigned and kept out of any subset.
top_score = per_cluster[type_cols].max(axis=1)
per_cluster["label"] = per_cluster["best match"].where(top_score >= WEAK, "unassigned")
adata.obs["cell_type"] = adata.obs["leiden"].map(per_cluster["label"]).astype("category")
per_cluster["n cells"] = adata.obs["leiden"].value_counts().sort_index().values

# Composition of every cluster, so the cut can be judged rather than guessed.
# This covers all clusters, not just the ones scored endothelial - a cluster the
# automatic pick missed is exactly the one you need to be able to see.
per_cluster = per_cluster.join(pd.crosstab(adata.obs["leiden"], adata.obs["condition"]))
per_cluster = per_cluster.join(pd.crosstab(adata.obs["leiden"], adata.obs["patient"]))
per_cluster.to_csv(ROOT / "results/cluster_identity.csv")

print("\n=== cluster identity ===", flush=True)
print(per_cluster.to_string(), flush=True)

sc.pl.dotplot(adata, present, groupby="leiden", standard_scale="var",
              show=False, save="_04_markers.png")

adata.write(ROOT / "data/processed.h5ad")

# also save just the endothelial clusters, if we can identify them
print("\n=== cell types assigned ===", flush=True)
print(adata.obs["cell_type"].value_counts().to_string(), flush=True)

dropped = per_cluster.index[per_cluster["label"] == "unassigned"].tolist()
if dropped:
    print(f"\n    left unassigned (best score under {WEAK}) - check the dotplot "
          f"if you think one of these belongs somewhere:", flush=True)
    for c in dropped:
        print(f"      cluster {c}: best was {per_cluster.loc[c, 'best match']} at "
              f"{top_score[c]}, {per_cluster.loc[c, 'n cells']:,} cells", flush=True)

ec_clusters = per_cluster.index[per_cluster["label"] == "endothelial"].tolist()
if ec_clusters:
    ec = adata[adata.obs["cell_type"] == "endothelial"].copy()
    ec.write(ROOT / "data/endothelial.h5ad")
    print(f"\n    endothelial clusters {ec_clusters}: {ec.n_obs:,} cells", flush=True)
    print(pd.crosstab(ec.obs["patient"], ec.obs["condition"]).to_string(), flush=True)
    pd.crosstab(ec.obs["patient"], ec.obs["condition"]).to_csv(ROOT / "results/endothelial_counts.csv")
else:
    print("\n    no cluster scored endothelial - check the dotplot", flush=True)
print(f"\n[{time.time()-t0:5.0f}s] done. figures in results/figures/, object in data/processed.h5ad", flush=True)
print("\nNext: look at the cluster table above and the dotplot, decide which")
print("clusters are endothelial, then we subset to those.")
