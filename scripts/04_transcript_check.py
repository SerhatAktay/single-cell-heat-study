"""Are the wf-single-cell transcript matrices comparable between 0 and 60 min? (They are not.)"""
import numpy as np
import pandas as pd
import scanpy as sc

from common import *

a = sc.read_h5ad(RES / "long_tx.h5ad")
ann = pd.read_csv(REF / "tx2gene.tsv", sep="\t").set_index("transcript")
a = a[:, a.var_names.isin(ann.index)]
tx = pd.DataFrame({t: np.asarray(a.X[(a.obs.time == t).values].sum(0)).ravel() for t in TIMES},
                  index=a.var_names)
tx = tx / tx.sum() * 1e6
gene = tx.groupby(ann.loc[tx.index, "gene"]).sum()

fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.6), sharex=True, sharey=True)
out = {}
for axis, d, name in ((ax[0], gene, "genes"), (ax[1], tx, "transcripts")):
    d = d[d.max(axis=1) > 5]
    one = (d.min(axis=1) == 0)
    out[name] = dict(n=len(d), only_one_time=int(one.sum()), fraction=float(one.mean()))
    axis.scatter(d.HS00 + 0.1, d.HS60 + 0.1, s=3, color=np.where(one, "#eda100", INK), alpha=0.5,
                 rasterized=True)
    axis.set(xscale="log", yscale="log", xlabel="0 min, CPM + 0.1",
             title=f"{name}: {one.mean():.1%} of {len(d)}\nseen in only one run (amber)")
ax[0].set_ylabel("60 min, CPM + 0.1")
fig.suptitle("Pipeline long-read tables: transcript assignments differ between runs (genes: see fig. 24)")
fig.tight_layout()
save(fig, "fig11_transcript_artefact")
res = pd.DataFrame(out).T
res.to_csv(RES / "transcript_check.tsv", sep="\t")
print(res)

ex = ann.loc[tx.index, ["gene", "tx_type"]].join(tx)
ex = ex[ex.gene.isin(["AK6", "OAZ1", "TOMM22", "CHCHD4"]) & (ex[TIMES].max(axis=1) > 5)]
ex.sort_values(["gene", "HS00"]).to_csv(RES / "transcript_artefact_examples.tsv", sep="\t")
