"""
Robustness checks reported in the paper (CPU only, from saved outputs).

  1. Title-clustered bootstrap (resample the 9 titles of a split) for the planned
     contrasts, and the per-title sign of each contrast.
  2. Per-title EdgeF1 of every native_test model.
  3. EdgeF1 validity controls on native_test: crops with no ground-truth edge in
     the hole, blank white fill, ground truth shifted by 1 and 2 px, artwork from
     another crop, and EdgeF1 on the hole interior (hole eroded by 2 px).
  4. Titles of the 150-crop diffusion subset.

Run after `evaluate.py score native_test`, `evaluate.py score native_val` and
`evaluate.py whitefill native_test`. Writes eval/review_checks.json.
"""
import collections
import json
import os
import sys

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate import OUT, DIFFUSION_N, edge_stats, load_protocol  # noqa: E402

PROTOCOL = os.path.join(HERE, "..", "protocol")
RNG = np.random.default_rng(0)
CONTRASTS = [("anime_lama", "zs_lama"), ("ft_lama", "zs_lama"), ("anime_lama", "ft_lama"),
             ("zs_lama", "ffc_gan"), ("zs_lama", "xie_x1.5"), ("zs_lama", "s2"), ("s2", "s1"), ("s2", "ffc_gan")]


def titles(split):
    paths = np.load(os.path.join(PROTOCOL, f"{split}_masks.npz"))["paths"]
    return np.array([str(p).split("/")[1] for p in paths])


def cluster_ci(x, t, B=10000):
    ut = np.unique(t)
    idx = {u: np.where(t == u)[0] for u in ut}
    sums = np.array([x[idx[u]].sum() for u in ut])
    cnt = np.array([len(idx[u]) for u in ut])
    draws = RNG.integers(0, len(ut), (B, len(ut)))
    bm = sums[draws].sum(1) / cnt[draws].sum(1)
    return [float(v) for v in np.percentile(bm, [2.5, 97.5])]


def contrasts(split):
    P = np.load(os.path.join(HERE, f"perrow_{split}.npz"))
    t = titles(split)
    out = {}
    for a, b in CONTRASTS:
        if f"{a}__edge_f1" not in P or f"{b}__edge_f1" not in P:
            continue
        for k in ("edge_f1", "lpips_hole"):
            x = P[f"{a}__{k}"] - P[f"{b}__{k}"]
            ok = ~np.isnan(x)
            per_title = {u: float(x[ok & (t == u)].mean()) for u in np.unique(t)}
            sign = np.sign(x[ok].mean())
            out[f"{a}-{b}:{k}"] = {"mean": float(x[ok].mean()), "cluster_ci": cluster_ci(x[ok], t[ok]),
                                   "titles_same_sign": int(sum(np.sign(v) == sign for v in per_title.values())),
                                   "n_titles": len(per_title), "per_title": per_title}
    return out


def per_title_table():
    P = np.load(os.path.join(HERE, "perrow_native_test.npz"))
    t = titles("native_test")
    tab = {}
    for m in sorted({k.split("__")[0] for k in P.files}):
        x = P[f"{m}__edge_f1"]
        tt = t[:len(x)]
        tab[m] = {u: float(x[tt == u].mean()) for u in np.unique(tt)}
    return tab


def _edges(a):
    return cv2.Canny(a, 60, 160) > 0


def edge_controls():
    G, M = load_protocol("native_test")
    n = len(G)
    res = {"n": n, "crops_without_gt_edges": sum(not (_edges(G[i]) & (M[i] > 0)).any() for i in range(n))}

    def mean_f1(make, masks=M):
        return float(np.mean([edge_stats(make(i), G[i], masks[i])[0] for i in range(n)]))

    def white(i):
        o = G[i].copy(); o[M[i] > 0] = 255; return o

    def shift(i, s):
        o = G[i].copy(); sh = np.roll(G[i], s, axis=1); o[M[i] > 0] = sh[M[i] > 0]; return o

    def other(i):
        j = (i + n // 2) % n
        o = G[i].copy(); o[M[i] > 0] = G[j][M[i] > 0]; return o

    res["blank_white_fill"] = mean_f1(white)
    res["gt_shift_1px"] = mean_f1(lambda i: shift(i, 1))
    res["gt_shift_2px"] = mean_f1(lambda i: shift(i, 2))
    res["other_crop_artwork"] = mean_f1(other)

    k = np.ones((5, 5), np.uint8)
    inner = [(cv2.erode((M[i] > 0).astype(np.uint8), k) > 0).astype(np.uint8) for i in range(n)]
    share = []
    for i in range(n):
        h = M[i] > 0
        e = _edges(white(i)) & h
        if h.any() and e.sum():
            share.append(float((e & ~(inner[i] > 0)).sum() / e.sum()))
    res["blank_fill_edges_in_boundary_band"] = float(np.mean(share))

    res["interior_edge_f1"] = {"blank_white_fill": mean_f1(white, inner)}
    odir = os.path.join(OUT, "native_test")
    files = [(f[:-4], os.path.join(odir, f)) for f in sorted(os.listdir(odir))]
    wf = os.path.join(OUT, "native_test_extra", "zs_lama_whitefill.npz")
    if os.path.exists(wf):
        files.append(("zs_lama_whitefill", wf))
    for name, f in files:
        O = np.load(f)["out"]
        res["interior_edge_f1"][name] = float(np.mean([edge_stats(O[i], G[i], inner[i])[0]
                                                       for i in range(len(O))]))
    return res


def main():
    out = {"contrasts_test": contrasts("native_test"), "contrasts_val": contrasts("native_val"),
           "per_title_edge_f1_test": per_title_table(), "edge_controls": edge_controls(),
           "diffusion_subset_titles": dict(collections.Counter(map(str, titles("native_test")[:DIFFUSION_N])))}
    json.dump(out, open(os.path.join(HERE, "review_checks.json"), "w"), indent=1)
    for s in ("contrasts_test", "contrasts_val"):
        print("==", s)
        for k, v in out[s].items():
            print(f"  {k:28s} {v['mean']:+.4f} title-CI [{v['cluster_ci'][0]:+.4f},{v['cluster_ci'][1]:+.4f}] "
                  f"same sign {v['titles_same_sign']}/{v['n_titles']}")
    print("== edge controls", json.dumps(out["edge_controls"], indent=1))
    print("== diffusion subset", out["diffusion_subset_titles"])


if __name__ == "__main__":
    main()
