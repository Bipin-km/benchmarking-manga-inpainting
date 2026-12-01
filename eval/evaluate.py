"""
Reproduces every table of the paper.

Protocols
  native_test  primary benchmark: 907 crops of 512x512 at native resolution
  native_val   the same construction on the validation split (replication)
  p384         secondary: 907 whole spreads resized to 384x384 (squashed)

Models (hole convention in brackets)
  zs_lama      public Big-LaMa, no manga training           [holes = 0]
  anime_lama   Big-LaMa fine-tuned on ~300k manga/anime images
               (huggingface.co/dreMaz/AnimeMangaInpainting)  [holes = 0]
  ft_lama, ffc_gan, ffc_uffc, ffc_ctxattn, pconv, s1, s2
               trained with recipes/ (see README)            [holes = white]
  xie, xie_x1.5  Xie et al. 2021 at native scale / input upscaled 1.5x [white]
  sd15, moebius  diffusion inpainters, first 150 native_test crops only
                 (run them in an environment with diffusers / Moebius)

Usage
  python eval/evaluate.py run   <protocol> <model>     # saves raw outputs
  python eval/evaluate.py score <protocol>             # metrics + paired stats
  python eval/evaluate.py subset150                    # Table 3 (diffusion subset)
  python eval/evaluate.py whitefill <native_test|native_val>
                                  # hole-fill pitfall: LaMa given white holes

Title-clustered intervals, per-title signs and the EdgeF1 controls are in
eval/review_checks.py (run after `score native_test` and `score native_val`).

Environment: MANGA109_ROOT (corpus), MANGA_CKPT_ROOT (our checkpoints, laid out
as <root>/<run id>/best.pt), ANIME_LAMA_CKPT, XIE_ROOT and MLE_ROOT (Xie et al.),
MOEBIUS_ROOT (Moebius).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import numpy as np
import cv2

OUT = os.path.join(HERE, "outputs")
CKPT_ROOT = os.environ.get("MANGA_CKPT_ROOT", os.path.join(REPO, "checkpoints"))
ANIME_CKPT = os.environ.get("ANIME_LAMA_CKPT",
                            os.path.join(REPO, "external", "anime_manga_lama", "lama_large_512px.ckpt"))
TRAINED = {  # model -> (run id = checkpoint folder, registry arch)
    "ft_lama": ("lama_transfer_brush_v1", "lama"),
    "ffc_gan": ("projected_d_test_v2", "vanilla"),
    "ffc_uffc": ("uffc_test_kaggle_v2", "uffc"),
    "ffc_ctxattn": ("attn2_test_v2", "attn_noffc"),
    "pconv": ("pconv_baseline_v1", "pconv"),
    "s1": ("lama_slim_s1", "lama_slim"),
    "s2": ("lama_distill_s2", "lama_slim"),
}
DIFFUSION_N = 150


def load_protocol(name):
    if name == "p384":
        from fixed_mask_protocol import load_pinned, PIN_FULL
        _, masks, images, _ = load_pinned(PIN_FULL)
        return ((images + 1) * 127.5).round().astype(np.uint8), masks
    from native_protocol import load_native
    return load_native(name)


# ---------------------------------------------------------------- models
def get_model(name, dev):
    """Returns (generator, hole fill value in [-1,1], run in fp32?)."""
    import torch
    if name in ("zs_lama", "anime_lama"):
        from mangainpaint.model_lama import LamaTransferG
    if name == "zs_lama":
        return LamaTransferG(freeze_up_to=0).to(dev).eval(), -1.0, True
    if name == "anime_lama":
        G = LamaTransferG(freeze_up_to=0)
        sd = torch.load(ANIME_CKPT, map_location="cpu", weights_only=True)["gen_state_dict"]
        G.net.load_state_dict(sd, strict=True)
        return G.to(dev).eval(), -1.0, True
    if name in ("xie", "xie_x1.5"):
        from xie2021 import Xie2021G
        return Xie2021G(dev).eval(), 1.0, True
    if name == "sd15":
        from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler
        from eval_sd15_zeroshot import DiffusionZeroShotG, MODEL_ID
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, variant="fp16",
            safety_checker=None, requires_safety_checker=False)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(dev)
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_attention_slicing(); pipe.enable_vae_slicing()
        return DiffusionZeroShotG(pipe).to(dev).eval(), 1.0, False
    if name == "moebius":
        from moebius_wrapper import build_moebius_pipe, MoebiusZeroShotG
        return MoebiusZeroShotG(build_moebius_pipe(str(dev))).to(dev).eval(), 1.0, False
    from mangainpaint.checkpoint_registry import build_generator, load_generator_state_dict
    run_id, arch = TRAINED[name]
    ck = torch.load(os.path.join(CKPT_ROOT, run_id, "best.pt"), map_location=dev, weights_only=False)
    G = build_generator(arch, dict(ck.get("cfg", {})), dev)
    load_generator_state_dict(G, arch, ck["G"], strict=False)
    return G.eval(), 1.0, name == "ft_lama"


def run(protocol, name, fill_override=None, out_name=None):
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda")
    imgs, masks = load_protocol(protocol)
    if name in ("sd15", "moebius"):
        imgs, masks = imgs[:DIFFUSION_N], masks[:DIFFUSION_N]
    G, fill, fp32 = get_model(name, dev)
    if fill_override is not None:
        fill = fill_override
    up = 1.5 if name == "xie_x1.5" else 1.0
    outs = []
    with torch.no_grad():
        for i in range(len(masks)):
            img = torch.from_numpy(imgs[i]).float().div(127.5).sub(1)[None, None].to(dev)
            m = torch.from_numpy(masks[i].astype(np.float32))[None, None].to(dev)
            x = torch.cat([img * (1 - m) + fill * m, m], 1)
            if name.startswith("xie"):
                torch.manual_seed(1234 + i)
            # sd15 and moebius reseed themselves with a fixed seed (42) per call
            if up != 1.0:
                s = int(round(x.shape[-1] * up / 128)) * 128
                xi = torch.cat([F.interpolate(x[:, :1], size=(s, s), mode="bicubic", align_corners=False).clamp(-1, 1),
                                F.interpolate(x[:, 1:], size=(s, s), mode="nearest")], 1)
                o = F.interpolate(G(xi).float(), size=x.shape[-2:], mode="bicubic", align_corners=False)
            elif fp32:
                o = G(x)
            else:
                with torch.amp.autocast("cuda"):
                    o = G(x)
            o = o.float().clamp(-1, 1) * m + img * (1 - m)
            outs.append(((o[0, 0] + 1) * 127.5).round().byte().cpu().numpy())
    odir = os.path.join(OUT, protocol if out_name is None else protocol + "_extra")
    os.makedirs(odir, exist_ok=True)
    np.savez_compressed(os.path.join(odir, f"{out_name or name}.npz"), out=np.stack(outs))
    print(f"done {protocol} {out_name or name}")


# --------------------------------------------------------------- metrics
def ssim_hole(p, t, m):
    """SSIM map (Gaussian 11x11, sigma 1.5, data in [0,1]) averaged over hole pixels."""
    p, t = p.astype(np.float64) / 255.0, t.astype(np.float64) / 255.0
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    b = lambda a: cv2.GaussianBlur(a, (11, 11), 1.5)
    mp, mt = b(p), b(t)
    vp, vt, cv = b(p * p) - mp * mp, b(t * t) - mt * mt, b(p * t) - mp * mt
    s = ((2 * mp * mt + C1) * (2 * cv + C2)) / ((mp * mp + mt * mt + C1) * (vp + vt + C2))
    return float(s[m > 0].mean()) if m.any() else float("nan")


def edge_stats(p, t, m, tol=0):
    """EdgeF1 inside the hole: Canny 60/160, strict pixel matching (tol=0) or
    matching within `tol` pixels. Returns (F1, precision, recall)."""
    hole = m > 0
    ep = (cv2.Canny(p, 60, 160) > 0) & hole
    et = (cv2.Canny(t, 60, 160) > 0) & hole
    if tol:
        k = np.ones((2 * tol + 1,) * 2, np.uint8)
        prec = (ep & (cv2.dilate(et.astype(np.uint8), k) > 0)).sum() / max(ep.sum(), 1)
        rec = (et & (cv2.dilate(ep.astype(np.uint8), k) > 0)).sum() / max(et.sum(), 1)
    else:
        tp = (ep & et).sum()
        prec, rec = tp / max(ep.sum(), 1), tp / max(et.sum(), 1)
    return (0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))), float(prec), float(rec)


KEYS = ("edge_f1", "edge_p", "edge_r", "edge_f1_tol1", "lpips", "lpips_hole", "psnr", "ssim_hole")
CONTRASTS = [("anime_lama", "zs_lama"), ("ft_lama", "zs_lama"), ("anime_lama", "ft_lama"),
             ("zs_lama", "ffc_gan"), ("zs_lama", "s2"), ("s2", "s1"), ("s2", "ffc_gan"),
             ("zs_lama", "xie"), ("zs_lama", "xie_x1.5"), ("xie_x1.5", "xie"),
             ("zs_lama", "sd15"), ("zs_lama", "moebius")]


def score(protocol):
    import torch
    import torch.nn.functional as F
    import lpips
    from scipy.stats import wilcoxon
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    lp_map = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(dev).eval()
    imgs, masks = load_protocol(protocol)
    odir = os.path.join(OUT, protocol)
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 127.5 - 1)[None, None].repeat(1, 3, 1, 1).to(dev)
    per = {}
    for f in sorted(os.listdir(odir)):
        n = f[:-4]
        O = np.load(os.path.join(odir, f))["out"]
        rows = []
        for i in range(len(O)):
            p, t, m = O[i], imgs[i], masks[i]
            hole = m > 0
            with torch.no_grad():
                pt, tt = T(p), T(t)
                whole = float(lp(F.interpolate(pt, size=224, mode="bilinear", align_corners=False),
                                 F.interpolate(tt, size=224, mode="bilinear", align_corners=False)))
                lmap = lp_map(pt, tt)[0, 0].cpu().numpy()
            mse = float(((p.astype(np.float64) - t)[hole] ** 2).mean()) if hole.any() else np.nan
            f1, pr, rc = edge_stats(p, t, m)
            rows.append({"edge_f1": f1, "edge_p": pr, "edge_r": rc,
                         "edge_f1_tol1": edge_stats(p, t, m, tol=1)[0],
                         "lpips": whole, "lpips_hole": float(lmap[hole].mean()) if hole.any() else np.nan,
                         "psnr": 10 * np.log10(255.0 ** 2 / max(mse, 1e-10)),
                         "ssim_hole": ssim_hole(p, t, m),
                         "ink": float((t[hole] < 102).mean()) if hole.any() else 0.0})
        per[n] = rows
    np.savez(os.path.join(HERE, f"perrow_{protocol}.npz"),
             **{f"{n}__{k}": np.array([x[k] for x in r]) for n, r in per.items() for k in KEYS + ("ink",)})
    stratum = lambda v: "sparse" if v < 0.05 else ("moderate" if v < 0.20 else "dense")
    res = {"protocol": protocol, "models": {}, "paired": {}}
    for n, rows in per.items():
        r = {"n": len(rows), **{k: float(np.nanmean([x[k] for x in rows])) for k in KEYS}, "strata": {}}
        for s in ("sparse", "moderate", "dense"):
            b = [x["edge_f1"] for x in rows if stratum(x["ink"]) == s]
            r["strata"][s] = {"n": len(b), "edge_f1": float(np.mean(b)) if b else None}
        res["models"][n] = r
    rng = np.random.default_rng(0)
    pv = {}
    for a, b in CONTRASTS:
        if a not in per or b not in per:
            continue
        nn_ = min(len(per[a]), len(per[b]))
        for k in ("edge_f1", "lpips_hole", "lpips"):
            x = np.array([r[k] for r in per[a][:nn_]]) - np.array([r[k] for r in per[b][:nn_]])
            x = x[~np.isnan(x)]
            bm = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
            nz = x[x != 0]
            key = f"{a}-{b}:{k}"
            better = (x > 0) if k == "edge_f1" else (x < 0)
            res["paired"][key] = {"n": int(len(x)), "mean": float(x.mean()),
                                  "ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                                  "p": float(wilcoxon(nz).pvalue) if len(nz) > 10 else 1.0,
                                  "first_strictly_better": float(better.mean()), "ties": float((x == 0).mean())}
            pv[key] = res["paired"][key]["p"]
    run_max = 0.0
    for r_, key in enumerate(sorted(pv, key=pv.get)):      # Holm
        run_max = max(run_max, min(1.0, (len(pv) - r_) * pv[key]))
        res["paired"][key]["p_holm"] = run_max
    json.dump(res, open(os.path.join(HERE, f"results_{protocol}.json"), "w"), indent=1)
    for n, r in sorted(res["models"].items(), key=lambda kv: -kv[1]["edge_f1"]):
        print(f"{n:11s} n={r['n']:4d} EdgeF1={r['edge_f1']:.4f} LPIPS_hole={r['lpips_hole']:.4f} "
              f"LPIPS={r['lpips']:.4f} PSNR={r['psnr']:.2f} SSIM_hole={r['ssim_hole']:.4f}")


def subset150():
    from scipy.stats import wilcoxon
    d = np.load(os.path.join(HERE, "perrow_native_test.npz"))
    names = sorted({k.split("__")[0] for k in d.files})
    out = {"models": {}, "paired": {}}
    for m in names:
        out["models"][m] = {k: float(np.nanmean(d[f"{m}__{k}"][:DIFFUSION_N])) for k in KEYS}
    rng = np.random.default_rng(0)
    # pair order fixes the bootstrap draws; it is the order used for the paper
    pairs = []
    for b in ("moebius", "sd15"):
        pairs += [("zs_lama", b, "edge_f1"), ("zs_lama", b, "lpips_hole"),
                  ("ffc_gan", b, "edge_f1"), ("ffc_gan", b, "lpips_hole")]
    pairs += [("pconv", "moebius", k) for k in ("psnr", "edge_f1", "lpips_hole", "ssim_hole")]
    for a, b, k in pairs:
        if a in names and b in names:
            x = d[f"{a}__{k}"][:DIFFUSION_N] - d[f"{b}__{k}"][:DIFFUSION_N]
            x = x[~np.isnan(x)]
            bm = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
            out["paired"][f"{a}-{b}:{k}"] = [float(x.mean()), float(np.percentile(bm, 2.5)),
                                             float(np.percentile(bm, 97.5)), float(wilcoxon(x[x != 0]).pvalue)]
    json.dump(out, open(os.path.join(HERE, "results_native_test_subset150.json"), "w"), indent=1)
    for m, r in out["models"].items():
        print(f"{m:11s} EdgeF1={r['edge_f1']:.3f} LPIPS_hole={r['lpips_hole']:.3f} PSNR={r['psnr']:.2f}")


def whitefill(protocol):
    """Hole-fill pitfall: zero-shot LaMa given white-filled holes (the convention
    of our own models) against its own zero fill. Needs `run <protocol> zs_lama`."""
    import torch
    import lpips
    path = os.path.join(OUT, protocol + "_extra", "zs_lama_whitefill.npz")
    if not os.path.exists(path):
        run(protocol, "zs_lama", fill_override=1.0, out_name="zs_lama_whitefill")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp_map = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(dev).eval()
    imgs, masks = load_protocol(protocol)
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 127.5 - 1)[None, None].repeat(1, 3, 1, 1).to(dev)
    res = {}
    for tag, f in (("white_fill", path), ("zero_fill", os.path.join(OUT, protocol, "zs_lama.npz"))):
        O = np.load(f)["out"]
        f1s, lps, psnrs = [], [], []
        for i in range(len(O)):
            p, t, m = O[i], imgs[i], masks[i]
            hole = m > 0
            f1s.append(edge_stats(p, t, m)[0])
            with torch.no_grad():
                lmap = lp_map(T(p), T(t))[0, 0].cpu().numpy()
            lps.append(float(lmap[hole].mean()) if hole.any() else np.nan)
            mse = float(((p.astype(np.float64) - t)[hole] ** 2).mean()) if hole.any() else np.nan
            psnrs.append(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)) if hole.any() else np.nan)
        res[tag] = {"n": len(O), "edge_f1": float(np.mean(f1s)), "lpips_hole": float(np.nanmean(lps)),
                    "psnr": float(np.nanmean(psnrs)), "per_crop_edge_f1": f1s}
    w, z = np.array(res["white_fill"]["per_crop_edge_f1"]), np.array(res["zero_fill"]["per_crop_edge_f1"])
    res["share_worse_with_white_fill"] = float((w < z).mean())
    json.dump(res, open(os.path.join(HERE, f"results_{protocol}_whitefill.json"), "w"), indent=1)
    for tag in ("zero_fill", "white_fill"):
        r = res[tag]
        print(f"{tag:10s} EdgeF1={r['edge_f1']:.3f} LPIPS_hole={r['lpips_hole']:.3f} PSNR={r['psnr']:.2f}")
    print(f"white fill worse on {100 * res['share_worse_with_white_fill']:.0f}% of crops")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "run":
        run(sys.argv[2], sys.argv[3])
    elif c == "score":
        score(sys.argv[2])
    elif c == "subset150":
        subset150()
    elif c == "whitefill":
        whitefill(sys.argv[2])
