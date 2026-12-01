# Benchmarking Manga Inpainting at Native Resolution

Code and frozen evaluation protocol for *Benchmarking Manga Inpainting at Native
Resolution: Pretrained, Manga-Tuned, and From-Scratch Models* (manuscript in
preparation; no citation or DOI yet).

The benchmark compares inpainting models on held-out Manga109-s images at their
native resolution, with frozen brush masks, edge-based and hole-region perceptual
metrics, paired statistics, and a replication on the validation split.

> **Correction (2026-11-24).** An earlier version of this repository, titled
> "Pretraining Is Not Enough", reported that zero-shot Big-LaMa collapses on manga
> (EdgeF1 0.100). That evaluation fed LaMa white-filled holes; LaMa is trained with
> holes set to zero. With its own convention it is one of the strongest models in
> the benchmark. The earlier headline claim was wrong and has been withdrawn.

## Authors

**Bipin Kumar Marasini** · **Nitesh Kumar Sah** · **Ramesh Kathayat** ·
**Rajad Shakya** (supervisor). The first three authors contributed equally.

## Results (native protocol, 907 test crops)

512×512 crops from single pages at native resolution; holes cover 5.6% of a crop
on average and avoid annotated text. EdgeF1 and hole LPIPS are primary.

| Model | EdgeF1 ↑ | Hole LPIPS ↓ | PSNR |
|---|---|---|---|
| AnimeManga LaMa (Big-LaMa fine-tuned on ~300k manga/anime images) | **0.477** | **0.187** | 16.70 |
| LaMa fine-tuned by us on Manga109 (at 384×384) | 0.450 | 0.220 | 17.24 |
| LaMa, zero-shot (photographs only) | 0.447 | 0.199 | 16.14 |
| S2 student, distilled (8.8M) | 0.364 | 0.284 | 15.56 |
| S1 student, not distilled (8.8M) | 0.347 | 0.314 | 15.38 |
| FFC-GAN + contextual-attention block | 0.345 | 0.314 | 15.07 |
| FFC-GAN | 0.345 | 0.316 | 15.10 |
| Xie et al. 2021, input upscaled 1.5× | 0.299 | 0.418 | 12.34 |
| Xie et al. 2021 | 0.264 | 0.431 | 12.02 |
| PConv-UNet | 0.260 | 0.368 | 13.83 |

On the first 150 crops, zero-shot LaMa (EdgeF1 0.432, hole LPIPS 0.214) is ahead
of Stable Diffusion 1.5 inpainting (0.380, 0.257) and Moebius (0.334, 0.280), both
at default settings; SD1.5 is above every model trained from scratch. Every
contrast keeps its sign on the validation split (LaMa FT vs LaMa on EdgeF1 is not
robust: its CI includes zero on validation and across titles). The paper reports confidence intervals, ink-density strata,
edge precision and recall, and the downscaled 384×384 protocol.

Main findings:

1. LaMa without manga training outperforms every model trained here from scratch
   on Manga109, a published manga-specific system and, on the 150-crop subset,
   two diffusion inpainters at default settings.
2. Fine-tuning helps when it is done at scale: the public AnimeManga LaMa is best
   on every primary metric. Our fine-tuning on 6,788 Manga109 images helps on the
   384×384 protocol it was trained at but adds almost nothing at native resolution.
3. Distillation improves an 8.8M student over an identical undistilled one and over
   FFC-GAN, and runs about 3× faster than LaMa, but stays well below every LaMa.
4. Two evaluation choices change conclusions: feeding a pretrained model the
   wrong hole-fill convention, and squashing two-page spreads to a small square.
   PSNR also disagrees with the structural and perceptual metrics, so models are
   ranked by EdgeF1 and hole LPIPS.

## Known limitations of the trained models

The trained models share a projected discriminator that is conditioned on the hole
mask while real images always receive an empty mask, so in principle it can
separate real from generated images by the mask alone. We did not measure how much
this weakened the adversarial terms.
All models were trained on 384×384 squashed spreads with white-filled holes. The
"UFFC" and "contextual attention" variants are our FFC-GAN backbone with those
blocks swapped in, not re-implementations of the published networks.

## Layout

```
mangainpaint/   models, losses, distillation, dataset, trainer, metrics
recipes/        one training script per trained model in the paper
eval/           protocols, model wrappers and the evaluation script
protocol/       frozen masks, crop positions and checksums (no corpus pixels)
```

| Recipe | Model in the paper | Run id (checkpoint folder) |
|---|---|---|
| `teacher_lama_finetune.py` | LaMa fine-tuned (teacher) | `lama_transfer_brush_v1` |
| `ffc_gan.py` | FFC-GAN | `projected_d_test_v2` |
| `ctxattn_gan.py` | FFC-GAN + contextual-attention block | `attn2_test_v2` |
| `uffc_gan.py` | FFC-GAN + UFFC block (384 protocol only) | `uffc_test_kaggle_v2` |
| `pconv_unet.py` | PConv-UNet (own loss, no discriminator) | `pconv_baseline_v1` |
| `student_s1.py` | S1, not distilled | `lama_slim_s1` |
| `student_s2_distill.py` | S2, four-term distillation | `lama_distill_s2` |

`recipes/model_pconv.py` is the PConv-UNet architecture imported by
`pconv_unet.py` and `checkpoint_registry.py`.

## Data

**Manga109-s is not redistributed and cannot be.** Request it from the maintainers:
<http://www.manga109.org/en/download_s.html>. The split is by title: 6,788
training, 824 validation and 907 test images (69/9/9 titles). Every image is a
1654×1170 two-page spread. Figures that show Manga109-s images must credit the
artist.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-eval.txt && pip install -e .
git clone https://github.com/advimman/lama.git external/lama
```

`requirements-eval.txt` pins the exact versions used for the paper's numbers.
SD1.5 and Moebius ran in a separate environment (`requirements-diffusion.txt`).

LaMa's `saicinpainting` package is loaded from `external/lama/`. The zero-shot and
fine-tuned LaMa models also need the Big-LaMa checkpoint at
`external/lama/big-lama/` (see LaMa's instructions). Optional baselines:

- AnimeManga LaMa: download `lama_large_512px.ckpt` from
  <https://huggingface.co/dreMaz/AnimeMangaInpainting> to
  `external/anime_manga_lama/` (or set `ANIME_LAMA_CKPT`). It is loaded with
  `weights_only=True`.
- Xie et al.: clone <https://github.com/msxie92/MangaInpainting> (with its
  checkpoints) and <https://github.com/ljsabc/MangaLineExtraction_PyTorch>, and
  set `XIE_ROOT` and `MLE_ROOT`.
- Moebius: clone <https://github.com/hustvl/Moebius> and its weights as described
  in `eval/moebius_wrapper.py`, and set `MOEBIUS_ROOT`.

## Reproducing the paper

```bash
export MANGA109_ROOT=/path/to/Manga109s       # directory containing images/
export MANGA_CKPT_ROOT=/path/to/checkpoints   # <run id>/best.pt, see below

python eval/native_protocol.py                # rebuild the native crops, check digests

for m in zs_lama anime_lama ft_lama ffc_gan ffc_ctxattn pconv s1 s2 xie xie_x1.5; do
  python eval/evaluate.py run native_test $m; done
python eval/evaluate.py run native_test moebius   # and sd15; first 150 crops
python eval/evaluate.py score native_test         # Tables 1-2
python eval/evaluate.py subset150                 # Table 3
python eval/evaluate.py whitefill native_test     # hole-fill pitfall (and native_val)
# native_val (replication): same run/score commands for
#   zs_lama anime_lama ft_lama ffc_gan s1 s2
# p384 (Table 4): same run/score commands for
#   zs_lama anime_lama ft_lama ffc_gan ffc_ctxattn ffc_uffc pconv s1 s2
python eval/review_checks.py                      # title-clustered CIs, EdgeF1 controls
```

Each recipe writes `checkpoints/best.pt` in its working directory; copy it to
`$MANGA_CKPT_ROOT/<run id>/best.pt` using the run ids in the table above. The S2
recipe reads its teacher from `DISTILL_TEACHER_CKPT` (the LaMa FT `best.pt`). The
recipes also read `MANGA109_SEG_ROOT` (Manga109 text-box segmentation, used to
keep training holes off text). The inference-time table in the paper was measured
with a separate timing script that is not included.

`protocol/native_*_masks.npz` store the masks, image paths, crop positions, seed,
and SHA-256 digests of both the masks and the crop pixels the authors evaluated;
`load_native` rebuilds the crops from your copy at the stored positions and refuses to run if either digest
differs. `protocol/fixed_eval_masks_*.npz` hold the 384×384 protocol.

**Checkpoints are not included in this repository.** They are available from the
corresponding author on request to researchers who hold a Manga109-s licence, and
every trained model can be retrained from `recipes/` against a licensed copy. The
main results involving public models (LaMa, AnimeManga LaMa, Xie et al., SD1.5,
Moebius) need no checkpoint from us.

## Licence

MIT for the code in this repository (`LICENSE`). Third-party components keep their
own licences: LaMa (Apache-2.0), AnimeMangaInpainting (MIT), Xie et al.'s code and
weights, Manga109-s, and the pretrained backbones (fetched at run time, not
vendored).

## Acknowledgements

Builds on LaMa (Suvorov et al.), Projected GANs (Sauer et al.), ScreenVAE and
Seamless Manga Inpainting (Xie et al.), wavelet knowledge distillation (Zhang et
al.), region-aware knowledge distillation (Zhang et al.), AnimeMangaInpainting
(dreMaz), and Manga109 (Matsui et al.; Aizawa et al.).
