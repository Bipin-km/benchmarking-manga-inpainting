"""
Stable Diffusion 1.5 inpainting, zero-shot, as used in the paper
(`python eval/evaluate.py run native_test sd15`, first 150 crops).

`DiffusionZeroShotG` wraps a diffusers `StableDiffusionInpaintPipeline` in the
shared `forward(x)` contract (x = [B,2,H,W]: masked grayscale in [-1,1] plus a
1 = hole mask; output [B,1,H,W] in [-1,1]). Grayscale is replicated to RGB, the
pipeline runs at 512x512 (the native crop size, so no resizing happens on the
native protocol) with an empty prompt, DPM-Solver++ (set in evaluate.py), 20
steps, guidance 1.0 and a fixed seed (42) for every call; the output is
converted back to grayscale with BT.601 luma weights. The pipeline applies the
mask itself, so the fill value of the input hole does not matter.

MODEL_ID is a community mirror of the original runwayml checkpoint, loaded as
the fp16 variant. If it is unavailable, "sd-legacy/stable-diffusion-inpainting"
hosts the same weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

SD_SIZE = 512
NUM_STEPS = 20
GUIDANCE_SCALE = 1.0  # near-unconditional fill with an empty prompt
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
GEN_SEED = 42


class DiffusionZeroShotG(nn.Module):
    """Wraps a diffusers `StableDiffusionInpaintPipeline` in this codebase's
    shared `forward(x)` contract (x=[B,2,H,W]: 1ch masked grayscale [-1,1] +
    1ch mask, out [B,1,H,W] [-1,1]) so eval/evaluate.py runs it like
    every other model. Every call reseeds with the same fixed seed."""

    def __init__(self, pipe, sd_size=SD_SIZE, num_steps=NUM_STEPS,
                guidance_scale=GUIDANCE_SCALE, seed=GEN_SEED):
        super().__init__()
        self.pipe = pipe
        self.sd_size = sd_size
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale
        self.seed = seed

    @torch.no_grad()
    def forward(self, x):
        masked, mask = x[:, 0:1], x[:, 1:2]
        B, _, H, W = masked.shape
        device = masked.device

        img01 = ((masked + 1) / 2).clamp(0, 1)
        img_rgb = img01.repeat(1, 3, 1, 1)
        img_rgb_r = F.interpolate(img_rgb, size=(self.sd_size, self.sd_size),
                                  mode="bilinear", align_corners=False).clamp(0, 1)
        mask_r = F.interpolate(mask.float(), size=(self.sd_size, self.sd_size), mode="nearest")

        pil_imgs = [TF.to_pil_image(img_rgb_r[b].cpu()) for b in range(B)]
        pil_masks = [TF.to_pil_image(mask_r[b].cpu()) for b in range(B)]

        gen = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(self.seed)
        # Diffusion's own internal precision is pipeline-managed (fp16
        # weights loaded explicitly below); disabling ambient autocast here
        # avoids double-casting, same defensive pattern this codebase uses
        # around every other frozen pretrained-photo-domain backbone.
        with torch.amp.autocast(device.type, enabled=False):
            result = self.pipe(
                prompt=[""] * B, image=pil_imgs, mask_image=pil_masks,
                num_inference_steps=self.num_steps, guidance_scale=self.guidance_scale,
                height=self.sd_size, width=self.sd_size,
                generator=gen, output_type="pt",
            ).images

        # `output_type="pt"` returns a (B,3,H,W) tensor in modern diffusers;
        # defensive fallback to a PIL-list return for older/mismatched
        # versions, since this path is untested against the real package.
        if torch.is_tensor(result):
            out = result
        else:
            out = torch.stack([TF.to_tensor(im) for im in result])

        out = out.to(device=device, dtype=torch.float32)
        out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        gray01 = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        return (gray01.clamp(0, 1) * 2 - 1).clamp(-1, 1)
