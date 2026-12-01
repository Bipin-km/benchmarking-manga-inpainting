"""
Xie et al. (SIGGRAPH 2021), "Seamless Manga Inpainting with Semantics
Awareness", wrapped for this repository's generator contract:
forward(x) with x = [B, 2, H, W] (masked grayscale in [-1,1], holes white;
mask with 1 = hole), returning [B, 1, H, W] in [-1,1].

Setup (not vendored):
  git clone https://github.com/msxie92/MangaInpainting  $XIE_ROOT
      (download their MangaInpainting and ScreenVAE checkpoints into
       $XIE_ROOT/checkpoints/mangainpaintor and $XIE_ROOT/checkpoints/ScreenVAE)
  git clone https://github.com/ljsabc/MangaLineExtraction_PyTorch  $MLE_ROOT
      (with its erika.pth weights)

The pipeline follows their test.py: dilate the mask twice, extract structural
lines, encode screentone with ScreenVAE, run the semantic stage, then the
appearance stage, then composite. Lines are extracted from the masked page,
since the page under the hole is not available to an inpainting method. Their
semantic stage samples noise; seed torch before each call for reproducibility.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

XIE_ROOT = os.environ.get("XIE_ROOT", "external/MangaInpainting")
MLE_ROOT = os.environ.get("MLE_ROOT", "external/MangaLineExtraction_PyTorch")
for _p in (XIE_ROOT, MLE_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _Config:
    def __init__(self, device):
        self.PATH = os.path.join(XIE_ROOT, "checkpoints", "mangainpaintor")
        self.GPU = [0]
        self.SHRIK_ITERS = 5
        self.DEVICE = device


class Xie2021G(nn.Module):
    def __init__(self, device):
        super().__init__()
        from src.models import SemanticInpaintingModel, MangaInpaintingModel
        from src.svae import ScreenVAE
        from src.morphology import Dilation2d
        from model_torch import res_skip
        self.device = device
        self.line_net = res_skip().to(device)
        self.line_net.load_state_dict(torch.load(os.path.join(MLE_ROOT, "erika.pth"),
                                                 map_location=device))
        self.line_net.eval()
        cfg = _Config(device)
        self.semantic_model = SemanticInpaintingModel(cfg).to(device)
        self.semantic_model.load()
        self.semantic_model.eval()
        self.manga_model = MangaInpaintingModel(cfg).to(device)
        self.manga_model.load()
        self.manga_model.eval()
        self.screenvae = ScreenVAE(save_dir=os.path.join(XIE_ROOT, "checkpoints", "ScreenVAE")).to(device)
        self.screenvae.eval()
        self.dilate = Dilation2d(1, 1, 3, soft_max=False).to(device)

    def _lines(self, img):
        h, w = img.shape[-2:]
        v = ((img + 1.0) * 127.5).clamp(0, 255)
        rows, cols = int(np.ceil(h / 16)) * 16, int(np.ceil(w / 16)) * 16
        patch = torch.ones((1, 1, rows, cols), dtype=torch.float32, device=self.device)
        patch[0, 0, :h, :w] = v[0, 0]
        y = self.line_net(patch)[:, :, :h, :w].clamp(0, 255) / 255.0 * 2 - 1
        return -y if y.mean().item() == -1 else y

    @torch.no_grad()
    def forward(self, x):
        outs = []
        with torch.amp.autocast(x.device.type, enabled=False):   # NaNs under fp16
            for i in range(x.shape[0]):
                page, m = x[i:i + 1, :1].float(), x[i:i + 1, 1:].float()
                lines = self._lines(page)
                masks = self.dilate(m, iterations=2)
                manga_masked = page * (1 - masks) + masks
                lines_masked = lines * (1 - masks) + masks
                screen_masked = self.screenvae(manga_masked, lines_masked, rep=True)
                screenl, linesl, _ = self.semantic_model.test(screen_masked, lines_masked, masks)
                o = self.manga_model(page, torch.cat([screenl[-1], linesl[-1]], 1), masks)
                outs.append((o * masks + page * (1 - masks)).clamp(-1, 1))
        return torch.cat(outs, 0).to(x.dtype)
