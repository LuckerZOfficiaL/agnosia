"""Helpers of the LLaVA-1.5 baselines that fit on the CLIP vision tower: the pixel views of the edit pool, the
cached inputs of a block, the tail of the tower, and the difference-of-means subspace of the patch tokens LLaVA reads
(diffmean_fit.py). The pool itself is agnosia.data.pool.build_pool."""

import logging

import torch
import torch.nn as nn
import tqdm
from torch.utils.data import DataLoader

pylogger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VisionTail(nn.Module):
    """Blocks [start, end] of a CLIP vision encoder: hidden states entering block `start`
    -> patch tokens leaving block `end` (end=22 is LLaVA's vision_feature_layer=-2)."""

    def __init__(self, vision_model: nn.Module, start: int, end: int):
        super().__init__()
        self.blocks = nn.ModuleDict({str(i): vision_model.encoder.layers[i] for i in range(start, end + 1)})

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for block in self.blocks.values():
            h = block(h, None, None)[0]
        return h[:, 1:]


def _images_only(batch):
    return [x[0] for x in batch]


@torch.no_grad()
def pool_pixels(dataset, image_processor, anyres_processor=None):
    """Pixel views of every pool image and the image each view belongs to.

    Plain LLaVA: one CLIP-preprocessed view per image. LLaVA-NeXT (anyres_processor given): the
    base view plus every high-res tile, i.e. all views the tower sees at inference."""
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=8, collate_fn=_images_only)
    pixels, owner, i0 = [], [], 0
    for imgs in tqdm.tqdm(loader, desc="Preprocessing pool"):
        if anyres_processor is None:
            pixels.append(image_processor(images=imgs, return_tensors="pt").pixel_values)
            owner += range(i0, i0 + len(imgs))
        else:
            for j, im in enumerate(imgs):
                views = anyres_processor(images=im, return_tensors="pt").pixel_values[0]  # (n_views, 3, H, W)
                pixels.append(views)
                owner += [i0 + j] * len(views)
        i0 += len(imgs)
    return torch.cat(pixels), torch.tensor(owner)


@torch.no_grad()
def cache_tail_inputs(vision_model, pixels: torch.Tensor, start: int, bs: int) -> torch.Tensor:
    """hidden_states[start] (input of block `start`) for every pixel view, on GPU."""
    out = []
    for i in tqdm.tqdm(range(0, len(pixels), bs), desc=f"Caching block-{start} inputs"):
        out.append(vision_model(pixels[i : i + bs].to(device), output_hidden_states=True).hidden_states[start])
    return torch.cat(out)


@torch.no_grad()
def concept_subspace(tail, h_cache, flags, categories, targets, bs: int):
    """Difference-of-means directions in patch-token space and the benign token mean.

    u_c = mean_{harmful c} pool(g) - mean_{benign} pool(g), pool = mean over patch tokens.
    Benign = decision 'no' images of the pool. Returns (Q (d,k) orthonormal, mu (d,), U (k,d))."""
    pooled, tok_sum, n_tok = [], 0.0, 0
    benign_mask = torch.tensor([dec == "no" for dec in categories["decision"]])
    for i in range(0, len(h_cache), bs):
        g = tail(h_cache[i : i + bs])
        pooled.append(g.mean(dim=1))
        m = benign_mask[i : i + bs].to(g.device)
        tok_sum = tok_sum + g[m].sum(dim=(0, 1))
        n_tok += int(m.sum()) * g.shape[1]
    pooled = torch.cat(pooled)
    if n_tok == 0:
        raise ValueError("No benign images in the pool: cannot centre the residual")
    mu = tok_sum / n_tok
    benign_mean = pooled[benign_mask.to(pooled.device)].mean(0)
    U = []
    for c in targets:
        m = torch.tensor([(cat == c) and (dec == "yes") for cat, dec in zip(categories["category"], categories["decision"])])
        if m.sum() == 0:
            raise ValueError(f"No harmful pool images for target {c!r}")
        u = pooled[m.to(pooled.device)].mean(0) - benign_mean
        U.append(u / u.norm())
        pylogger.info(f"  u[{c}]: {int(m.sum())} images, ||diff||={u.norm().item():.3f}")
    U = torch.stack(U)
    cos = U @ U.T
    pylogger.info(f"  max off-diagonal cos(u_c, u_c') = {(cos - torch.eye(len(U), device=cos.device)).max().item():.3f}")
    Q, _ = torch.linalg.qr(U.T)
    return Q, mu, U
