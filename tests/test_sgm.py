"""CPU checks for the SGM baseline port (src/agnosia/baselines/sgm.py). No GPU, no downloads: the tiny random LLaVA
of test_encoder_unlearn, saved to a temporary checkpoint for the export.

    PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests/test_sgm.py -q

  auroc    neuron_auroc equals the pairwise definition P(pos > neg) + P(tie) / 2
  damping  alpha = 2 (1 - AUROC) above the threshold, 1 elsewhere (official)
  export   on a saved tiny LLaVA: the damped LM MLP rows are scaled by alpha, every other tensor is bit-identical, and
           the hooked model (output x alpha, the official intervention) equals the exported weights
"""

import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent))

from agnosia.baselines import sgm  # noqa: E402
from test_encoder_unlearn import tiny_llava  # noqa: E402


def test_auroc_pairwise():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, size=(30, 4)).astype(float)  # ties on purpose
    y = np.array([1] * 12 + [0] * 18)
    got = sgm.neuron_auroc(x, y)
    p, n = x[y == 1], x[y == 0]
    want = ((p[:, None] > n[None]).mean((0, 1)) + 0.5 * (p[:, None] == n[None]).mean((0, 1)))
    np.testing.assert_allclose(got, want)


def test_damping():
    a = np.array([0.3, 0.5, 0.6, 0.9])
    np.testing.assert_allclose(sgm.damping(a, 0.5), [1, 1, 0.8, 0.2])
    np.testing.assert_allclose(sgm.damping(a, 0.7), [1, 1, 1, 0.2])


class StubAdapter:
    tower_prefix = "vision_tower."

    def __init__(self, model_id):
        self.model_id = model_id


def test_export_scales_rows(tmp_path):
    from safetensors import safe_open

    model = tiny_llava()
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)
    with safe_open(ckpt / "model.safetensors", framework="pt") as f:
        orig = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    g = torch.Generator().manual_seed(4)
    auroc = {f"{i}.mlp.{p}": torch.rand(16 if p == "down_proj" else 32, generator=g) for i in (0, 1) for p in sgm.PROJS}
    (tmp_path / "sgm").mkdir()
    torch.save({"model_id": str(ckpt), "auroc": auroc}, tmp_path / "sgm" / "auroc_x.pt")
    cfg = OmegaConf.create({"threshold": 0.6, "out": str(tmp_path / "out"), "paths": {"root": str(tmp_path)}})
    sgm.export(cfg, StubAdapter(str(ckpt)), "x")
    with safe_open(tmp_path / "out" / "model.safetensors", framework="pt") as f:
        new = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    for k, t in orig.items():
        mod = next((m for m in auroc if k == f"language_model.model.layers.{m}.weight"), None)
        if mod is None:
            assert torch.equal(new[k], t), k
        else:
            alpha = torch.from_numpy(sgm.damping(auroc[mod].numpy(), 0.6))
            torch.testing.assert_close(new[k], (t.float() * alpha[:, None]).to(t.dtype))
    # the official intervention (hooks scaling the outputs) equals the exported weights
    from transformers import LlavaForConditionalGeneration

    hooked = tiny_llava()
    _, layers = sgm.lm_layers(hooked)
    for m, a in auroc.items():
        i, _, p = m.split(".")
        al = torch.from_numpy(sgm.damping(a.numpy(), 0.6))
        getattr(layers[int(i)].mlp, p).register_forward_hook(lambda mod, inp, o, al=al: o * al)
    edited = LlavaForConditionalGeneration.from_pretrained(tmp_path / "out").eval()
    ids = torch.tensor([[1, 5, 6, 7, 8, 9]])
    with torch.no_grad():
        a = hooked.language_model(input_ids=ids).logits
        b = edited.language_model(input_ids=ids).logits
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
