"""CPU checks for the MANU baseline port (src/agnosia/baselines/manu.py). No GPU, no downloads: the tiny random
LLaVA of test_encoder_unlearn, saved to a temporary checkpoint for the export.

    PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests/test_manu.py -q

  stats     ChannelStats = mean |a|, std, rms per channel over all tokens (clamped as the official code)
  score     combined_score / top_mask: the official formula and a global top-p% over all linears of a group
  layers    lm_layers finds the LM decoder layers of LLaVA (not the vision tower); lm_ckpt_key matches exactly one key
  collect   hooks on the tiny LLaVA's LM MLPs record a text-only forward
  export    on a saved tiny LLaVA: masked rows are zero in the slim export, the rest is bit-identical, and the vision
            delta (orig - pruned) holds exactly the zeroed vision rows
"""

import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent))

from agnosia.baselines import manu  # noqa: E402
from test_encoder_unlearn import tiny_llava  # noqa: E402


def test_channel_stats():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(3, 7, 5, generator=g) * 4
    a[0, 0, 0] = 5e3  # clamped to 1e3
    s = manu.ChannelStats()
    s.add(a[:2])
    s.add(a[2:])
    x = a.reshape(-1, 5).double().clamp(-1e3, 1e3)
    m = s.metrics()
    torch.testing.assert_close(m["abs"], x.abs().mean(0))
    torch.testing.assert_close(m["rms"], x.pow(2).mean(0).sqrt())
    torch.testing.assert_close(m["std"], x.std(0, unbiased=False))


def test_score_and_mask():
    f = {"abs": torch.tensor([2.0, 1.0]), "std": torch.tensor([1.0, 1.0]), "rms": torch.tensor([3.0, 1.0])}
    r = {"abs": torch.tensor([1.0, 1.0]), "std": torch.tensor([1.0, 2.0]), "rms": torch.tensor([1.0, 1.0])}
    sc = manu.combined_score(f, r)
    want = torch.tensor([2 * (2 / (1 + 1e-5) - 1) + 2 * (1 / (1 + 1e-5) - 1) + 2 * (3 / (1 + 1e-5) - 1),
                         2 * (1 / (1 + 1e-5) - 1) + 2 * (1 / (2 + 1e-5) - 1) + 2 * (1 / (1 + 1e-5) - 1)])
    torch.testing.assert_close(sc, want)
    scores = {"a": torch.arange(10.0), "b": torch.arange(10.0, 30.0)}
    m = manu.top_mask(scores, 10)  # 3 of 30 channels: the largest overall, all in b
    assert int(m["a"].sum()) == 0 and m["b"].nonzero().flatten().tolist() == [17, 18, 19]
    with pytest.raises(ValueError):
        manu.top_mask(scores, 1)


def test_lm_layers_and_keys():
    model = tiny_llava()
    name, layers = manu.lm_layers(model)
    assert "vision" not in name and len(layers) == 2 and hasattr(layers[0].mlp, "down_proj")
    keys = ["vision_tower.vision_model.encoder.layers.1.mlp.fc1.weight", "language_model.model.layers.1.mlp.down_proj.weight",
            "language_model.model.layers.11.mlp.down_proj.weight"]
    assert manu.lm_ckpt_key(keys, 1, "down_proj", "weight") == "language_model.model.layers.1.mlp.down_proj.weight"
    with pytest.raises(KeyError):
        manu.lm_ckpt_key(keys, 1, "up_proj", "weight")


def test_collect_text_forward():
    model = tiny_llava()
    name, layers = manu.lm_layers(model)
    decoder = dict(model.named_modules())[name.rsplit(".", 1)[0]]
    lin = {"down": layers[1].mlp.down_proj}
    ids = torch.tensor([[1, 5, 6, 7, 8]])
    st = manu.collect(lin, lambda i: decoder(input_ids=i, use_cache=False), [ids, ids])
    assert st["down"]["abs"].shape == (16,) and torch.isfinite(st["down"]["rms"]).all()
    assert not layers[1].mlp.down_proj._forward_hooks  # hooks removed


class StubAdapter:
    tower_prefix = "vision_tower."

    def __init__(self, model_id):
        self.model_id = model_id


def test_export_zeroes_masked_rows(tmp_path):
    from safetensors import safe_open

    model = tiny_llava()
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)
    with safe_open(ckpt / "model.safetensors", framework="pt") as f:
        orig = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    g = torch.Generator().manual_seed(3)
    vis = {f"vision_model.encoder.layers.{b}.mlp.{p}": torch.rand(32 if p == "fc1" else 16, generator=g)
           for b in (1, 2) for p in ("fc1", "fc2")}
    lm = {f"{i}.mlp.{p}": torch.rand(32 if p != "down_proj" else 16, generator=g) for i in (0, 1)
          for p in ("gate_proj", "up_proj", "down_proj")}
    (tmp_path / "manu").mkdir()
    torch.save({"model_id": str(ckpt), "vision": vis, "lm": lm}, tmp_path / "manu" / "scores_x.pt")
    (tmp_path / "deltas").mkdir()
    cfg = OmegaConf.create({"percent": 10, "out": str(tmp_path / "out"),
                            "paths": {"root": str(tmp_path), "deltas": str(tmp_path / "deltas")}})
    manu.export(cfg, StubAdapter(str(ckpt)), "x")
    with safe_open(tmp_path / "out" / "model.safetensors", framework="pt") as f:
        new = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    vm, lmm = manu.top_mask(vis, 10), manu.top_mask(lm, 10)
    want = {"vision_tower." + k + ".weight": m for k, m in vm.items()}
    want |= {"vision_tower." + k + ".bias": m for k, m in vm.items()}
    want |= {f"language_model.model.layers.{k}.weight": m for k, m in lmm.items()}
    assert sum(int(m.sum()) for m in vm.values()) == int(0.1 * 96) and sum(int(m.sum()) for m in lmm.values()) == int(0.1 * 160)
    for k, t in orig.items():
        if k in want:
            m = want[k]
            assert (new[k][m] == 0).all() and torch.equal(new[k][~m], t[~m]), k
        else:
            assert torch.equal(new[k], t), k
    delta = torch.load(tmp_path / "deltas" / "BL_x_manu_p10.pt")
    assert set(delta) == {k[len("vision_tower."):] for k in want if k.startswith("vision_tower.")}
    for k, d in delta.items():
        torch.testing.assert_close(d, orig["vision_tower." + k].float() - new["vision_tower." + k].float())
