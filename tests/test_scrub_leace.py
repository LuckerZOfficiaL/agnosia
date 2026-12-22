"""CPU checks for the LEACE concept-scrubbing baseline (src/agnosia/baselines/scrub_leace.py). No GPU, no downloads:
the tiny random LLaVA of test_encoder_unlearn.

    PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests/test_scrub_leace.py -q

  eraser    shrunk LEACE makes every class mean equal (the guarantee step 2 also gives)
  tokens    scrub_tokens: the patch eraser acts on patch tokens, the CLS eraser on CLS
  fit       fit_scrub on a tiny LLaVA tower: after each fitted block, the pooled class means of the scrubbed outputs
            are equal
  hooks     register_scrub_hooks reproduces the fitted scrubbing on hidden_states[vision_feature_layer] (what LLaVA
            reads), and leaves the input of the first scrubbed block untouched
  vllm      install_vllm on a fake vLLM-style model (blocks returning a tensor, as CLIP / Qwen / InternS1, or a tuple,
            as SigLIP): the right block list is found, the erasers act after their blocks, scrub_calls counts the calls
  probe     readout_probe.layer_features with the erasers gives equal pooled class means after the scrubbed blocks
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from agnosia.baselines import scrub_leace
from agnosia.baselines.leace_vlm import fit_leace_shrunk
from agnosia.baselines.scrub_leace import erase, fit_scrub, max_gap, pooled, scrub_tokens
from test_encoder_unlearn import tiny_llava


def classes(n=330, d=16, k=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    groups = torch.arange(n) % k
    X = torch.randn(n, d, generator=g, dtype=torch.float64) + 3 * torch.randn(k, d, generator=g, dtype=torch.float64)[groups]
    return X, groups


def test_eraser_equalizes_class_means():
    X, groups = classes()
    Q, L, mu = fit_leace_shrunk(X, torch.nn.functional.one_hot(groups).double(), shrinkage=0.1)
    Xe = erase(X, {"Q": Q, "L": L, "mu": mu})
    assert max_gap(X, groups, 10) > 1.0
    assert max_gap(Xe, groups, 10) < 1e-8


class TinyAdapter:
    """The Llava15Adapter interface on the tiny LLaVA tower (CLS at 0)."""
    name, cls_index = "llava15", 0

    def __init__(self, tower):
        self.tower = tower

    def context(self, n):
        return None

    def embed(self, px):
        vm = self.tower.vision_model
        return vm.pre_layrnorm(vm.embeddings(px))

    def run_blocks(self, h, start, end, ctx):
        for i in range(start, end + 1):
            h = self.tower.vision_model.encoder.layers[i](h, None, None)[0]
        return h

    def patch_tokens(self, h):
        return h[:, 1:]

    def views(self, imgs):
        return torch.stack(imgs), torch.arange(len(imgs))


def test_scrub_tokens_routes_cls_and_patches():
    g = torch.Generator().manual_seed(2)
    er = {p: {"Q": torch.randn(16, 3, generator=g), "L": torch.randn(16, 3, generator=g), "mu": torch.randn(16, generator=g)}
          for p in ("patch_mean", "cls")}
    x = torch.randn(4, 5, 16, generator=g)
    y = scrub_tokens(TinyAdapter(None), x, er)
    torch.testing.assert_close(y[:, 1:], erase(x[:, 1:], er["patch_mean"]))
    torch.testing.assert_close(y[:, 0], erase(x[:, 0], er["cls"]))


def fitted(monkeypatch, n=44):
    monkeypatch.setattr(scrub_leace, "device", torch.device("cpu"))
    model = tiny_llava()
    ad = TinyAdapter(model.vision_tower)
    px = torch.randn(n, 3, 28, 28, generator=torch.Generator().manual_seed(3))
    groups = torch.arange(n) % 11
    px = px + 0.5 * groups[:, None, None, None].float()  # class-dependent images, so the class means differ
    with torch.no_grad():
        h1 = ad.run_blocks(ad.embed(px), 0, 0, None)  # tokens entering block 1
    er = fit_scrub(ad, h1, torch.arange(n), groups, 10, [1, 2], ["patch_mean", "cls"], 8, 0.1)
    return model, ad, px, groups, h1, er


def test_fit_equalizes_pooled_means(monkeypatch):
    model, ad, px, groups, h1, er = fitted(monkeypatch)
    h = h1
    with torch.no_grad():
        for b in (1, 2):
            out = ad.run_blocks(h, b, b, None)
            h = scrub_tokens(ad, out, er[b])
            for p in ("patch_mean", "cls"):
                assert max_gap(pooled(ad, out, p).double(), groups, 10) > 1e-3
                assert max_gap(pooled(ad, h, p).double(), groups, 10) < 1e-4, (b, p)


def test_hooks_reproduce_fit(monkeypatch, tmp_path):
    from agnosia.scripts.caption_vhd11k import register_scrub_hooks

    model, ad, px, groups, h1, er = fitted(monkeypatch)
    with torch.no_grad():
        want = scrub_tokens(ad, ad.run_blocks(scrub_tokens(ad, ad.run_blocks(h1, 1, 1, None), er[1]), 2, 2, None), er[2])
        before = model.vision_tower(px, output_hidden_states=True).hidden_states
    f = tmp_path / "s.scrub.pt"
    torch.save({"model": "llava15", "blocks": [1, 2], "pools": ["patch_mean", "cls"], "erasers": er}, f)
    register_scrub_hooks(model, str(f))
    with torch.no_grad():
        hs = model.vision_tower(px, output_hidden_states=True).hidden_states
    layer = model.config.vision_feature_layer  # -2: the output of block 2 of 4
    torch.testing.assert_close(hs[layer], want, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(hs[1], before[1])  # input of block 1 (output of block 0) is not scrubbed
    assert (hs[layer] - before[layer]).abs().max() > 1e-3


class Block(torch.nn.Module):
    def __init__(self, d, tup):
        super().__init__()
        self.lin, self.tup = torch.nn.Linear(d, d), tup

    def forward(self, x):
        y = x + torch.tanh(self.lin(x))
        return (y, None) if self.tup else y


class CompiledBlock(Block):
    """As vLLM's @support_torch_compile blocks when not compiled (Qwen2.5-VL / Qwen3-VL vision blocks): __call__ goes
    straight to forward, so module hooks never run."""

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def fake_vllm(cls_name, tup, d=16, n=4, block=Block):
    enc = type(cls_name, (torch.nn.Module,), {})()
    setattr(enc, {"InternS1VisionEncoder": "layer"}.get(cls_name, "layers" if "Encoder" in cls_name else "blocks"),
            torch.nn.ModuleList(block(d, tup) for _ in range(n)))
    model = torch.nn.Module()
    model.vision = torch.nn.Module()
    model.vision.encoder = enc
    return model


def test_install_vllm(tmp_path):
    from agnosia.baselines.scrub_hooks import install_vllm, scrub_calls, vision_blocks

    torch.manual_seed(0)
    g = torch.Generator().manual_seed(5)
    for cls_name, tup, pools, block in (("CLIPEncoder", False, ("patch_mean", "cls"), Block),
                                        ("SiglipEncoder", True, ("patch_mean",), Block),
                                        ("Qwen2_5_VisionTransformer", False, ("patch_mean",), CompiledBlock),
                                        ("Qwen3_VisionTransformer", False, ("patch_mean",), CompiledBlock),
                                        ("InternS1VisionEncoder", False, ("patch_mean", "cls"), Block)):
        model = fake_vllm(cls_name, tup, block=block)
        er = {b: {p: {"Q": torch.randn(16, 3, generator=g), "L": torch.randn(16, 3, generator=g), "mu": torch.randn(16, generator=g)}
                  for p in pools} for b in (1, 2)}
        f = tmp_path / f"{cls_name}.scrub.pt"
        torch.save({"model": "x", "blocks": [1, 2], "erasers": er}, f)
        _, blocks = vision_blocks(model)
        x = torch.randn(2, 5, 16, generator=g)
        with torch.no_grad():
            want = x
            for b, blk in enumerate(blocks):
                out = blk(want)
                want = out[0] if tup else out
                if b in er:
                    want = scrub_tokens(TinyAdapter(None), want, er[b]) if "cls" in pools else erase(want, er[b]["patch_mean"])
            assert "blocks 1-2" in install_vllm(model, str(f))
            h = x
            for blk in blocks:
                out = blk(h)
                h = out[0] if tup else out
        torch.testing.assert_close(h, want)
        assert scrub_calls(model) == {1: 1, 2: 1}


def test_probe_features_scrubbed(monkeypatch):
    from agnosia.scripts import readout_probe

    model, ad, px, groups, h1, er = fitted(monkeypatch)
    monkeypatch.setattr(readout_probe, "device", torch.device("cpu"))
    ds = [(px[i], None) for i in range(len(px))]
    with torch.no_grad():
        plain = readout_probe.layer_features(ad, ds, [2, 3], 8)
        scrubbed = readout_probe.layer_features(ad, ds, [2, 3], 8, er)
    for l in (2, 3):  # layer l = output of block l-1: blocks 1 and 2 are scrubbed
        assert max_gap(plain[l].double(), groups, 10) > 1e-3
        assert max_gap(scrubbed[l].double(), groups, 10) < 1e-4, l
