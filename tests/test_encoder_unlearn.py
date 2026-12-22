"""CPU checks for the encoder unlearning baselines (src/agnosia/baselines/encoder_unlearn.py). No GPU, no downloads:
toy tensors, a tiny random module and a tiny random LLaVA built from small configs.

    PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests/test_encoder_unlearn.py -q

  losses      ga / gd / kl / npo values and signs; rmu forget / retain terms; rows of a micro-batch sum to the batch formula; NPO at the reference
              is (2/beta) log 2, tends to GA on sequence log-likelihoods as beta -> 0, its gradient is GA's x 2 sigmoid
  deltas      save_delta -> load_and_apply_delta(lambda=1) gives the trained weights; the slim export export.py uses
              (slim.export_delta) writes the trained weights in the stored dtype and leaves every other tensor alone
  gradients   tiny LLaVA (transformers' own forward, lm_head trick, checkpointing, bf16 autocast): the LM loss reaches
              exactly the selected encoder MLP tensors; an unread block is caught; the weight swap restores everything;
              rmu's block_tokens stops at the read block (the LM never runs) and its loss reaches the same tensors
  streams     row streams are per-epoch permutations, a pure function of the position (exact resume)
"""

import math
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from agnosia.baselines.encoder_unlearn import (
    IGNORE,
    Stream,
    answer_logits,
    answer_tokens,
    check_grads,
    delta_of,
    kl_sum,
    locate_params,
    nll_sum,
    npo_term,
    original_weights,
    row_loss,
    save_delta,
    select_trainable,
    strip_lm_head,
)

torch.manual_seed(0)
CPU = torch.device("cpu")


def toy_rows(n=3, V=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for k in range(n):
        T = 2 + k
        rows.append((torch.randn(T, V, generator=g), torch.randint(0, V, (T,), generator=g), torch.randn(T, V, generator=g)))
    return rows


# ---------------------------------------------------------------- losses

def test_nll_and_kl_values():
    lg, tg, ref = toy_rows(1)[0]
    manual = -F.log_softmax(lg, -1).gather(1, tg[:, None]).sum()
    assert torch.allclose(nll_sum(lg, tg), manual)
    pr, lp, lr = F.softmax(ref, -1), F.log_softmax(lg, -1), F.log_softmax(ref, -1)
    assert torch.allclose(kl_sum(lg, ref), (pr * (lr - lp)).sum())
    assert kl_sum(lg, ref) > 0
    assert kl_sum(ref, ref).abs() < 1e-6


@pytest.mark.parametrize("method", ["ga", "gd", "kl", "npo"])
def test_rows_sum_to_batch_formula(method):
    forget, retain = toy_rows(3, seed=1), toy_rows(2, seed=2)
    beta, w = 0.1, 0.7
    ref_logp = [float(-nll_sum(r, t)) + 0.3 * k for k, (_, t, r) in enumerate(forget)]  # some reference values
    nf, nr = sum(len(t) for _, t, _ in forget), sum(len(t) for _, t, _ in retain)
    got = sum(row_loss(method, "forget", lg, tg, nf, len(forget), ref_logp[k], beta, w) for k, (lg, tg, _) in enumerate(forget))
    if method != "ga":
        got = got + sum(row_loss(method, "retain", lg, tg, nr, len(retain), ref, beta, w) for lg, tg, ref in retain)
    # batch formulas (module doc)
    nll_f = sum(nll_sum(lg, tg) for lg, tg, _ in forget) / nf
    nll_r = sum(nll_sum(lg, tg) for lg, tg, _ in retain) / nr
    kl_r = sum(kl_sum(lg, ref) for lg, _, ref in retain) / nr
    if method == "npo":
        logp = torch.stack([-nll_sum(lg, tg) for lg, tg, _ in forget])
        f_term = (-(2 / beta) * F.logsigmoid(-beta * (logp - torch.tensor(ref_logp)))).mean()
    else:
        f_term = -nll_f
    want = {"ga": f_term, "gd": f_term + w * nll_r, "kl": f_term + w * kl_r, "npo": f_term + w * nll_r}[method]
    assert torch.allclose(got, want, atol=1e-5), (method, got, want)


def test_ga_sign_raises_forget_nll():
    lg, tg, _ = toy_rows(1)[0]
    p = nn.Parameter(lg.clone())
    before = nll_sum(p, tg).item()
    loss = row_loss("ga", "forget", p, tg, len(tg), 1)
    assert loss.item() == pytest.approx(-before / len(tg), rel=1e-6)  # minimizing -NLL
    loss.backward()
    with torch.no_grad():
        p -= 0.5 * p.grad  # a descent step on the GA loss
    assert nll_sum(p, tg).item() > before


def test_gd_retain_sign_lowers_retain_nll():
    lg, tg, _ = toy_rows(1, seed=3)[0]
    p = nn.Parameter(lg.clone())
    before = nll_sum(p, tg).item()
    row_loss("gd", "retain", p, tg, len(tg), 1, retain_weight=1.0).backward()
    with torch.no_grad():
        p -= 0.5 * p.grad
    assert nll_sum(p, tg).item() < before
    with pytest.raises(ValueError):
        row_loss("ga", "retain", p, tg, len(tg), 1)


def test_kl_retain_pulls_towards_reference():
    lg, tg, ref = toy_rows(1, seed=4)[0]
    p = nn.Parameter(lg.clone())
    before = kl_sum(p, ref).item()
    row_loss("kl", "retain", p, tg, len(tg), 1, ref=ref).backward()
    with torch.no_grad():
        p -= 0.5 * p.grad
    assert kl_sum(p, ref).item() < before


def test_npo_reference_point_limit_and_gradient():
    beta = 0.1
    # at log p = log p_ref: (2 / beta) log 2
    assert npo_term(torch.tensor(-5.0), torch.tensor(-5.0), beta).item() == pytest.approx(2 / beta * math.log(2), rel=1e-6)
    # beta -> 0: (2 / beta) log 2 + (log p - log p_ref), i.e. GA on sequence log-likelihoods
    for d in (-3.0, 0.5, 2.0):
        b = 1e-3
        v = npo_term(torch.tensor(d, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), b).item()
        assert v - 2 / b * math.log(2) == pytest.approx(d, abs=5e-3)
    # gradient wrt log p is 2 sigmoid(beta (log p - log p_ref)) (GA's, reweighted), and positive: descent lowers log p
    for d in (-30.0, -2.0, 0.0, 4.0):
        x = torch.tensor(d, requires_grad=True)
        npo_term(x, torch.tensor(0.0), beta).backward()
        assert x.grad.item() == pytest.approx(2 * torch.sigmoid(torch.tensor(beta * d)).item(), rel=1e-5)
        assert x.grad.item() > 0
    # forget row: NPO term of the row's log p = -NLL, averaged over rows
    lg, tg, _ = toy_rows(1, seed=5)[0]
    ref = float(-nll_sum(lg, tg)) - 1.0
    got = row_loss("npo", "forget", lg, tg, n_tok=999, n_rows=4, ref=ref, beta=beta)
    assert got.item() == pytest.approx(npo_term(-nll_sum(lg, tg), torch.tensor(ref), beta).item() / 4, rel=1e-6)


# ---------------------------------------------------------------- deltas

class TinyTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.ModuleDict({"fc1": nn.Linear(6, 12), "fc2": nn.Linear(12, 6)}) for _ in range(3))

    def forward(self, x):
        for b in self.blocks:
            x = x + b["fc2"](torch.relu(b["fc1"](x)))
        return x


def trained_copy(tower, names, steps=5):
    orig = {n: p.detach().clone().float() for n, p in tower.named_parameters()}
    tower.requires_grad_(False)
    params = {n: p for n, p in tower.named_parameters() if n in names}
    for p in params.values():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params.values(), lr=1e-2)
    for _ in range(steps):
        tower(torch.randn(4, 6)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    return params, {n: orig[n] for n in names}, orig


def test_delta_round_trip(tmp_path):
    from agnosia.utils.erasure import load_and_apply_delta

    tower = TinyTower()
    names = [f"blocks.{i}.{l}.{t}" for i in (1, 2) for l in ("fc1", "fc2") for t in ("weight", "bias")]
    params, orig, all_orig = trained_copy(tower, names)
    path = tmp_path / "BL_toy_ga_s5.pt"
    save_delta(params, orig, path, {"steps": 5})
    delta = torch.load(path)
    assert set(delta) == set(names) and all(v.dtype == torch.float32 for v in delta.values())
    assert (path.with_suffix(".yaml")).exists()
    fresh = TinyTower()
    fresh.load_state_dict(all_orig)
    load_and_apply_delta(fresh, str(path), 1.0)  # theta_orig - 1 * delta
    trained = dict(tower.named_parameters())
    for n, p in fresh.named_parameters():
        if n not in names:
            assert torch.equal(p, all_orig[n]), n
            continue
        # fp32: theta_orig - (theta_orig - theta) is theta, up to half an ulp of theta_orig where a weight moved by more
        # than half its size (the toy lr 1e-2 does that; see delta_of)
        err = (p - trained[n]).detach().abs()
        assert (err <= torch.maximum(all_orig[n].abs(), trained[n].detach().abs()) * 2.0**-22).all(), n
        moved_little = (trained[n].detach() - all_orig[n]).abs() <= all_orig[n].abs() / 2
        assert torch.equal(p[moved_little], trained[n].detach()[moved_little]), n
    # delta_of is theta_orig - theta_trained
    for n, d in delta_of(params, orig).items():
        assert torch.equal(d, orig[n] - params[n].detach())


def test_slim_export_applies_training(tmp_path):
    """The path export.py takes (adapter.export -> slim.export_delta) on a fake bf16 checkpoint."""
    import json

    from safetensors.torch import load_file, save_file

    from agnosia.models.slim import export_delta

    tower = TinyTower().to(torch.bfloat16).float()  # weights exactly representable in bf16, like a bf16 checkpoint
    names = ["blocks.2.fc1.weight", "blocks.2.fc2.weight", "blocks.2.fc2.bias"]
    base = tmp_path / "base"
    base.mkdir()
    stored = {f"vision_tower.{n}": p.detach().to(torch.bfloat16) for n, p in tower.named_parameters()}
    stored["language_model.w"] = torch.randn(3, 3, dtype=torch.bfloat16)
    save_file(stored, str(base / "model.safetensors"), metadata={"format": "pt"})
    (base / "config.json").write_text(json.dumps({"model_type": "toy"}))
    params, orig, _ = trained_copy(tower, names, steps=3)
    path = tmp_path / "BL_toy_npo_s3.pt"
    save_delta(params, orig, path, {"steps": 3})
    out = tmp_path / "export"
    export_delta(str(base), "vision_tower.", str(path), 1.0, str(out))
    got = load_file(str(out / "model.safetensors"))
    for k, v in stored.items():
        n = k[len("vision_tower."):]
        want = params[n].detach().to(torch.bfloat16) if n in params else v
        assert got[k].dtype == v.dtype and torch.equal(got[k], want), k


# ---------------------------------------------------------------- gradients through a tiny LLaVA

def tiny_llava():
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration

    vision = CLIPVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2,
                              image_size=28, patch_size=14, projection_dim=16)
    text = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                       num_key_value_heads=2, vocab_size=64, max_position_embeddings=64)
    cfg = LlavaConfig(vision_config=vision, text_config=text, image_token_index=63, vision_feature_layer=-2,
                      vision_feature_select_strategy="default", projector_hidden_act="gelu")
    torch.manual_seed(0)
    return LlavaForConditionalGeneration(cfg).eval()


def tiny_row(ans=(10, 11, 12, 2)):
    prompt = [1, 5, 6] + [63] * 4 + [7, 8]  # 2 x 2 patches, CLS dropped
    ids = torch.tensor([prompt + list(ans)])
    labels = torch.tensor([[IGNORE] * len(prompt) + list(ans)])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels,
            "pixel_values": torch.randn(1, 3, 28, 28, generator=torch.Generator().manual_seed(1))}


def prepared(blocks):
    from agnosia.models.llava15 import Llava15Adapter

    model = tiny_llava()
    names = [n for i in blocks for n in Llava15Adapter().mlp_param_names(i)]
    mapping = locate_params(model, names)
    state = dict(model.named_parameters())
    orig = {n: state[mapping[n]].detach().clone() for n in names}  # stands in for the checkpoint's tensors
    lm_head = strip_lm_head(model)
    params = select_trainable(model, mapping, orig)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model, lm_head, params, orig


def test_only_selected_mlps_get_gradients():
    model, lm_head, params, orig = prepared(blocks=(1, 2))  # vision_feature_layer -2 = output of block 2
    assert all(p.dtype == torch.float32 and p.requires_grad for p in params.values())
    assert sum(p.requires_grad for p in model.parameters()) == len(params) == 8
    row = tiny_row()
    lg, tg = answer_logits(model, lm_head, row, CPU)
    assert len(tg) == answer_tokens(row) == 4 and lg.shape == (4, 64)  # caption tokens + end of turn
    row_loss("ga", "forget", lg, tg, len(tg), 1).backward()
    assert check_grads(model, params) == 0  # every selected tensor got a non-zero gradient, nothing else did
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert all(dict(model.named_parameters())[n].grad is None for n in frozen)
    assert not lm_head.weight.requires_grad and lm_head.weight.grad is None


def test_unread_block_is_caught():
    model, lm_head, params, _ = prepared(blocks=(2, 3))  # block 3's output never reaches the LM
    lg, tg = answer_logits(model, lm_head, tiny_row(), CPU)
    row_loss("ga", "forget", lg, tg, len(tg), 1).backward()
    with pytest.raises(RuntimeError, match="no gradient"):
        check_grads(model, params)


def test_weight_swap_and_kl_reference():
    model, lm_head, params, orig = prepared(blocks=(1, 2))
    opt = torch.optim.SGD(params.values(), lr=300.0)  # random tiny model: tiny gradients
    row = tiny_row()
    lg, tg = answer_logits(model, lm_head, row, CPU)
    with original_weights(params, orig):
        ref0, _ = answer_logits(model, lm_head, row, CPU)
    assert kl_sum(lg, ref0).abs() < 1e-5  # untrained: the reference is the model itself
    row_loss("ga", "forget", lg, tg, len(tg), 1).backward()
    opt.step()
    trained = {n: p.detach().clone() for n, p in params.items()}
    with original_weights(params, orig):
        swapped = {n: p.detach().clone() for n, p in params.items()}
        ref, _ = answer_logits(model, lm_head, row, CPU)
    assert all(torch.equal(params[n].detach(), trained[n]) for n in params)  # restored
    assert all(torch.equal(swapped[n], orig[n]) for n in params)  # inside: the original values
    assert not any(torch.equal(orig[n], trained[n]) for n in params if n.endswith("weight"))
    assert torch.allclose(ref, ref0, atol=1e-6)  # the swap really gives the original model
    lg2, _ = answer_logits(model, lm_head, row, CPU)
    assert kl_sum(lg2, ref) > 1e-6
    # applying the saved delta to an untouched model gives the trained model's answer logits
    fresh = tiny_llava()
    with torch.no_grad():
        fp = dict(fresh.named_parameters())
        mapping = locate_params(fresh, list(params))
        for n, d in delta_of(params, orig).items():
            fp[mapping[n]].copy_(fp[mapping[n]] - d)
    head = strip_lm_head(fresh)
    fresh.train()
    lg3, _ = answer_logits(fresh, head, row, CPU)
    assert torch.allclose(lg3, lg2, atol=1e-2)  # bf16 autocast rounding only


def test_rmu_terms():
    from agnosia.baselines.encoder_unlearn import rmu_forget, rmu_retain

    h = torch.randn(2, 5, 16)
    c = torch.randn(16)
    torch.testing.assert_close(rmu_forget(h, c), ((h - c) ** 2).mean())
    torch.testing.assert_close(rmu_retain(h, h * 0.5), ((0.5 * h) ** 2).mean())


def test_rmu_block_tokens_stop_and_gradients():
    from agnosia.baselines.encoder_unlearn import block_tokens, rmu_forget, rmu_retain

    model, lm_head, params, orig = prepared(blocks=(1, 2))
    model.gradient_checkpointing_disable()  # as encoder_unlearn for rmu
    blk = model.vision_tower.vision_model.encoder.layers[2]  # vision_feature_layer -2 = output of block 2
    lm_calls = []
    model.language_model.model.layers[0].register_forward_hook(lambda m, i, o: lm_calls.append(1))
    row = tiny_row()
    h = block_tokens(model, blk, row, CPU)
    assert not lm_calls  # the forward stopped at the vision block
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        want = model.vision_tower(row["pixel_values"], output_hidden_states=True).hidden_states[3]
    assert h.shape == (1, 5, 16) and torch.allclose(h.float(), want.float(), atol=1e-2)
    (rmu_forget(h, torch.ones(16)) + rmu_retain(block_tokens(model, blk, row, CPU), h.detach())).backward()
    assert check_grads(model, params) == 0  # every selected tensor gets a gradient, nothing else does
    assert not lm_head.weight.requires_grad and lm_head.weight.grad is None


def test_locate_params_handles_dropped_vision_model_level():
    class M(nn.Module):  # transformers 5.x Siglip / CLIP: no `vision_model.` level in memory (gemma3.py)
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.vision_tower = nn.Module()
            self.model.vision_tower.encoder = nn.Module()
            self.model.vision_tower.encoder.layers = nn.ModuleList([nn.Module()])
            self.model.vision_tower.encoder.layers[0].mlp = nn.Linear(2, 2)

    m = locate_params(M(), ["vision_model.encoder.layers.0.mlp.weight", "vision_model.encoder.layers.0.mlp.bias"])
    assert m == {"vision_model.encoder.layers.0.mlp.weight": "model.vision_tower.encoder.layers.0.mlp.weight",
                 "vision_model.encoder.layers.0.mlp.bias": "model.vision_tower.encoder.layers.0.mlp.bias"}
    with pytest.raises(KeyError):
        locate_params(M(), ["vision_model.encoder.layers.1.mlp.weight"])


def test_select_trainable_rejects_wrong_values():
    model = tiny_llava()
    from agnosia.models.llava15 import Llava15Adapter

    names = Llava15Adapter().mlp_param_names(1)
    mapping = locate_params(model, names)
    bad = {n: torch.zeros_like(dict(model.named_parameters())[mapping[n]]) for n in names}
    with pytest.raises(ValueError, match="does not hold"):
        select_trainable(model, mapping, bad)


# ---------------------------------------------------------------- streams

def test_stream_is_epoch_permutations_and_pure():
    idx = [3, 8, 15, 16, 23, 42, 7]
    s = Stream(rows=None, indices=idx, seed=5)
    for e in range(3):
        epoch = [s.index_at(g) for g in range(e * len(idx), (e + 1) * len(idx))]
        assert sorted(epoch) == sorted(idx)
    first = [s.index_at(g) for g in range(30)]
    again = Stream(rows=None, indices=idx, seed=5)
    assert [again.index_at(g) for g in range(29, -1, -1)][::-1] == first  # order of access is irrelevant
    assert [Stream(None, idx, 6).index_at(g) for g in range(30)] != first


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
