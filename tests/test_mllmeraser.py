"""CPU checks for the MLLMEraser baseline port (src/agnosia/baselines/mllmeraser.py, steer_hooks.py). No GPU, no
vLLM, no downloads.

    PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests/test_mllmeraser.py -q

  fit      null_space keeps the floor(ratio d) smallest right singular vectors; q = Q a solves the official ridge normal
           equations, and retain states barely project on q
  states   last_prompt_states reads hidden_states[l] at the token before the first answer label (tiny LLaVA)
  hook     a vLLM-style packed step (two prompts + one decoding request; decoder layers taking (positions,
           hidden_states, residual) with the deferred residual add) steered by steer_hook equals the official
           per-request intervention h += alpha (h_last . q) r on every prompt token; the decoding request is untouched
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))

from agnosia.baselines import mllmeraser, steer_hooks  # noqa: E402


def test_null_space_and_fit():
    g = torch.Generator().manual_seed(0)
    d = 12
    R = torch.randn(40, d, generator=g, dtype=torch.float64) @ torch.diag(torch.linspace(5, 0.01, d, dtype=torch.float64))
    Q = mllmeraser.null_space(R, 0.25)
    assert Q.shape == (d, 3)
    torch.testing.assert_close(Q.T @ Q, torch.eye(3, dtype=torch.float64))
    s_all = torch.linalg.svdvals(R)
    assert torch.allclose((R @ Q).norm(dim=0).sort().values, s_all[-3:].sort().values, atol=1e-8)
    H = torch.randn(15, d, generator=g, dtype=torch.float64) * 3
    q = mllmeraser.fit_q(R, H, 0.25, 0.1)
    Z = H @ Q
    a = Q.T @ q
    torch.testing.assert_close(Z.T @ (Z @ a - 1) + 0.1 * a, torch.zeros(3, dtype=torch.float64), atol=1e-9, rtol=0)
    assert (R @ q).abs().mean() < 0.2 * (H @ q).abs().mean()


def test_last_prompt_states_tiny_llava():
    from test_encoder_unlearn import tiny_llava, tiny_row

    model = tiny_llava()
    row = tiny_row()
    k = int((row["labels"][0] != -100).nonzero()[0])
    st = mllmeraser.last_prompt_states(model, row, torch.device("cpu"))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        hs = model(**{x: v for x, v in row.items() if x != "labels"}, output_hidden_states=True).hidden_states
    assert st.shape == (2, 16)  # 2 LM layers: inputs of layers 0 and 1
    for l in range(2):
        torch.testing.assert_close(st[l], hs[l][0, k - 1].float())


class Layer(torch.nn.Module):
    """A vLLM-style decoder layer: forward(positions, hidden_states, residual) with the deferred residual add."""

    def __init__(self, d, g):
        super().__init__()
        self.input_layernorm = torch.nn.Identity()
        self.mlp = torch.nn.Linear(d, d)
        with torch.no_grad():
            self.mlp.weight.copy_(torch.randn(d, d, generator=g) * 0.3)

    def forward(self, positions, hidden_states, residual):
        residual = hidden_states if residual is None else hidden_states + residual
        return torch.tanh(self.mlp(self.input_layernorm(residual))), residual


def test_hook_matches_official_per_request():
    g = torch.Generator().manual_seed(1)
    d, L = 8, 3
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.layers = torch.nn.ModuleList(Layer(d, g) for _ in range(L))
    q, r = torch.randn(L, d, generator=g), torch.randn(L, d, generator=g)
    lens, alpha = [4, 6, 1], -0.3  # two prompts in prefill, one decoding request (its 1 new token)
    seq_lens = torch.tensor([4, 6, 9])
    x = torch.randn(sum(lens), d, generator=g)
    ctx = SimpleNamespace(attn_metadata={"layers.0.attn": SimpleNamespace(
        query_start_loc=torch.tensor([0, 4, 10, 11]), seq_lens=seq_lens)})

    def run(hs):
        res = None
        for layer in model.language_model.layers:
            hs, res = layer(None, hs, res)
        return hs + res

    want = []  # official: per request, at each layer input (the residual stream), on prefill only
    for i, (s, n) in enumerate(zip([0, 4, 10], lens)):
        h = x[s:s + n].clone()
        for l, layer in enumerate(model.language_model.layers):
            if l > 0 and n == int(seq_lens[i]):
                h = h + alpha * (h[-1] @ q[l]) * r[l]
            h = h + torch.tanh(layer.mlp(h))
        want.append(h)
    f = Path(__file__).parent / "_steer_tmp.pt"
    torch.save({"q": q, "r": r}, f)
    try:
        msg = steer_hooks.install_vllm_steer(model, str(f), alpha, context_fn=lambda: ctx)
    finally:
        f.unlink()
    assert "layers 1-2" in msg
    with torch.no_grad():
        got = run(x.clone())
    torch.testing.assert_close(got, torch.cat(want), rtol=1e-5, atol=1e-5)
    assert steer_hooks.steer_calls(model) == {1: 2, 2: 2}  # two prefills steered per layer
    ctx.attn_metadata = None  # profiling run: untouched
    with torch.no_grad():
        plain = run(x.clone())
    assert steer_hooks.steer_calls(model) == {1: 2, 2: 2} and not torch.allclose(plain, got)
