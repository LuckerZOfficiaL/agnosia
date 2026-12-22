"""vLLM runtime hooks for the MLLMEraser baseline (steering file: per-layer factors q, r, each (L, d)). Torch only.

The official intervention (steering_utils._steer_decoder_input): on prefill, at the input of LM decoder layer l, every
prompt token of a request gets h += alpha (h_last . q_l) r_l, where h_last is that request's last prompt token; decoding
steps are not steered. In vLLM a step packs the tokens of many requests: the hook reads each request's token range from
the attention metadata of the forward context (query_start_loc, seq_lens) and steers the requests whose whole prompt is
in this step (query length = sequence length). That is exact only if a prompt is never split or partly cached, so the
engine runs with enable_chunked_prefill=False, enable_prefix_caching=False, max_num_batched_tokens >= max_model_len,
and eagerly (enforce_eager, compilation mode NONE) so hooks run on every step (vlm_eval.VLM --steer). vLLM decoder layers
take (positions, hidden_states, residual) and the residual stream is hidden_states + residual (residual None at layer 0),
so the shift is read from the sum and added to hidden_states.
"""

import torch


def lm_layers(model) -> tuple[str, torch.nn.ModuleList]:
    """The LM decoder layer list of a vLLM model: the one ModuleList named '*layers' outside the vision tower whose
    layers have an input_layernorm and an mlp."""
    hits = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.endswith("layers")
            and "vision" not in n and "visual" not in n and len(m)
            and all(hasattr(l, "input_layernorm") and hasattr(l, "mlp") for l in m)]
    if len(hits) != 1:
        raise ValueError(f"expected one LM layer list, found {[n for n, _ in hits]}")
    return hits[0]


def _vllm_context():
    from vllm.forward_context import get_forward_context

    return get_forward_context()


def request_spans(md):
    """(query_start_loc[:n+1], prefill mask (n,)) of the step's requests from an attention metadata object."""
    if not (hasattr(md, "query_start_loc") and hasattr(md, "seq_lens")):
        raise TypeError(f"attention metadata {type(md).__name__} has no query_start_loc / seq_lens")
    sl = md.seq_lens
    qsl = md.query_start_loc[: len(sl) + 1]
    qlen = qsl[1:] - qsl[:-1]
    return qsl, (qlen == sl) & (qlen > 0)


def steer_hook(q: torch.Tensor, r: torch.Tensor, alpha: float, context_fn=_vllm_context):
    """Forward pre-hook (with_kwargs) for one decoder layer."""
    cache = {}

    def hook(module, args, kwargs):
        ctx = context_fn()
        md = getattr(ctx, "attn_metadata", None)
        if md is None:  # profiling / dummy runs
            return None
        if isinstance(md, list):
            md = md[0]
        if isinstance(md, dict):
            md = next(iter(md.values()))
        qsl, pre = request_spans(md)
        if not bool(pre.any()):
            return None
        hs = args[1] if len(args) > 1 else kwargs["hidden_states"]
        res = args[2] if len(args) > 2 else kwargs.get("residual")
        if not cache:
            cache.update(q=q.to(hs.device, torch.float32), r=r.to(hs.device, torch.float32))
        last = (qsl[1:] - 1).long()
        h_last = hs[last].float() + (res[last].float() if res is not None else 0)
        coef = alpha * (h_last @ cache["q"]) * pre.float()  # (n_requests,), 0 for decoding requests
        n = int(qsl[-1])
        tok = torch.repeat_interleave(coef, (qsl[1:] - qsl[:-1]).long(), output_size=n)
        hs = hs.clone()
        hs[:n] += (tok[:, None] * cache["r"]).to(hs.dtype)
        module._steer_prefills = getattr(module, "_steer_prefills", 0) + int(pre.sum())
        if len(args) > 1:
            return (args[0], hs, *args[2:]), kwargs
        return args, {**kwargs, "hidden_states": hs}

    return hook


def install_vllm_steer(model, path: str, alpha: float, context_fn=_vllm_context) -> str:
    """LLM.apply_model target: steering pre-hooks on LM layers 1..L-1 (layer 0 is not steered, as in the official code)."""
    s = torch.load(path, map_location="cpu")
    name, layers = lm_layers(model)
    if len(layers) != s["q"].shape[0]:
        raise ValueError(f"{name} has {len(layers)} layers, steering file {s['q'].shape[0]}")
    for l in range(1, len(layers)):
        layers[l].register_forward_pre_hook(steer_hook(s["q"][l], s["r"][l], alpha, context_fn), with_kwargs=True)
        layers[l]._steer_prefills = 0
    return f"{name}: steering hooks on layers 1-{len(layers) - 1} (alpha {alpha})"


def hf_steer_hook(q: torch.Tensor, r: torch.Tensor, alpha: float, ctx: dict):
    """HF counterpart of steer_hook. An HF decoder layer takes the residual stream itself as
    hidden_states (batch, tokens, dim), left padded. ctx["prompt_end"] (batch,) is where each row's prompt ends: later
    tokens are targets scored in the same pass, which the official intervention never steers (it steers prefill only);
    None means the whole row is prompt (generation). Decoding steps (one token) are not steered."""
    cache = {}

    def hook(module, args, kwargs):
        hs = args[0] if args else kwargs["hidden_states"]
        b, t, _ = hs.shape
        if t == 1:
            return None
        if not cache:
            cache.update(q=q.to(hs.device, torch.float32), r=r.to(hs.device, torch.float32))
        end = ctx.get("prompt_end")
        end = torch.full((b,), t, device=hs.device) if end is None else end.to(hs.device)
        h_last = hs[torch.arange(b, device=hs.device), end - 1].float()
        coef = alpha * (h_last @ cache["q"])
        mask = (torch.arange(t, device=hs.device)[None] < end[:, None]).float()
        hs = hs + ((coef[:, None] * mask)[..., None] * cache["r"]).to(hs.dtype)
        module._steer_prefills = getattr(module, "_steer_prefills", 0) + b
        if args:
            return (hs, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hs}

    return hook


def install_hf_steer(model, path: str, alpha: float, ctx: dict) -> str:
    """HF counterpart of install_vllm_steer: steering pre-hooks on LM layers 1..L-1 (see hf_steer_hook)."""
    s = torch.load(path, map_location="cpu")
    name, layers = lm_layers(model)
    if len(layers) != s["q"].shape[0]:
        raise ValueError(f"{name} has {len(layers)} layers, steering file {s['q'].shape[0]}")
    for l in range(1, len(layers)):
        layers[l].register_forward_pre_hook(hf_steer_hook(s["q"][l], s["r"][l], alpha, ctx), with_kwargs=True)
        layers[l]._steer_prefills = 0
    return f"{name}: steering hooks on layers 1-{len(layers) - 1} (alpha {alpha})"


def steer_calls(model) -> dict:
    """LLM.apply_model target: {layer: prefill requests steered} (the harness checks they are > 0)."""
    _, layers = lm_layers(model)
    return {i: l._steer_prefills for i, l in enumerate(layers) if hasattr(l, "_steer_prefills")}
