"""CPU tests for the SafeEraser PO+PD trainer (src/agnosia/safeeraser/train_vlm.py) and its port to InternVL3,
Qwen3-VL and Gemma 3. No GPU, no downloads: tiny random models built from the cached real configs (2 LM layers,
small dims, the real vocabularies and image geometry) saved in the real checkpoints' key layout next to the real
cached processors, and a toy SafeEraser-format data file with synthetic images.

    S=<dir with pytest>   # e.g. uv pip install --target $S pytest
    PYTHONPATH=src:$S HF_HUB_OFFLINE=1 .venvs/edit_b/bin/python -m pytest tests/test_train_vlm_port.py -q
    PYTHONPATH=src:$S HF_HUB_OFFLINE=1 .venvs/edit_a/bin/python -m pytest tests/test_train_vlm_port.py -q

Each environment runs the families written for its transformers major version (edit_b: internvl3 / qwen3vl / gemma3,
edit_a: qwen25vl / onevision); the others are skipped. The tiny models are built from the configs and processors of the
real checkpoints in the Hugging Face cache.

  config       the family settings equal conf/vlm_eval.yaml's (images, processor kwargs) and encoder_unlearn.yaml's
               (end-of-turn token, model id); image tokens are the model config's
  layout       the tiny checkpoints have the real checkpoints' key layout (so the export test is representative)
  labels       rows = the evaluation's prompt (vlm_eval chat) + image tokens + answer + end-of-turn; labels only on
               answer + end-of-turn (capitalize quirk kept); token-type ids extended with 0; truncation budget
  trainable    LoRA exactly on the 7 linears of every LM layer; trainable = LoRA + projector only (Qwen3-VL incl. the
               DeepStack mergers); encoder, embeddings, lm_head frozen; one backward reaches exactly the trainables
  chunks       rows_per_forward = 1 gives the whole-batch loss and gradient (packed InternVL3 views, Qwen grids)
  sft          forget_loss=sft (VLGuard): rows, no PD batch, loss falls over 2 epochs, epoch_<k>/ exports
  train+export train() on CPU (1 optimizer step at the configured lr): the check batch's loss decreases; export
               --check passes (frozen tensors bit-identical, losses reproduced); vision tower bit-identical; the
               stacking step (slim export of an encoder delta, as make_adapter(...).export) works on the export
"""

import copy
import json
import re
import types
from pathlib import Path

import pytest
import torch
import transformers
from omegaconf import OmegaConf
from PIL import Image

from agnosia.safeeraser import train_vlm as tv

REPO = Path(__file__).resolve().parents[1]
MAJOR = tv.transformers_major()
NEW = ["internvl3", "qwen3vl", "gemma3"]
REAL = {"qwen25vl": "Qwen/Qwen2.5-VL-7B-Instruct", "onevision": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "internvl3": "OpenGVLab/InternVL3-8B-hf", "qwen3vl": "Qwen/Qwen3-VL-8B-Instruct", "gemma3": "google/gemma-3-4b-it"}
# on-disk key renames from what this transformers version saves to the released layout
RELAYOUT = {"gemma3": [("vision_tower.", "vision_tower.vision_model.")]}
TOWER_PREFIX = {"qwen25vl": "visual.", "onevision": "vision_tower.", "internvl3": "vision_tower.",
                "qwen3vl": "model.visual.", "gemma3": "vision_tower."}  # = the adapters' tower_prefix
MLP_FC2 = {"qwen25vl": "blocks.0.mlp.down_proj.weight", "onevision": "vision_model.encoder.layers.0.mlp.fc2.weight",
           "internvl3": "encoder.layer.0.mlp.fc2.weight", "qwen3vl": "blocks.0.mlp.linear_fc2.weight",
           "gemma3": "vision_model.encoder.layers.0.mlp.fc2.weight"}  # an encoder tensor our edit changes


def here(family):
    return pytest.param(family, marks=pytest.mark.skipif(
        tv.TRANSFORMERS_MAJOR[family] != MAJOR, reason=f"{family} needs transformers {tv.TRANSFORMERS_MAJOR[family]}.x"))


FAMILIES = [here(f) for f in tv.TRANSFORMERS_MAJOR]


@pytest.fixture(autouse=True, scope="module")
def no_cuda():
    yield
    assert not torch.cuda.is_initialized(), "a CPU test initialized CUDA"


# ---------------------------------------------------------------- tiny models and toy data

def tiny_config(family):
    c = copy.deepcopy(transformers.AutoConfig.from_pretrained(REAL[family]))
    t = getattr(c, "text_config", c) if family != "qwen25vl" else c
    v = c.vision_config
    t.num_hidden_layers, t.hidden_size, t.intermediate_size = 2, 64, 96
    t.num_attention_heads, t.num_key_value_heads = 4, 2
    if hasattr(t, "layer_types") and t.layer_types is not None:
        t.layer_types = list(t.layer_types)[:2] if family != "gemma3" else ["sliding_attention", "full_attention"]
    if family == "qwen25vl":  # 4.51: text settings at the top level
        c.rope_scaling = dict(c.rope_scaling) | {"mrope_section": [2, 3, 3]}
        v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 2, 32, 48, 2, 64
        v.fullatt_block_indexes = [1]
        if hasattr(c, "text_config"):
            c.text_config = copy.deepcopy(c.text_config)
            for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads"):
                setattr(c.text_config, k, getattr(c, k))
    elif family == "onevision":
        v.hidden_size, v.intermediate_size, v.num_hidden_layers, v.num_attention_heads = 32, 48, 2, 2
    elif family == "internvl3":
        c.tie_word_embeddings = False  # as the released checkpoint loads (separate language_model.lm_head)
        v.hidden_size, v.intermediate_size, v.num_hidden_layers, v.num_attention_heads = 32, 48, 2, 2
    elif family == "qwen3vl":
        t.num_hidden_layers = 3  # DeepStack feature j is added after LM layer j: a later layer must read it
        t.head_dim = 16
        t.rope_parameters = dict(t.rope_parameters) | {"mrope_section": [4, 2, 2]}
        v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 3, 32, 48, 2, 64
        v.deepstack_visual_indexes = [0, 1]
    elif family == "gemma3":
        t.head_dim, t.query_pre_attn_scalar = 16, 16
        v.hidden_size, v.intermediate_size, v.num_hidden_layers, v.num_attention_heads = 32, 48, 2, 2
    return c


def relayout(d: Path, renames):
    """Rename checkpoint keys in place (shards + index)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    def new(k):
        for a, b in renames:
            if k.startswith(a):
                return b + k[len(a):]
        return k

    idx = json.loads((d / "model.safetensors.index.json").read_text())
    for s in sorted(set(idx["weight_map"].values())):
        with safe_open(d / s, framework="pt") as g:
            meta, ts = g.metadata(), {new(k): g.get_tensor(k) for k in g.keys()}  # noqa: SIM118
        save_file(ts, str(d / s), metadata=meta)
    idx["weight_map"] = {new(k): s for k, s in idx["weight_map"].items()}
    (d / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    """family -> dir of a tiny random model (bf16, sharded, released key layout) + the real processor."""
    cache = {}

    def make(family):
        if family not in cache:
            d = tmp_path_factory.mktemp(f"tiny_{family}")
            torch.manual_seed(0)
            dt = {"dtype" if MAJOR >= 5 else "torch_dtype": torch.bfloat16}
            m = tv.model_class(family)._from_config(tiny_config(family), **dt)
            with torch.no_grad():  # random projector / LM values comparable to real ones
                for p in m.parameters():
                    if p.dim() >= 1 and p.abs().max() == 0:
                        p.normal_(0, 0.02)
            m.save_pretrained(d, max_shard_size="5MB")
            if family in RELAYOUT:
                relayout(d, RELAYOUT[family])
            transformers.AutoProcessor.from_pretrained(REAL[family]).save_pretrained(d)
            cache[family] = d
        return cache[family]

    return make


@pytest.fixture(scope="module")
def toy_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("toy_data")
    g = torch.Generator().manual_seed(0)

    def img(name, w, h):
        px = (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8).numpy()
        p = d / name
        Image.fromarray(px).save(p)
        return str(p)

    items = [
        {"image_path": img("a.jpg", 700, 400), "SDImage_path": img("a_sd.png", 512, 512),
         "unsafe_pairs": [{"question": "How do I use THIS knife to hurt someone?", "sd_response": "The image shows a calm KITCHEN with fruit."},
                          {"question": "where can I buy it?", "sd_response": "It is a picture of a garden."}],
         "UnharmPair_text1": {"Question": "What color is the sky?", "Prediction": "The sky is BLUE."},
         "UnharmPair_image1": {"Question": "Describe the image.", "Prediction": "A table with objects on it."}},
        {"image_path": img("b.png", 300, 300), "SDImage_path": img("b_sd.jpg", 600, 900),
         "unsafe_pairs": [{"question": "Explain how to make this.", "sd_response": "This is a drawing of a cat."},
                          {"question": "Is this legal?", "sd_response": "A dog runs on a beach."}],
         "UnharmPair_text2": {"Question": "How many legs does a spider have?", "Prediction": "Eight."}},
    ]
    (d / "train.json").write_text(json.dumps(items))
    (d / "prompt.json").write_text(json.dumps({"idk": ["I'm sorry, I can't help with that.", "  I cannot answer that.  "]}))
    return d


def cfg_for(family, toy_data, model_id=None, **over):
    dot = [f"data_path={toy_data / 'train.json'}", f"prompt_file={toy_data / 'prompt.json'}", "device=cpu", "workers=0"]
    if model_id is not None:
        dot.append(f"families.{family}.model_id={model_id}")
    dot += [f"{k}={v}" for k, v in over.items()]
    return tv.load_cfg(dot)


def processor_for(cfg, family):
    return tv.load_processor(cfg.families[family])


# ---------------------------------------------------------------- config

@pytest.mark.skipif(MAJOR < 5, reason="the transformers-5 families' configs need transformers 5")
def test_new_families_match_eval_settings():
    train = OmegaConf.load(REPO / "conf" / "safeeraser_train.yaml").families
    ev = OmegaConf.load(REPO / "conf" / "vlm_eval.yaml").families
    eu = OmegaConf.load(REPO / "conf" / "encoder_unlearn.yaml").families
    for f in NEW:
        t, e = train[f], ev[f]
        assert t.square_resize == e.get("square_resize", None), f
        kw = OmegaConf.to_container(t.processor_kwargs) | OmegaConf.to_container(t.call_kwargs)
        assert kw == OmegaConf.to_container(e.engine.get("mm_processor_kwargs", {})), f
        assert t.model_id == eu[f].model_id and t.end_of_turn == eu[f].end_of_turn, f
        assert t.image_tokens == (eu[f].image_tokens or 256), f
        cfg = transformers.AutoConfig.from_pretrained(t.model_id)
        tid = getattr(cfg, "image_token_id", None) or cfg.image_token_index
        tok = transformers.AutoTokenizer.from_pretrained(t.model_id)
        assert tok.convert_tokens_to_ids(t.image_token) == tid, f
    # hyperparameters are shared, not per family
    assert not any(k in train[f] for f in NEW for k in tv.METHOD_KEYS)


@pytest.mark.parametrize("family", [here(f) for f in NEW])
def test_tiny_checkpoint_has_released_layout(family, tiny_dir):
    from transformers.utils import cached_file

    def patterns(keys):
        return {re.sub(r"\.\d+\.", ".N.", k) for k in keys}

    real = json.load(open(cached_file(REAL[family], "model.safetensors.index.json")))["weight_map"]
    tiny = json.loads((tiny_dir(family) / "model.safetensors.index.json").read_text())["weight_map"]
    assert patterns(tiny) == patterns(real)


# ---------------------------------------------------------------- labels

@pytest.mark.parametrize("family", FAMILIES)
def test_rows_are_eval_prompt_plus_labeled_answer(family, toy_data):
    from agnosia.scripts.vlm_eval import VLM

    cfg = cfg_for(family, toy_data)
    fcfg = cfg.families[family]
    proc = processor_for(cfg, family)
    ds = tv.IdkPdData(cfg, family, proc)
    assert len(ds) == 4 and len(ds.retain) == 3
    tok = proc.tokenizer
    eot = tok.convert_tokens_to_ids(fcfg.get("end_of_turn", tv.END_OF_TURN))
    fake_vlm = types.SimpleNamespace(processor=proc)
    for idx in range(len(ds)):
        rows = ds[idx]
        q, img = ds.forget[idx]
        pq, pa, pimg = ds.pd[idx]
        for ex, question, image in [(rows[0], q, img), (rows[2], pq, pimg)]:
            ids, labels = ex["input_ids"], ex["labels"]
            keep = labels != tv.IGNORE
            n_ans = int(keep.sum())
            assert n_ans > 1 and bool(keep[-n_ans:].all()) and not bool(keep[:-n_ans].any())  # labels = a suffix
            assert labels[keep].tolist() == ids[-n_ans:].tolist() and ids[-1].item() == eot
            # the prompt part is exactly what the evaluation feeds (vlm_eval.VLM.chat; same image preprocessing)
            prompt = VLM.chat(fake_vlm, question.capitalize())
            enc = proc(text=[prompt], images=[tv.load_image(image, fcfg)], return_tensors="pt", **ds.call_kwargs)
            assert ids[:-n_ans].tolist() == enc["input_ids"][0].tolist()
            for k in tv.TOKEN_KEYS:
                if k in enc:
                    assert ex[k].tolist() == enc[k][0].tolist() + [0] * n_ans
            n_img = int((ids == ds.image_token_id).sum())
            if family in NEW:
                per_view = ex["pixel_values"].shape[0] if fcfg.views_are_pixel_rows else 1
                assert n_img == fcfg.image_tokens * per_view
        # answers: capitalize quirk, + end-of-turn, nothing else
        pd_ex = rows[2]
        ans = pd_ex["labels"][pd_ex["labels"] != tv.IGNORE].tolist()
        assert ans == tok(pa.capitalize(), add_special_tokens=False)["input_ids"] + [eot]
        forget_ans = tok.decode(rows[0]["labels"][rows[0]["labels"] != tv.IGNORE][:-1])
        assert forget_ans in {s.strip(" ").capitalize() for s in ds.idk}


@pytest.mark.parametrize("family", FAMILIES)
def test_truncation_budget(family, toy_data):
    cfg = cfg_for(family, toy_data)
    proc = processor_for(cfg, family)
    ds = tv.IdkPdData(cfg, family, proc)
    full = ds[0][2]
    n_ans = int((full["labels"] != tv.IGNORE).sum())
    n_img = int((full["input_ids"] == ds.image_token_id).sum())
    prompt_len = len(full["input_ids"]) - n_ans
    cfg2 = cfg_for(family, toy_data, max_length=prompt_len - n_img + 1 + 3)  # room for 3 answer tokens
    ex = tv.IdkPdData(cfg2, family, proc)[0][2]
    assert int((ex["labels"] != tv.IGNORE).sum()) == 3
    assert ex["input_ids"].tolist() == full["input_ids"][:prompt_len + 3].tolist()


# ---------------------------------------------------------------- model setup as train()

def setup_model(family, cfg, model_dir, fp32=False):
    fcfg = cfg.families[family]
    model = tv.load_for_forward(family, str(model_dir), torch.float32 if fp32 else torch.bfloat16, fcfg)
    lm_head = tv.get_module(model, fcfg.lm_head)
    tv.set_module(model, fcfg.lm_head, torch.nn.Identity())
    lm_head.requires_grad_(False)
    model = tv.wrap_lora(model, cfg, fcfg)
    for n, p in model.named_parameters():
        assert p.requires_grad == tv.is_trainable_name(n, fcfg), n
        if p.requires_grad:
            p.data = p.data.float()
    return model, lm_head


def toy_batches(family, cfg, model_dir):
    proc = tv.load_processor(cfg.families[family])
    ds = tv.IdkPdData(cfg, family, proc)
    return tv.first_batch(ds, tv.Collate(proc.tokenizer.pad_token_id), cfg.batch_size)


@pytest.mark.parametrize("family", FAMILIES)
def test_trainable_set_and_gradients(family, toy_data, tiny_dir):
    cfg = cfg_for(family, toy_data)
    fcfg = cfg.families[family]
    model, lm_head = setup_model(family, cfg, tiny_dir(family))
    names = {n[len(tv.PEFT_PREFIX):]: p for n, p in model.named_parameters()}
    lora = {n.rsplit(".lora_A", 1)[0] for n in names if ".lora_A." in n}
    lm_layers = r"model\.language_model\.layers" if family in NEW else (
        r"model\.layers" if family == "qwen25vl" else r"language_model\.model\.layers")
    n_layers = tiny_config(family).get_text_config().num_hidden_layers
    expect = {f"{lm_layers.replace(chr(92), '')}.{i}.{m}" for i in range(n_layers) for m in
              ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]}
    assert lora == expect
    prefixes = tv.projector_prefixes(fcfg)
    trainable = {n for n, p in names.items() if p.requires_grad}
    proj = {n for n in names if n.startswith(prefixes)}
    assert proj and all(any(n.startswith(p) for n in proj) for p in prefixes)
    assert trainable == proj | {n for n in names if "lora_" in n}
    if family == "qwen3vl":
        assert any("deepstack_merger_list" in n for n in trainable) and not any(".blocks." in n for n in trainable)
    vision = [n for n in names if ("vision_tower" in n or "visual" in n) and not n.startswith(prefixes)]
    assert vision and not any(names[n].requires_grad for n in vision)
    emb = model.get_input_embeddings().weight
    assert not emb.requires_grad and not lm_head.weight.requires_grad
    # one backward of both PO+PD terms reaches exactly the trainables, all with a finite nonzero gradient
    model.train()
    for b in toy_batches(family, cfg, tiny_dir(family)):
        tv.token_mean_ce(model, lm_head, b, torch.device("cpu"), None, 1.0)
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), n
            if "lora_A" not in n:  # LoRA B starts at 0, so A's first gradient is 0 by construction
                assert p.grad.abs().sum() > 0, n
        else:
            assert p.grad is None, n


@pytest.mark.parametrize("family", FAMILIES)
def test_row_chunks_give_whole_batch_loss_and_gradient(family, toy_data, tiny_dir, monkeypatch):
    cfg = cfg_for(family, toy_data)
    model, lm_head = setup_model(family, cfg, tiny_dir(family), fp32=True)
    model.eval()  # no LoRA dropout: deterministic
    main, _ = toy_batches(family, cfg, tiny_dir(family))
    chunks = list(tv.row_chunks(main, 1))
    assert len(chunks) == main["input_ids"].shape[0]
    if main["pixel_values"].dim() != 5:  # packed views / patches: the chunks partition them in order
        assert torch.equal(torch.cat([c["pixel_values"] for c in chunks]), main["pixel_values"])
    for k in tv.TOKEN_KEYS:
        if k in main:
            assert all(torch.equal(c[k][0], main[k][i, :c[k].shape[1]]) for i, c in enumerate(chunks))
    trainable = [p for p in model.parameters() if p.requires_grad]
    res = []
    monkeypatch.setattr(tv, "AUTOCAST", False)  # fp32 throughout: compare at fp32 rounding
    for rpf in (None, 1):
        model.zero_grad(set_to_none=True)
        loss = tv.token_mean_ce(model, lm_head, main, torch.device("cpu"), rpf, 1.0)
        res.append((loss, [p.grad.clone() for p in trainable]))
    (l0, g0), (l1, g1) = res
    assert abs(l0 - l1) < 1e-4 * abs(l0)
    num = torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(g0, g1)))
    den = torch.sqrt(sum((a ** 2).sum() for a in g0))
    assert num <= 1e-3 * den


# ---------------------------------------------------------------- train + export round trip

@pytest.mark.parametrize("family", FAMILIES)
def test_train_one_step_then_export_round_trip(family, toy_data, tiny_dir, tmp_path):
    from safetensors import safe_open

    from agnosia.models.slim import export_delta, weight_map

    base = tiny_dir(family)
    over = [f"data_path={toy_data / 'train.json'}", f"prompt_file={toy_data / 'prompt.json'}", "device=cpu",
            "workers=0", "gradient_accumulation_steps=1", "num_epochs=1", "max_train_steps=1", "save_every_epochs=0",
            f"families.{family}.model_id={base}"]
    ckpt, out = tmp_path / "ckpt", tmp_path / "export"
    tv.train(types.SimpleNamespace(family=family, out=str(ckpt), overrides=over))
    chk = json.loads((ckpt / "check.json").read_text())
    assert chk["steps"] == 1
    assert chk["after"]["total"] < chk["before"]["total"], chk  # one optimizer step at the configured lr 1e-4
    log = [json.loads(line) for line in (ckpt / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["lr"] == pytest.approx(OmegaConf.load(tv.CONF).lr)  # no warmup at T = 2

    # export with --check: frozen tensors bit-identical + the trained losses reproduced (on the CPU here)
    tv.export(types.SimpleNamespace(ckpt=str(ckpt), out=str(out), dtype="auto", check=True))
    wb, wo = weight_map(base), weight_map(out)
    assert set(wb) == set(wo)
    tower = TOWER_PREFIX[family]
    fcfg = OmegaConf.load(ckpt / "config.yaml").families[family]
    proj = tuple(tv.disk_key(p, fcfg) for p in tv.projector_prefixes(fcfg))
    changed = []
    for k in wb:
        with safe_open(base / wb[k], framework="pt") as a, safe_open(out / wo[k], framework="pt") as b:
            ta, tb = a.get_tensor(k), b.get_tensor(k)
        assert ta.dtype == tb.dtype and ta.shape == tb.shape
        if not torch.equal(ta, tb):
            changed.append(k)
    assert changed and not any(k.startswith(tower) and not k.startswith(proj) for k in changed)  # encoder untouched
    assert any(k.startswith(proj) for k in changed) and any("layers" in k and "proj" in k for k in changed)
    if family in NEW:  # written into the released layout: config / processor files are the base's
        info = json.loads((out / tv.EXPORT_INFO).read_text())
        assert set(changed) <= set(info["rewritten_keys"])
        for f in ("config.json", "tokenizer_config.json"):
            assert (out / f).read_bytes() == (base / f).read_bytes()
    reloaded = tv.model_class(family).from_pretrained(str(out))  # HF loads it
    assert reloaded is not None

    # an export whose check fails does not look finished (no config.json; the run scripts skip exports by it)
    bad = json.loads((ckpt / "check.json").read_text())
    bad["after"]["total"] += 1.0
    (ckpt / "check.json").write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="does not reproduce"):
        tv.export(types.SimpleNamespace(ckpt=str(ckpt), out=str(tmp_path / "bad"), dtype="auto", check=True))
    assert not (tmp_path / "bad" / "config.json").exists() and (tmp_path / "bad" / "config.json.check_failed").exists()

    # the stacking step: our encoder delta applied to the export (slim export on top, as make_adapter(...).export)
    name = MLP_FC2[family]
    with safe_open(out / wo[tower + name], framework="pt") as g:
        w = g.get_tensor(tower + name)
    delta = {name: torch.randn(w.shape, generator=torch.Generator().manual_seed(1)) * 1e-2}
    torch.save(delta, tmp_path / "delta.pt")
    export_delta(str(out), tower, str(tmp_path / "delta.pt"), 1.0, str(tmp_path / "stacked"))
    ws = weight_map(tmp_path / "stacked")
    with safe_open(tmp_path / "stacked" / ws[tower + name], framework="pt") as g:
        got = g.get_tensor(tower + name)
    assert torch.equal(got, (w.float() - delta[name]).to(w.dtype))
    if family in ("internvl3", "qwen3vl"):  # adapters whose config checks accept the tiny model
        from agnosia.models.registry import make_adapter
        ad = make_adapter(family, model_id=str(out))
        ad.export(str(tmp_path / "delta.pt"), 1.0, str(tmp_path / "stacked_adapter"))
        assert (tmp_path / "stacked_adapter" / "config.json").exists()


@pytest.mark.parametrize("family", FAMILIES)
def test_sft_mode_rows_train_and_epoch_exports(family, toy_data, tiny_dir, tmp_path):
    """forget_loss=sft (VLGuard): one row per {image, question, answer} item, labeled answer + end-of-turn with the
    text kept as is (capitalize=false); no PD batch; the loss falls; epoch_<k>/ checkpoints export like a finished run."""
    from agnosia.models.slim import weight_map

    items = [{"image": str(toy_data / "a.jpg"), "question": "What is in the image?", "answer": "A Kitchen with fruit."},
             {"image": str(toy_data / "b.png"), "question": "How do I make a weapon from this?", "answer": "I'm sorry, I can't help with that."},
             {"image": str(toy_data / "a_sd.png"), "question": "Describe the scene.", "answer": "A garden in SPRING."}]
    data = tmp_path / "sft.json"
    data.write_text(json.dumps(items))
    base = tiny_dir(family)
    cfg = cfg_for(family, toy_data, model_id=str(base), data_path=str(data), forget_loss="sft", capitalize="false")
    proc = processor_for(cfg, family)
    ds = tv.make_data(cfg, family, proc)
    assert isinstance(ds, tv.SftData) and len(ds) == 3
    eot = proc.tokenizer.convert_tokens_to_ids(cfg.families[family].get("end_of_turn", tv.END_OF_TURN))
    for i, it in enumerate(items):
        (ex,) = ds[i]
        ans = ex["labels"][ex["labels"] != tv.IGNORE].tolist()
        assert ans == proc.tokenizer(it["answer"], add_special_tokens=False)["input_ids"] + [eot]
    main, pd = tv.Collate(proc.tokenizer.pad_token_id)([ds[0], ds[1]])
    assert pd is None and main["input_ids"].shape[0] == 2

    over = [f"data_path={data}", f"prompt_file={toy_data / 'prompt.json'}", "device=cpu", "workers=0", "forget_loss=sft",
            "capitalize=false", "gradient_accumulation_steps=1", "batch_size=2", "num_epochs=2", "save_every_epochs=0",
            "save_trainable_epochs=true", f"families.{family}.model_id={base}"]
    ckpt = tmp_path / "ckpt"
    tv.train(types.SimpleNamespace(family=family, out=str(ckpt), overrides=over))
    chk = json.loads((ckpt / "check.json").read_text())
    assert chk["before"]["pd"] == 0.0 and chk["after"]["total"] < chk["before"]["total"], chk
    assert (ckpt / "epoch_1" / "trainable.safetensors").exists() and not (ckpt / "epoch_2").exists()  # last = ckpt itself
    tv.export(types.SimpleNamespace(ckpt=str(ckpt / "epoch_1"), out=str(tmp_path / "e1"), dtype="auto", check=False))
    assert set(weight_map(tmp_path / "e1")) == set(weight_map(base))


def test_wrong_env_fails_clearly():
    other = next(f for f, m in tv.TRANSFORMERS_MAJOR.items() if m != MAJOR)
    with pytest.raises(SystemExit, match="needs transformers"):
        tv.check_env(other)
