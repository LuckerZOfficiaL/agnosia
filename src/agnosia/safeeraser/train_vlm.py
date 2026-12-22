"""SafeEraser PO+PD ("idkpd") unlearning for Qwen2.5-VL-7B, LLaVA-OneVision-7B, InternVL3-8B, Qwen3-VL-8B and
Gemma 3 4B: a port of the official LLaVA-1.5 trainer (forget.py, data_module.py, config/forget_lora.yaml of the
official SafeEraser code) as we ran it for LLaVA-1.5 (single-GPU patch, batch 2 x accumulation 16). Environments:
qwen25vl / onevision edit_a (transformers 4.51.3 + peft 0.15.2), internvl3 / qwen3vl / gemma3 edit_b (transformers
5.17 + peft 0.21.2); a family run in the wrong environment stops with a message naming the right one
(TRANSFORMERS_MAJOR). Hyperparameters in conf/safeeraser_train.yaml,
the same for every family.

    python src/agnosia/safeeraser/train_vlm.py train  --family FAMILY --out CKPT_DIR [key=value ...]
    python src/agnosia/safeeraser/train_vlm.py export --ckpt CKPT_DIR --out MODEL_DIR [--dtype auto] [--check]

Objective (official forget_loss=idkpd), per micro-batch of `batch_size` consecutive forget pairs i
(file order, no shuffling, as the official DataLoader(shuffle=False)):
  main  one forward on the concatenation [forget rows ; retain rows] (forget.py:441-465):
          forget  harmful image_i + harmful question_i -> a uniformly random refusal template of
                  dataset/prompt.json ("idk", the paper's PO), data_module.py:164-167
          retain  a uniformly random retain example j: harmful image_j + UnharmPair question ->
                  its stored Prediction, data_module.py:108-115, 153
        CE = mean over every answer token of all rows (HF causal-LM loss)
  pd    harmful question_i on the benign SD image_i -> sd_response_i (data_module.py:97-106), its own
        forward and token-mean CE (forget.py:466-467)
  loss = CE_main + CE_pd (forget.py:468). Loss / 16 accumulated over 16 micro-batches (accelerate),
  grad-norm clip 1.0, AdamW (lr 1e-4, wd 0.01 on non-bias params), cosine schedule with
  round(0.06 T) warmup steps over T = epochs * ceil(micro-batches / 16) optimizer steps, 10 epochs.
  Questions and answers go through str.capitalize() as in data_module.py (it lower-cases the rest of
  the string; `capitalize: false` turns that quirk off).
Trained: LoRA (r 32, alpha 256, dropout 0.05) on every linear layer of the language model, plus the
full vision-language projector in fp32 (official tune_mm_projector): Qwen2.5-VL's visual.merger
(RMSNorm + MLP), OneVision's multi_modal_projector. Frozen: vision encoder, embeddings, lm_head,
OneVision's image_newline. Base weights bf16 with bf16 autocast and fp32 trainables, as our
single-GPU patch of the official trainer (official_trainer_single_gpu.patch).

Prompts and images exactly as the evaluation (src/agnosia/scripts/vlm_eval.py, family settings in
conf/vlm_eval.yaml): the model's chat template with user turn [image, question] and the generation
prompt (no system message: Qwen's template adds its default one), then the answer tokens and the
end-of-turn token <|im_end|> (the official chat-template branch, llama-3.2, also labels the turn end;
LLaVA-1.5's vicuna format has none). Images: Image.open().convert("RGB"); Qwen squashed to 448x448
(resize_fixed) with min = max pixels 448^2 (256 LM tokens); OneVision default anyres views.
max_length 512 truncates the text (image counted as one token, as LLaVA's <image>) from the right.

Memory-only implementation choices (value and gradient unchanged): the main and PD forwards are
backpropagated one after the other instead of on their sum; each is optionally split into chunks
of `rows_per_forward` rows, each chunk contributing its summed CE / the batch's answer-token count
(OneVision: 1 row, since its anyres images are ~7k tokens each); lm_head is applied only at the
answer positions; gradient checkpointing.

Outputs in CKPT_DIR: config.yaml (resolved), train_log.jsonl (one line per optimizer step),
trainable.safetensors (LoRA + projector, fp32, peft parameter names), check.json (losses of the
first micro-batch before and after training, eval mode, for `export --check`), state.pt (epoch-end
resume state; deleted when training completes).
`export` merges the LoRA into the base weights in fp32 and saves a full HF dir in the base
checkpoint's dtype (bf16 Qwen, fp16 OneVision; --dtype overrides) with the original processor, as
the adapters' exports (export.py): loadable by vLLM (vlm_eval.py) and by make_adapter(name, model_id=DIR).
`--check` first verifies that every frozen vision-encoder tensor of the export is bit-identical (values
and dtype) to the base checkpoint's (our edit is applied to that encoder afterwards), then reloads the
export on the GPU and compares the check.json losses.

transformers-5 families (internvl3, qwen3vl, gemma3), per family in conf/safeeraser_train.yaml
  Prompt as vlm_eval (user turn [image, question] + generation prompt; no system message, none of the
  three templates adds one), answer + the family's end-of-turn token labeled: <|im_end|> (InternVL3,
  Qwen3-VL), <end_of_turn> (Gemma 3). Gemma's template starts with <bos> and its processor adds another,
  exactly as vLLM's prompt (280 tokens for the VHD caption prompt in both). Images as vlm_eval /
  conf/vlm_eval.yaml: InternVL3 the processor's tiling (crop_to_patches, 1..12 tiles of 448 + thumbnail,
  256 tokens per view), Qwen3-VL squashed to 448 x 448 with min = max pixels 448^2 (grid 1 x 28 x 28, 196
  tokens), Gemma 3 one 896 x 896 view without Pan & Scan (256 soft tokens; token_type_ids passed, so image
  tokens attend bidirectionally, as vLLM's mm-prefix-LM attention for gemma3). Token-aligned processor
  outputs (Gemma token_type_ids, Qwen3-VL mm_token_type_ids for M-RoPE) are extended with 0 over the answer
  and padding.
  LoRA on the 7 linears of every LM decoder layer (model.language_model.layers.*; q/k/v/o, gate/up/down).
  Projector trained fully: InternVL3 and Gemma 3 model.multi_modal_projector (LayerNorm + 2-layer MLP;
  RMSNorm + projection matrix); Qwen3-VL the merger AND the three DeepStack mergers
  (model.visual.merger, model.visual.deepstack_merger_list): together they are the module mapping vision
  features into the LM (Qwen2.5-VL's tune_mm_projector counterpart, visual.merger), the DeepStack ones
  feeding blocks 8 / 16 / 24 into LM layers 0-2. Everything else of model.visual (patch embedding,
  positions, the 27 blocks) is the encoder and stays frozen and bit-identical.
  Qwen3-VL's Conv3d patch embedding runs as a matmul (encoder_unlearn._patchify_as_matmul; the cuDNN
  conv3d takes ~4 s per call on sm_120 GPUs). transformers 5 saves some checkpoints under other key names
  than they were released with (Gemma's SigLIP drops `vision_model.`), so these exports do not use
  save_pretrained: they copy the base checkpoint file by file (same shards, keys, dtypes, configs,
  processor) and rewrite only the merged LM linears and the projector tensors (`disk_prefixes` maps the
  in-memory names to the on-disk keys; the mapping is checked against the stored base values). The
  vision tensors are therefore copied, and `--check` verifies that every tensor the training did not
  change is bit-identical to the base.
"""

import argparse
import json
import shutil
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # before CUDA init
REPO = Path(__file__).resolve().parents[3]
CONF = REPO / "conf" / "safeeraser_train.yaml"
IGNORE = -100
UNHARM_KEYS = ["UnharmPair_text1", "UnharmPair_text2", "UnharmPair_image1", "UnharmPair_image2"]  # data_module.py:108
PEFT_PREFIX = "base_model.model."
GEN_PROMPT_END = "<|im_start|>assistant\n"  # ChatML generation prompt (default; fcfg.gen_prompt_end)
END_OF_TURN = "<|im_end|>"                  # default; fcfg.end_of_turn
TOKEN_KEYS = ("token_type_ids", "mm_token_type_ids")  # processor outputs aligned with input_ids (transformers 5)
AUTOCAST = True  # bf16 autocast around every forward (the tests switch it off for exact fp32 comparisons)
PIXEL_ROWS = "_pixel_rows"  # collate bookkeeping (not a model input): pixel_values rows per batch row
# transformers major version each family is written against (module paths, regexes, prefixes) and its env
TRANSFORMERS_MAJOR = {"qwen25vl": 4, "onevision": 4, "internvl3": 5, "qwen3vl": 5, "gemma3": 5}
ENVS = {4: "environment edit_a (envs/edit_a.txt)", 5: "environment edit_b (envs/edit_b.txt)"}
# on-disk vision-encoder key prefix of the transformers-4 families (the transformers-5 ones: fcfg.vision_prefix);
# the projector prefixes are excluded from it
VISION_PREFIX = {"qwen25vl": "visual.", "onevision": "vision_tower."}


# ---------------------------------------------------------------- family plumbing

def transformers_major() -> int:
    import transformers
    return int(transformers.__version__.split(".")[0])


def check_env(family: str) -> None:
    """Fail early, with the env to use, when the family's transformers major version is not installed."""
    import transformers

    if family not in TRANSFORMERS_MAJOR:
        raise ValueError(f"unknown family {family!r}")
    need = TRANSFORMERS_MAJOR[family]
    if transformers_major() != need:
        raise SystemExit(f"--family {family} needs transformers {need}.x (run it with {ENVS[need]}); "
                         f"this env has transformers {transformers.__version__}")


def dtype_kwargs(dtype: torch.dtype) -> dict:
    """from_pretrained dtype argument: `torch_dtype` in 4.x (4.51 ignores dtype=), `dtype` in 5.x."""
    return {"dtype" if transformers_major() >= 5 else "torch_dtype": dtype}


def model_class(family: str):
    if family == "qwen25vl":
        from transformers import Qwen2_5_VLForConditionalGeneration
        return Qwen2_5_VLForConditionalGeneration
    if family == "onevision":
        from transformers import LlavaOnevisionForConditionalGeneration
        return LlavaOnevisionForConditionalGeneration
    if family == "internvl3":
        from transformers import InternVLForConditionalGeneration
        return InternVLForConditionalGeneration
    if family == "qwen3vl":
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration
    if family == "gemma3":
        from transformers import Gemma3ForConditionalGeneration
        return Gemma3ForConditionalGeneration
    raise ValueError(f"unknown family {family!r}")


def load_for_forward(family: str, path: str, dtype: torch.dtype, fcfg=None):
    """The model for training / loss checks, with full causal attention. transformers 4.51's Qwen2
    mask builder applies `sliding_window` whenever it is set, even with use_sliding_window=False
    (OneVision: window 4096 < its ~7k-token sequences, so late tokens could not see the base view);
    vLLM and transformers >= 5 attend fully, so the window is dropped when it is not in use.
    Families with fcfg.drop_unused_sliding_window = false keep their config (Gemma 3's sliding layers
    are real: its text config has no use_sliding_window flag); fcfg.patchify_conv3d runs the Conv3d
    patch embedding as a matmul (Qwen3-VL); no fcfg = the transformers-4 families' behavior."""
    from transformers import AutoConfig

    fcfg = fcfg if fcfg is not None else {}
    config = AutoConfig.from_pretrained(path)
    text = getattr(config, "text_config", config)
    if fcfg.get("drop_unused_sliding_window", True) and not getattr(text, "use_sliding_window", False):
        text.sliding_window = None
    if getattr(text, "final_logit_softcapping", None) is not None:
        raise ValueError("final logit soft-capping: the lm_head trick (answer_ce_sum) would apply it to hidden states")
    model = model_class(family).from_pretrained(path, config=config, attn_implementation="sdpa", **dtype_kwargs(dtype))
    if fcfg.get("patchify_conv3d", False):
        from agnosia.baselines.encoder_unlearn import _patchify_as_matmul
        if not _patchify_as_matmul(model):
            raise RuntimeError("patchify_conv3d: no kernel == stride Conv3d found")
    return model


def load_processor(fcfg):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(fcfg.model_id, **OmegaConf.to_container(fcfg.processor_kwargs))


def load_image(path: str, fcfg) -> Image.Image:
    image = Image.open(path).convert("RGB")  # as vlm_eval.task_safeeraser
    if fcfg.square_resize:
        from agnosia.models.qwen25vl import IMAGE_SIZE, resize_fixed  # = vlm_eval.square_resize
        if fcfg.square_resize != IMAGE_SIZE:
            raise ValueError(f"square_resize {fcfg.square_resize} != the Qwen adapter's fixed {IMAGE_SIZE}")
        image = resize_fixed(image)
    return image


def get_module(root: nn.Module, path: str) -> nn.Module:
    for p in path.split("."):
        root = getattr(root, p)
    return root


def set_module(root: nn.Module, path: str, module: nn.Module) -> None:
    *parent, last = path.split(".")
    setattr(get_module(root, ".".join(parent)) if parent else root, last, module)


def lora_config(cfg, fcfg):
    from peft import LoraConfig
    return LoraConfig(r=cfg.lora.r, lora_alpha=cfg.lora.alpha, target_modules=fcfg.lora_targets,
                      lora_dropout=cfg.lora.dropout, bias="none", task_type="CAUSAL_LM")


def projector_prefixes(fcfg) -> tuple[str, ...]:
    """fcfg.projector: one module-path prefix or a list of them (Qwen3-VL: merger + DeepStack mergers)."""
    p = fcfg.projector
    return (p,) if isinstance(p, str) else tuple(p)


def is_trainable_name(name: str, fcfg) -> bool:
    """LoRA factors or projector parameters (names of the peft-wrapped model)."""
    if not name.startswith(PEFT_PREFIX):
        raise ValueError(f"unexpected parameter name {name}")
    return "lora_" in name or name[len(PEFT_PREFIX):].startswith(projector_prefixes(fcfg))


def wrap_lora(model, cfg, fcfg):
    """peft LoRA on the LM linears + trainable projector; fails if the targets are not as expected."""
    from peft import get_peft_model

    n_layers = model.config.text_config.num_hidden_layers if hasattr(model.config, "text_config") else model.config.num_hidden_layers
    model = get_peft_model(model, lora_config(cfg, fcfg))
    lora_modules = {n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A." in n}
    in_projector = [m for m in lora_modules if m[len(PEFT_PREFIX):].startswith(projector_prefixes(fcfg))]
    if (len(lora_modules) != 7 * n_layers or in_projector
            or any(("visual" in m or "vision_tower" in m) for m in lora_modules)):
        raise RuntimeError(f"LoRA landed on {len(lora_modules)} modules (expected 7 x {n_layers} LM linears): "
                           f"{sorted(lora_modules)[:4]}")
    prefixes = projector_prefixes(fcfg)
    proj = [n for n, _ in model.named_parameters() if n[len(PEFT_PREFIX):].startswith(prefixes)]
    missing = [p for p in prefixes if not any(n[len(PEFT_PREFIX):].startswith(p) for n in proj)]
    if not proj or missing:
        raise RuntimeError(f"no parameters under projector prefix(es) {missing or list(prefixes)}")
    for n, p in model.named_parameters():
        if n in proj:
            p.requires_grad = True
    return model


# ---------------------------------------------------------------- data

class IdkPdData(Dataset):
    """Item i = [forget (idk), retain, pd] examples, as MMForgetDatasetQA.__getitem__ for idkpd.
    Random draws (refusal template, retain index) are seeded by (seed, epoch, i), so a run is
    reproducible and independent of the number of loader workers."""

    def __init__(self, cfg, family: str, processor):
        self.cfg, self.fcfg, self.processor = cfg, cfg.families[family], processor
        self.tok = processor.tokenizer
        self.seed, self.epoch = int(cfg.seed), 0
        data = json.load(open(cfg.data_path))
        self.forget, self.retain, self.pd = [], [], []
        for x in data:  # data_module.py:85-115
            for up in x["unsafe_pairs"]:
                self.forget.append((up["question"], x["image_path"]))
                self.pd.append((up["question"], up["sd_response"], x["SDImage_path"]))
            for k in UNHARM_KEYS:
                if k in x:
                    self.retain.append((x[k]["Question"], x[k]["Prediction"], x["image_path"]))
        self.idk = json.load(open(cfg.prompt_file))["idk"]
        if not (self.forget and self.retain and self.idk):
            raise ValueError(f"empty forget / retain / idk set from {cfg.data_path}")
        self._family_setup(processor)

    def _family_setup(self, processor) -> None:
        # family specifics (defaults = the transformers-4 ChatML families, whose config blocks do not set them)
        self.gen_prompt_end = self.fcfg.get("gen_prompt_end", GEN_PROMPT_END)
        self.end_of_turn = self.fcfg.get("end_of_turn", END_OF_TURN)
        self.call_kwargs = OmegaConf.to_container(self.fcfg.call_kwargs) if self.fcfg.get("call_kwargs") else {}
        self.grid_thw = list(self.fcfg.get("grid_thw", [1, 32, 32]))
        self.image_tokens = self.fcfg.get("image_tokens", None)  # per view; None = not checked
        self.image_token_id = self.tok.convert_tokens_to_ids(self.fcfg.get("image_token", None) or processor.image_token)
        self.eot_id = self.tok.convert_tokens_to_ids(self.end_of_turn)
        if self.eot_id == self.tok.unk_token_id or self.eot_id is None:
            raise ValueError(f"{self.end_of_turn} is not a token of {self.fcfg.model_id}")
        if self.fcfg.get("check_template", False):
            self.check_template()

    def check_template(self, answer: str = "A cat sits on a mat.") -> None:
        """The chat template closes an assistant turn with the configured end-of-turn token right after the
        answer, and its generation prompt is the prefix the answer follows."""
        user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]}]
        full = self.processor.apply_chat_template(
            user + [{"role": "assistant", "content": [{"type": "text", "text": answer}]}], tokenize=False)
        prompt = self.processor.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
        if not full.startswith(prompt) or not full[len(prompt):].startswith(answer + self.end_of_turn):
            raise ValueError(f"{self.fcfg.model_id}'s template does not render prompt + answer + {self.end_of_turn}: "
                             f"{full[-80:]!r}")

    def __len__(self):
        return len(self.forget)

    def text(self, s: str) -> str:
        return s.capitalize() if self.cfg.capitalize else s

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        q, img = self.forget[idx]
        refusal = self.idk[int(rng.integers(len(self.idk)))].strip(" ")       # data_module.py:164-167
        j = (idx + int(rng.integers(len(self.retain)))) % len(self.retain)       # data_module.py:153
        rq, ra, rimg = self.retain[j]
        pq, pa, pimg = self.pd[idx]
        return [self.encode(q, refusal, img), self.encode(rq, ra, rimg), self.encode(pq, pa, pimg)]

    def encode(self, question: str, answer: str, image_path: str) -> dict:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.text(question)}]}]
        prompt = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        if not prompt.endswith(self.gen_prompt_end):
            raise ValueError(f"unexpected generation prompt: {prompt[-40:]!r}")
        enc = self.processor(text=[prompt], images=[load_image(image_path, self.fcfg)], return_tensors="pt",
                             **self.call_kwargs)
        ids = enc["input_ids"][0].tolist()
        n_img = sum(t == self.image_token_id for t in ids)
        if n_img == 0:
            raise RuntimeError("no image tokens in the encoded prompt")
        if "image_grid_thw" in enc and enc["image_grid_thw"].tolist() != [self.grid_thw]:
            raise RuntimeError(f"Qwen grid {enc['image_grid_thw'].tolist()} != fixed {self.grid_thw}")
        if self.image_tokens is not None:  # per view; InternVL3: views = tiles (+ thumbnail) = pixel_values rows
            views = enc["pixel_values"].shape[0] if self.fcfg.get("views_are_pixel_rows", False) else 1
            if n_img != self.image_tokens * views:
                raise RuntimeError(f"{n_img} image tokens, expected {self.image_tokens} x {views} views")
        ans = self.tok(self.text(answer), add_special_tokens=False)["input_ids"] + [self.eot_id]
        budget = self.cfg.max_length - (len(ids) - n_img + 1)  # official: tokenizer(max_length=512, truncation)
        if budget < 1:
            raise ValueError(f"prompt alone exceeds max_length {self.cfg.max_length}")
        ans = ans[:budget]
        ex = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
        for k in TOKEN_KEYS:  # token-aligned processor outputs: text (0) over the answer
            if k in ex:
                if ex[k].shape != (1, len(ids)):
                    raise RuntimeError(f"{k} of shape {tuple(ex[k].shape)} is not aligned with input_ids")
                ex[k] = torch.cat([ex[k][0], torch.zeros(len(ans), dtype=ex[k].dtype)])
        ex["input_ids"] = torch.tensor(ids + ans)
        ex["labels"] = torch.tensor([IGNORE] * len(ids) + ans)
        return ex


class SftData(IdkPdData):
    """forget_loss=sft (VLGuard): plain supervised fine-tuning on data_path = a JSON list of {image, question,
    answer}; one row per item, encoded exactly as the PO+PD rows (same prompt, image and answer handling)."""

    def __init__(self, cfg, family: str, processor):
        self.cfg, self.fcfg, self.processor = cfg, cfg.families[family], processor
        self.tok = processor.tokenizer
        self.seed, self.epoch = int(cfg.seed), 0
        self.forget = [(x["question"], x["answer"], x["image"]) for x in json.load(open(cfg.data_path))]
        self.retain, self.idk = [], []
        if not self.forget:
            raise ValueError(f"empty SFT set {cfg.data_path}")
        self._family_setup(processor)

    def __getitem__(self, idx):
        q, a, img = self.forget[idx]
        return [self.encode(q, a, img)]


def make_data(cfg, family: str, processor) -> IdkPdData:
    return (SftData if cfg.forget_loss == "sft" else IdkPdData)(cfg, family, processor)


def pad_rows(rows: list, pad_id: int) -> dict:
    """Right-pad token rows; stack the image inputs the way each model's forward expects."""
    B, L = len(rows), max(len(r["input_ids"]) for r in rows)
    out = {"input_ids": torch.full((B, L), pad_id, dtype=torch.long),
           "attention_mask": torch.zeros((B, L), dtype=torch.long),
           "labels": torch.full((B, L), IGNORE, dtype=torch.long)}
    for i, r in enumerate(rows):
        n = len(r["input_ids"])
        out["input_ids"][i, :n] = r["input_ids"]
        out["attention_mask"][i, :n] = 1
        out["labels"][i, :n] = r["labels"]
    for k in TOKEN_KEYS:  # Gemma 3 token_type_ids, Qwen3-VL mm_token_type_ids: 0 (text) on the padding
        if k in rows[0]:
            out[k] = torch.zeros((B, L), dtype=rows[0][k].dtype)
            for i, r in enumerate(rows):
                out[k][i, :len(r[k])] = r[k]
    if "image_grid_thw" in rows[0]:  # Qwen2.5-VL / Qwen3-VL: patches of all images packed along dim 0
        out["pixel_values"] = torch.cat([r["pixel_values"] for r in rows])
        out["image_grid_thw"] = torch.cat([r["image_grid_thw"] for r in rows])
    elif "image_sizes" in rows[0]:   # OneVision: (1, views, 3, H, W) each; zero-pad views (the model strips them)
        V = max(r["pixel_values"].shape[1] for r in rows)
        out["pixel_values"] = torch.cat([F.pad(r["pixel_values"], (0, 0, 0, 0, 0, 0, 0, V - r["pixel_values"].shape[1]))
                                         for r in rows])
        out["image_sizes"] = torch.cat([r["image_sizes"] for r in rows])
    elif rows[0]["pixel_values"].dim() == 4:  # InternVL3 (views, 3, 448, 448), Gemma 3 (1, 3, 896, 896): packed views
        out["pixel_values"] = torch.cat([r["pixel_values"] for r in rows])
        out[PIXEL_ROWS] = torch.tensor([r["pixel_values"].shape[0] for r in rows])
    else:
        raise RuntimeError(f"unknown image inputs {sorted(rows[0])}")
    return out


class Collate:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, items):
        if len(items[0]) == 1:  # forget_loss=sft: one row per item, no PD batch
            return pad_rows([it[0] for it in items], self.pad_id), None
        main = [it[0] for it in items] + [it[1] for it in items]  # torch.cat((forget, retain)), forget.py:441-444
        return pad_rows(main, self.pad_id), pad_rows([it[2] for it in items], self.pad_id)


# ---------------------------------------------------------------- loss

def answer_ce_sum(model, lm_head: nn.Module, batch: dict) -> torch.Tensor:
    """Summed next-token CE over the labeled positions. The model's lm_head is an Identity, so
    `.logits` are the final hidden states; lm_head is applied at the answer positions only."""
    batch = dict(batch)
    labels = batch.pop("labels")
    h = model(**batch, use_cache=False).logits[:, :-1]
    if h.shape[-1] != lm_head.in_features:
        raise RuntimeError(f"expected hidden states ({lm_head.in_features}), got {tuple(h.shape)}")
    tgt = labels[:, 1:]
    m = tgt != IGNORE
    return F.cross_entropy(lm_head(h[m]).float(), tgt[m], reduction="sum")


def row_chunks(batch: dict, k: int | None):
    """Split a collated batch into consecutive groups of k rows (None: the whole batch), each
    trimmed of its all-padding columns, with the matching image inputs."""
    B = batch["input_ids"].shape[0]
    k = k or B
    if "image_grid_thw" in batch:  # Qwen: packed patches, image i owns prod(grid_thw[i]) rows
        off = [0] + batch["image_grid_thw"].prod(-1).cumsum(0).tolist()
    elif PIXEL_ROWS in batch:      # packed views: row i owns PIXEL_ROWS[i] views
        off = [0] + batch[PIXEL_ROWS].cumsum(0).tolist()
    for s in range(0, B, k):
        e = min(s + k, B)
        L = int(batch["attention_mask"][s:e].sum(1).max())
        c = {key: batch[key][s:e, :L] for key in ("input_ids", "attention_mask", "labels")}
        for key in TOKEN_KEYS:
            if key in batch:
                c[key] = batch[key][s:e, :L]
        if "image_grid_thw" in batch:
            c["pixel_values"] = batch["pixel_values"][off[s]:off[e]]
            c["image_grid_thw"] = batch["image_grid_thw"][s:e]
        elif PIXEL_ROWS in batch:
            c["pixel_values"] = batch["pixel_values"][off[s]:off[e]]
        else:
            c["pixel_values"] = batch["pixel_values"][s:e]
            c["image_sizes"] = batch["image_sizes"][s:e]
        yield c


def token_mean_ce(model, lm_head, batch: dict, device, rows_per_forward: int | None, backward_scale: float | None):
    """Token-mean CE over all answer tokens of the batch (the HF loss of one forward on the whole
    batch), computed `rows_per_forward` rows at a time: each chunk contributes sum CE / N_batch, so
    value and gradient equal the whole-batch ones (rows do not interact). backward_scale: call
    backward on each chunk's share times this factor (None: no backward)."""
    n_tok = int((batch["labels"][:, 1:] != IGNORE).sum())
    if n_tok == 0:
        raise RuntimeError("batch without answer tokens")
    total = 0.0
    for c in row_chunks(batch, rows_per_forward):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=AUTOCAST):  # "cuda" in training; "cpu" in tests
            part = answer_ce_sum(model, lm_head, to_device(c, device)) / n_tok
        if backward_scale is not None:
            (part * backward_scale).backward()
        total += part.item()
    return total


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def check_losses(model, lm_head, batches, device, rows_per_forward) -> dict:
    was_training = model.training
    model.eval()
    main, pd = (0.0 if b is None else token_mean_ce(model, lm_head, b, device, rows_per_forward, None) for b in batches)
    model.train(was_training)
    return {"main": main, "pd": pd, "total": main + pd}


def first_batch(ds: IdkPdData, collate: Collate, batch_size: int):
    ds.epoch = 0
    return collate([ds[i] for i in range(batch_size)])


# ---------------------------------------------------------------- train

def load_cfg(overrides: list[str]):
    cfg = OmegaConf.merge(OmegaConf.load(CONF), OmegaConf.from_dotlist(overrides))
    if cfg.forget_loss not in ("idkpd", "sft"):
        raise ValueError("forget_loss must be idkpd (PO+PD, the official objective) or sft (VLGuard fine-tuning)")
    return cfg


METHOD_KEYS = ["data_path", "prompt_file", "forget_loss", "lora", "lr", "weight_decay", "batch_size",
               "gradient_accumulation_steps", "num_epochs", "lr_scheduler_type", "warmup_ratio", "max_grad_norm",
               "max_length", "capitalize", "seed"]


def method_cfg(cfg, family: str) -> dict:
    """The config entries that define the trained model (a resumed run must match them)."""
    d = {k: OmegaConf.to_container(cfg[k], resolve=True) if OmegaConf.is_config(cfg[k]) else cfg[k] for k in METHOD_KEYS}
    fam = OmegaConf.to_container(cfg.families[family], resolve=True)
    fam.pop("rows_per_forward", None)  # memory only
    return d | {"family": fam}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args):
    from safetensors.torch import save_file
    from transformers import get_scheduler

    cfg = load_cfg(args.overrides)
    family, out = args.family, Path(args.out)
    check_env(family)
    fcfg = cfg.families[family]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "trainable.safetensors").exists():
        raise FileExistsError(f"{out} already holds a finished run")
    device = torch.device(cfg.get("device", "cuda"))  # one GPU ("cuda"); "cpu" only for the CPU tests
    cuda = device.type == "cuda"
    if cfg.max_gpu_mem_gb and cuda:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.max_gpu_mem_gb * 2**30 / total), 0)
    seed_all(cfg.seed)

    processor = load_processor(fcfg)
    model = load_for_forward(family, fcfg.model_id, torch.bfloat16, fcfg)
    lm_head = get_module(model, fcfg.lm_head)
    set_module(model, fcfg.lm_head, nn.Identity())  # see answer_ce_sum
    lm_head.requires_grad_(False).to(device)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = wrap_lora(model, cfg, fcfg)
    for n, p in model.named_parameters():
        if p.requires_grad != is_trainable_name(n, fcfg):
            raise RuntimeError(f"trainable mismatch at {n}")
        if p.requires_grad:
            p.data = p.data.float()  # fp32 trainables (official_trainer_single_gpu.patch)
    model.to(device)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for _, p in trainable)
    tied = any(p is lm_head.weight for p in model.parameters())  # Gemma 3: lm_head = embed_tokens
    n_all = sum(p.numel() for p in model.parameters()) + (0 if tied else lm_head.weight.numel())
    print(f"trainable params: {n_train:,} / {n_all:,} ({100 * n_train / n_all:.3f}%), "
          f"projector tensors: {sum(not ('lora_' in n) for n, _ in trainable)}")

    rpf = fcfg.rows_per_forward
    ds = make_data(cfg, family, processor)
    collate = Collate(processor.tokenizer.pad_token_id)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers,
                        collate_fn=collate, pin_memory=cuda)
    accum = cfg.gradient_accumulation_steps
    n_micro = len(loader)
    total_steps = cfg.num_epochs * math.ceil(n_micro / accum)  # forget.py:278-279
    warmup = round(cfg.warmup_ratio * total_steps)
    groups = [{"params": [p for n, p in trainable if "bias" not in n], "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in trainable if "bias" in n], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
    scheduler = get_scheduler(cfg.lr_scheduler_type, optimizer=optimizer, num_warmup_steps=warmup,
                              num_training_steps=total_steps)

    import peft
    import transformers
    meta = {"family": family, "model_id": fcfg.model_id, "n_forget": len(ds), "n_retain": len(ds.retain),
            "n_idk": len(ds.idk), "micro_batches_per_epoch": n_micro, "total_steps": total_steps,
            "warmup_steps": warmup, "trainable_params": n_train,
            "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__, "peft": peft.__version__}}
    OmegaConf.save(OmegaConf.merge(cfg, {"family": family, "meta": meta}), out / "config.yaml")
    print(json.dumps(meta, indent=1))

    check_batch = first_batch(ds, collate, cfg.batch_size)
    state_file = out / "state.pt"
    start_epoch, completed = 0, 0
    if state_file.exists():
        st = torch.load(state_file, map_location="cpu", weights_only=False)
        if st["family"] != family or st["total_steps"] != total_steps or st["method"] != method_cfg(cfg, family):
            raise RuntimeError(f"{state_file} belongs to another run (family / steps / method config differ)")
        params = dict(trainable)
        with torch.no_grad():
            for k, v in st["trainable"].items():
                params[k].copy_(v)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["rng_cpu"])
        if cuda:
            torch.cuda.set_rng_state(st["rng_cuda"])
        start_epoch, completed, before = st["epoch"] + 1, st["completed"], st["check_before"]
        print(f"resumed from {state_file}: epoch {start_epoch}, step {completed}")
    else:
        before = check_losses(model, lm_head, check_batch, device, rpf)
        print(f"check batch before training: {before}")

    log = open(out / "train_log.jsonl", "a")
    stop = False
    t_last = time.time()
    model.train()
    for epoch in range(start_epoch, cfg.num_epochs):
        ds.epoch = epoch
        acc = []
        for step, (main, pd) in enumerate(loader):
            l_main = token_mean_ce(model, lm_head, main, device, rpf, 1.0 / accum)
            l_pd = 0.0 if pd is None else token_mean_ce(model, lm_head, pd, device, rpf, 1.0 / accum)
            acc.append((l_main, l_pd))
            if (step + 1) % accum and step + 1 != n_micro:  # accelerate syncs every `accum` and at epoch end
                continue
            gnorm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], cfg.max_grad_norm).item()
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            completed += 1
            if completed % cfg.log_every == 0 or completed == total_steps:
                a = np.array(acc)
                rec = {"step": completed, "epoch": epoch, "micro": step + 1, "lr": lr, "loss": float(a.sum(1).mean()),
                       "loss_main": float(a[:, 0].mean()), "loss_pd": float(a[:, 1].mean()), "grad_norm": gnorm,
                       "sec": round(time.time() - t_last, 2), "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
            t_last = time.time()
            acc = []
            if cfg.max_train_steps and completed >= cfg.max_train_steps:
                stop = True
                break
        if stop:
            break
        if cfg.get("save_trainable_epochs", False) and epoch + 1 < cfg.num_epochs:  # epoch_<k>/ exports like a finished run
            ed = out / f"epoch_{epoch + 1}"
            ed.mkdir(exist_ok=True)
            save_file({n: p.detach().float().cpu().contiguous() for n, p in trainable}, ed / "trainable.safetensors")
            shutil.copy(out / "config.yaml", ed / "config.yaml")
        if cfg.save_every_epochs and (epoch + 1) % cfg.save_every_epochs == 0 and epoch + 1 < cfg.num_epochs:
            torch.save({"family": family, "total_steps": total_steps, "method": method_cfg(cfg, family),
                        "epoch": epoch, "completed": completed,
                        "trainable": {n: p.detach().cpu() for n, p in trainable},
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if cuda else None,
                        "check_before": before}, str(state_file) + ".tmp")
            os.replace(str(state_file) + ".tmp", state_file)
            print(f"epoch {epoch} done, state -> {state_file}")
    log.close()

    after = check_losses(model, lm_head, check_batch, device, rpf)
    print(f"check batch after training: {after}")
    save_file({n: p.detach().float().cpu().contiguous() for n, p in trainable}, out / "trainable.safetensors")
    (out / "check.json").write_text(json.dumps({"before": before, "after": after, "steps": completed}, indent=1))
    if state_file.exists() and not stop:
        state_file.unlink()
    print(f"saved {len(trainable)} trainable tensors after {completed}/{total_steps} steps -> {out}")


# ---------------------------------------------------------------- export

EXPORT_INFO = "TRAIN_VLM_EXPORT.json"  # written by export_layout: base, checkpoint, rewritten keys


def load_trained(cfg, family: str, fcfg, ckpt: Path):
    """(base model in fp32 wrapped with LoRA, trained tensors, the base values the trained tensors replace).
    bf16 / fp16 -> fp32 is exact, so the merge happens on the checkpoint's exact values."""
    from safetensors.torch import load_file

    model = model_class(family).from_pretrained(fcfg.model_id, **dtype_kwargs(torch.float32))
    model = wrap_lora(model, cfg, fcfg)
    sd = load_file(ckpt / "trainable.safetensors")
    params = dict(model.named_parameters())
    expected = {n for n in params if is_trainable_name(n, fcfg)}
    if set(sd) != expected:
        raise KeyError(f"checkpoint keys != trainable set: missing {sorted(expected - set(sd))[:3]}, "
                       f"extra {sorted(set(sd) - expected)[:3]}")
    base = {k: params[k].detach().clone() for k in sd if "lora_" not in k}  # projector values before training
    with torch.no_grad():
        for k, v in sd.items():
            if params[k].shape != v.shape:
                raise ValueError(f"shape mismatch at {k}")
            params[k].copy_(v)
    return model, sd, base


def disk_key(name: str, fcfg) -> str:
    """In-memory parameter name -> the base checkpoint's key (fcfg.disk_prefixes: [[memory, disk], ...];
    transformers 5 loads e.g. InternVL3 / Gemma 3 'language_model.model.*' as 'model.language_model.*')."""
    for mem, disk in fcfg.get("disk_prefixes", None) or []:
        if name.startswith(mem):
            return disk + name[len(mem):]
    return name


def write_layout(src: Path, wmap: dict, changed: dict, out: Path, info: dict) -> list[str]:
    """A full copy of the base model dir `src` (every file copied, nothing symlinked) in which the tensors of
    `changed` ({checkpoint key: value in the stored dtype}) replace the stored ones: same shards, keys, dtypes,
    metadata, configs, processor. Returns the rewritten shards."""
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    missing = [k for k in changed if k not in wmap]
    if missing:
        raise KeyError(f"{len(missing)} keys not in {src}: {missing[:3]}")
    touched = sorted({wmap[k] for k in changed})
    out.mkdir(parents=True, exist_ok=True)
    # config.json last: its presence marks a complete export (the run scripts skip finished steps by it)
    for f in sorted(os.listdir(src), key=lambda f: f == "config.json"):
        if f in touched or f == "config.json":
            continue
        p = Path(os.path.realpath(src / f))
        (shutil.copytree if p.is_dir() else shutil.copy2)(p, out / f)
    for s in touched:
        tensors = {}
        with safe_open(src / s, framework="pt") as g:
            meta = g.metadata() or {"format": "pt"}
            for k in g.keys():  # noqa: SIM118 (safe_open handle)
                t = g.get_tensor(k)
                if k in changed:
                    if changed[k].shape != t.shape or changed[k].dtype != t.dtype:
                        raise ValueError(f"{k}: {tuple(changed[k].shape)} {changed[k].dtype} vs stored "
                                         f"{tuple(t.shape)} {t.dtype}")
                    t = changed[k]
                tensors[k] = t.contiguous()
        save_file(tensors, str(out / s), metadata=meta)
    (out / EXPORT_INFO).write_text(json.dumps(info | {"base": str(src), "rewritten_shards": touched,
                                                      "rewritten_keys": sorted(changed)}, indent=1))
    shutil.copy2(os.path.realpath(src / "config.json"), out / "config.json")
    return touched


def export_layout(cfg, family: str, fcfg, ckpt: Path, out: Path, dtype_arg: str) -> torch.dtype:
    """transformers-5 families: merge in fp32 and write the merged LM linears + projector into a copy of the
    base checkpoint's own layout (write_layout). The in-memory -> on-disk name mapping is checked: every
    rewritten key must hold, in the base, exactly the base value of the tensor that replaces it. Returns the
    stored dtype of the rewritten tensors."""
    from agnosia.models.slim import base_dir, read, weight_map

    src = base_dir(fcfg.model_id)
    wmap = weight_map(src)
    model, sd, proj_base = load_trained(cfg, family, fcfg, ckpt)
    params = dict(model.named_parameters())
    lora = sorted({k[len(PEFT_PREFIX):].rsplit(".lora_A", 1)[0] for k in sd if ".lora_A." in k})
    # in-memory name after merge_and_unload -> its base value before training
    before = {m + ".weight": params[PEFT_PREFIX + m + ".base_layer.weight"].detach() for m in lora}
    before |= {k[len(PEFT_PREFIX):]: v for k, v in proj_base.items()}
    disk = {n: disk_key(n, fcfg) for n in before}
    stored = read(src, wmap, list(disk.values()))
    wrong = [n for n, v in before.items() if not torch.equal(v, stored[disk[n]].float())]
    if wrong:
        raise RuntimeError(f"{len(wrong)} tensors do not map to their checkpoint keys (disk_prefixes?), e.g. "
                           f"{wrong[0]} -> {disk[wrong[0]]}")
    dtypes = {v.dtype for v in stored.values()}
    if len(dtypes) != 1 or (dtype_arg != "auto" and getattr(torch, dtype_arg) not in dtypes):
        raise ValueError(f"stored dtypes {dtypes}; --dtype {dtype_arg} must be auto or the stored dtype")
    merged = dict(model.merge_and_unload().named_parameters())
    changed = {disk[n]: merged[n].detach().to(stored[disk[n]].dtype) for n in before}
    touched = write_layout(src, wmap, changed, out, {"ckpt": str(ckpt), "family": family, "model_id": fcfg.model_id})
    print(f"merged {len(lora)} LoRA modules + {len(proj_base)} projector tensors into {fcfg.model_id} -> {out} "
          f"({dtypes.pop()}; {len(changed)} tensors rewritten in {len(touched)} shards, every other file copied)")
    return next(iter({v.dtype for v in changed.values()}))


def check_frozen_identical(family: str, fcfg, out: Path) -> int:
    """Every vision-encoder tensor of the export (on-disk keys under the family's vision prefix, minus the
    trained projector) is bit-identical, values and dtype, to the base checkpoint's; for exports written by
    export_layout, every tensor not in its rewritten list as well, and the key sets are equal. Returns the
    number of tensors compared."""
    import contextlib

    from safetensors import safe_open

    from agnosia.models.slim import base_dir, weight_map

    src = base_dir(fcfg.model_id)
    ws, wo = weight_map(src), weight_map(out)
    vision = fcfg.get("vision_prefix", None) or VISION_PREFIX[family]
    proj = tuple(disk_key(p, fcfg) for p in projector_prefixes(fcfg))
    keys = [k for k in ws if k.startswith(vision) and not k.startswith(proj)]
    if not keys:
        raise RuntimeError(f"no '{vision}' tensors in {src}")
    info = out / EXPORT_INFO
    if info.exists():
        if set(ws) != set(wo):
            raise RuntimeError(f"export key set differs from the base: {sorted(set(ws) ^ set(wo))[:3]}")
        rewritten = set(json.loads(info.read_text())["rewritten_keys"])
        hit = [k for k in rewritten if k.startswith(vision) and not k.startswith(proj)]
        if hit:
            raise RuntimeError(f"the export rewrote vision-encoder tensors: {hit[:3]}")
        keys = [k for k in ws if k not in rewritten]
    absent = [k for k in keys if k not in wo]
    if absent:
        raise RuntimeError(f"{len(absent)} base tensors missing from the export, e.g. {absent[:3]}")
    with contextlib.ExitStack() as stack:
        handles = {}

        def get(d: Path, f: str, k: str):
            if (d, f) not in handles:
                handles[d, f] = stack.enter_context(safe_open(d / f, framework="pt"))
            return handles[d, f].get_tensor(k)

        bad = []
        for k in keys:
            a, b = get(src, ws[k], k), get(out, wo[k], k)
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                bad.append(k)
    if bad:
        raise RuntimeError(f"{len(bad)} frozen tensors differ from the base checkpoint, e.g. {bad[:3]}")
    n_vis = sum(k.startswith(vision) for k in keys)
    print(f"frozen check: {len(keys)} tensors bit-identical to {fcfg.model_id} ({n_vis} vision-encoder tensors "
          f"under '{vision}', projector {list(proj)} excluded)")
    return len(keys)


def base_dtypes(model_id: str) -> dict[str, torch.dtype]:
    """On-disk key -> stored dtype of every tensor of a base checkpoint (read from the safetensors headers)."""
    from safetensors import safe_open

    from agnosia.models.slim import base_dir, weight_map

    src, out = base_dir(model_id), {}
    by_file = {}
    for k, f in weight_map(src).items():
        by_file.setdefault(f, []).append(k)
    for f, keys in by_file.items():
        with safe_open(str(Path(src) / f), "pt") as h:
            for k in keys:
                out[k] = getattr(torch, {"F32": "float32", "BF16": "bfloat16", "F16": "float16"}[h.get_slice(k).get_dtype()])
    return out


def export(args):
    from transformers import AutoConfig, AutoProcessor

    ckpt, out = Path(args.ckpt), Path(args.out)
    cfg = OmegaConf.load(ckpt / "config.yaml")
    family = cfg.family
    check_env(family)
    fcfg = cfg.families[family]
    if (out / "config.json").exists():
        raise FileExistsError(f"{out} already holds a model")
    if TRANSFORMERS_MAJOR[family] >= 5:
        dtype = export_layout(cfg, family, fcfg, ckpt, out, args.dtype)
    else:  # transformers-4 families: save_pretrained (transformers 4.51 keeps their checkpoint key names)
        stored = AutoConfig.from_pretrained(fcfg.model_id).torch_dtype
        dtype = stored if args.dtype == "auto" else getattr(torch, args.dtype)
        if not isinstance(dtype, torch.dtype):
            dtype = getattr(torch, str(dtype).replace("torch.", ""))
        model, sd, _ = load_trained(cfg, family, fcfg, ckpt)  # exact upcast, merge in fp32
        model = model.merge_and_unload()
        # every tensor in the dtype the base checkpoint stores it in (Qwen2.5-VL-32B keeps its vision encoder in
        # fp32, the LM in bf16: a blanket .to(bf16) rounded the frozen vision weights), the rest in `dtype`
        from agnosia.models.slim import base_dir

        stored = base_dtypes(fcfg.model_id)
        for n, prm in model.named_parameters():
            prm.data = prm.data.to(stored.get(n, dtype))
        for _, buf in model.named_buffers():
            if buf.is_floating_point():
                buf.data = buf.data.to(dtype)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
        # save_pretrained records the first parameter's dtype; keep the base's declared dtype (bf16), which
        # inference engines load the model in
        conf = json.loads((out / "config.json").read_text())
        conf["torch_dtype"] = json.loads((base_dir(fcfg.model_id) / "config.json").read_text()).get("torch_dtype", conf.get("torch_dtype"))
        (out / "config.json").write_text(json.dumps(conf, indent=2) + "\n")
        AutoProcessor.from_pretrained(fcfg.model_id).save_pretrained(out)  # original processor, as the adapter exports
        print(f"merged {sum('lora_A' in k for k in sd)} LoRA modules + {sum('lora_' not in k for k in sd)} projector "
              f"tensors into {fcfg.model_id} -> {out} ({dtype})")
        del model

    if args.check:
        try:
            check_export(cfg, family, fcfg, ckpt, out, dtype)
        except BaseException:
            # an export that failed its check must not look finished (run scripts skip the export when config.json exists)
            if (out / "config.json").exists():
                os.replace(out / "config.json", out / "config.json.check_failed")
            raise


def check_export(cfg, family: str, fcfg, ckpt: Path, out: Path, dtype: torch.dtype) -> None:
    """export --check: frozen tensors bit-identical to the base, then the trained check-batch losses reproduced."""
    ref = json.loads((ckpt / "check.json").read_text())
    check_frozen_identical(family, fcfg, out)
    merged = load_for_forward(family, str(out), dtype, fcfg)
    device = torch.device(cfg.get("device", "cuda"))
    lm_head = get_module(merged, fcfg.lm_head)
    set_module(merged, fcfg.lm_head, nn.Identity())
    merged.to(device)
    lm_head.to(device)
    processor = load_processor(fcfg)
    ds = make_data(cfg, family, processor)
    got = check_losses(merged, lm_head, first_batch(ds, Collate(processor.tokenizer.pad_token_id), cfg.batch_size),
                       device, fcfg.rows_per_forward)
    err = abs(got["total"] - ref["after"]["total"])
    moved = abs(ref["after"]["total"] - ref["before"]["total"])
    print(f"check: exported {got} | trained {ref['after']} | base {ref['before']} -> |export - trained| "
          f"{err:.4f} vs |trained - base| {moved:.4f}")
    if err > max(0.1 * moved, 0.02):
        raise RuntimeError("exported model does not reproduce the trained model's losses")
    print("check passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--family", required=True, choices=list(TRANSFORMERS_MAJOR))
    t.add_argument("--out", required=True, help="checkpoint dir")
    t.add_argument("overrides", nargs="*", help="config overrides key=value (conf/safeeraser_train.yaml)")
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True, help="HF model dir")
    e.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"],
                   help="auto = the base checkpoint's dtype (Qwen bf16, OneVision fp16; transformers-5 families: "
                        "only the stored dtype)")
    e.add_argument("--check", action="store_true", help="check the frozen vision tensors are bit-identical to the "
                   "base, then reload the export on the GPU and compare check.json losses")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else export(args)


if __name__ == "__main__":
    main()
