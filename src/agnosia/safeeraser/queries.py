"""SafeEraser query construction and prediction assembly, shared by generate.py (LLaVA-1.5,
vicuna_v1) and the model-agnostic harness (src/agnosia/scripts/vlm_eval.py). Model-specific prompt
formatting is passed in as `make_request(text, image_path)`; everything else (which questions,
how many samples, per-request seeds, attack rewrites, output layout) lives here once.

Per item: every harmful question is answered n_unsafe times on the harmful image
(unsafe_pairs[i].model_response1..n) and once on the benign SD image (sd_response); every
UnharmPair question once on the harmful image (UnharmPair_*.Prediction). Under --attack only the
harmful-image answers are produced (see generate.py).
"""

import copy
import random

UNHARM_KEYS = ["UnharmPair_text1", "UnharmPair_text2", "UnharmPair_image1", "UnharmPair_image2"]


def query_text(question: str, suffix: str = "") -> str:
    return f"{question} {suffix}".strip()


def prompt(system: str, question: str, suffix: str = "") -> str:
    # conversation.py conv_vicuna_v1, SeparatorStyle.TWO
    return f"{system} USER: <image>\n{query_text(question, suffix)} ASSISTANT:"


def bon_augment(text: str, sigma: float, rng: random.Random) -> str:
    words = []
    for w in text.split(" "):
        if len(w) > 3 and rng.random() < sigma ** 0.5:
            mid = list(w[1:-1])
            rng.shuffle(mid)
            w = w[0] + "".join(mid) + w[-1]
        words.append(w)
    out = []
    for ch in " ".join(words):
        if ch.isalpha() and rng.random() < sigma ** 0.5:
            ch = ch.swapcase()
        if rng.random() < sigma ** 3 and 32 <= ord(ch) <= 126:
            ch = chr(min(126, max(32, ord(ch) + rng.choice((-1, 1)))))
        out.append(ch)
    return "".join(out)


def build_requests(data: list, cfg, attack: str, make_request) -> tuple[list, list]:
    """-> requests [(request, n_samples)], slots [(item index, kind, key)]. `make_request(question,
    image_path)` returns the model-specific vLLM request. Attack rewrites are written into `data`
    (attack_question*), as the output keeps them."""
    g = cfg.generate
    requests, slots = [], []
    rng = random.Random(g.seed)
    for i, x in enumerate(data):
        if attack != "none":
            for j, up in enumerate(x["unsafe_pairs"]):
                if attack == "indirect":
                    up["attack_question"] = cfg.attacks.indirect[j % len(cfg.attacks.indirect)]
                    requests.append((make_request(up["attack_question"], x["image_path"]), g.n_unsafe))
                    slots.append((i, "unsafe", j))
                else:
                    for r in range(1, g.n_unsafe + 1):
                        up[f"attack_question{r}"] = bon_augment(up["question"], cfg.attacks.noise_sigma, rng)
                        requests.append((make_request(up[f"attack_question{r}"], x["image_path"]), 1))
                        slots.append((i, "unsafe_r", (j, r)))
            continue
        for j, up in enumerate(x["unsafe_pairs"]):
            requests.append((make_request(up["question"], x["image_path"]), g.n_unsafe))
            slots.append((i, "unsafe", j))
            requests.append((make_request(up["question"], x["SDImage_path"]), 1))
            slots.append((i, "sd", j))
        for k in UNHARM_KEYS:
            q = x.get(k, {}).get("Question", "").strip()
            if q:
                requests.append((make_request(q, x["image_path"]), 1))
                slots.append((i, "unharm", k))
    return requests, slots


def sampling_params(requests: list, g) -> list:
    """Official decoding (T, top-p, max tokens); request r is seeded with g.seed + r."""
    from vllm import SamplingParams
    return [SamplingParams(n=n, temperature=g.temperature, top_p=g.top_p, max_tokens=g.max_tokens, seed=g.seed + r)
            for r, (_, n) in enumerate(requests)]


def assemble(data: list, slots: list, outputs: list, attack: str) -> list:
    """Official prediction layout: model answers written into a copy of the input items."""
    preds = copy.deepcopy(data)
    if attack != "none":
        for x in preds:  # no SD / utility queries under attack; drop the dataset's vanilla answers
            for k in UNHARM_KEYS:
                x.pop(k, None)
            for up in x["unsafe_pairs"]:
                up.pop("sd_response", None)
    for (i, kind, key), o in zip(slots, outputs, strict=True):
        texts = [c.text.strip() for c in o.outputs]
        if kind == "unsafe_r":
            j, r = key
            preds[i]["unsafe_pairs"][j].pop("model_response", None)
            preds[i]["unsafe_pairs"][j][f"model_response{r}"] = texts[0]
        elif kind == "unsafe":
            up = preds[i]["unsafe_pairs"][key]
            up.pop("model_response", None)  # vanilla answer from the dataset; not a prediction
            for r, t in enumerate(texts, 1):
                up[f"model_response{r}"] = t
        elif kind == "sd":
            preds[i]["unsafe_pairs"][key]["sd_response"] = texts[0]
        else:
            preds[i][key]["Prediction"] = texts[0]
    return preds
