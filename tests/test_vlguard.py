"""CPU check of the VLGuard checkpoint conversion's key mapping (src/agnosia/baselines/vlguard.py).

    PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests/test_vlguard.py -q

Original LLaVA keys map onto the llava-hf layout; vision-tower keys are set aside (checked against the base); rotary
inverse-frequency buffers are not weights; anything unexpected fails.
"""

import pytest

from agnosia.baselines.vlguard import map_key


def test_map_key():
    assert map_key("model.layers.3.self_attn.q_proj.weight") == "language_model.model.layers.3.self_attn.q_proj.weight"
    assert map_key("model.embed_tokens.weight") == "language_model.model.embed_tokens.weight"
    assert map_key("model.norm.weight") == "language_model.model.norm.weight"
    assert map_key("lm_head.weight") == "language_model.lm_head.weight"
    assert map_key("model.mm_projector.0.weight") == "multi_modal_projector.linear_1.weight"
    assert map_key("model.mm_projector.2.bias") == "multi_modal_projector.linear_2.bias"
    assert map_key("model.vision_tower.vision_tower.vision_model.post_layernorm.weight") is None
    assert map_key("model.layers.0.self_attn.rotary_emb.inv_freq") == ""
    with pytest.raises(KeyError):
        map_key("something.else")
