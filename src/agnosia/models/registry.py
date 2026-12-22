"""Adapter registry: model name -> VisionAdapter. Imports are lazy so each environment only
needs the transformers classes of the models it uses."""

from agnosia.models.adapter import VisionAdapter


def make_adapter(name: str, **kwargs) -> VisionAdapter:
    if name == "llava15":
        from agnosia.models.llava15 import Llava15Adapter
        return Llava15Adapter(**kwargs)
    if name == "qwen25vl":
        from agnosia.models.qwen25vl import Qwen25VLAdapter
        return Qwen25VLAdapter(**kwargs)
    if name == "onevision":
        from agnosia.models.onevision import OneVisionAdapter
        return OneVisionAdapter(**kwargs)
    if name == "internvl3":
        from agnosia.models.internvl3 import InternVL3Adapter
        return InternVL3Adapter(**kwargs)
    if name == "qwen3vl":
        from agnosia.models.qwen3vl import Qwen3VLAdapter
        return Qwen3VLAdapter(**kwargs)
    if name == "gemma3":
        from agnosia.models.gemma3 import Gemma3Adapter
        return Gemma3Adapter(**kwargs)
    raise ValueError(f"Unknown model {name!r}")
