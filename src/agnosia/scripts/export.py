"""Export a VLM with a vision-tower delta baked in (theta - lambda * delta), for vLLM.

    python src/agnosia/scripts/export.py MODEL DELTA.pt LAMBDA OUT_DIR [MODEL_ID]
"""

import sys

from agnosia.models.registry import make_adapter


def main():
    model, delta, lam, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    kwargs = {"model_id": sys.argv[5]} if len(sys.argv) > 5 else {}
    make_adapter(model, **kwargs).export(delta, lam, out)
    print(f"exported {model} + {delta} at lambda={lam} -> {out}")


if __name__ == "__main__":
    main()
