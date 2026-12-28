"""Fixed local V6 inference worker. UTF-8 pipes, no credentials or tools."""

import json
import sys
from pathlib import Path


def main():
    import os

    if os.getenv("V32_GPU_PACKAGES"):
        sys.path.append(str(Path(os.environ["V32_GPU_PACKAGES"]).resolve(strict=True)))
    from experiments.slm.quant_v6 import load, predict_one
    from experiments.slm.v32_route import resolve

    model, tok, meta = load("bf16", sys.argv[1])

    def predict(text):
        return predict_one(model, tok, text)

    predict("查看供应商档案")
    print(json.dumps({"ready": meta["adapter"]}), flush=True)
    for line in sys.stdin:
        text = json.loads(line)
        via, obj = resolve(text, predict)
        print(json.dumps(dict(via=via, proposal=obj)), flush=True)


if __name__ == "__main__":
    main()
