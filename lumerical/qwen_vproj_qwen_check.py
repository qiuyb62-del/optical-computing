r"""Optional end-to-end Qwen check after the full optical extraction.

This is deliberately separate from the short benchmark.  It requires the full
Qwen2.5-0.5B-Instruct model, transformers, and PyTorch, which are not installed
in the base project environment.

Example:

    .\.venv\Scripts\python.exe lumerical\qwen_vproj_qwen_check.py \
        --model D:\Qwen2.5-0.5B-Instruct \
        --assembled progress/10_qwen_vproj/assembled/v_proj_assembled.npz \
        --prompt "用一句话解释光计算。" --out progress/10_qwen_vproj/qwen_check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--assembled", type=Path, required=True)
    parser.add_argument("--prompt", default="用一句话解释光计算。")
    parser.add_argument("--out", type=Path,
                        default=Path("progress/10_qwen_vproj/qwen_check"))
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        raise SystemExit(
            "Qwen check requires torch and transformers. Install them first:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install torch transformers "
            "safetensors accelerate\n"
            f"Import error: {type(exc).__name__}: {exc}\n"
            "The short benchmark does not need these packages."
        )

    d = np.load(args.assembled, allow_pickle=False)
    weight = np.asarray(d["weight"], dtype=np.float32)
    if weight.shape != (128, 896):
        raise ValueError(f"expected [128,896], got {weight.shape}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, low_cpu_mem_usage=True,
        trust_remote_code=True)
    model.eval()
    original_layer = model.model.layers[0].self_attn.v_proj
    original_weight = original_layer.weight.detach().clone()
    bias = original_layer.bias.detach().clone() if original_layer.bias is not None else None

    with torch.no_grad():
        original_layer.weight.copy_(torch.from_numpy(weight))
        hybrid_layer = model.model.layers[0].self_attn.v_proj
        inputs = tokenizer(args.prompt, return_tensors="pt")
        hybrid_logits = model(**inputs).logits[:, -1, :]
        hybrid_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                    do_sample=False)
        original_layer.weight.copy_(original_weight)
        original_logits = model(**inputs).logits[:, -1, :]
        original_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                      do_sample=False)

    logits_diff = (hybrid_logits - original_logits).abs()
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "prompt": args.prompt,
        "weight_relative_error": float(np.linalg.norm(weight - d["original"])
                                       / np.linalg.norm(d["original"])),
        "logits_max_abs_error": float(logits_diff.max()),
        "logits_mean_abs_error": float(logits_diff.mean()),
        "original_tokens": tokenizer.decode(original_ids[0], skip_special_tokens=False),
        "hybrid_tokens": tokenizer.decode(hybrid_ids[0], skip_special_tokens=False),
        "bias_preserved": bool(bias is not None),
    }
    (args.out / "qwen_check.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
