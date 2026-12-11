#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""KVarN E2E sanity: serve a dense GQA model with a kvarn KV-cache dtype.

Compares against a float16 baseline on the same prompts (greedy) and
reports the KV-cache capacity from the engine logs.

Usage:  python /vllm-workspace/scripts/kvarn_e2e.py [model_path] [dtype]
"""

import os
import re
import sys

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B"
KV_DTYPE = sys.argv[2] if len(sys.argv) > 2 else "kvarn_k4v2_g128"

PROMPTS = [
    "The capital of France is",
    "Write a Python function that computes the n-th Fibonacci number using memoization.",
    (
        "Summarize the following: Large language models use key-value caches to "
        "avoid recomputing attention over previous tokens during autoregressive "
        "decoding. As context lengths grow, the memory footprint of these caches "
        "dominates GPU memory, motivating quantization of cached keys and values. "
        "Naive low-bit quantization of K/V accumulates error over long reasoning "
        "chains because key errors propagate through softmax exponentials and "
        "value errors are averaged by attention weights. Recent work shows that "
        "normalizing the variance of cached elements before quantization, via a "
        "fast Hadamard rotation followed by iterative scale balancing, mitigates "
        "this error accumulation and preserves reasoning accuracy at four and "
        "even two bits per element. In two sentences:"
    ),
]


def run(kv_cache_dtype: str, tag: str):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL,
        kv_cache_dtype=kv_cache_dtype,
        block_size=128,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=8192,
        max_num_seqs=16,
        gpu_memory_utilization=0.85,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    outs = llm.generate(PROMPTS, sp)
    texts = [o.outputs[0].text for o in outs]
    blocks = getattr(llm.llm_engine.engine_core.cv, "_num_gpu_blocks", None)
    print(f"\n=== {tag} outputs ===")
    for p, t in zip(PROMPTS, texts):
        print(f"[{p[:40]}...] -> {t[:120]!r}")
    return texts, blocks


def main():
    base_texts, _ = run("auto", "baseline fp16")
    kvarn_texts, _ = run(KV_DTYPE, KV_DTYPE)

    print("\n=== comparison ===")
    for i, (a, b) in enumerate(zip(base_texts, kvarn_texts)):
        same_prefix = a.strip()[:20] == b.strip()[:20]
        print(f"prompt {i}: greedy-prefix-match={same_prefix}")
    print("E2E DONE")


if __name__ == "__main__":
    main()
