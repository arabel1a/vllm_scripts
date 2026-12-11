#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""KVarN-on-Ascend Phase-0 feasibility probe.

Run on an NPU box (Atlas 800T A2 / 910B):  python scripts/kvarn_probe.py

Checks, in order:
  1. Device / environment info
  2. torch.quantile availability on NPU (opt-in KVARN_RTN_QUANTILE path)
  3. Store->dequant round-trip per preset on NPU (+ CPU-vs-NPU agreement)
  4. Flush microbench: batched Sinkhorn + RTN pack (runs off the hot path,
     once per filled 128-token block per head)
  5. Dequant microbench (per-step materialize cost driver)
  6. Hadamard GEMM microbench (write-path rotation)
  7. npu_fused_infer_attention_score fp16 varlen TND probe vs SDPA reference
     (GQA and MHA) -- de-risks the fp16 materialized-buffer decision
"""

import sys
import time
import traceback

import torch

EXIT_FAIL = 0


def fail(msg: str):
    global EXIT_FAIL
    EXIT_FAIL = 1
    print(f"  [FAIL] {msg}")


def ok(msg: str):
    print(f"  [ OK ] {msg}")


def section(title: str):
    print(f"\n=== {title} ===")


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return (a @ b / (a.norm() * b.norm())).item()


def timed(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def main():
    section("1. device / env")
    import torch_npu  # noqa: F401

    assert torch.npu.is_available(), "NPU not available"
    dev = torch.device("npu")
    props = torch.npu.get_device_properties(0)
    ok(f"device={props.name} ai_core_count={getattr(props, 'ai_core_count', '?')}")

    from vllm_ascend.quantization.methods.kv_cache.kvarn.config import (
        KVARN_PRESETS,
        KVarNConfig,
    )
    from vllm_ascend.quantization.methods.kv_cache.kvarn.dequant import (
        kvarn_dequant_tile_k,
        kvarn_dequant_tile_v,
    )
    from vllm_ascend.quantization.methods.kv_cache.kvarn.sinkhorn import (
        variance_normalize_batched,
    )
    from vllm_ascend.quantization.methods.kv_cache.kvarn.store import (
        kvarn_store_tile_k_batch_from_sinkhorn,
        kvarn_store_tile_v_batch_from_sinkhorn,
    )

    section("2. torch.quantile on NPU")
    try:
        t = torch.randn(64, 128, 128, device=dev)
        lo = torch.quantile(t, 0.005, dim=2)
        ok(f"torch.quantile works (lo shape {tuple(lo.shape)})")
    except Exception as e:
        fail(f"torch.quantile unavailable: {e} (KVARN_RTN_QUANTILE must stay unset)")

    section("3. round-trip per preset (NPU, vs CPU agreement)")
    for name in KVARN_PRESETS:
        cfg = KVarNConfig.from_cache_dtype(name, 128)
        torch.manual_seed(0)
        k_tiles = torch.randn(16, 128, cfg.group)
        v_tiles = torch.randn(16, cfg.group, 128)

        def _store(tiles, is_k, device):
            bal, sc, sr = variance_normalize_batched(
                tiles.to(device), iterations=cfg.sinkhorn_iters)
            fn = (kvarn_store_tile_k_batch_from_sinkhorn if is_k
                  else kvarn_store_tile_v_batch_from_sinkhorn)
            bits = cfg.key_bits if is_k else cfg.value_bits
            return fn(bal, sc.squeeze(1), sr.squeeze(-1), bits=bits)

        for is_k, tiles in ((True, k_tiles), (False, v_tiles)):
            rec_c = _store(tiles, is_k, "cpu")
            rec_n = _store(tiles, is_k, dev)
            packed_ok = torch.equal(
                rec_c["q_packed_uint8"], rec_n["q_packed_uint8"].cpu())
            bits = cfg.key_bits if is_k else cfg.value_bits
            if is_k:
                out = kvarn_dequant_tile_k(
                    rec_n["q_packed_uint8"][0].cpu(), rec_n["s_col_K"][0].cpu(),
                    rec_n["zp_K"][0].cpu(), rec_n["s_row_K"][0].cpu(),
                    cfg.group, bits=bits)
            else:
                out = kvarn_dequant_tile_v(
                    rec_n["q_packed_uint8"][0].cpu(), rec_n["s_col_V"][0].cpu(),
                    rec_n["s_row_V"][0].cpu(), rec_n["zp_V"][0].cpu(),
                    128, bits=bits)
            cos = cosine(out, tiles[0])
            name_ = f"{name} {'K' if is_k else 'V'}"
            if not packed_ok:
                fail(f"{name_}: CPU/NPU packed records differ")
            elif cos < (0.99 if (is_k or bits == 4) else 0.85):
                fail(f"{name_}: round-trip cos={cos:.4f}")
            else:
                ok(f"{name_}: cos={cos:.4f}, packed CPU==NPU")

    section("4. flush microbench (Sinkhorn + RTN pack, off hot path)")
    for n_tiles in (64, 256, 1024):
        k = torch.randn(n_tiles, 128, 128, device=dev)
        v = torch.randn(n_tiles, 128, 128, device=dev)

        def flush(k=k, v=v):
            for tiles, bits, fn in (
                (k, 4, kvarn_store_tile_k_batch_from_sinkhorn),
                (v, 2, kvarn_store_tile_v_batch_from_sinkhorn),
            ):
                bal, sc, sr = variance_normalize_batched(tiles, iterations=8)
                fn(bal, sc.squeeze(1), sr.squeeze(-1), bits=bits)

        ms = timed(flush)
        # One flush of this size == n_tiles filled (block, head) tiles.
        # e.g. 8 KV heads * 8 newly-filled blocks per step -> 64 tiles.
        ok(f"{n_tiles:5d} K+V tiles: {ms:8.3f} ms")

    section("5. dequant microbench (per-step materialize driver)")
    # This IS the Phase-1 materialize kernel: vectorized batched dequant of
    # packed tiles straight into a contiguous fp16 buffer (rotated frame).
    def dequant_k_batch(packed, s_col, zp, s_row, bits):
        # packed [N, D, group/pack] u8; s_col/zp [N, D] f16; s_row [N, group] f16
        pack = 8 // bits
        mask = (1 << bits) - 1
        C = packed.shape[-1] * pack
        q = torch.empty(*packed.shape[:-1], C, dtype=torch.float32, device=packed.device)
        for j in range(pack):
            q[..., j::pack] = ((packed >> (j * bits)) & mask).float()
        return (q * s_col.float().unsqueeze(-1) + zp.float().unsqueeze(-1)) \
            * s_row.float().unsqueeze(1)

    for n_tiles in (256, 1024):
        qpk = torch.randint(0, 255, (n_tiles, 128, 64), dtype=torch.uint8, device=dev)
        qpv = torch.randint(0, 255, (n_tiles, 128, 32), dtype=torch.uint8, device=dev)
        sck, zpk = torch.randn(n_tiles, 128, device=dev, dtype=torch.float16)[None] \
            .expand(2, -1, -1).unbind(0)
        srk = torch.randn(n_tiles, 128, device=dev, dtype=torch.float16)
        scv, zpv = torch.randn(n_tiles, 128, device=dev, dtype=torch.float16)[None] \
            .expand(2, -1, -1).unbind(0)
        srv = torch.randn(n_tiles, 128, device=dev, dtype=torch.float16)

        def mat(qpk=qpk, qpv=qpv):
            _ = dequant_k_batch(qpk, sck, zpk, srk, bits=4).half()
            _ = dequant_k_batch(qpv, scv, zpv, srv, bits=2).half()

        ms = timed(mat)
        # n_tiles == (block, head) records; 1024 tiles ~ 8 heads * 128 blocks
        ok(f"{n_tiles:5d} tiles materialize (k4+v2, to fp16): {ms:8.3f} ms")

    section("6. Hadamard GEMM microbench (write-path rotation)")
    x = torch.randn(8192, 128, device=dev, dtype=torch.float16)
    H = torch.randn(128, 128, device=dev, dtype=torch.float16)
    ms = timed(lambda: torch.mm(x, H))
    ok(f"[8192,128]x[128,128] fp16 mm: {ms:.3f} ms")

    section("7. NPU varlen attention ops probe vs SDPA (materialize path)")
    import torch_npu

    def sdpa_ref(q, k, v, q_lens, kv_lens, hq, hkv, D, scale, dtype):
        # Reference: per-request fp32 SDPA with GQA broadcast.
        outs = []
        qo = 0
        ko = 0
        for ql, kl in zip(q_lens, kv_lens):
            qi = q[qo:qo + ql].float()      # [ql, hq, D]
            ki = k[ko:ko + kl].float()      # [kl, hkv, D]
            vi = v[ko:ko + kl].float()
            rep = hq // hkv
            o = torch.nn.functional.scaled_dot_product_attention(
                qi.transpose(0, 1), ki.transpose(0, 1).repeat_interleave(rep, 0),
                vi.transpose(0, 1).repeat_interleave(rep, 0), scale=scale)
            outs.append(o.transpose(0, 1).reshape(ql, hq * D))
            qo += ql
            ko += kl
        return torch.cat(outs).to(dtype)

    def run_case(hq, hkv, dtype, q_lens, kv_lens):
        from itertools import accumulate

        D = 128
        scale = D ** -0.5
        torch.manual_seed(7)
        # TND layout: [total_tokens, num_heads, head_dim]
        q = torch.randn(sum(q_lens), hq, D, device=dev, dtype=dtype)
        k = torch.randn(sum(kv_lens), hkv, D, device=dev, dtype=dtype)
        v = torch.randn(sum(kv_lens), hkv, D, device=dev, dtype=dtype)
        # NOTE: npu_fusion_attention requires CUMULATIVE lengths on this CANN
        # build (plain per-request lengths raise error 161001). FIA v2
        # (npu_fused_infer_attention_score_v2) accepts plain lengths but was
        # found to be nondeterministically broken for non-paged TND varlen
        # here (garbage/NaN across fresh processes), so it is not probed.
        out = torch_npu.npu_fusion_attention(
            q, k, v,
            head_num=hq,
            input_layout="TND",
            scale=scale,
            actual_seq_qlen=list(accumulate(q_lens)),
            actual_seq_kvlen=list(accumulate(kv_lens)),
        )[0]
        ref = sdpa_ref(q, k, v, q_lens, kv_lens, hq, hkv, D, scale, dtype)
        return cosine(out.float(), ref.float())

    kv_lens = [130, 37, 128, 200]
    for hq, hkv, label in ((8, 2, "GQA 8q/2kv"), (8, 8, "MHA 8q/8kv")):
        for dtype in (torch.float16, torch.bfloat16):
            name = f"{label} {str(dtype).split('.')[-1]} decode q=1x4"
            try:
                cos = run_case(hq, hkv, dtype, [1] * 4, kv_lens)
                ok(f"{name}: cos={cos:.5f}") if cos > 0.999 else fail(
                    f"{name}: cos={cos:.5f}")
            except Exception:
                fail(f"{name}: raised\n" + traceback.format_exc(limit=3))
    # Chunked-prefill continuation shape: multi-token queries per request.
    for dtype in (torch.float16, torch.bfloat16):
        name = f"GQA multi-token q=[3,1,8,2] {str(dtype).split('.')[-1]}"
        try:
            cos = run_case(8, 2, dtype, [3, 1, 8, 2], kv_lens)
            ok(f"{name}: cos={cos:.5f}") if cos > 0.999 else fail(
                f"{name}: cos={cos:.5f}")
        except Exception:
            fail(f"{name}: raised\n" + traceback.format_exc(limit=3))

    print("\n=== SUMMARY ===")
    print("PROBE " + ("FAILED" if EXIT_FAIL else "PASSED"))
    sys.exit(EXIT_FAIL)


if __name__ == "__main__":
    main()
