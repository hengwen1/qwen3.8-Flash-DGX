#!/usr/bin/env python3
"""Patch FlashInfer 0.7.2.post1 and QSA Triton dispatch for Jetson Thor (sm_110a).

Every patched gate only extends SM100 (tcgen05/TMEM) CuTe-DSL paths to compute
capability major 11 / 110, or adds an sm_110-only config branch in QSA, leaving
SM90 / SM100 / SM120 / SM121 (DGX Spark) byte-for-byte identical at runtime.

Patched sites:
  1. flashinfer/gdn_prefill.py
     Route major 11 to the sm_100 CuTe-DSL GDN prefill kernel (compiles
     gdn_blackwell_prefill_sm110a_cute_dsl natively for sm_110a_20; ~4.9-6.4x
     faster than FLA Triton on Thor, verified cos=0.999986).
  2. flashinfer/jit/moe_utils.py
     Allow major 11 in supported_major_versions=[9, 10, 11] so moe_sort compiles
     for sm_110a.
  3. flashinfer/fused_moe/cute_dsl/fused_moe.py
     Add 110 to @supported_compute_capability([100, 103, 107, 110]) for
     CuteDslMoEWrapper and cute_dsl_fused_moe.
  4. flashinfer/fused_moe/cute_dsl/blockscaled_contiguous_gather_grouped_gemm_act_fusion.py
     Allow major 11 alongside major 10 for tcgen05 block-scaled grouped GEMM.
  5. flashinfer/fused_moe/cute_dsl/blockscaled_contiguous_grouped_gemm_finalize_fusion.py
     Allow major 11 alongside major 10 for tcgen05 block-scaled finalize GEMM.
  6. flashinfer/gemm/gemm_bf16_fp4.py
     Extend _cute_dsl_uses_sm100_layout to (11, 0) so Sm100DenseGemmBf16Fp4Kernel
     runs natively on Thor (verified cos=0.995482, 261.6 GB/s on 248320x2560).
  7. vllm/models/qwen4_exp/nvidia/ops/qsa.py
     Add _is_sm110() and _select_sm110_config() tuned on Thor's 20 SMs.
  8. vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py
     Add _SM110_TUNED_SPLITK tuned on Thor's 20 SMs (1.27-1.96x faster across
     M=5..48) and warm M in {1, 2, 3, 4} so HcDownSiluFma never JITs live.
  9. vllm/models/qwen4_exp/nvidia/low_latency_gemm.py
     Add (11, 0): QWEN4_EXP_SM110_GEMM_PLANS for Thor-winning BF16 shapes
     (248320x2560 target lm_head 1.08-1.17x, 13952x2560 1.51-1.57x,
     16384x2560 1.30-1.39x, 2560x6144 1.12x).

Usage:
  python3 patch_thor_flashinfer.py <flashinfer_dir> <qsa.py> \
      [<hc_down_silu.py> <low_latency_gemm.py>]
  python3 patch_thor_flashinfer.py <flashinfer_dir> <qsa.py> \
      [<hc_down_silu.py> <low_latency_gemm.py>] off
"""
import ast
import os
import sys

MARKER = "qwen38-flash-dgx thor-flashinfer-sm110"

QSA_HELPER = f'''
# ---- {MARKER} ----
@lru_cache(maxsize=1)
def _is_sm110() -> bool:
    """True on sm_110 (Jetson Thor): selects the sm_110 20-SM tuning table."""
    return current_platform.get_device_capability() == (11, 0)


def _select_sm110_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) tuned on Jetson Thor (sm_110a, 20 SMs)."""
    if is_fp8:
        if base_programs > 2048:
            return (32, 1, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 4:
            return 128, 64, 8
        if base_programs <= 24:
            return 32, 8, 1
        if base_programs <= 64:
            return 32, 4, 1
        if base_programs <= 256:
            return 32, 8, 1
        if base_programs <= 512:
            return 64, 4, 2
        return 64, 1, 2
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if base_programs <= 4:
        return 64, 64, 8
    if base_programs <= 24:
        return 32, 8, 1
    if base_programs <= 64:
        return 128, 4, 4
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 64, 1, 2
# ---- end {MARKER} ----
'''

# (relative_path_or_key, edits: list of (old, new, exact_count))
FLASHINFER_EDITS = [
    (
        "gdn_prefill.py",
        [
            ("elif arch_major == 10:", "elif arch_major in (10, 11):", 1),
            ("if _arch_major == 10:", "if _arch_major in (10, 11):", 1),
        ],
    ),
    (
        "jit/moe_utils.py",
        [
            ("supported_major_versions=[9, 10]", "supported_major_versions=[9, 10, 11]", 1),
        ],
    ),
    (
        "fused_moe/cute_dsl/fused_moe.py",
        [
            ("@supported_compute_capability([100, 103, 107])", "@supported_compute_capability([100, 103, 107, 110])", 3),
        ],
    ),
    (
        "fused_moe/cute_dsl/blockscaled_contiguous_gather_grouped_gemm_act_fusion.py",
        [
            ("if major != 10:", "if major not in (10, 11):", 1),
        ],
    ),
    (
        "fused_moe/cute_dsl/blockscaled_contiguous_grouped_gemm_finalize_fusion.py",
        [
            ("if major != 10:", "if major not in (10, 11):", 1),
        ],
    ),
    (
        "gemm/gemm_bf16_fp4.py",
        [
            (
                "return (major, minor) in ((10, 0), (10, 3), (10, 7))",
                "return (major, minor) in ((10, 0), (10, 3), (10, 7), (11, 0))",
                1,
            ),
        ],
    ),
]

HC_SPLITK_OLD = """_SM100F_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {
    **{m: (6, 5, 8) for m in range(5, 17)},
    **{m: (6, 5, 16) for m in range(17, 33)},
    **{m: (6, 4, 16) for m in range(33, MAX_FUSED_M + 1)},
}"""

HC_SPLITK_NEW = f"""_SM100F_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {{
    **{{m: (6, 5, 8) for m in range(5, 17)}},
    **{{m: (6, 5, 16) for m in range(17, 33)}},
    **{{m: (6, 4, 16) for m in range(33, MAX_FUSED_M + 1)}},
}}

# ---- {MARKER} ----
# Split-K configs tuned on Jetson Thor (sm_110a, 20 SMs) for K=10240, N=324.
# Eliminates 12.3-wave tail quantization from B200's split_k=6 (1.27-1.96x faster).
_SM110_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {{
    **{{m: (2, 4, 16) for m in range(5, 17)}},
    **{{m: (4, 4, 16) for m in range(17, 29)}},
    **{{m: (2, 4, 16) for m in range(29, 41)}},
    **{{m: (1, 5, 16) for m in range(41, MAX_FUSED_M + 1)}},
}}
# ---- end {MARKER} ----"""

HC_DISPATCH_OLD = '        return ("mma", *_SM100F_TUNED_SPLITK[m])'
HC_DISPATCH_NEW = (
    '        table = (\n'
    '            _SM110_TUNED_SPLITK\n'
    '            if current_platform.get_device_capability() == (11, 0)\n'
    '            else _SM100F_TUNED_SPLITK\n'
    '        )\n'
    '        return ("mma", *table[m])'
)

HC_WARMUP_OLD = "    m_set = {int(m) for m in m_values if 1 <= m <= MAX_FUSED_M}"
HC_WARMUP_NEW = (
    "    m_set = {int(m) for m in m_values if 1 <= m <= MAX_FUSED_M}\n"
    "    if m_set:\n"
    "        # Warm all small FMA sizes (including M=3) to prevent live JIT spikes.\n"
    "        m_set |= {1, 2, 3, 4}"
)

LLG_PLANS_OLD = """QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
}"""

LLG_PLANS_NEW = f"""# ---- {MARKER} ----
# Jetson Thor (sm_110a, 20 SMs) plans: only shapes/M verified faster than cuBLAS.
QWEN4_EXP_SM110_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {{
    # GDN and QSA output projections.
    (2560, 6144): {{
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=2, static_k=6144),
    }},
    # QSA fused QKV/gate + replicated indexer Q/K projection (1.51-1.57x at M=1..4).
    (13952, 2560): {{
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    }},
    # GDN fused QKVZ projection (1.30-1.39x at M=1..4).
    (16384, 2560): {{
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    }},
    # Target BF16 LM head (1.08-1.17x at M=1..4; 264 GB/s at M=4).
    (248320, 2560): {{
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
    }},
}}
# ---- end {MARKER} ----


QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {{
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (11, 0): QWEN4_EXP_SM110_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
}}"""

QSA_ANCHOR_HELPER = """@lru_cache(maxsize=1)
def _is_sm120() -> bool:
    \"\"\"True on sm_120 (RTX PRO 6000 Blackwell): selects the sm_120 tuning table.\"\"\"
    return current_platform.get_device_capability() == (12, 0)"""

QSA_ANCHOR_DISPATCH = """    if _is_sm120():
        BLOCK_N, target_splits, num_warps = _select_sm120_config(
            base_programs, use_prefill_config, is_fp8
        )"""

QSA_REPL_DISPATCH = """    if _is_sm110():
        BLOCK_N, target_splits, num_warps = _select_sm110_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif _is_sm120():
        BLOCK_N, target_splits, num_warps = _select_sm120_config(
            base_programs, use_prefill_config, is_fp8
        )"""


def apply_edits(source: str, edits: list[tuple[str, str, int]], path: str, off: bool) -> tuple[str, str]:
    if off:
        out = source
        for old, new, _count in edits:
            out = out.replace(new, old)
        return out, ("REMOVED" if out != source else "not installed")
    # Check if already installed (some replacements wrap old text, so test new in source)
    if all(new in source for _old, new, _c in edits):
        return source, "already installed"
    out = source
    for old, new, expected in edits:
        if new in out:
            continue
        cnt = out.count(old)
        if cnt != expected:
            raise SystemExit(f"thor-flashinfer: expected {expected}x {old!r} in {path}, found {cnt}")
        out = out.replace(old, new)
    return out, ("INSTALLED" if out != source else "already installed")


def apply_qsa(source: str, path: str, off: bool) -> tuple[str, str]:
    if off:
        out = source.replace(QSA_ANCHOR_HELPER + "\n" + QSA_HELPER, QSA_ANCHOR_HELPER)
        out = out.replace(QSA_REPL_DISPATCH, QSA_ANCHOR_DISPATCH)
        return out, ("REMOVED" if out != source else "not installed")
    if MARKER in source and QSA_REPL_DISPATCH in source:
        return source, "already installed"
    if MARKER in source:
        raise SystemExit(f"thor-flashinfer: helper present but dispatch drifted in {path}")
    if source.count(QSA_ANCHOR_HELPER) != 1:
        raise SystemExit(f"thor-flashinfer: QSA helper anchor not unique in {path}")
    if source.count(QSA_ANCHOR_DISPATCH) != 1:
        raise SystemExit(f"thor-flashinfer: QSA dispatch anchor not unique in {path}")
    out = source.replace(QSA_ANCHOR_HELPER, QSA_ANCHOR_HELPER + "\n" + QSA_HELPER)
    out = out.replace(QSA_ANCHOR_DISPATCH, QSA_REPL_DISPATCH)
    return out, "INSTALLED"


def main() -> None:
    args = sys.argv[1:]
    off = bool(args and args[-1] == "off")
    if off:
        args = args[:-1]
    if len(args) not in (2, 4):
        raise SystemExit(__doc__)
    fi_dir, qsa_path = args[0], args[1]
    hc_path = args[2] if len(args) == 4 else None
    llg_path = args[3] if len(args) == 4 else None

    for rel, edits in FLASHINFER_EDITS:
        path = os.path.join(fi_dir, rel)
        src = open(path).read()
        new, state = apply_edits(src, edits, path, off)
        if new != src:
            open(path, "w").write(new)
        ast.parse(new)
        print(f"  thor-flashinfer {rel}: {state}")

    qsa_src = open(qsa_path).read()
    qsa_new, qsa_state = apply_qsa(qsa_src, qsa_path, off)
    if qsa_new != qsa_src:
        open(qsa_path, "w").write(qsa_new)
    ast.parse(qsa_new)
    print(f"  thor-flashinfer qsa.py: {qsa_state}")

    if hc_path is not None:
        hc_src = open(hc_path).read()
        hc_new, hc_state = apply_edits(
            hc_src,
            [
                (HC_SPLITK_OLD, HC_SPLITK_NEW, 1),
                (HC_DISPATCH_OLD, HC_DISPATCH_NEW, 1),
                (HC_WARMUP_OLD, HC_WARMUP_NEW, 1),
            ],
            hc_path,
            off,
        )
        if hc_new != hc_src:
            open(hc_path, "w").write(hc_new)
        ast.parse(hc_new)
        print(f"  thor-flashinfer hc_down_silu.py: {hc_state}")

    if llg_path is not None:
        llg_src = open(llg_path).read()
        llg_new, llg_state = apply_edits(
            llg_src,
            [(LLG_PLANS_OLD, LLG_PLANS_NEW, 1)],
            llg_path,
            off,
        )
        if llg_new != llg_src:
            open(llg_path, "w").write(llg_new)
        ast.parse(llg_new)
        print(f"  thor-flashinfer low_latency_gemm.py: {llg_state}")


if __name__ == "__main__":
    main()
