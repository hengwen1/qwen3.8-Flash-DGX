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
  6. vllm/models/qwen4_exp/nvidia/ops/qsa.py
     Add _is_sm110() and _select_sm110_config() tuned on Thor's 20 SMs.

Usage:
  python3 patch_thor_flashinfer.py <flashinfer_dir> <qsa.py>
  python3 patch_thor_flashinfer.py <flashinfer_dir> <qsa.py> off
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
]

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
    # Check if already installed
    if all(new in source and old not in source for old, new, _c in edits):
        return source, "already installed"
    out = source
    for old, new, expected in edits:
        if new in out and old not in out:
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
    if len(args) != 2:
        raise SystemExit(__doc__)
    fi_dir, qsa_path = args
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


if __name__ == "__main__":
    main()
