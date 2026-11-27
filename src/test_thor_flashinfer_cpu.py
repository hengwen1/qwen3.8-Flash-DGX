#!/usr/bin/env python3
"""CPU unit checks for src/patch_thor_flashinfer.py (no GPU, no flashinfer/vllm)."""
import ast
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(HERE, "patch_thor_flashinfer.py")

FILES = {
    "fi/gdn_prefill.py": (
        "def f(arch_major, _arch_major):\n"
        "    if arch_major == 9:\n"
        "        pass\n"
        "    elif arch_major == 10:\n"
        "        pass\n"
        "    if _arch_major == 10:\n"
        "        return 'sm100'\n"
        "    return 'other'\n"
    ),
    "fi/jit/moe_utils.py": (
        "def gen(cc):\n"
        "    return cc.get_nvcc_flags_list(\n"
        "        supported_major_versions=[9, 10], map_sm107_to_100f=True\n"
        "    )\n"
    ),
    "fi/fused_moe/cute_dsl/fused_moe.py": (
        "def supported_compute_capability(x):\n"
        "    return lambda fn: fn\n\n"
        "@supported_compute_capability([100, 103, 107])\n"
        "def a(): pass\n\n"
        "@supported_compute_capability([100, 103, 107])\n"
        "def b(): pass\n\n"
        "@supported_compute_capability([100, 103, 107])\n"
        "def c(): pass\n"
    ),
    "fi/fused_moe/cute_dsl/blockscaled_contiguous_gather_grouped_gemm_act_fusion.py": (
        "def run(major):\n"
        "    if major != 10:\n"
        "        raise ValueError('bad')\n"
    ),
    "fi/fused_moe/cute_dsl/blockscaled_contiguous_grouped_gemm_finalize_fusion.py": (
        "def run(major):\n"
        "    if major != 10:\n"
        "        raise ValueError('bad')\n"
    ),
    "fi/gemm/gemm_bf16_fp4.py": (
        "def _cute_dsl_uses_sm100_layout(major: int, minor: int) -> bool:\n"
        "    return (major, minor) in ((10, 0), (10, 3), (10, 7))\n"
    ),
    "qsa.py": (
        "from functools import lru_cache\n\n"
        "class Platform:\n"
        "    cap = (11, 0)\n"
        "    def get_device_capability(self):\n"
        "        return self.cap\n"
        "current_platform = Platform()\n\n"
        "@lru_cache(maxsize=1)\n"
        "def _is_sm120() -> bool:\n"
        "    \"\"\"True on sm_120 (RTX PRO 6000 Blackwell): selects the sm_120 tuning table.\"\"\"\n"
        "    return current_platform.get_device_capability() == (12, 0)\n\n"
        "def _select_sm120_config(bp, prefill, fp8):\n"
        "    return 64, 2, 2\n\n"
        "def _select_config(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8=False):\n"
        "    base_programs = num_rows * num_kv_heads\n"
        "    if _is_sm120():\n"
        "        BLOCK_N, target_splits, num_warps = _select_sm120_config(\n"
        "            base_programs, use_prefill_config, is_fp8\n"
        "        )\n"
        "    else:\n"
        "        BLOCK_N, target_splits, num_warps = 32, 64, 4\n"
        "    return BLOCK_N, num_warps, target_splits\n"
    ),
    "hc_down_silu.py": (
        "class Platform:\n"
        "    cap = (11, 0)\n"
        "    def get_device_capability(self):\n"
        "        return self.cap\n"
        "current_platform = Platform()\n"
        "MAX_FUSED_M = 48\n"
        "_SM100F_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {\n"
        "    **{m: (6, 5, 8) for m in range(5, 17)},\n"
        "    **{m: (6, 5, 16) for m in range(17, 33)},\n"
        "    **{m: (6, 4, 16) for m in range(33, MAX_FUSED_M + 1)},\n"
        "}\n"
        "class HcDownSiluGemm:\n"
        "    def dispatch(self, m: int):\n"
        "        if m <= 4:\n"
        "            return ('fma', m, 10240, 128)\n"
        "        return (\"mma\", *_SM100F_TUNED_SPLITK[m])\n"
        "def warmup_set(m_values):\n"
        "    m_set = {int(m) for m in m_values if 1 <= m <= MAX_FUSED_M}\n"
        "    return m_set\n"
    ),
    "low_latency_gemm.py": (
        "def SkinnyGemmConfig(*a, **kw):\n"
        "    return (a, kw)\n"
        "QWEN4_EXP_SM103_GEMM_PLANS = {}\n"
        "QWEN4_EXP_SM100_GEMM_PLANS = {}\n"
        "QWEN4_EXP_SM90_GEMM_PLANS = {}\n"
        "QWEN4_EXP_SM121_GEMM_PLANS = {}\n"
        "QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[\n"
        "    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]\n"
        "] = {\n"
        "    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,\n"
        "    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,\n"
        "    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,\n"
        "    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,\n"
        "}\n"
    ),
}


def run(fi_dir, qsa_path, hc_path, llg_path, off=False):
    args = [sys.executable, PATCH, fi_dir, qsa_path, hc_path, llg_path] + (["off"] if off else [])
    return subprocess.run(args, capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for rel, content in FILES.items():
            p = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(content)
        fi_dir = os.path.join(tmp, "fi")
        qsa_p = os.path.join(tmp, "qsa.py")
        hc_p = os.path.join(tmp, "hc_down_silu.py")
        llg_p = os.path.join(tmp, "low_latency_gemm.py")

        r1 = run(fi_dir, qsa_p, hc_p, llg_p)
        assert r1.returncode == 0, r1.stdout + r1.stderr
        assert r1.stdout.count("INSTALLED") == len(FILES), r1.stdout

        r2 = run(fi_dir, qsa_p, hc_p, llg_p)
        assert r2.returncode == 0, r2.stdout + r2.stderr
        assert r2.stdout.count("already installed") == len(FILES), r2.stdout

        for rel in FILES:
            ast.parse(open(os.path.join(tmp, rel)).read())

        ns = {}
        exec(compile(open(qsa_p).read(), qsa_p, "exec"), ns)
        assert ns["_select_config"](1, 2, False, 2048, is_fp8=True) == (128, 8, 64)
        assert ns["_select_config"](16, 2, False, 2048, is_fp8=False) == (128, 4, 4)

        hc_ns = {}
        exec(compile(open(hc_p).read(), hc_p, "exec"), hc_ns)
        assert hc_ns["HcDownSiluGemm"]().dispatch(8) == ("mma", 2, 4, 16)
        assert hc_ns["HcDownSiluGemm"]().dispatch(24) == ("mma", 4, 4, 16)
        assert hc_ns["HcDownSiluGemm"]().dispatch(48) == ("mma", 1, 5, 16)
        assert 3 in hc_ns["warmup_set"]([1, 2, 4, 8])
        hc_ns["current_platform"].cap = (10, 0)
        assert hc_ns["HcDownSiluGemm"]().dispatch(8) == ("mma", 6, 5, 8)

        llg_ns = {}
        exec(compile(open(llg_p).read(), llg_p, "exec"), llg_ns)
        assert (11, 0) in llg_ns["QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY"]
        assert (248320, 2560) in llg_ns["QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY"][(11, 0)]

        r3 = run(fi_dir, qsa_p, hc_p, llg_p, off=True)
        assert r3.returncode == 0, r3.stdout + r3.stderr
        for rel, orig in FILES.items():
            assert open(os.path.join(tmp, rel)).read() == orig, f"revert mismatch: {rel}"

        # Drift check
        open(os.path.join(fi_dir, "jit/moe_utils.py"), "w").write("def gen(): pass\n")
        r4 = run(fi_dir, qsa_p, hc_p, llg_p)
        assert r4.returncode != 0
    print("all thor-flashinfer CPU checks passed")


if __name__ == "__main__":
    main()
