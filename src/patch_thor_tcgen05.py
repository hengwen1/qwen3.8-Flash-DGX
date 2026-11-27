#!/usr/bin/env python3
"""Opt-in tcgen05 kernel paths on Jetson Thor (sm_110a, compute capability 11.0).

vLLM steers every Blackwell-class tcgen05 kernel with
``is_device_capability_family(100)`` (sm_10x only) or ``major == 10``, so on a
Thor (major 11) the engine silently picks slower generic fallbacks: the
FlashAttention-first priority list instead of FlashInfer's trtllm-gen
attention, a non-flashinfer MoE for the NVFP4 routed experts, the Triton GDN
prefill kernel, and cuBLAS for the MoE router GEMM. The wheel itself already
ships sm_110f cubins (CMake builds ``11.0f`` on CUDA >= 13; the published
image also lists ``11.0`` in ``TORCH_CUDA_ARCH_LIST``), so the kernels are
there — only the gates keep them off.

Base: re-derived for **vLLM v0.33.0** (the pinned ``vllm/vllm-openai:v0.33.0``
digest, build commit 4ba787e). The five anchor sites and their semantics are
unchanged from the v0.31.0 derivation; what moved in 0.33 and was checked
against it:
  * ``fused_moe/oracle/nvfp4.py`` now picks the NvFp4 backend from an ordered
    list — FLASHINFER_TRTLLM, FLASHINFER_CUTEDSL, CUTEDSL_BATCHED,
    FLASHINFER_CUTLASS, VLLM_CUTLASS, ... Each is filtered through its
    ``_supports_current_device()``, i.e. the gates patched here. The two
    CuteDSL experts stay family(100)-only in 0.33, so a Thor still lands on
    the re-armed FLASHINFER_CUTLASS part (MOE) — the ordering change does not
    reorder anything on sm_110a.
  * ``experts/cutlass_moe.py`` (stock VLLM_CUTLASS NvFp4) now accepts family
    110 on its own, and ``vllm_flash_attn``'s FA4 guard accepts 11.x: both
    need no patch.
  * ``router/gate_linear.py`` gained a ``VLLM_BATCH_INVARIANT`` conjunct next
    to ``is_blackwell``; the patched expression feeds both uses unchanged.
  * ``mamba/gdn/qwen_gdn_linear_attn.py`` gained ROCm ``aiter_flydsl``
    handling ahead of the CUDA branch; the CUDA gate sequence is identical.
  * ``platforms/cuda.py::_get_backend_priorities`` is byte-identical.
The per-part DEFAULTS below were probed on the v0.31 image's flashinfer 0.7.0;
the v0.33 image pins flashinfer-python 0.7.2.post1 and ships prebuilt kernels
(``flashinfer download-kernels``), so re-probe them there with
bench/probe_fi_cutlass_moe.py before trusting the defaults on a 0.33 build.

This patch extends five of those gates to capability family 110 behind runtime
environment checks. Inert by default and on any other GPU: the injected
expressions require ``VLLM_THOR_TCGEN05=1`` AND family 110. serve.sh sets the
variable automatically on detected Thor boxes; disable per part with
``VLLM_THOR_TCGEN05_<PART>=0`` (or arm the opt-in parts with =1):

  ATTN    platforms/cuda.py::_get_backend_priorities
          FlashInfer (trtllm-gen tcgen05 attention) first for causal non-MLA.
          DEFAULT OFF: flashinfer 0.7.0 has no sm_110 trtllm-gen attention
          kernels (supports_trtllm_attention() is False on a Thor, prefill and
          decode). Arm with VLLM_THOR_TCGEN05_ATTN=1 only on flashinfer builds
          that add them; stock FlashAttention remains the attention path.
  MOE_CUTEDSL
          fused_moe/experts/flashinfer_cutedsl_moe.py::_supports_current_device
          FlashInfer CuTe-DSL NVFP4 MoE (tcgen05 MMA + TMEM). Requires
          patch_thor_flashinfer.py so FlashInfer's moe_utils and CuTe-DSL
          kernels accept SM110. DEFAULT ON (verified 1.59-1.87x faster prefill
          and cos=0.986842 on Thor); disable with VLLM_THOR_TCGEN05_MOE_CUTEDSL=0
          to fall back to FLASHINFER_CUTLASS.
  MOE     fused_moe/experts/flashinfer_cutlass_moe.py::_supports_current_device
          FLASHINFER_CUTLASS NvFp4 MoE — flashinfer's CUTLASS fused MoE JITs
          from source for the detected arch, and its sm100 module already
          accepts major 11 ("110" routes to gen_cutlass_fused_moe_sm100_module,
          supported_major_versions=[10, 11]; verified to compile and execute
          on a Thor). Upstream excludes SM110 here citing
          flashinfer-ai/flashinfer#3134 (still excluded in 0.33); this gate
          re-arms family 110 behind the env check. DEFAULT OFF in helper
          (serve.sh sets =1 as fallback when MOE_CUTEDSL=0).
  MOE_TRTLLM
          fused_moe/experts/trtllm_nvfp4_moe.py::_supports_current_device
          The trtllm-gen NVFP4 fused MoE. DEFAULT OFF and dead on flashinfer
          0.7.x: the BMM cubin package ships Sm100f/Sm103a/Sm107a SASS only,
          and SASS does not cross compute-capability majors, so there is
          nothing to load on a Thor (major 11) — arming this part crashes the
          boot with "No supported CUDA architectures found". It stays wired
          for flashinfer builds that add Sm110a cubins.
  GDN     mamba/gdn/qwen_gdn_linear_attn.py GDN backend selection
          FlashInfer GDN prefill on sm_110a (CuTe-DSL kernel via
          patch_thor_flashinfer.py). DEFAULT ON (verified 4.9-6.4x faster
          than FLA Triton, cos=0.999986). Disable with VLLM_THOR_TCGEN05_GDN=0.
  ROUTER  fused_moe/router/gate_linear.py::is_blackwell
          bf16x3 cuTe-DSL router GEMM (JIT-compiled, tcgen05 MMA). Verified
          numerically on a Thor (matches an fp32 reference to 0.0 max err) and
          is armed by default. First thing to turn off
          (VLLM_THOR_TCGEN05_ROUTER=0) if a Thor boot fails on a different
          flashinfer build.
  W4A16   kernels/linear/nvfp4/flashinfer.py & kernels/linear/__init__.py
          FlashInfer CuTe-DSL BF16 x NVFP4 W4A16 GEMM (Sm100DenseGemmBf16Fp4Kernel,
          tcgen05 MMA + TMA) for quantized draft lm_head (MTP3 & DFlash2).
          Requires patch_thor_flashinfer.py (_cute_dsl_uses_sm100_layout).
          DEFAULT OFF: verified cos=0.995482, 261.6 GB/s vs Marlin 249.4 GB/s
          on 248320x2560, but cold FlashInfer AutoTuner compilation of W4A16
          alongside the loaded 75 GiB model + 13 GiB KV + 16k-token logits can
          exceed Thor's 122 GiB unified memory. Opt in with
          VLLM_THOR_TCGEN05_W4A16=1 (safest with FI_AUTOTUNE=0).

Usage:
  python3 patch_thor_tcgen05.py <cuda.py> <trtllm_nvfp4_moe.py> \
      <flashinfer_cutlass_moe.py> <qwen_gdn_linear_attn.py> \
      <gate_linear.py> <flashinfer_cutedsl_moe.py> \
      [<nvfp4_flashinfer.py> <linear_init.py>]               install
  ... off                                                    remove
"""
import ast
import sys

MARKER = "qwen38-flash-dgx thor-tcgen05"

HELPER = '''

# ---- {marker}: opt-in tcgen05 kernel paths on Jetson Thor (sm_110a) ----
def _thor_tcgen05(part: str) -> bool:
    """True when VLLM_THOR_TCGEN05=1 arms the gate and the part is not
    disabled with VLLM_THOR_TCGEN05_<PART>=0. Only meaningful when the
    calling expression also matches capability family 110 (Thor); returns
    False everywhere else, so the patch is inert on GB10/Spark and upstream
    hardware. Parts whose flashinfer kernels do not exist for sm_110 yet
    (attention, GDN prefill, as of flashinfer 0.7.0) default off and are
    armed explicitly with VLLM_THOR_TCGEN05_<PART>=1."""
    import os as _os
    if _os.environ.get("VLLM_THOR_TCGEN05", "") != "1":
        return False
    default = {"ATTN": "0", "MOE": "0", "MOE_TRTLLM": "0", "W4A16": "0"}.get(part, "1")
    return _os.environ.get("VLLM_THOR_TCGEN05_" + part, default) == "1"
# ---- end {marker} ----
'''

# (file key, helper-anchor, patch-anchor, replacement)
PATCHES = [
    # 1. Attention backend priorities: treat capability 11.0 like SM100 for
    # causal, non-MLA attention (this model is not MLA).
    (
        "cuda.py",
        "logger = init_logger(__name__)",
        "        if device_capability.major == 10 and not use_non_causal:",
        "        if (\n"
        "            device_capability.major == 10\n"
        "            or (_thor_tcgen05(\"ATTN\") and device_capability.major == 11)\n"
        "        ) and not use_non_causal:",
    ),
    # 2. trtllm-gen NVFP4 fused MoE (tcgen05) for the routed experts.
    #    Dead on flashinfer 0.7.0 (no Sm110a cubins in the BMM package); kept
    #    as its own part so VLLM_THOR_TCGEN05_MOE can arm the one flashinfer
    #    MoE that actually runs on a Thor (FLASHINFER_CUTLASS, patch 2b).
    (
        "trtllm_nvfp4_moe.py",
        "from vllm.platforms import current_platform",
        "        return (\n"
        "            p.is_cuda()\n"
        "            and p.is_device_capability_family(100)\n"
        "            and has_flashinfer_trtllm_fused_moe()\n"
        "        )",
        "        return (\n"
        "            p.is_cuda()\n"
        "            and (\n"
        "                p.is_device_capability_family(100)\n"
        "                or (\n"
        "                    _thor_tcgen05(\"MOE_TRTLLM\")\n"
        "                    and p.is_device_capability_family(110)\n"
        "                )\n"
        "            )\n"
        "            and has_flashinfer_trtllm_fused_moe()\n"
        "        )",
    ),
    # 2b. FLASHINFER_CUTLASS NvFp4 MoE: flashinfer's CUTLASS fused MoE JITs
    #     from source ("110" -> sm100 module, supported_major_versions=[10,
    #     11]) — verified to compile sm_110a and execute on a Thor. Upstream
    #     excludes SM110 citing flashinfer-ai/flashinfer#3134; re-armed here
    #     behind the shared MOE opt-in. This is what VLLM_THOR_TCGEN05_MOE=1
    #     buys on a Thor today.
    (
        "flashinfer_cutlass_moe.py",
        "logger = init_logger(__name__)",
        "        return (\n"
        "            p.is_cuda()\n"
        "            and (\n"
        "                p.is_device_capability(90)\n"
        "                or p.is_device_capability_family(100)\n"
        "                # SM110 excluded: flashinfer-ai/flashinfer#3134\n"
        "                or p.is_device_capability_family(120)\n"
        "            )\n"
        "            and has_flashinfer_cutlass_fused_moe()\n"
        "        )",
        "        return (\n"
        "            p.is_cuda()\n"
        "            and (\n"
        "                p.is_device_capability(90)\n"
        "                or p.is_device_capability_family(100)\n"
        "                # SM110 excluded upstream: flashinfer-ai/flashinfer#3134.\n"
        "                # thor-tcgen05: re-armed on family 110 — unlike the\n"
        "                # trtllm-gen cubins, these CUTLASS kernels JIT from\n"
        "                # source and the sm100 module already accepts major 11.\n"
        "                or p.is_device_capability_family(120)\n"
        "                or (\n"
        "                    _thor_tcgen05(\"MOE\")\n"
        "                    and p.is_device_capability_family(110)\n"
        "                )\n"
        "            )\n"
        "            and has_flashinfer_cutlass_fused_moe()\n"
        "        )",
    ),
    # 3. FlashInfer GDN prefill backend on sm_110a (linear-attention layers).
    (
        "qwen_gdn_linear_attn.py",
        "from vllm.platforms import current_platform",
        "        # The in-tree CuteDSL kernel targets SM100 only, so it stays off here.\n"
        "        supports_flashinfer = True\n"
        "\n"
        "    if backend in [\"flashinfer\", \"auto\"] and supports_flashinfer:",
        "        # The in-tree CuteDSL kernel targets SM100 only, so it stays off here.\n"
        "        supports_flashinfer = True\n"
        "    elif (\n"
        "        _thor_tcgen05(\"GDN\")\n"
        "        and current_platform.is_device_capability_family(110)\n"
        "        and head_k_dim == 128\n"
        "        and current_platform.get_cuda_runtime_major() >= 13\n"
        "    ):\n"
        "        # thor-tcgen05: FlashInfer GDN prefill on sm_110a (Jetson Thor).\n"
        "        # No CuteDSL either — that kernel is SM100-only.\n"
        "        supports_flashinfer = True\n"
        "\n"
        "    if backend in [\"flashinfer\", \"auto\"] and supports_flashinfer:",
    ),
    # 4. MoE router GEMM tiers (the bf16x3 cuTe-DSL one uses tcgen05 MMA).
    (
        "gate_linear.py",
        "from vllm.platforms import current_platform",
        "        is_blackwell = current_platform.is_device_capability_family(100)",
        "        is_blackwell = current_platform.is_device_capability_family(100) or (\n"
        "            _thor_tcgen05(\"ROUTER\")\n"
        "            and current_platform.is_device_capability_family(110)\n"
        "        )",
    ),
    # 5. FLASHINFER_CUTEDSL NVFP4 MoE (tcgen05.mma.kind.block_scale + TMEM).
    (
        "flashinfer_cutedsl_moe.py",
        "from vllm.platforms import current_platform",
        "        return (\n"
        "            p.is_cuda()\n"
        "            and p.is_device_capability_family(100)\n"
        "            and has_flashinfer_cutedsl_moe_nvfp4()\n"
        "        )",
        "        return (\n"
        "            p.is_cuda()\n"
        "            and (\n"
        "                p.is_device_capability_family(100)\n"
        "                or (\n"
        "                    _thor_tcgen05(\"MOE_CUTEDSL\")\n"
        "                    and p.is_device_capability_family(110)\n"
        "                )\n"
        "            )\n"
        "            and has_flashinfer_cutedsl_moe_nvfp4()\n"
        "        )",
    ),
    # 6a. FlashInfer CuTe-DSL W4A16 BF16xNVFP4 linear kernel (draft lm_head).
    (
        "nvfp4_flashinfer.py",
        "from vllm.platforms import current_platform",
        "        if compute_capability not in (100, 103) and not (\n"
        "            compute_capability >= 120 and compute_capability < 130\n"
        "        ):",
        "        if (\n"
        "            compute_capability not in (100, 103)\n"
        "            and not (_thor_tcgen05(\"W4A16\") and compute_capability == 110)\n"
        "            and not (compute_capability >= 120 and compute_capability < 130)\n"
        "        ):",
    ),
    # 6b. NVFP4 W4A16 linear oracle: prefer FlashInfer CuTe-DSL over Marlin on Thor.
    (
        "linear_init.py",
        "logger = init_logger(__name__)",
        "        if compute_capability in (100, 103) and cutedsl_ok:",
        "        if (\n"
        "            compute_capability in (100, 103)\n"
        "            or (_thor_tcgen05(\"W4A16\") and compute_capability == 110)\n"
        "        ) and cutedsl_ok:",
    ),
]

HELPER = HELPER.replace("{marker}", MARKER)
HELPER_LINE_1 = "# ---- " + MARKER + ": opt-in tcgen05 kernel paths on Jetson Thor (sm_110a) ----"
HELPER_END = "# ---- end " + MARKER + " ----"


def install(source: str, helper_anchor: str, patch_anchor: str, replacement: str,
            path: str = "") -> str:
    if HELPER_LINE_1 in source:
        # Idempotent: installed replacements contain their anchor text (the
        # GDN one wraps it), so test the replacement first.
        if replacement in source:
            return source
        if patch_anchor in source:
            raise SystemExit("thor-tcgen05: helper present but gate drifted: " + patch_anchor[:60])
        raise SystemExit("thor-tcgen05: helper present but gate expression not found in " + path)
    if source.count(helper_anchor) != 1:
        raise SystemExit("thor-tcgen05: helper anchor not unique: " + helper_anchor)
    if source.count(patch_anchor) != 1:
        raise SystemExit("thor-tcgen05: gate anchor not unique: " + patch_anchor[:60])
    source = source.replace(helper_anchor, helper_anchor + HELPER)
    # The GDN anchor is contained in its replacement; patch it before the
    # helper marker could ever appear inside an anchor (it does not).
    return source.replace(patch_anchor, replacement)


def remove(source: str, helper_anchor: str, replacement: str, patch_anchor: str) -> str:
    # Exact inverse of install: the helper was inserted as anchor + HELPER.
    out = source.replace(helper_anchor + HELPER, helper_anchor)
    if replacement in out:
        out = out.replace(replacement, patch_anchor)
    return out


def main() -> None:
    args = [a for a in sys.argv[1:]]
    off = args and args[-1] == "off"
    paths = args[:-1] if off else args
    if len(paths) != len(PATCHES):
        raise SystemExit(__doc__)
    for (key, helper_anchor, patch_anchor, replacement), path in zip(PATCHES, paths):
        source = open(path).read()
        if off:
            new = remove(source, helper_anchor, replacement, patch_anchor)
            state = "REMOVED" if new != source else "not installed"
        else:
            new = install(source, helper_anchor, patch_anchor, replacement, path)
            state = "INSTALLED" if new != source else "already installed"
        if new != source:
            open(path, "w").write(new)
        ast.parse(new)  # syntax gate; aborts the docker build on drift
        print(f"  thor-tcgen05 {key}: {state} (inert unless VLLM_THOR_TCGEN05=1)")


if __name__ == "__main__":
    main()
