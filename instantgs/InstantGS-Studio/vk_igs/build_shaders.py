#!/usr/bin/env python3
"""Compile Studio shaders for Vulkan 1.1. Use SPIRV-Tools when available."""
import argparse
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

GLSLANG = shutil.which("glslangValidator") or shutil.which("glslang")
VALIDATOR = shutil.which("spirv-val")
HERE = Path(__file__).resolve().parent
KERNELS = ("clear_counts project bin_count prefix bin_fill sort forward loss_base "
           "loss_ssim1 loss_ssim2 reduce_mse backward backward_pipe backward_portable reduce_params adam "
           "backward_stream dens_mark dens_cut dens_scan dens_prefix dens_apply sort_warp "
           "forward_block backward_block forward_cache backward_cache project_fused loss_fused "
           "reduce_adam backward_lean sort_rank forward_mask forward_cache_mask backward_mask backward_atom "
           "loss_patch backward_abs backward_moment backward_pack moment_apply "
           "bank_project bank_reduce bank_adam bank_mark bank_apply "
           "sort_reg forward_duo backward_dot "
           "affine_ssim affine_loss "
           "backward_strip backward_pixel "
           "backward_pair backward_fetch "
           "sort_coop "
           "eye_a eye_b "
           "sh_project sh_adam sh_apply "
           "forward_wave backward_lane backward_add "
           "loss_pool "
           "forward_light "
           "group_project group_adam "
           "forward_joint "
           "backward_row "
           "backward_twin backward_span "
           "loss_band loss_axis quality guard compact_a compact_b backward_hi backward_hidot backward_resid backward_xor9 backward_vec2 backward_hit2 backward_gather backward_ids backward_single backward_x3 backward_press backward_stride backward_scatter backward_mixed backward_ahead backward_tail backward_quads backward_rotate backward_indexed backward_select backward_mirror backward_neighbor backward_linear backward_fold backward_weave backward_row_mirror backward_row_fold hired_a hired_b sort_mid four_a four_b planes_b "
           "mixed_project mixed_fill quads_mse "
           "replay_reset replay_mask replay_read replay_math replay_sum replay_store "
           "replay168_mask replay168_read replay168_math replay168_sum replay168_store mask_last grad_b base_b five_b one_b").split()


def generate(src, kernels, output, legacy=False):
    lines = ["#pragma once", f"// Auto-generated from instantgs/vk_igs/{src} via glslang.",
             "#include <cstddef>", "#include <cstdint>", "", "namespace loopgs::igs::vk {"]
    if legacy:
        lines.append("#define IGS_LEGACY_PROJECTION 1")
    with tempfile.TemporaryDirectory() as tmp:
        spv = Path(tmp) / "kernel.spv"
        for kernel in kernels:
            defines = [f"-DK_{kernel.upper()}"] if kernel else []
            if kernel and kernel.startswith("replay168_"):
                defines = ["-DIGS_REPLAY_ROW", "-DK_REPLAY_" + kernel.split("_")[1].upper()]
            if legacy:
                defines.append("-DIGS_LEGACY_PROJECTION")
            subprocess.run([GLSLANG, "--quiet", "-V",
                            "--target-env", "vulkan1.1", "-S", "comp", *defines,
                            HERE/src, "-o", spv], check=True)
            if VALIDATOR:
                subprocess.run([VALIDATOR, "--target-env", "vulkan1.1", spv], check=True)
            words = [f"0x{x:08x}u" for x, in struct.iter_unpack("<I", spv.read_bytes())]
            name = "kSpv_" + Path(src).stem + ("_" + kernel if kernel else "")
            lines.append(f"inline constexpr uint32_t {name}[] = {{")
            lines.extend("    " + ", ".join(words[i:i+8]) + "," for i in range(0, len(words), 8))
            lines.extend(["};", f"inline constexpr size_t {name}_Bytes = sizeof({name});"])
            if kernel:
                lines.append("")
    lines.extend(["}  // namespace loopgs::igs::vk", ""])
    output.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"{output.name}: {len(kernels)} modules compiled")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--legacy-projection",action="store_true",
                   help="use the original interleaved 96-byte projection buffer")
    p.add_argument("--out", type=Path, default=HERE.parent/"entry/src/main/cpp/runtime/vk_igs")
    args = p.parse_args()
    if not GLSLANG:
        p.error("Add glslang or glslangValidator to PATH")
    if not VALIDATOR:
        print("spirv-val unavailable, skipping optional SPIR-V validation", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    generate("igs_raster_forward.comp", [None], args.out/"spirv_igs_forward.h")
    generate("igs_train.comp", KERNELS, args.out/"spirv_igs_train.h",args.legacy_projection)
