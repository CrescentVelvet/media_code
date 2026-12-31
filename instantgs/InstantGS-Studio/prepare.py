#!/usr/bin/env python3
"""Prepare an isolated Studio runtime from LoopGS, local training sources and GLSL."""
import argparse
import filecmp
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CPP = Path("entry/src/main/cpp")
NATIVE = ROOT / CPP / "runtime"
MARKER = ".igs-generated"


def copy_if_changed(source, dest):
    if os.path.isfile(dest) and filecmp.cmp(source, dest, shallow=False):
        return dest
    return shutil.copy2(source, dest)


def patch(work, *names):
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn",
                    *(ROOT / name for name in names)], cwd=work, check=True)


def inject(path, key, replacement):
    text = path.read_text(encoding="utf-8")
    if text.count(key) != 1:
        raise RuntimeError(f"Unexpected binding in {path}")
    path.write_text(text.replace(key, replacement), encoding="utf-8", newline="\n")


def materialize(reference):
    source = reference.resolve() / CPP
    if not (source / "third_party/ceres_ohos_arm64/lib/libceres.a").is_file():
        raise FileNotFoundError(f"Missing LoopGS arm64 Ceres in {source}. Set --reference or IGS_LOOPGS_DIR.")
    if (source / "instantgs_mobile.cpp").exists():
        raise RuntimeError("Use the unmodified LoopGS reference, not a previously integrated app.")
    if NATIVE.is_symlink() or (NATIVE.exists() and not (NATIVE / MARKER).is_file()):
        raise RuntimeError(f"Unrecognized runtime directory: {NATIVE}")
    with tempfile.TemporaryDirectory(prefix="igs-native-") as tmp:
        target = Path(tmp) / CPP
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(
            "*Identifier", "*.o", ".cxx", ".git", "oh_modules", "CMakeFiles", "CMakeCache.txt"))
        patch(tmp, "native.patch")
        # The capture patch expects LF even in the mixed-ending reference.
        camera = target / "gs_ar_capture.cpp"
        camera.write_bytes(camera.read_bytes().replace(b"\r\n", b"\n"))
        patch(tmp, "viewer.patch", "capture.patch", "trajectory.patch")
        patch(tmp, "observations.patch")
        app = ROOT / "app_src"
        for name in ("instantgs_mobile.cpp", "instantgs_mobile.h"):
            shutil.copy2(app / name, target / name)
        shaders = target / "vk_igs"
        shutil.copytree(app / "vk_igs", shaders)
        subprocess.run([sys.executable, ROOT / "vk_igs/build_shaders.py", "--out", shaders], check=True)
        key = '        {"runInstantGS",'
        binding = target / "napi_bench.cpp"
        inject(binding, key, '        {"prepareClip", nullptr, loopgs::studio::PrepareClip, '
               'nullptr, nullptr, nullptr, napi_default, nullptr},\n'
               '        {"warmBalanced", nullptr, loopgs::igs::WarmBalanced, '
               'nullptr, nullptr, nullptr, napi_default, nullptr},\n'
               '        {"forgetPreview", nullptr, loopgs::igs::ForgetPreview, '
               'nullptr, nullptr, nullptr, napi_default, nullptr},\n' + key)
        binding.write_bytes(b'#include "studio_media.h"\n' + binding.read_bytes())
        types = target / "types/libentry/Index.d.ts"
        types.write_bytes(types.read_bytes().rstrip() +
                          b"\nexport const prepareClip: (workDir: string) => Promise<string>;\n"
                          b"export const warmBalanced: (enable: boolean) => void;\n"
                          b"export const forgetPreview: () => void;\n")
        (target / MARKER).write_bytes(b"Native snapshot. Source edits belong in app_src or prepare.py.\n")
        shutil.copytree(target, NATIVE, dirs_exist_ok=True, copy_function=copy_if_changed)
        for name in ("instantgs_mobile.cpp", "vk_igs/igs_vk_trainer.h", "vk_igs/spirv_igs_train.h"):
            print(name, hashlib.sha256((NATIVE / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=os.environ.get(
        "IGS_LOOPGS_DIR", ROOT.parent / "LoopGS-BA-ondevice"))
    materialize(parser.parse_args().reference)
