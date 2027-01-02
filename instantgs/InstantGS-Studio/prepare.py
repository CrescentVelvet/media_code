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
        patch(tmp, "observations.patch", "refine_viewer.patch")
        # Pose dispatches use 4/6 lanes while training uses 8. Workers that
        # had no work must acknowledge the generation before curFn_ changes.
        common = target / "gs_npu_common.h"
        inject(common, 'const int dispatchWorkers = clamped - 1;',
               'const int dispatchWorkers = maxThreads_ - 1;')
        inject(common, 'if (fnPtr && tid < active) {\n                (*fnPtr)(tid);',
               'if (fnPtr) {\n                if (tid < active) (*fnPtr)(tid);')
        patch(tmp, "pose_prefix.patch")
        patch(tmp, "pose_quality.patch", "ply_export.patch")
        patch(tmp, "first_view.patch")
        patch(tmp, "view_async.patch")
        patch(tmp, "switch_sort.patch")
        patch(tmp, "switch_storage.patch")
        app = ROOT / "app_src"
        shutil.copy2(app / "igs_pose_prefix.inl",target / "igs_pose_prefix.inl")
        shutil.copy2(app / "rolling_capture.inl",target / "rolling_capture.inl")
        inject(camera, '#include "studio_motion.h"', '#include "studio_motion.h"\n#include <fstream>')
        decl = 'bool WriteArFramesMeta(const std::string &path,'
        inject(camera, decl, '#include "rolling_capture.inl"\n\n' + decl)
        inject(target / "gs_ar_capture.h", decl,
               'bool SnapshotRollingClip(const std::string& path, int count);\n' + decl)
        front = target / "gs_frontend.cpp"
        # Only the full InstantGS camera set may request the second solve.
        sfm = target / "gs_frontend_ar_sfm.inc.h"
        inject(sfm, 'std::vector<ArMatchedPair> *beforeRefine = nullptr) {',
               'std::vector<ArMatchedPair> *beforeRefine = nullptr, bool orbitRetry = false) {')
        inject(front, 'memo && prefixRequest ? &beforeRefine : nullptr);',
               'memo && prefixRequest ? &beforeRefine : nullptr, cfg.instantGS && cfg.igsTrajectory>=2);')
        inject(sfm, '                               const ArFocalRefineConfig *focalCfg = nullptr) {\n    const int N = static_cast<int>(out.registered.size());',
               '                               const ArFocalRefineConfig *focalCfg = nullptr, bool orbitRetry = false) {\n    const int N = static_cast<int>(out.registered.size());')
        inject(sfm, 'const bool refinedOk = RefineArWithPriors(kpts704, verifiedPairs, res, &frames, rgb1008ByKf, enableIcLk, focalCfg);',
               'const bool refinedOk = RefineArWithPriors(kpts704, verifiedPairs, res, &frames, rgb1008ByKf, enableIcLk, focalCfg, orbitRetry);')
        inject(sfm, '    auto validateAndPublish = [&](const std::vector<Mat3> &RsVal,',
               '    bool retrying = false;\n    auto validateAndPublish = [&](const std::vector<Mat3> &RsVal,')
        inject(sfm, '        if (groups[main] < required) return false;',
               '        if (groups[main] < required) return false;\n        if (retrying && groups[main] != nc) return false;')
        shutil.copy2(app / "igs_orbit_refine.inl",target / "igs_orbit_refine.inl")
        inject(sfm, '    if (focalOptActive || std::abs(alpha) > 1e-9) {\n        return validateAndPublish(',
               '    #include "igs_orbit_refine.inl"\n    if (focalOptActive || std::abs(alpha) > 1e-9) {\n        return validateAndPublish(')
        entry = 'std::string RunPoseFrontendImpl(const PoseFrontendConfig &cfg) {'
        inject(front, entry, entry + r'''
    const bool rolling = cfg.instantGS && cfg.workDir.size()>8 &&
        cfg.workDir.compare(cfg.workDir.size()-8,8,"/rolling")==0;
    if(rolling && !SnapshotRollingClip(cfg.workDir,cfg.numPoseKfs))
        return R"({"ok":false,"error":"Capture prefix unavailable"})";''')
        drain = '    g_deferredThumbWriter.StopAndJoin();\n    ArOverlapDrainAndReleaseAllModels();\n    const std::string mode = cfg.frontendMode'
        inject(front,drain,'    if(!rolling) {\n        g_deferredThumbWriter.StopAndJoin();\n'
               '        ArOverlapDrainAndReleaseAllModels();\n    }\n    const std::string mode = cfg.frontendMode')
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
