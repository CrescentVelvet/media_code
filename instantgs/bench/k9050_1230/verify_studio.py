#!/usr/bin/env python3
"""Audit the Studio import against the delivered source and an optional same-path HAP."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

STUDIO = Path(__file__).resolve().parents[2] / "InstantGS-Studio"
MAIN = Path("entry/src/main")
RUNTIME = MAIN / "cpp/runtime"
HAP = Path("entry/build/default/outputs/default/entry-default-unsigned.hap")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tree(root):
    if not root.is_dir():
        raise FileNotFoundError(root)
    return {p.relative_to(root).as_posix(): digest(p.read_bytes())
            for p in root.rglob("*") if p.is_file() and "oh_modules" not in p.parts}


def compare(label, expected, actual):
    diff = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if not expected or diff:
        raise ValueError(f"{label}: {len(diff)} mismatches, first paths {diff[:8]}")
    print(f"{label}: {len(actual)} identical files")


def package(path):
    with ZipFile(path) as z:
        if len(set(z.namelist())) != len(z.namelist()):
            raise ValueError(f"Duplicate HAP entries in {path}")
        if json.loads(z.read("module.json"))["app"]["bundleName"] != "com.example.myapplication":
            raise ValueError(f"Unexpected bundle in {path}")
        for name in ("libs/arm64-v8a/libentry.so", "ets/modules.abc"):
            if not z.getinfo(name).file_size:
                raise ValueError(f"Empty {name} in {path}")
        # Reading every member also checks its CRC. Ignore packaging timestamps.
        return {name: digest(z.read(name)) for name in z.namelist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", required=True, type=Path, help="Delivered instantgs directory")
    parser.add_argument("--studio", type=Path, default=STUDIO, help="Prepared project under test")
    parser.add_argument("--same-path-hap", type=Path, help="Reference HAP built at the same absolute path")
    args = parser.parse_args()
    origin = args.delivery / "InstantGS-Studio"
    if origin.resolve() == args.studio.resolve():
        parser.error("Use two separate Studio directories")
    compare("ArkTS", tree(origin / MAIN / "ets"), tree(args.studio / MAIN / "ets"))
    compare("Native runtime", tree(origin / RUNTIME), tree(args.studio / RUNTIME))
    for sub, suffixes in (("vk_igs", {".comp", ".glsl"}), ("app_src", {".cpp", ".h"})):
        def sources(root):
            return {k: v for k, v in tree(root / sub).items()
                    if Path(k).suffix in suffixes and not Path(k).name.startswith("spirv_")}
        compare(sub, sources(args.delivery), sources(args.studio))
    hap = package(args.studio / HAP)
    print("Built HAP", len(hap), "entries, libentry.so", hap["libs/arm64-v8a/libentry.so"])
    if args.same_path_hap:
        compare("Unpacked HAP", package(args.same_path_hap), hap)


if __name__ == "__main__":
    main()
