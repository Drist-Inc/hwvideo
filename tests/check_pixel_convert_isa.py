#!/usr/bin/env python3
"""Layer 3: Binary ISA purity, strict EVEX AVX-512BW/DQ decoding, and K-hash checker for hwvideo.

Thin project adapter over the unified `simd_verify` package (auto-falls back to
`tests/_vendor/simd-verify/src/simd_verify`).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

TESTS_DIR = pathlib.Path(__file__).resolve().parent
VENDOR_DIR = TESTS_DIR / "_vendor" / "simd-verify" / "src"
if str(VENDOR_DIR) not in sys.path:
    sys.path.append(str(VENDOR_DIR))

from simd_verify.cache import file_sha256  # noqa: E402
from simd_verify.isa import (  # noqa: E402
    PolicyError,
    audit_archive,
    check_dispatch_contract,
    load_policy_toml,
)

POLICY_PATH = TESTS_DIR / "verify.toml"

TC_DISPATCH_REQS = (
    ("max_leaf >= 1", r"max_leaf\s*>=\s*1"),
    ("OSXSAVE (CPUID.1:ECX[27])", r"1u\s*<<\s*27"),
    ("AVX (CPUID.1:ECX[28])", r"1u\s*<<\s*28"),
    ("max_leaf >= 7", r"max_leaf\s*>=\s*7"),
    ("XCR0 0x6 (XMM+YMM)", r"0x0?6u"),
    ("XCR0 0xE6 (XMM+YMM+opmask+ZMM)", r"0x[eE]6u"),
    ("AVX2 (CPUID.7.0:EBX[5])", r"1u\s*<<\s*5"),
    ("AVX512F (CPUID.7.0:EBX[16])", r"1u\s*<<\s*16"),
    ("AVX512BW (CPUID.7.0:EBX[30])", r"1u\s*<<\s*30"),
    ("AVX512VL (CPUID.7.0:EBX[31])", r"1u\s*<<\s*31"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objdump")
    parser.add_argument("archive")
    parser.add_argument("--tilecodec-archive", default="")
    parser.add_argument("--tc-dispatch", default="")
    parser.add_argument("--cache-dir", default="")
    args = parser.parse_args()

    cache_dir = args.cache_dir or os.environ.get("HWVIDEO_PROOF_CACHE", "")
    try:
        policy = load_policy_toml(POLICY_PATH)
        policy_sha = file_sha256(POLICY_PATH)
        res = audit_archive(
            args.archive,
            policy=policy,
            objdump=args.objdump,
            arch="auto",
            cache_dir=cache_dir,
            cache_prefix="hwvideo_pixel_convert_isa",
            extra_cache_parts=(policy_sha,),
        )
        if not res.ok:
            raise SystemExit("PIXEL_CONVERT ISA PURITY FAILURE:\n  - " + "\n  - ".join(res.errors))

        if args.tilecodec_archive:
            tc_policy = {
                "x86_64": policy["tilecodec_x86_64"],
                "aarch64": policy["tilecodec_aarch64"],
            }
            tc_extra = [policy_sha]
            if args.tc_dispatch and pathlib.Path(args.tc_dispatch).is_file():
                tc_src = pathlib.Path(args.tc_dispatch).read_text(encoding="utf-8")
                tc_extra.append(file_sha256(args.tc_dispatch))
                if res.arch != "aarch64":
                    d_errs = check_dispatch_contract(
                        tc_src,
                        required_patterns=TC_DISPATCH_REQS,
                        function_name="detect_impl",
                    )
                    if d_errs:
                        raise SystemExit("TC_DISPATCH CONTRACT FAILURE:\n  - " + "\n  - ".join(d_errs))

            tc_res = audit_archive(
                args.tilecodec_archive,
                policy=tc_policy,
                objdump=args.objdump,
                arch="auto",
                cache_dir=cache_dir,
                cache_prefix="hwvideo_tilecodec_isa",
                extra_cache_parts=tuple(tc_extra),
                run_self_test=False,
            )
            if not tc_res.ok:
                raise SystemExit("TILECODEC ISA PURITY FAILURE:\n  - " + "\n  - ".join(tc_res.errors))
    except (OSError, ValueError, PolicyError) as exc:
        raise SystemExit(f"HWVIDEO ISA PURITY FAILURE: {exc}") from exc

    if res.cache_hit:
        print(f"[CACHE HIT] K-hash={res.khash[:16]} (hwvideo pixel_convert_isa)")
        return

    if res.arch == "aarch64":
        print(f"hwvideo ARM64 NEON ISA purity checks passed (K-hash={res.khash[:16]})")
    else:
        tc_note = " + tilecodec 8-TU + tc_dispatch" if args.tilecodec_archive else ""
        print(
            f"hwvideo x86_64 5-TU{tc_note} strict EVEX BW/DQ ISA purity checks passed "
            f"(K-hash={res.khash[:16]})"
        )


if __name__ == "__main__":
    main()
