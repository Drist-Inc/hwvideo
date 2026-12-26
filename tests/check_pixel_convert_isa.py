#!/usr/bin/env python3
"""Layer 3: Binary ISA purity, strict EVEX AVX-512BW/DQ decoding, AVX-SSE hygiene, and K-hash checker.

Works with both GNU objdump and LLVM objdump.
Uses raw instruction bytes to reliably distinguish legacy, VEX (0xC4/0xC5), and EVEX (0x62)
encodings, and classifies AVX-512BW, AVX-512DQ, and BMI1/BMI2 separately.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

# EVEX-encoded byte/word instructions that require AVX-512BW (gated by pixel_convert_avx512).
AVX512BW_MNEMONICS = {
    "vpshufb", "vpalignr", "vpmaddubsw", "vpmulhrsw",
    "vpabsb", "vpabsw",
    "vpacksswb", "vpackuswb", "vpackssdw", "vpackusdw",
    "vpaddb", "vpaddw", "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw",
    "vpsubb", "vpsubw", "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
    "vpavgb", "vpavgw",
    "vpcmpeqb", "vpcmpeqw", "vpcmpgtb", "vpcmpgtw",
    "vpcmpb", "vpcmpub", "vpcmpw", "vpcmpuw",
    "vpmaxsb", "vpmaxsw", "vpmaxub", "vpmaxuw",
    "vpminsb", "vpminsw", "vpminub", "vpminuw",
    "vpmulhuw", "vpmulhw", "vpmullw", "vpmaddwd",
    "vpsadbw", "vdbpsadbw",
    "vpmovsxbw", "vpmovzxbw", "vpmovwb", "vpmovswb", "vpmovuswb",
    "vpunpckhbw", "vpunpckhwd", "vpunpcklbw", "vpunpcklwd",
    "vpsllw", "vpsllvw", "vpsrlw", "vpsrlvw", "vpsraw", "vpsravw",
    "vpshufhw", "vpshuflw", "vpermw", "vpermi2w", "vpermt2w",
    "vpbroadcastb", "vpbroadcastw",
    "vmovdqu8", "vmovdqu16",
    "vpblendmb", "vpblendmw",
    "vptestmb", "vptestmw", "vptestnmb", "vptestnmw",
    "vpmovm2b", "vpmovm2w", "vpmovb2m", "vpmovw2m",
}

AVX512BW_OPMASK_MNEMONICS = {
    "kmovd", "kmovq", "kaddd", "kaddq", "kandd", "kandq", "kandnd", "kandnq",
    "knotd", "knotq", "kord", "korq", "kortestd", "kortestq",
    "kshiftld", "kshiftlq", "kshiftrd", "kshiftrq", "ktestd", "ktestq",
    "kunpckwd", "kunpckdq", "kxnord", "kxnorq", "kxord", "kxorq",
}

# EVEX-encoded doubleword/quadword instructions that require AVX-512DQ (NOT gated by Linux RTCD!).
AVX512DQ_MNEMONICS = {
    "vpmullq",
    "vandps", "vandpd", "vandnps", "vandnpd",
    "vorps", "vorpd", "vxorps", "vxorpd",
    "vcvtqq2ps", "vcvtqq2pd", "vcvtuqq2ps", "vcvtuqq2pd",
    "vcvtps2qq", "vcvtpd2qq", "vcvtps2uqq", "vcvtpd2uqq",
    "vcvttps2qq", "vcvttpd2qq", "vcvttps2uqq", "vcvttpd2uqq",
    "vextractf32x8", "vextracti32x8", "vinsertf32x8", "vinserti32x8",
    "vextractf64x2", "vextracti64x2", "vinsertf64x2", "vinserti64x2",
    "vbroadcastf32x2", "vbroadcastf64x2", "vbroadcasti32x2", "vbroadcasti64x2",
    "vfpclassps", "vfpclasspd", "vfpclassss", "vfpclasssd",
    "vrangeps", "vrangepd", "vrangess", "vrangesd",
    "vreduceps", "vreducepd", "vreducess", "vreducesd",
    "vpmovm2d", "vpmovm2q", "vpmovd2m", "vpmovq2m",
}

AVX512DQ_OPMASK_MNEMONICS = {
    "kmovb", "kaddb", "kaddw", "kandb", "kandnb", "knotb", "korb",
    "kortestb", "kshiftlb", "kshiftrb", "ktestb", "ktestw", "kxnorb", "kxorb",
}

BMI_MNEMONICS = {
    "andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt",
    "bzhi", "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx",
}

POST_SSE2_MNEMONICS = {
    "addsubpd", "addsubps", "haddpd", "haddps", "hsubpd", "hsubps",
    "lddqu", "movddup", "movshdup", "movsldup",
    "pabsb", "pabsd", "pabsw", "palignr", "phaddd", "phaddsw", "phaddw",
    "phsubd", "phsubsw", "phsubw", "pmaddubsw", "pmulhrsw", "pshufb",
    "psignb", "psignd", "psignw",
    "blendpd", "blendps", "blendvpd", "blendvps", "pblendw", "pblendvb",
    "pinsrb", "pinsrd", "pinsrq", "pextrb", "pextrd", "pextrq",
    "packusdw", "pcmpeqq", "pmaxsb", "pmaxsd", "pmaxud", "pmaxuw",
    "pminsb", "pminsd", "pminud", "pminuw",
    "pmovsxbd", "pmovsxbq", "pmovsxbw", "pmovsxdq", "pmovsxwd", "pmovsxwq",
    "pmovzxbd", "pmovzxbq", "pmovzxbw", "pmovzxdq", "pmovzxwd", "pmovzxwq",
    "pmuldq", "pmulld", "ptest", "roundpd", "roundps", "roundsd", "roundss",
    "crc32", "crc32b", "crc32w", "crc32l", "crc32q",
    "pcmpestri", "pcmpestrm", "pcmpistri", "pcmpistrm", "pcmpgtq",
    "popcnt", "popcntw", "popcntl", "popcntq",
    "aesenc", "aesenclast", "aesdec", "aesdeclast", "aesimc", "aeskeygenassist",
    "pclmulqdq",
}

LEGACY_SSE_OPCODES = {
    0x10, 0x11, 0x28, 0x29, 0x58, 0x59, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67,
    0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75,
    0x76, 0x7E, 0x7F, 0xC2, 0xC6, 0xD4, 0xD5, 0xD6, 0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD,
    0xDE, 0xDF, 0xE0, 0xE3, 0xE4, 0xE5, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF,
    0xF4, 0xF5, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE,
}

COMMENT_RE = re.compile(r"#.*$")
HEX_ADDR_RE = re.compile(r"0[xX][0-9a-fA-F]+")
# Require mnemonic to begin with a letter so wrapped GNU objdump continuation lines are never parsed as insns.
INSN_LINE_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}\s+)+)\s*([a-zA-Z].*)$")


def is_compat_bsf_tzcnt(raw_bytes: list[int]) -> bool:
    """F3 [REX] 0F BC executes as BSF on pre-BMI1 CPUs (valid on baseline x86-64)."""
    if len(raw_bytes) >= 3 and raw_bytes[0] == 0xF3:
        if raw_bytes[1] == 0x0F and raw_bytes[2] == 0xBC:
            return True
        if len(raw_bytes) >= 4 and 0x40 <= raw_bytes[1] <= 0x4F and raw_bytes[2] == 0x0F and raw_bytes[3] == 0xBC:
            return True
    return False


def classify_insn(raw_bytes: list[int], mn: str) -> dict[str, bool]:
    is_vex = bool(raw_bytes) and raw_bytes[0] in (0xC4, 0xC5)
    is_evex = bool(raw_bytes) and raw_bytes[0] == 0x62
    is_avx512bw = (is_evex and mn in AVX512BW_MNEMONICS) or (mn in AVX512BW_OPMASK_MNEMONICS)
    is_avx512dq = (is_evex and mn in AVX512DQ_MNEMONICS) or (mn in AVX512DQ_OPMASK_MNEMONICS)
    is_bmi = (mn in BMI_MNEMONICS) and not is_compat_bsf_tzcnt(raw_bytes)
    is_post_sse2 = (not is_vex and not is_evex) and (mn in POST_SSE2_MNEMONICS)
    # Detect legacy non-VEX/EVEX SSE vector instruction (0F <opc> with optional 66/F2/F3 prefix).
    idx = 0
    if idx < len(raw_bytes) and raw_bytes[idx] in (0x66, 0xF2, 0xF3):
        idx += 1
    if idx < len(raw_bytes) and 0x40 <= raw_bytes[idx] <= 0x4F:
        idx += 1
    is_legacy_sse = (
        not is_vex
        and not is_evex
        and idx + 1 < len(raw_bytes)
        and raw_bytes[idx] == 0x0F
        and raw_bytes[idx + 1] in LEGACY_SSE_OPCODES
    )
    return {
        "vex": is_vex,
        "evex": is_evex,
        "avx512bw": is_avx512bw,
        "avx512dq": is_avx512dq,
        "bmi": is_bmi,
        "post_sse2": is_post_sse2,
        "legacy_sse": is_legacy_sse,
        "vzeroupper": mn == "vzeroupper",
    }


def decoder_self_test() -> None:
    """Synthetic self-checks ensuring BW, DQ, VEX, EVEX, and BMI classifiers cannot regress silently."""
    assert classify_insn([0x62, 0xF2, 0x7D, 0x48, 0x00, 0xC1], "vpshufb")["avx512bw"]
    assert not classify_insn([0x62, 0xF2, 0x7D, 0x48, 0x00, 0xC1], "vpshufb")["avx512dq"]
    assert classify_insn([0x62, 0xF1, 0x7C, 0x48, 0x54, 0xC1], "vandps")["avx512dq"]
    assert classify_insn([0x62, 0xF3, 0x7D, 0x48, 0x3B, 0xC1, 0x01], "vextracti32x8")["avx512dq"]
    assert classify_insn([0x62, 0xF3, 0x7D, 0x48, 0x3A, 0xC1, 0x01], "vinserti32x8")["avx512dq"]
    assert classify_insn([0xC5, 0xF8, 0x92, 0xC0], "kmovb")["avx512dq"]
    assert classify_insn([0xC4, 0xE2, 0x78, 0xF7, 0xC1], "shlx")["bmi"]
    assert classify_insn([0x66, 0x0F, 0xF5, 0xC1], "pmaddwd")["legacy_sse"]
    # Wrapped continuation line from GNU objdump must NOT match INSN_LINE_RE.
    assert INSN_LINE_RE.match("  7c6:\t62 08 ") is None


def parse_archive_objects(
    objdump: str, archive: str, pattern: str, khasher: "hashlib._Hash"
) -> tuple[dict[str, list[str]], str]:
    cmd = [objdump, "-d", archive]
    if "llvm" not in pathlib.Path(objdump).name.lower():
        cmd = [objdump, "-dw", archive]
    assembly = subprocess.check_output(cmd, text=True)
    objects: dict[str, list[str]] = {}
    architecture = ""
    current = None
    obj_re = re.compile(pattern)

    for line in assembly.splitlines():
        if "file format" in line:
            match = obj_re.search(line)
            current = objects.setdefault(match[1], []) if match else None
            if match and not architecture:
                architecture = line.split("file format", 1)[1]
            if match:
                khasher.update(f"==={match[1]}===\n".encode())
        elif current is not None:
            current.append(line)
            if m := INSN_LINE_RE.match(line):
                raw_hex = " ".join(m[1].split())
                insn = HEX_ADDR_RE.sub("0x?", COMMENT_RE.sub("", m[2]).strip())
                khasher.update(f"{raw_hex}|{insn.lower()}\n".encode())
    return objects, architecture


def analyze_tu(lines: list[str]) -> tuple[dict[str, int], str]:
    counts = {
        "vex": 0, "evex": 0, "avx512bw": 0, "avx512dq": 0,
        "bmi": 0, "post_sse2": 0, "legacy_sse": 0, "vzeroupper": 0,
    }
    for line in lines:
        m = INSN_LINE_RE.match(line)
        if not m:
            continue
        raw_bytes = [int(tok, 16) for tok in m[1].split()]
        insn = m[2].strip().split()
        if not insn:
            continue
        mn = insn[0].lower()
        flags = classify_insn(raw_bytes, mn)
        for k, v in flags.items():
            if v:
                counts[k] += 1
    return counts, "\n".join(lines)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"ISA PURITY FAILURE: {message}")


def write_cache_atomic(cache_path: pathlib.Path, payload: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(cache_path.parent), prefix=".tmp_isa_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, sort_keys=True)
        os.replace(tmp_name, cache_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def check_tc_dispatch_contract(dispatch_path: pathlib.Path) -> None:
    """Verify tc_dispatch.cpp CPUID/XCR0 checks match AVX2 + AVX-512F/BW/VL TU policies."""
    require(dispatch_path.is_file(), f"missing tilecodec dispatch source: {dispatch_path}")
    src = dispatch_path.read_text(encoding="utf-8")
    m = re.search(r"detect_impl\s*\(\s*\)\s*\{", src)
    require(m is not None, "tc_dispatch.cpp missing detect_impl()")
    depth = 0
    start = m.end() - 1
    body = None
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                body = src[start:i + 1]
                break
    require(body is not None, "tc_dispatch.cpp unterminated detect_impl()")
    reqs = [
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
    ]
    for label, pat in reqs:
        require(re.search(pat, body) is not None, f"tc_dispatch.cpp detect_impl() missing: {label}")


def audit_tilecodec(
    tc_objects: dict[str, list[str]], tc_arch: str, tc_dispatch: str
) -> None:
    if "aarch64" in tc_arch or "arm64" in tc_arch:
        neon_lines = tc_objects.get("tc_neon", [])
        require(bool(neon_lines), "missing tc_neon object in hwvideo_tilecodec")
        neon_asm = "\n".join(neon_lines)
        require(re.search(r"\b(ld4|st4)\b", neon_asm) is not None, "tc_neon missing NEON ld4/st4")
        print("hwvideo_tilecodec ARM64 NEON ISA purity checks passed")
        return

    baseline_names = ("tc_dispatch", "tc_scalar", "tc_entropy", "tc_codec", "hybrid_pipeline")
    for name in baseline_names:
        lines = tc_objects.get(name, [])
        require(bool(lines), f"missing {name} object in hwvideo_tilecodec")
        c, _ = analyze_tu(lines)
        require(c["vex"] == 0 and c["evex"] == 0, f"VEX/EVEX leaked into {name}")
        require(c["avx512bw"] == 0 and c["avx512dq"] == 0, f"AVX-512 leaked into {name}")
        require(c["post_sse2"] == 0, f"post-SSE2 instruction leaked into {name}")
        require(c["bmi"] == 0, f"BMI leaked into {name}")

    sse2_lines = tc_objects.get("tc_sse2", [])
    require(bool(sse2_lines), "missing tc_sse2 object in hwvideo_tilecodec")
    sse2_c, _ = analyze_tu(sse2_lines)
    require(sse2_c["vex"] == 0 and sse2_c["evex"] == 0, "VEX/EVEX leaked into tc_sse2")
    require(sse2_c["post_sse2"] == 0, "post-SSE2 instruction leaked into tc_sse2")
    require(sse2_c["bmi"] == 0, "BMI leaked into tc_sse2")
    require(sse2_c["legacy_sse"] > 0, "tc_sse2 missing SSE2 vector instructions")

    avx2_lines = tc_objects.get("tc_avx2", [])
    require(bool(avx2_lines), "missing tc_avx2 object in hwvideo_tilecodec")
    avx2_c, avx2_asm = analyze_tu(avx2_lines)
    require(avx2_c["evex"] == 0 and avx2_c["avx512bw"] == 0 and avx2_c["avx512dq"] == 0,
            "EVEX/AVX-512 leaked into tc_avx2")
    require(avx2_c["bmi"] == 0, "BMI leaked into tc_avx2")
    require(avx2_c["legacy_sse"] == 0, "legacy non-VEX SSE in tc_avx2")
    require(avx2_c["vzeroupper"] > 0, "tc_avx2 missing vzeroupper")
    require(re.search(r"\bymm\d+\b", avx2_asm) is not None, "tc_avx2 missing YMM instructions")

    avx512_lines = tc_objects.get("tc_avx512", [])
    require(bool(avx512_lines), "missing tc_avx512 object in hwvideo_tilecodec")
    avx512_c, avx512_asm = analyze_tu(avx512_lines)
    require(avx512_c["evex"] > 0, "tc_avx512 missing EVEX instructions")
    require(avx512_c["avx512dq"] == 0, f"ungated AVX-512DQ leaked into tc_avx512 ({avx512_c['avx512dq']})")
    require(avx512_c["bmi"] == 0, "BMI leaked into tc_avx512")
    require(avx512_c["legacy_sse"] == 0, "legacy non-VEX SSE in tc_avx512")
    require(avx512_c["vzeroupper"] > 0, "tc_avx512 missing vzeroupper")
    require(re.search(r"\bzmm\d+\b", avx512_asm) is not None, "tc_avx512 missing ZMM instructions")

    if tc_dispatch:
        check_tc_dispatch_contract(pathlib.Path(tc_dispatch))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objdump")
    parser.add_argument("archive")
    parser.add_argument("--tilecodec-archive", default="")
    parser.add_argument("--tc-dispatch", default="")
    parser.add_argument("--cache-dir", default="")
    args = parser.parse_args()

    decoder_self_test()
    khasher = hashlib.sha256()
    khasher.update(pathlib.Path(__file__).read_bytes())
    khasher.update(b"\x00")
    objects, architecture = parse_archive_objects(
        args.objdump,
        args.archive,
        r"\b(pixel_convert(?:_sse2|_sse41|_avx2|_avx512)?)\.cpp\.o(?:bj)?\)?:",
        khasher,
    )
    tc_objects: dict[str, list[str]] = {}
    tc_arch = ""
    if args.tilecodec_archive:
        tc_objects, tc_arch = parse_archive_objects(
            args.objdump,
            args.tilecodec_archive,
            r"\b(tc_(?:dispatch|scalar|entropy|codec|sse2|avx2|avx512|neon)|hybrid_pipeline)\.cpp\.o(?:bj)?\)?:",
            khasher,
        )
        if args.tc_dispatch and pathlib.Path(args.tc_dispatch).is_file():
            khasher.update(pathlib.Path(args.tc_dispatch).read_bytes())
    khash = khasher.hexdigest()

    cache_dir = args.cache_dir or os.environ.get("HWVIDEO_PROOF_CACHE", "")
    cache_path = pathlib.Path(cache_dir) / f"isa_{khash}.json" if cache_dir else None
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("status") == "PASS" and cached.get("khash") == khash:
                print(f"[CACHE HIT] K-hash={khash[:16]} (hwvideo pixel_convert_isa)")
                return
        except (OSError, json.JSONDecodeError):
            pass

    base_c, base = analyze_tu(objects.get("pixel_convert", []))
    require("active_simd_backend" in base and "rgb32_to_nv12" in base, "missing pixel_convert dispatch object")

    if "aarch64" in architecture or "arm64" in architecture:
        require(re.search(r"\bld4\b", base) is not None, "missing NEON vld4q deinterleave")
        if args.tilecodec_archive:
            audit_tilecodec(tc_objects, tc_arch, args.tc_dispatch)
        if cache_path:
            write_cache_atomic(cache_path, {"status": "PASS", "tool": "check_pixel_convert_isa", "khash": khash})
        print(f"hwvideo ARM64 NEON ISA purity checks passed (K-hash={khash[:16]})")
        return

    sse2_c, sse2 = analyze_tu(objects.get("pixel_convert_sse2", []))
    sse41_c, sse41 = analyze_tu(objects.get("pixel_convert_sse41", []))
    avx2_c, avx2 = analyze_tu(objects.get("pixel_convert_avx2", []))
    avx512_c, avx512 = analyze_tu(objects.get("pixel_convert_avx512", []))

    require("sse2_ops" in sse2, "missing pixel_convert_sse2 object")
    require("sse41_ops" in sse41, "missing pixel_convert_sse41 object")
    require("avx2_ops" in avx2, "missing pixel_convert_avx2 object")
    require("avx512_ops" in avx512, "missing pixel_convert_avx512 object")

    # 1. Baseline & SSE2: ZERO VEX/EVEX/BW/DQ/BMI/post-SSE2
    for name, c in (("pixel_convert", base_c), ("pixel_convert_sse2", sse2_c)):
        require(c["vex"] == 0 and c["evex"] == 0, f"VEX/EVEX leaked into {name}")
        require(c["post_sse2"] == 0, f"post-SSE2 instruction leaked into {name}")
        require(c["bmi"] == 0, f"BMI leaked into {name}")
    require(re.search(r"\bpmaddwd\b", sse2) is not None, "SSE2 kernel missing pmaddwd")

    # 2. SSE4.1: ZERO VEX/EVEX/BMI, must emit pshufb
    require(sse41_c["vex"] == 0 and sse41_c["evex"] == 0, "VEX/EVEX leaked into pixel_convert_sse41")
    require(sse41_c["bmi"] == 0, "BMI leaked into pixel_convert_sse41")
    require(re.search(r"\bpshufb\b", sse41) is not None, "SSE4.1 kernel missing pshufb")

    # 3. AVX2: ZERO EVEX/BW/DQ/BMI/legacy SSE, must emit YMM vpmaddwd + vzeroupper
    require(avx2_c["evex"] == 0 and avx2_c["avx512bw"] == 0 and avx2_c["avx512dq"] == 0,
            "EVEX/AVX-512 leaked into pixel_convert_avx2")
    require(avx2_c["bmi"] == 0, "BMI leaked into pixel_convert_avx2")
    require(avx2_c["legacy_sse"] == 0, "legacy non-VEX SSE in pixel_convert_avx2")
    require(avx2_c["vzeroupper"] > 0, "pixel_convert_avx2 missing vzeroupper")
    require(re.search(r"\bvpmaddwd\b.*ymm", avx2) is not None, "AVX2 kernel missing YMM vpmaddwd")

    # 4. AVX-512 (F+BW+VL): EVEX + BW present, ZERO AVX-512DQ (not gated!), ZERO BMI, ZERO legacy SSE, vzeroupper > 0
    require(avx512_c["evex"] > 0 and avx512_c["avx512bw"] > 0, "AVX-512 kernel missing EVEX/BW encoding")
    require(avx512_c["avx512dq"] == 0, f"ungated AVX-512DQ leaked into pixel_convert_avx512 ({avx512_c['avx512dq']})")
    require(avx512_c["bmi"] == 0, "BMI leaked into pixel_convert_avx512")
    require(avx512_c["legacy_sse"] == 0, "legacy non-VEX SSE in pixel_convert_avx512")
    require(avx512_c["vzeroupper"] > 0, "pixel_convert_avx512 missing vzeroupper")
    require(re.search(r"\bvpmaddwd\b.*zmm", avx512) is not None, "AVX-512 kernel missing ZMM vpmaddwd")
    require(re.search(r"\bvpmovusdb\b", avx512) is not None, "AVX-512 kernel missing vpmovusdb")

    if args.tilecodec_archive:
        audit_tilecodec(tc_objects, tc_arch, args.tc_dispatch)

    if cache_path:
        write_cache_atomic(cache_path, {"status": "PASS", "tool": "check_pixel_convert_isa", "khash": khash})
    tc_note = " + tilecodec 8-TU + tc_dispatch" if args.tilecodec_archive else ""
    print(f"hwvideo x86_64 5-TU{tc_note} strict EVEX BW/DQ ISA purity checks passed (K-hash={khash[:16]})")


if __name__ == "__main__":
    main()
