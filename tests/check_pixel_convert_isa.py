"""Layer 3 Binary ISA Purity Check for hwvideo pixel_convert TUs (GNU or LLVM objdump)."""
import re
import subprocess
import sys

assembly = subprocess.check_output([sys.argv[1], "-d", sys.argv[2]], text=True)
objects: dict[str, list[str]] = {}
architecture = ""
current = None

for line in assembly.splitlines():
    if "file format" in line:
        match = re.search(r"\b(pixel_convert(?:_sse2|_sse41|_avx2|_avx512)?)\.cpp\.o(?:bj)?\)?:", line)
        current = objects.setdefault(match[1], []) if match else None
        if match and match[1] == "pixel_convert":
            architecture = line.split("file format", 1)[1]
    elif current is not None:
        current.append(line)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"ISA PURITY FAILURE: {message}")


base = "\n".join(objects.get("pixel_convert", []))
require("active_simd_backend" in base and "rgb32_to_nv12" in base, "missing pixel_convert dispatch object")

if "aarch64" in architecture or "arm64" in architecture:
    require(re.search(r"\bld4\b", base) is not None, "missing NEON vld4q deinterleave")
    print("hwvideo ARM64 NEON ISA purity checks passed")
    sys.exit(0)

sse2 = "\n".join(objects.get("pixel_convert_sse2", []))
sse41 = "\n".join(objects.get("pixel_convert_sse41", []))
avx2 = "\n".join(objects.get("pixel_convert_avx2", []))
avx512 = "\n".join(objects.get("pixel_convert_avx512", []))

require("sse2_ops" in sse2, "missing pixel_convert_sse2 object")
require("sse41_ops" in sse41, "missing pixel_convert_sse41 object")
require("avx2_ops" in avx2, "missing pixel_convert_avx2 object")
require("avx512_ops" in avx512, "missing pixel_convert_avx512 object")

# Raw byte prefix detectors for 64-bit x86_64:
#   VEX:  c4 / c5
#   EVEX: 62
VEX_OR_EVEX_RE = re.compile(r"^\s*[0-9a-f]+:\s+(?:c4|c5|62)\s", re.M)
EVEX_RE = re.compile(r"^\s*[0-9a-f]+:\s+62\s", re.M)
POST_SSE2_RE = re.compile(r"\b(?:pshufb|pblendw|pblendvb|palignr|pinsrb|pextrb|packusdw|pmaxsd|pminsd|pmuldq)\b")

# 1. Baseline & SSE2 TUs: ZERO VEX/EVEX and ZERO post-SSE2 instructions.
require(not VEX_OR_EVEX_RE.search(base), "VEX/EVEX leaked into baseline pixel_convert.cpp.o")
require(not POST_SSE2_RE.search(base), "post-SSE2 instruction leaked into baseline pixel_convert.cpp.o")
require(not VEX_OR_EVEX_RE.search(sse2), "VEX/EVEX leaked into pixel_convert_sse2.cpp.o")
require(not POST_SSE2_RE.search(sse2), "post-SSE2 instruction leaked into pixel_convert_sse2.cpp.o")
require(re.search(r"\bpmaddwd\b", sse2) is not None, "SSE2 kernel missing pmaddwd")

# 2. SSE4.1 TU: ZERO VEX/EVEX, must use SSE4.1/SSSE3 pshufb.
require(not VEX_OR_EVEX_RE.search(sse41), "VEX/EVEX leaked into pixel_convert_sse41.cpp.o")
require(re.search(r"\bpshufb\b", sse41) is not None, "SSE4.1 kernel missing pshufb")

# 3. AVX2 TU: ZERO EVEX, must use YMM vpmaddwd + vzeroupper, ZERO legacy non-VEX SSE vector instructions.
require(not EVEX_RE.search(avx2), "EVEX leaked into pixel_convert_avx2.cpp.o")
require(re.search(r"\bvpmaddwd\b.*ymm", avx2) is not None, "AVX2 kernel missing YMM vpmaddwd")
require("vzeroupper" in avx2, "AVX2 kernel missing vzeroupper")

# Check for legacy SSE vector instructions (non-v prefixed xmm vector ops) in AVX2 / AVX-512 TUs.
LEGACY_SSE_VEC_RE = re.compile(
    r"^\s*[0-9a-f]+:\s+(?:(?:66|f2|f3)\s+)?0f\s+(?:10|11|28|29|58|59|60|61|62|63|64|65|66|67|68|69|6a|6b|6c|6d|6e|6f|70|71|72|73|74|75|76|7e|7f|c2|c6|d4|d5|d6|d8|d9|da|db|dc|dd|de|df|e0|e3|e4|e5|e8|e9|ea|eb|ec|ed|ee|ef|f4|f5|f8|f9|fa|fb|fc|fd|fe)\s",
    re.M,
)
require(not LEGACY_SSE_VEC_RE.search(avx2), "legacy non-VEX SSE instruction in AVX2 TU (AVX-SSE stall risk)")

# 4. AVX-512 TU: must use ZMM EVEX vpmaddwd + vpmovusdb + vzeroupper, ZERO legacy SSE.
require(EVEX_RE.search(avx512) is not None, "AVX-512 kernel missing EVEX encoding")
require(re.search(r"\bvpmaddwd\b.*zmm", avx512) is not None, "AVX-512 kernel missing ZMM vpmaddwd")
require(re.search(r"\bvpmovusdb\b", avx512) is not None, "AVX-512 kernel missing vpmovusdb")
require("vzeroupper" in avx512, "AVX-512 kernel missing vzeroupper")
require(not LEGACY_SSE_VEC_RE.search(avx512), "legacy non-VEX SSE instruction in AVX-512 TU (AVX-SSE stall risk)")

print("hwvideo x86_64 5-TU ISA purity checks passed (scalar, sse2, sse4.1, avx2, avx512)")
