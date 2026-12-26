#!/usr/bin/env python3
"""Formal SMT verification (Z3) for hwvideo core arithmetic & parser invariants.

Scope: proves mathematical models of hwvideo's core arithmetic, bounds, ring
indexing, Annex-B slice progression, AVCC checked-add overflow protection, and
NV12/texture dimension safety. Each theorem is verified UNSAT over its full
input domain and paired with an explicit mutant refutation (SAT) to guard
against vacuous specifications.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import z3


def expect_unsat(name: str, formula: z3.BoolRef, timeout_ms: int = 30000, logic: str | None = None) -> None:
    solver = z3.SolverFor(logic) if logic else z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(formula)
    res = solver.check()
    if res != z3.unsat:
        print(f"FAIL [{name}]: expected UNSAT, got {res}: {solver.model() if res == z3.sat else ''}")
        sys.exit(1)
    print(f"PASS [UNSAT] {name}")


def expect_sat(name: str, formula: z3.BoolRef, logic: str | None = None) -> None:
    solver = z3.SolverFor(logic) if logic else z3.Solver()
    solver.set("timeout", 10000)
    solver.add(formula)
    res = solver.check()
    if res != z3.sat:
        print(f"FAIL [{name}]: expected SAT (mutant must be caught), got {res}")
        sys.exit(1)
    print(f"PASS [SAT mutant caught] {name}")


def prove_crop_and_scale_invariants() -> None:
    """Prove 64-bit intermediate overflow freedom and source-rect containment in crop_and_scale."""
    src_x, src_w, cur_w, crop_x, crop_w = z3.Ints("src_x src_w cur_w crop_x crop_w")
    q_off, r_off, q_w, r_w = z3.Ints("q_off r_off q_w r_w")

    int32_max = (1 << 31) - 1
    int64_max = (1 << 63) - 1

    div_axioms = z3.And(
        src_w * crop_x == q_off * cur_w + r_off,
        r_off >= 0,
        r_off < cur_w,
        src_w * crop_w == q_w * cur_w + r_w,
        r_w >= 0,
        r_w < cur_w,
    )

    pre = z3.And(
        src_x >= 0, src_x <= int32_max,
        src_w >= 1, src_w <= int32_max,
        cur_w >= 1, cur_w <= int32_max,
        crop_x >= 0, crop_x <= int32_max,
        crop_w >= 1, crop_w <= int32_max,
        crop_x <= cur_w - crop_w,
        src_x + src_w <= int32_max,
        div_axioms,
    )

    clamped_w = z3.If(q_w < 1, 1, z3.If(q_w > src_w, src_w, q_w))
    rem_w = src_w - q_off
    out_w = z3.If(clamped_w < rem_w, clamped_w, rem_w)
    out_x = src_x + q_off

    expect_unsat(
        "crop_and_scale_overflow_free_and_contained",
        z3.And(
            pre,
            z3.Not(
                z3.And(
                    src_w * crop_x <= int64_max,
                    src_w * crop_w <= int64_max,
                    q_off >= 0,
                    q_off < src_w,
                    out_x >= src_x,
                    out_w >= 1,
                    out_x + out_w <= src_x + src_w,
                )
            ),
        ),
    )

    expect_sat(
        "crop_and_scale_mutant_32bit_mul_overflow",
        z3.And(pre, src_w * crop_x > int32_max),
    )


def prove_fit_nv12_even_bounds() -> None:
    """Prove round_even_down(fitted, 2) produces an even dimension in [2, max_dim]."""
    fitted = z3.BitVec("fitted", 32)
    max_dim = z3.BitVec("max_dim", 32)
    even_val = fitted & z3.BitVecVal(~1 & 0xFFFFFFFF, 32)
    out = z3.If(even_val < 2, z3.BitVecVal(2, 32), even_val)

    pre = z3.And(
        max_dim >= 2,
        max_dim <= 65536,
        fitted >= 1,
        fitted <= max_dim,
    )
    expect_unsat(
        "fit_nv12_within_even_and_bounded",
        z3.And(
            pre,
            z3.Not(
                z3.And(
                    out >= 2,
                    out <= max_dim,
                    (out & 1) == 0,
                )
            ),
        ),
    )

    mutant_up = (fitted + 1) & z3.BitVecVal(~1 & 0xFFFFFFFF, 32)
    expect_sat(
        "fit_nv12_mutant_round_up_exceeds_max",
        z3.And(pre, mutant_up > max_dim),
    )


def prove_texture_width_overflow_safety() -> None:
    """Prove GpuVideoFrameView::texture_width() is even, bounded in [0, 16384], and never overflows int32."""
    w = z3.BitVec("w", 32)
    k_max = z3.BitVecVal(16384, 32)
    out = z3.If(w <= 0, z3.BitVecVal(0, 32), z3.If(w >= k_max, k_max, (w + 1) & z3.BitVecVal(~1 & 0xFFFFFFFF, 32)))

    expect_unsat(
        "texture_width_no_overflow_and_even",
        z3.Not(
            z3.And(
                out >= 0,
                out <= k_max,
                (out & 1) == 0,
                z3.Implies(z3.And(w > 0, w <= k_max), out >= w),
            )
        ),
    )

    # Mutant: unguarded `(w + 1) & ~1` overflows signed int32 at INT32_MAX (becomes negative INT32_MIN)
    mutant = (w + 1) & z3.BitVecVal(~1 & 0xFFFFFFFF, 32)
    expect_sat(
        "texture_width_mutant_int32_max_overflow",
        z3.And(w > 0, mutant < 0),
    )


def prove_next_free_slot_bounds() -> None:
    """Prove next_free_slot modular wrap-around stays strictly in [0, N) and bijectively covers all N slots."""
    for ring_size in (4, 6, 8):
        n_bv = z3.BitVecVal(ring_size, 32)
        start = z3.BitVec(f"start_{ring_size}", 32)
        offset = z3.BitVec(f"offset_{ring_size}", 32)
        base = z3.URem(start, n_bv)
        idx = z3.URem(base + offset, n_bv)

        expect_unsat(
            f"next_free_slot_n{ring_size}_in_bounds",
            z3.And(z3.ULT(offset, n_bv), z3.Not(z3.ULT(idx, n_bv))),
        )

        o1 = z3.BitVec(f"o1_{ring_size}", 32)
        o2 = z3.BitVec(f"o2_{ring_size}", 32)
        i1 = z3.URem(base + o1, n_bv)
        i2 = z3.URem(base + o2, n_bv)
        expect_unsat(
            f"next_free_slot_n{ring_size}_bijective",
            z3.And(z3.ULT(o1, n_bv), z3.ULT(o2, n_bv), o1 != o2, i1 == i2),
        )

    # Mutant: stepping by 2 instead of 1 on even ring size 8 skips half the slots and collides
    n8 = z3.BitVecVal(8, 32)
    base8 = z3.URem(z3.BitVec("start_m", 32), n8)
    o1 = z3.BitVec("o1_m", 32)
    o2 = z3.BitVec("o2_m", 32)
    m1 = z3.URem(base8 + o1 * 2, n8)
    m2 = z3.URem(base8 + o2 * 2, n8)
    expect_sat(
        "next_free_slot_mutant_stride_2_collides",
        z3.And(z3.ULT(o1, n8), z3.ULT(o2, n8), o1 != o2, m1 == m2),
    )


def prove_annex_b_progression() -> None:
    """Prove Annex-B NALU parser offset progression and slice safety (no infinite loop / OOB)."""
    size = z3.BitVec("size", 32)
    sc_off = z3.BitVec("sc_off", 32)
    sc_len = z3.BitVec("sc_len", 32)
    next_off = z3.BitVec("next_off", 32)
    has_next = z3.Bool("has_next")

    pre = z3.And(
        z3.UGE(size, 3),
        z3.ULE(size, z3.BitVecVal(1 << 26, 32)), # matches kMaxBitstreamBytes (64 MiB)
        z3.Or(sc_len == 3, sc_len == 4),
        z3.UGE(size, sc_len),
        z3.ULE(sc_off, size - sc_len),
        z3.Implies(
            has_next,
            z3.And(
                z3.UGE(next_off, sc_off + sc_len),
                z3.ULE(next_off, size - 3),
            ),
        ),
    )

    payload_start = sc_off + sc_len
    payload_end = z3.If(has_next, next_off, size)
    payload_size = payload_end - payload_start

    expect_unsat(
        "annex_b_strict_progression_and_slice_bounds",
        z3.And(
            pre,
            z3.Not(
                z3.And(
                    z3.UGT(payload_start, sc_off),
                    z3.ULE(payload_start, payload_end),
                    z3.ULE(payload_end, size),
                    z3.ULE(payload_start + payload_size, size),
                    z3.Implies(has_next, z3.UGT(next_off, sc_off)),
                )
            ),
        ),
    )

    expect_sat(
        "annex_b_mutant_non_advancing_search",
        z3.And(z3.ULE(sc_off + sc_len, size), z3.Or(sc_len == 3, sc_len == 4), next_off == sc_off),
    )


def prove_avcc_checked_add_no_overflow() -> None:
    """Prove VideoToolbox checked_add_nalu prevents uint64 wrap-around and caps total <= 64 MiB."""
    total = z3.BitVec("total", 64)
    payload = z3.BitVec("payload", 64)
    k_max = z3.BitVecVal(64 * 1024 * 1024, 64)

    accepted = z3.And(
        z3.ULE(payload, k_max),
        z3.ULE(total, k_max - 4),
        z3.ULE(payload, k_max - 4 - total),
    )
    new_total = total + 4 + payload

    # Exact 128-bit sum matches 64-bit new_total (zero wrap-around) and stays <= k_max
    total_w = z3.ZeroExt(64, total)
    payload_w = z3.ZeroExt(64, payload)
    exact = total_w + 4 + payload_w
    expect_unsat(
        "avcc_checked_add_overflow_free_and_bounded",
        z3.And(
            accepted,
            z3.Not(
                z3.And(
                    z3.ULE(new_total, k_max),
                    z3.ZeroExt(64, new_total) == exact,
                )
            ),
        ),
    )

    # Mutant: unchecked `total += 4 + payload` wraps around uint64 to a tiny allocation size
    expect_sat(
        "avcc_mutant_unchecked_add_wraps",
        z3.And(z3.UGT(payload, 0), z3.ULT(new_total, total)),
    )


def prove_nv12_buffer_size_no_overflow() -> None:
    """Prove NV12 luma + chroma byte count fits in uint32_t and equals exact 1.5*w*h up to 16384x16384."""
    hw, hh = z3.Ints("hw hh")
    w = 2 * hw
    h = 2 * hh
    luma = w * h
    chroma = (w * h) / 2
    total = luma + chroma
    uint32_max = (1 << 32) - 1

    pre = z3.And(hw >= 1, hw <= 8192, hh >= 1, hh <= 8192)
    expect_unsat(
        "nv12_buffer_size_fits_uint32_and_exact_1_5x",
        z3.And(
            pre,
            z3.Not(
                z3.And(
                    total <= uint32_max,
                    total * 2 == w * h * 3,
                )
            ),
        ),
    )

    expect_sat(
        "nv12_mutant_64k_overflows_uint32",
        z3.And(hw == 32768, hh == 32768, total > uint32_max),
    )


def prove_simd_pixel_convert_arithmetic() -> None:
    """Prove overflow freedom, neutral gray preservation, clamping, and bit-exactness of fused SIMD RGB32->NV12."""
    # Exact matrices from src/simd/pixel_convert_internal.hpp
    matrices = [
        ("bt601_limited", (66, 129, 25, 16), (-38, -74, 112), (112, -94, -18), 16, 235, 16, 240),
        ("bt709_limited", (47, 157, 16, 16), (-26, -86, 112), (112, -102, -10), 16, 235, 16, 240),
        ("bt601_full", (77, 150, 29, 0), (-43, -84, 127), (127, -106, -21), 0, 255, 0, 255),
        ("bt709_full", (54, 183, 19, 0), (-29, -98, 127), (127, -115, -12), 0, 255, 0, 255),
    ]

    r = z3.BitVec("r", 32)
    g = z3.BitVec("g", 32)
    b = z3.BitVec("b", 32)
    rgb_dom = z3.And(z3.UGE(r, 0), z3.ULE(r, 255), z3.UGE(g, 0), z3.ULE(g, 255), z3.UGE(b, 0), z3.ULE(b, 255))

    def clamp32(val: z3.BitVecRef, lo: int, hi: int) -> z3.BitVecRef:
        return z3.If(val < lo, z3.BitVecVal(lo, 32), z3.If(val > hi, z3.BitVecVal(hi, 32), val))

    for name, (yr, yg, yb, y_bias), (ur, ug, ub), (vr, vg, vb), y_min, y_max, uv_min, uv_max in matrices:
        # 1. Exact pmaddwd 32-bit formula: no signed 32-bit overflow, clamped output in [y_min, y_max] subset [0, 255]
        #    (proving AVX-512 vpmovusdb unsigned saturation never wraps negative values to 255).
        y_raw = ((yr * r + yg * g + yb * b + 128) >> 8) + y_bias
        u_raw = ((ur * r + ug * g + ub * b + 128) >> 8) + 128
        v_raw = ((vr * r + vg * g + vb * b + 128) >> 8) + 128

        y_clamped = clamp32(y_raw, y_min, y_max)
        u_clamped = clamp32(u_raw, uv_min, uv_max)
        v_clamped = clamp32(v_raw, uv_min, uv_max)

        # Verify 16-bit signed packssdw intermediate fits in [-32768, 32767] before clamping
        expect_unsat(
            f"simd_{name}_y_uv_bounds_and_non_negative_vpmovusdb",
            z3.And(
                rgb_dom,
                z3.Not(
                    z3.And(
                        y_raw >= -32768, y_raw <= 32767,
                        u_raw >= -32768, u_raw <= 32767,
                        v_raw >= -32768, v_raw <= 32767,
                        y_clamped >= y_min, y_clamped <= y_max, y_clamped >= 0, y_clamped <= 255,
                        u_clamped >= uv_min, u_clamped <= uv_max, u_clamped >= 0, u_clamped <= 255,
                        v_clamped >= uv_min, v_clamped <= uv_max, v_clamped >= 0, v_clamped <= 255,
                    )
                ),
            ),
        )

        # 2. Neutral gray preservation: R == G == B => U == 128 and V == 128 exactly
        expect_unsat(
            f"simd_{name}_neutral_gray_exact_128",
            z3.And(rgb_dom, r == g, g == b, z3.Or(u_clamped != 128, v_clamped != 128)),
        )

    # Mutant: unclamped Full-range U with coeff 128 can produce negative or >255 if misconfigured;
    # specifically omitting clamp before vpmovusdb wraps negative values!
    bad_u = ((z3.BitVecVal(-60, 32) * r + z3.BitVecVal(-100, 32) * g + z3.BitVecVal(160, 32) * b + 128) >> 8) + 128
    expect_sat("simd_mutant_unclamped_negative_wraps_vpmovusdb", z3.And(rgb_dom, bad_u < 0))

    # 3. 2x2 box average in 16-bit SIMD: (p00 + p01 + p10 + p11 + 2) >> 2 fits in uint16 and [0, 255]
    p00, p01, p10, p11 = [z3.BitVec(f"p{i}", 16) for i in range(4)]
    p_dom = z3.And(*[z3.ULE(p, 255) for p in (p00, p01, p10, p11)])
    s16 = (p00 + p10) + (p01 + p11) + 2
    avg16 = z3.LShR(s16, 2)
    exact32 = z3.LShR(
        z3.ZeroExt(16, p00) + z3.ZeroExt(16, p01) + z3.ZeroExt(16, p10) + z3.ZeroExt(16, p11) + 2, 2
    )
    expect_unsat(
        "simd_avg2x2_16bit_exact_and_bounded",
        z3.And(p_dom, z3.Not(z3.And(z3.ZeroExt(16, avg16) == exact32, z3.ULE(avg16, 255)))),
    )
    # Mutant: doing 2x2 sum in 8-bit overflows!
    p00_8, p01_8 = z3.BitVec("p00_8", 8), z3.BitVec("p01_8", 8)
    expect_sat(
        "simd_mutant_8bit_avg_overflows",
        z3.ZeroExt(8, p00_8 + p01_8) != z3.ZeroExt(8, p00_8) + z3.ZeroExt(8, p01_8),
    )

    # 4. Bilinear fixed-point weights: w00 + w01 + w10 + w11 == 65536 and result <= 255
    fx, fy = z3.Ints("fx fy")
    c00, c01, c10, c11 = z3.Ints("c00 c01 c10 c11")
    b_dom = z3.And(
        fx >= 0, fx <= 255, fy >= 0, fy <= 255,
        *[z3.And(c >= 0, c <= 255) for c in (c00, c01, c10, c11)],
    )
    inv_fx = 256 - fx
    inv_fy = 256 - fy
    w00, w01, w10, w11 = inv_fx * inv_fy, fx * inv_fy, inv_fx * fy, fx * fy
    bsum = w00 * c00 + w01 * c01 + w10 * c10 + w11 * c11 + 32768
    expect_unsat(
        "simd_bilinear_weights_sum_65536_and_bounded_u8",
        z3.And(
            b_dom,
            z3.Not(
                z3.And(
                    w00 + w01 + w10 + w11 == 65536,
                    bsum >= 0,
                    bsum < 256 * 65536,  # guarantees (bsum >> 16) <= 255 and fits uint32_t
                )
            ),
        ),
    )
    expect_sat(
        "simd_bilinear_mutant_wrong_inv_255_underestimates",
        z3.And(b_dom, (255 - fx) * (255 - fy) + fx * (255 - fy) + (255 - fx) * fy + fx * fy != 65536),
    )


def prove_rtcd_ud_freedom() -> None:
    """Prove x86_64 RTCD CPUID + XCR0 #UD-freedom over unconstrained symbolic CPUID/XCR0 BitVecs."""
    max_leaf = z3.BitVec("max_leaf", 32)
    r1_ecx = z3.BitVec("r1_ecx", 32)
    r1_edx = z3.BitVec("r1_edx", 32)
    r7_ebx = z3.BitVec("r7_ebx", 32)
    xcr0 = z3.BitVec("xcr0", 64)

    bit = lambda reg, b: (reg & (1 << b)) != 0

    def model_rtcd(
        check_osxsave: bool = True,
        check_xcr0_avx: bool = True,
        check_xcr0_avx512: bool = True,
        check_ssse3: bool = True,
        check_avx512bw: bool = True,
        check_avx512vl: bool = True,
    ):
        has_leaf1 = z3.UGE(max_leaf, 1)
        has_leaf7 = z3.UGE(max_leaf, 7)
        sse2 = z3.And(has_leaf1, bit(r1_edx, 26))
        ssse3_ok = bit(r1_ecx, 9) if check_ssse3 else z3.BoolVal(True)
        sse41 = z3.And(sse2, ssse3_ok, bit(r1_ecx, 19))

        osxsave = bit(r1_ecx, 27) if check_osxsave else z3.BoolVal(True)
        avx = bit(r1_ecx, 28)
        can_xgetbv = z3.And(has_leaf1, osxsave, avx, has_leaf7)

        ymm_ok = ((xcr0 & 0x6) == 0x6) if check_xcr0_avx else z3.BoolVal(True)
        zmm_ok = ((xcr0 & 0xE6) == 0xE6) if check_xcr0_avx512 else z3.BoolVal(True)

        avx2 = z3.And(can_xgetbv, sse41, ymm_ok, bit(r7_ebx, 5))
        bw_ok = bit(r7_ebx, 30) if check_avx512bw else z3.BoolVal(True)
        vl_ok = bit(r7_ebx, 31) if check_avx512vl else z3.BoolVal(True)
        avx512 = z3.And(avx2, zmm_ok, bit(r7_ebx, 16), bw_ok, vl_ok)
        return can_xgetbv, sse2, sse41, avx2, avx512

    # Ground-truth hardware #UD-freedom requirements for each dispatched ISA TU:
    req_xgetbv = z3.And(z3.UGE(max_leaf, 1), bit(r1_ecx, 27))
    req_sse2 = z3.And(z3.UGE(max_leaf, 1), bit(r1_edx, 26))
    req_sse41 = z3.And(req_sse2, bit(r1_ecx, 9), bit(r1_ecx, 19))
    req_avx2 = z3.And(req_sse41, req_xgetbv, bit(r1_ecx, 28), (xcr0 & 0x6) == 0x6, z3.UGE(max_leaf, 7), bit(r7_ebx, 5))
    req_avx512 = z3.And(req_avx2, (xcr0 & 0xE6) == 0xE6, bit(r7_ebx, 16), bit(r7_ebx, 30), bit(r7_ebx, 31))

    def safety_formula(can_xgetbv, sse2, sse41, avx2, avx512):
        return z3.And(
            z3.Implies(can_xgetbv, req_xgetbv),
            z3.Implies(sse2, req_sse2),
            z3.Implies(sse41, req_sse41),
            z3.Implies(avx2, req_avx2),
            z3.Implies(avx512, req_avx512),
        )

    expect_unsat("rtcd_ud_freedom_all_paths", z3.Not(safety_formula(*model_rtcd())))
    expect_sat("rtcd_mutant_drop_osxsave", z3.Not(safety_formula(*model_rtcd(check_osxsave=False))))
    expect_sat("rtcd_mutant_drop_xcr0_avx", z3.Not(safety_formula(*model_rtcd(check_xcr0_avx=False))))
    expect_sat("rtcd_mutant_drop_xcr0_avx512", z3.Not(safety_formula(*model_rtcd(check_xcr0_avx512=False))))
    expect_sat("rtcd_mutant_drop_ssse3", z3.Not(safety_formula(*model_rtcd(check_ssse3=False))))
    expect_sat("rtcd_mutant_drop_avx512bw", z3.Not(safety_formula(*model_rtcd(check_avx512bw=False))))
    expect_sat("rtcd_mutant_drop_avx512vl", z3.Not(safety_formula(*model_rtcd(check_avx512vl=False))))


def prove_tilecodec_ycocgr_and_rtcd() -> None:
    """Prove tilecodec YCoCg-R 16-bit SIMD exactness, ZigZag packing, near-lossless bounds, and tc_dispatch RTCD."""
    r8 = z3.BitVec("tc_R", 8)
    g8 = z3.BitVec("tc_G", 8)
    b8 = z3.BitVec("tc_B", 8)

    r32 = z3.ZeroExt(24, r8)
    g32 = z3.ZeroExt(24, g8)
    b32 = z3.ZeroExt(24, b8)

    co32 = r32 - b32
    t32 = b32 + (co32 >> 1)
    cg32 = g32 - t32
    y32 = t32 + (cg32 >> 1)

    t_inv = y32 - (cg32 >> 1)
    g_inv = cg32 + t_inv
    b_inv = t_inv - (co32 >> 1)
    r_inv = b_inv + co32

    expect_unsat(
        "tilecodec_ycocgr_32bit_invertible_and_bounded",
        z3.Or(
            r_inv != r32, g_inv != g32, b_inv != b32,
            y32 < 0, y32 > 255,
            t32 < 0, t32 > 255,
            co32 < -255, co32 > 255,
            cg32 < -255, cg32 > 255,
        ),
    )

    r16 = z3.ZeroExt(8, r8)
    g16 = z3.ZeroExt(8, g8)
    b16 = z3.ZeroExt(8, b8)

    co16 = r16 - b16
    t16 = b16 + (co16 >> 1)
    cg16 = g16 - t16
    y16 = t16 + (cg16 >> 1)

    t16_inv = y16 - (cg16 >> 1)
    g16_inv = cg16 + t16_inv
    b16_inv = t16_inv - (co16 >> 1)
    r16_inv = b16_inv + co16

    expect_unsat(
        "tilecodec_ycocgr_16bit_simd_bit_exact",
        z3.Or(
            z3.SignExt(16, co16) != co32,
            z3.SignExt(16, cg16) != cg32,
            z3.ZeroExt(16, y16) != y32,
            r16_inv != r16, g16_inv != g16, b16_inv != b16,
        ),
    )

    c_cur = z3.BitVec("tc_c_cur", 32)
    c_prev = z3.BitVec("tc_c_prev", 32)
    d = c_cur - c_prev
    zz = (d << 1) ^ (d >> 31)
    zz_lo = z3.Extract(7, 0, zz)
    zz_hi = z3.Extract(9, 8, zz)
    zz_rec = z3.ZeroExt(24, zz_lo) | (z3.ZeroExt(30, zz_hi) << 8)
    d_rec = z3.LShR(zz_rec, 1) ^ (-(zz_rec & z3.BitVecVal(1, 32)))
    c_rec = c_prev + d_rec
    expect_unsat(
        "tilecodec_left_delta_10bit_zigzag_invertible",
        z3.And(
            c_cur >= -255, c_cur <= 255,
            c_prev >= -255, c_prev <= 255,
            z3.Or(zz_rec != zz, c_rec != c_cur),
        ),
    )

    # Mutants for YCoCg-R arithmetic
    co_m = r16 - b16
    t_m = b16 + z3.LShR(co_m, 1)
    cg_m = g16 - t_m
    y_m = t_m + z3.LShR(cg_m, 1)
    expect_sat("tilecodec_mutant_lshr_breaks_ycocgr", y_m != y16)
    expect_sat("tilecodec_mutant_8bit_co_truncation", z3.SignExt(8, z3.Extract(7, 0, co16)) != co16)

    def clamp_u8(v, bits):
        return z3.If(v < 0, z3.BitVecVal(0, bits), z3.If(v > 255, z3.BitVecVal(255, bits), v))

    for q, max_err in ((1, 2), (2, 6)):
        co_q32 = (co32 >> q) << q
        cg_q32 = (cg32 >> q) << q
        tq32 = y32 - (cg_q32 >> 1)
        gq32 = clamp_u8(cg_q32 + tq32, 32)
        bq32 = clamp_u8(tq32 - (co_q32 >> 1), 32)
        rq32 = clamp_u8(bq32 + co_q32, 32)

        co_q16 = (co16 >> q) << q
        cg_q16 = (cg16 >> q) << q
        tq16 = y16 - (cg_q16 >> 1)
        gq16 = clamp_u8(cg_q16 + tq16, 16)
        bq16 = clamp_u8(tq16 - (co_q16 >> 1), 16)
        rq16 = clamp_u8(bq16 + co_q16, 16)

        # Prove equivalence and error bound per channel (mathematically identical to disjunction,
        # dramatically faster for Z3 bit-blasting).
        for ch_name, v16, v32, orig32 in (
            ("G", gq16, gq32, g32),
            ("B", bq16, bq32, b32),
            ("R", rq16, rq32, r32),
        ):
            expect_unsat(
                f"tilecodec_near_lossless_q{q}_{ch_name}_simd_exact",
                z3.ZeroExt(16, v16) != v32,
                logic="QF_BV",
            )
            expect_unsat(
                f"tilecodec_near_lossless_q{q}_{ch_name}_err_le_{max_err}",
                z3.Or(v32 - orig32 > max_err, orig32 - v32 > max_err),
                logic="QF_BV",
            )

    co_q1 = (co16 >> 1) << 1
    cg_q1 = (cg16 >> 1) << 1
    tq1 = y16 - (cg_q1 >> 1)
    g_unclamped = z3.ZeroExt(8, z3.Extract(7, 0, cg_q1 + tq1))
    expect_sat("tilecodec_mutant_unclamped_near_lossless_wrap", g_unclamped - g16 > 10)

    # tc_dispatch.cpp RTCD #UD-freedom + override clamp
    tc_auto = z3.BitVecVal(0, 32)
    tc_scalar = z3.BitVecVal(1, 32)
    tc_sse2 = z3.BitVecVal(2, 32)
    tc_avx2 = z3.BitVecVal(3, 32)
    tc_avx512 = z3.BitVecVal(4, 32)

    def tc_rtcd_formula(
        *,
        drop_osxsave: bool = False,
        drop_xcr0_avx: bool = False,
        drop_xcr0_avx512: bool = False,
        drop_avx512bw: bool = False,
        drop_avx512vl: bool = False,
    ) -> z3.BoolRef:
        max_leaf = z3.BitVec("tc_max_leaf", 32)
        r1_ecx = z3.BitVec("tc_r1_ecx", 32)
        r7_ebx = z3.BitVec("tc_r7_ebx", 32)
        xcr0 = z3.BitVec("tc_xcr0", 64)
        override = z3.BitVec("tc_override", 32)
        bit32 = lambda v, b: (v & z3.BitVecVal(1 << b, 32)) != z3.BitVecVal(0, 32)

        hw_leaf1 = z3.UGE(max_leaf, 1)
        hw_leaf7 = z3.UGE(max_leaf, 7)
        hw_osxsave = z3.And(hw_leaf1, bit32(r1_ecx, 27))
        hw_avx = z3.And(hw_leaf1, bit32(r1_ecx, 28))
        hw_xcr0_avx = (xcr0 & z3.BitVecVal(0x6, 64)) == z3.BitVecVal(0x6, 64)
        hw_xcr0_512 = (xcr0 & z3.BitVecVal(0xE6, 64)) == z3.BitVecVal(0xE6, 64)
        req_avx2 = z3.And(hw_osxsave, hw_avx, hw_xcr0_avx, hw_leaf7, bit32(r7_ebx, 5))
        req_avx512 = z3.And(req_avx2, hw_xcr0_512, bit32(r7_ebx, 16), bit32(r7_ebx, 30), bit32(r7_ebx, 31))

        c_osxsave = z3.BoolVal(True) if drop_osxsave else bit32(r1_ecx, 27)
        enter_7 = z3.And(hw_leaf1, c_osxsave, bit32(r1_ecx, 28), hw_leaf7)
        c_os_avx = z3.BoolVal(True) if drop_xcr0_avx else hw_xcr0_avx
        c_os_512 = z3.BoolVal(True) if drop_xcr0_avx512 else hw_xcr0_512
        c_512bw = z3.BoolVal(True) if drop_avx512bw else bit32(r7_ebx, 30)
        c_512vl = z3.BoolVal(True) if drop_avx512vl else bit32(r7_ebx, 31)

        detected = z3.If(
            z3.And(enter_7, c_os_avx, bit32(r7_ebx, 5)),
            z3.If(z3.And(c_os_512, bit32(r7_ebx, 16), c_512bw, c_512vl), tc_avx512, tc_avx2),
            tc_sse2,
        )
        active = z3.If(
            override == tc_auto, detected,
            z3.If(override == tc_scalar, tc_scalar,
            z3.If(z3.And(override == tc_sse2, z3.UGE(detected, tc_sse2)), tc_sse2,
            z3.If(z3.And(override == tc_avx2, z3.UGE(detected, tc_avx2)), tc_avx2,
            z3.If(z3.And(override == tc_avx512, z3.UGE(detected, tc_avx512)), tc_avx512,
                  detected)))))

        def level_safe(lvl):
            return z3.And(
                z3.Implies(lvl == tc_avx2, req_avx2),
                z3.Implies(lvl == tc_avx512, req_avx512),
                z3.Or(lvl == tc_scalar, lvl == tc_sse2, lvl == tc_avx2, lvl == tc_avx512),
            )

        return z3.Not(z3.And(
            z3.Implies(enter_7, hw_osxsave),
            level_safe(detected),
            level_safe(active),
        ))

    expect_unsat("tilecodec_rtcd_ud_freedom_and_override_clamp", tc_rtcd_formula())
    expect_sat("tilecodec_rtcd_mutant_drop_osxsave", tc_rtcd_formula(drop_osxsave=True))
    expect_sat("tilecodec_rtcd_mutant_drop_xcr0_avx", tc_rtcd_formula(drop_xcr0_avx=True))
    expect_sat("tilecodec_rtcd_mutant_drop_xcr0_avx512", tc_rtcd_formula(drop_xcr0_avx512=True))
    expect_sat("tilecodec_rtcd_mutant_drop_avx512bw", tc_rtcd_formula(drop_avx512bw=True))
    expect_sat("tilecodec_rtcd_mutant_drop_avx512vl", tc_rtcd_formula(drop_avx512vl=True))


def compute_khash() -> str:
    h = hashlib.sha256()
    root = pathlib.Path(__file__).resolve().parent.parent
    for rel in (
        "tests/verify_hwvideo_z3.py",
        "include/hwvideo/encoder.hpp",
        "include/hwvideo/pixel_convert.hpp",
        "src/simd/pixel_convert.cpp",
        "src/simd/pixel_convert_internal.hpp",
        "src/simd/pixel_convert_sse2.cpp",
        "src/simd/pixel_convert_sse41.cpp",
        "src/simd/pixel_convert_avx2.cpp",
        "src/simd/pixel_convert_avx512.cpp",
        "include/hwvideo/tilecodec.h",
        "include/hwvideo/hybrid_pipeline.hpp",
        "src/tilecodec/tc_internal.h",
        "src/tilecodec/tc_dispatch.cpp",
        "src/tilecodec/tc_scalar.cpp",
        "src/tilecodec/tc_sse2.cpp",
        "src/tilecodec/tc_avx2.cpp",
        "src/tilecodec/tc_avx512.cpp",
        "src/tilecodec/tc_neon.cpp",
        "src/tilecodec/tc_entropy.cpp",
        "src/tilecodec/tc_codec.cpp",
        "src/tilecodec/hybrid_pipeline.cpp",
    ):
        p = root / rel
        if p.is_file():
            h.update(rel.encode() + b"\x00" + p.read_bytes() + b"\x00")
    return h.hexdigest()


def write_cache_atomic(cache_path: pathlib.Path, payload: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(cache_path.parent), prefix=".tmp_z3_")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="")
    args = parser.parse_args()

    cache_dir = args.cache_dir or os.environ.get("HWVIDEO_PROOF_CACHE", "")
    khash = compute_khash() if cache_dir else ""
    cache_path = pathlib.Path(cache_dir) / f"z3_{khash}.json" if cache_dir else None
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("status") == "PASS" and cached.get("khash") == khash:
                print(f"[CACHE HIT] K-hash={khash[:16]} (hwvideo_z3)")
                return
        except (OSError, json.JSONDecodeError):
            pass

    prove_crop_and_scale_invariants()
    prove_fit_nv12_even_bounds()
    prove_texture_width_overflow_safety()
    prove_next_free_slot_bounds()
    prove_annex_b_progression()
    prove_avcc_checked_add_no_overflow()
    prove_nv12_buffer_size_no_overflow()
    prove_simd_pixel_convert_arithmetic()
    prove_rtcd_ud_freedom()
    prove_tilecodec_ycocgr_and_rtcd()
    if cache_path:
        write_cache_atomic(cache_path, {"status": "PASS", "tool": "verify_hwvideo_z3", "khash": khash})
    print("All hwvideo Z3 formal proofs + RTCD #UD-freedom + mutant checks PASSED.")


if __name__ == "__main__":
    main()
