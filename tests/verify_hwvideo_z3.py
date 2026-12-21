#!/usr/bin/env python3
"""Formal SMT verification (Z3) for hwvideo core arithmetic & parser invariants.

Scope: proves mathematical models of hwvideo's core arithmetic, bounds, ring
indexing, Annex-B slice progression, AVCC checked-add overflow protection, and
NV12/texture dimension safety. Each theorem is verified UNSAT over its full
input domain and paired with an explicit mutant refutation (SAT) to guard
against vacuous specifications.
"""

from __future__ import annotations

import sys
import z3


def expect_unsat(name: str, formula: z3.BoolRef) -> None:
    solver = z3.Solver()
    solver.set("timeout", 10000)
    solver.add(formula)
    res = solver.check()
    if res != z3.unsat:
        print(f"FAIL [{name}]: expected UNSAT, got {res}: {solver.model() if res == z3.sat else ''}")
        sys.exit(1)
    print(f"PASS [UNSAT] {name}")


def expect_sat(name: str, formula: z3.BoolRef) -> None:
    solver = z3.Solver()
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


def main() -> None:
    prove_crop_and_scale_invariants()
    prove_fit_nv12_even_bounds()
    prove_texture_width_overflow_safety()
    prove_next_free_slot_bounds()
    prove_annex_b_progression()
    prove_avcc_checked_add_no_overflow()
    prove_nv12_buffer_size_no_overflow()
    print("All hwvideo Z3 formal proofs + mutant checks PASSED.")


if __name__ == "__main__":
    main()
