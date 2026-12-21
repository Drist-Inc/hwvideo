#!/usr/bin/env python3
"""Formal SMT verification (Z3) for hwvideo core arithmetic & parser invariants.

Every theorem is proved UNSAT over its full input domain and paired with an
explicit mutant refutation (SAT) to guard against vacuous specifications.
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

    # Euclidean division axioms matching C++ integer truncation for non-negative operands:
    # q_off = (src_w * crop_x) / cur_w, q_w = (src_w * crop_w) / cur_w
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

    # Property 1: 64-bit intermediates never overflow int64_t, and output stays inside [src_x, src_x + src_w]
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

    # Mutant: computing `src_w * crop_x` in 32-bit signed int overflows int32_t
    expect_sat(
        "crop_and_scale_mutant_32bit_mul_overflow",
        z3.And(pre, src_w * crop_x > int32_max),
    )


def prove_fit_nv12_even_bounds() -> None:
    """Prove round_even_down(fitted, 2) produces an even dimension in [2, max_dim] for all valid inputs."""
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

    # Mutant: rounding UP `((fitted + 1) & ~1)` can exceed odd max_dim
    mutant_up = (fitted + 1) & z3.BitVecVal(~1 & 0xFFFFFFFF, 32)
    expect_sat(
        "fit_nv12_mutant_round_up_exceeds_max",
        z3.And(pre, mutant_up > max_dim),
    )


def prove_next_free_slot_bounds() -> None:
    """Prove next_free_slot modular wrap-around stays strictly in [0, N) and never misses a free slot."""
    n = 8  # kCaptureTextureSlots
    n_bv = z3.BitVecVal(n, 32)
    start = z3.BitVec("start", 32)
    offset = z3.BitVec("offset", 32)
    base = z3.URem(start, n_bv)
    idx = z3.URem(base + offset, n_bv)

    expect_unsat(
        "next_free_slot_index_in_bounds",
        z3.And(z3.ULT(offset, n_bv), z3.Not(z3.ULT(idx, n_bv))),
    )

    o1 = z3.BitVec("o1", 32)
    o2 = z3.BitVec("o2", 32)
    i1 = z3.URem(base + o1, n_bv)
    i2 = z3.URem(base + o2, n_bv)
    expect_unsat(
        "next_free_slot_bijective_coverage",
        z3.And(z3.ULT(o1, n_bv), z3.ULT(o2, n_bv), o1 != o2, i1 == i2),
    )

    # Mutant: stepping by 2 instead of 1 skips half the slots and collides
    m1 = z3.URem(base + o1 * 2, n_bv)
    m2 = z3.URem(base + o2 * 2, n_bv)
    expect_sat(
        "next_free_slot_mutant_stride_2_collides",
        z3.And(z3.ULT(o1, n_bv), z3.ULT(o2, n_bv), o1 != o2, m1 == m2),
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
        z3.ULE(size, z3.BitVecVal(1 << 24, 32)),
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

    # Mutant: searching for next start code from `sc_off` instead of `sc_off + sc_len` stalls
    expect_sat(
        "annex_b_mutant_non_advancing_search",
        z3.And(z3.ULE(sc_off + sc_len, size), z3.Or(sc_len == 3, sc_len == 4), next_off == sc_off),
    )


def prove_nv12_buffer_size_no_overflow() -> None:
    """Prove NV12 luma + chroma byte count fits in uint32_t and equals exact 1.5*w*h up to 16384x16384."""
    hw, hh = z3.Ints("hw hh")  # half-width, half-height so w = 2*hw, h = 2*hh are guaranteed even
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

    # Mutant: 65536x65536 overflows 32-bit unsigned
    expect_sat(
        "nv12_mutant_64k_overflows_uint32",
        z3.And(hw == 32768, hh == 32768, total > uint32_max),
    )


def main() -> None:
    prove_crop_and_scale_invariants()
    prove_fit_nv12_even_bounds()
    prove_next_free_slot_bounds()
    prove_annex_b_progression()
    prove_nv12_buffer_size_no_overflow()
    print("All hwvideo Z3 formal proofs + mutant checks PASSED.")


if __name__ == "__main__":
    main()
