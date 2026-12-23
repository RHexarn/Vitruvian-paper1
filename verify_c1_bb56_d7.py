"""Standalone Reproducible Verification Suite for Vitruvian Labs Paper #1.

Independently verifies non-self-dual Bivariate Bicycle code C1 [[56, 8, 7]] against
the Dec 2026 Yale self-dual BB [[56, 8, 6]] benchmark (arXiv:2612.17257) across:
  1. --mode algebraic      : Exact GF(2) CSS checks, exact HiGHS MILP (mip_rel_gap=0) distance
                             proof (d_Y=6 vs d_C1=7), rank-24 (12X+12Z) Steane intersection &
                             d_switch=(3,3), Depth-8 collision + X/Z commutation + noiseless check,
                             and exact d_circ=(3,3) proof (exhaustive wt1+wt2 DEM check + wt-3 witness).
  2. --mode stage_a        : Exact 9-qubit non-Clifford |T_L> statevector enumeration
                             (761 1-fault locations -> 0 leaks; full 15x15 2-fault scan -> 34/20,475).
  3. --mode h2h            : 100%-noisy circuit-level head-to-head race (p=1e-3, r=3, flagged Steane
                             3Z->3X just-in-time hand-off, all 24 Rd-0 switching detectors, strictly
                             nondestructive Open-syn wt==0, 100% noisy final_M, zero-oracle hybrid
                             BP+OSD + exact open0-wt<=3 + HiGHS MILP fallback, corrected |T_L> weight
                             formula T_inf = inf_A + 1.0*rx + 0.5*rz, and block-bootstrap marginal CI).
  4. --mode trapping_cliff : Fast demonstration of the C1 Z-basis BP+OSD trapping-set cliff
                             (undamped ms=0.0, osd_order=7 vs damped ms=0.625, osd_order=10).
  5. --mode all            : Runs algebraic + stage_a + h2h.

Dependencies (official PyPI only): numpy, scipy, stim, ldpc.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import fisher_exact
import stim
from ldpc.bposd_decoder import BpOsdDecoder


# ---------------------------------------------------------------------------
# 1. Exact GF(2) Linear Algebra & Bivariate Bicycle Code Construction
# ---------------------------------------------------------------------------

def shift_matrix(size: int, power: int) -> np.ndarray:
    return np.roll(np.eye(size, dtype=np.uint8), power % size, axis=1)


def gf2_rank(mat: np.ndarray) -> int:
    m = (mat.copy() % 2).astype(np.uint8)
    rows, cols = m.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            m[[r, piv]] = m[[piv, r]]
        for i in range(rows):
            if i != r and m[i, c]:
                m[i] ^= m[r]
        r += 1
        if r == rows:
            break
    return r


def gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    m = (mat.copy() % 2).astype(np.uint8)
    rows, cols = m.shape
    piv_cols: list[int] = []
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            m[[r, piv]] = m[[piv, r]]
        for i in range(rows):
            if i != r and m[i, c]:
                m[i] ^= m[r]
        piv_cols.append(c)
        r += 1
        if r == rows:
            break
    piv_set = set(piv_cols)
    free_cols = [c for c in range(cols) if c not in piv_set]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for bi, fc in enumerate(free_cols):
        basis[bi, fc] = 1
        for row_i, pc in enumerate(piv_cols):
            if m[row_i, fc]:
                basis[bi, pc] = 1
    return basis


def build_bb56(name: str, a_terms: list[tuple[int, int]], b_terms: list[tuple[int, int]]) -> dict[str, Any]:
    """Build BB code on Z_4 x Z_7 with H_X=[A|B], H_Z=[B^T|A^T] and 8x cyclic Steane logicals."""
    A = np.zeros((28, 28), dtype=np.uint8)
    for px, py in a_terms:
        A ^= np.kron(shift_matrix(4, px), shift_matrix(7, py)).astype(np.uint8)
    B = np.zeros((28, 28), dtype=np.uint8)
    for px, py in b_terms:
        B ^= np.kron(shift_matrix(4, px), shift_matrix(7, py)).astype(np.uint8)
    HX = np.hstack([A, B]).astype(np.uint8)
    HZ = np.hstack([B.T, A.T]).astype(np.uint8)
    L = np.zeros((8, 56), dtype=np.uint8)
    for i in range(8):
        L[i, 7 * i : 7 * (i + 1)] = 1

    assert np.all(((HX.astype(int) @ HZ.T.astype(int)) % 2) == 0), "CSS orthogonality failed!"
    rx, rz = gf2_rank(HX), gf2_rank(HZ)
    k = 56 - rx - rz
    assert k == 8, f"Expected k=8, got {k}"
    assert np.all(((HX.astype(int) @ L.T.astype(int)) % 2) == 0)
    assert np.all(((HZ.astype(int) @ L.T.astype(int)) % 2) == 0)
    assert np.array_equal((L.astype(int) @ L.T.astype(int)) % 2, np.eye(8, dtype=int))
    return {"name": name, "a_terms": a_terms, "b_terms": b_terms, "hx": HX, "hz": HZ, "lx": L, "lz": L, "n": 56, "k": k}


def exact_css_distance_milp(H_check: np.ndarray, L_opp: np.ndarray, time_limit: float = 120.0) -> int:
    """Exact minimum weight of vector e in ker(H_check) with e . L_opp_i == 1 (mod 2) for some i."""
    m, n = H_check.shape
    k = L_opp.shape[0]
    best = n + 1
    for i in range(k):
        A_eq = sparse.vstack([
            sparse.hstack([sparse.csc_matrix(H_check.astype(float)), sparse.diags(-2.0 * np.ones(m)), sparse.csc_matrix((m, 1))]),
            sparse.hstack([sparse.csc_matrix(L_opp[i : i + 1].astype(float)), sparse.csc_matrix((1, m)), sparse.csc_matrix([[-2.0]])]),
        ], format="csc")
        b_eq = np.zeros(m + 1, dtype=float)
        b_eq[-1] = 1.0
        c = np.concatenate([np.ones(n), np.zeros(m + 1)])
        ub = np.concatenate([np.ones(n), (H_check.sum(axis=1) // 2).astype(float), np.array([float(int(L_opp[i].sum()) // 2)])])
        res = milp(
            c=c,
            integrality=np.ones(n + m + 1, dtype=int),
            bounds=Bounds(np.zeros(n + m + 1), ub),
            constraints=LinearConstraint(A_eq, b_eq, b_eq),
            options={"mip_rel_gap": 0.0, "time_limit": time_limit},
        )
        assert res.success and res.x is not None, f"MILP failed on logical {i}: {res.message}"
        e = np.round(res.x[:n]).astype(np.uint8)
        assert np.all(((H_check @ e) % 2) == 0) and int((L_opp[i] @ e) % 2) == 1
        best = min(best, int(e.sum()))
    return best


def extract_steane_switch_basis(H_bb: np.ndarray, *, compute_d_switch: bool = False) -> tuple[list[tuple[list[int], list[int]]], int | None]:
    """Extract rank-12 Round-0 switching intersection (u H_bb == v H_steane8) and optionally prove exact d_switch."""
    h_cyc = np.array([np.roll([1, 0, 1, 1, 1, 0, 0], r) for r in range(3)], dtype=np.uint8)
    Hs8 = np.zeros((24, 56), dtype=np.uint8)
    for i in range(8):
        Hs8[3 * i : 3 * (i + 1), 7 * i : 7 * (i + 1)] = h_cyc
    ns = gf2_nullspace(np.hstack([H_bb.T, Hs8.T]))
    pairs: list[tuple[list[int], list[int]]] = []
    cur = np.zeros((0, 56), dtype=np.uint8)
    for ri in range(ns.shape[0]):
        u, v = ns[ri, :28], ns[ri, 28:]
        vec = (u @ H_bb) % 2
        if not np.any(vec):
            continue
        assert np.array_equal(vec, (v @ Hs8) % 2)
        tst = np.vstack([cur, vec[None, :]]) if cur.shape[0] else vec[None, :]
        if gf2_rank(tst) > cur.shape[0]:
            cur = tst
            pairs.append((np.where(u == 1)[0].tolist(), np.where(v == 1)[0].tolist()))
    assert len(pairs) == 12, f"Expected 12 switching stabilizers, got {len(pairs)}"
    assert np.all(cur.sum(axis=0) > 0), "d_switch == 1!"
    d_sw: int | None = None
    if compute_d_switch:
        L = np.zeros((8, 56), dtype=np.uint8)
        for i in range(8):
            L[i, 7 * i : 7 * (i + 1)] = 1
        d_sw = exact_css_distance_milp(cur, L)
    return pairs, d_sw


def expand_bb_layers(a_terms: list[tuple[int, int]], b_terms: list[tuple[int, int]], sched: tuple[list[int], list[int], list[int], list[int]]) -> list[list[tuple[str, int, int]]]:
    """Expand BB schedule to tick layers and assert BOTH vertex-disjointness AND exact X/Z CNOT commutation."""
    tXL, tXR, tZL, tZR = sched
    n_a, n_b = len(a_terms), len(b_terms)
    assert len(set(tXL + tXR)) == n_a + n_b and len(set(tZL + tZR)) == n_a + n_b
    assert len(set(tXL + tZL)) == n_a + n_b and len(set(tXR + tZR)) == n_a + n_b
    for i in range(n_a):
        for j in range(n_b):
            assert (tXL[i] < tZL[j]) == (tXR[j] < tZR[i]), f"X/Z CNOT commutation violated at ({i},{j})!"

    depth = max(max(tXL), max(tXR), max(tZL), max(tZR)) + 1
    layers: list[list[tuple[str, int, int]]] = [[] for _ in range(depth)]
    for idx, (px, py) in enumerate(a_terms):
        M = np.kron(shift_matrix(4, px), shift_matrix(7, py)).astype(np.uint8)
        MT = M.T
        for r in range(28):
            layers[tXL[idx]].append(("X", r, int(np.where(M[r] == 1)[0][0])))
            layers[tZR[idx]].append(("Z", r, 28 + int(np.where(MT[r] == 1)[0][0])))
    for idx, (px, py) in enumerate(b_terms):
        M = np.kron(shift_matrix(4, px), shift_matrix(7, py)).astype(np.uint8)
        MT = M.T
        for r in range(28):
            layers[tXR[idx]].append(("X", r, 28 + int(np.where(M[r] == 1)[0][0])))
            layers[tZL[idx]].append(("Z", r, int(np.where(MT[r] == 1)[0][0])))
    for li, lay in enumerate(layers):
        sd: set[int] = set()
        sa: set[tuple[str, int]] = set()
        for kind, r_idx, d_idx in lay:
            assert d_idx not in sd and (kind, r_idx) not in sa, f"CNOT collision in layer {li}!"
            sd.add(d_idx); sa.add((kind, r_idx))
    return [ly for ly in layers if ly]


def exact_check_no_wt1_wt2_logical_errors(circ: stim.Circuit) -> tuple[int, int, int]:
    """Exhaustively check ALL DEM columns (unbounded degree!) for weight-1 or weight-2 undetectable logical errors."""
    dem = circ.detector_error_model(decompose_errors=False).flattened()
    syn_to_obs: dict[int, set[int]] = {}
    wt1_log = 0
    wt2_log = 0
    n_cols = 0
    for inst in dem:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        d_mask = 0
        o_mask = 0
        for tg in inst.targets_copy():
            if tg.is_relative_detector_id():
                d_mask ^= (1 << int(tg.val))
            elif tg.is_logical_observable_id():
                o_mask ^= (1 << int(tg.val))
        if d_mask == 0 and o_mask == 0:
            continue
        n_cols += 1
        if d_mask == 0 and o_mask != 0:
            wt1_log += 1
        prev = syn_to_obs.get(d_mask)
        if prev is not None:
            if any((pm ^ o_mask) != 0 for pm in prev):
                wt2_log += 1
            prev.add(o_mask)
        else:
            syn_to_obs[d_mask] = {o_mask}
    return n_cols, wt1_log, wt2_log


# ---------------------------------------------------------------------------
# 2. Exact 9-Qubit Non-Clifford Stage-A |T_L> Core Verification
# ---------------------------------------------------------------------------

def run_stage_a_exact(p_phys: float = 1e-3, full_2f: bool = True) -> dict[str, Any]:
    """Exact 9-qubit statevector verification of Z-flagged 2-check |T_L> Steane core."""
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    H_xy = (X - Y) / math.sqrt(2.0)
    paulis = [I2, X, Y, Z]
    hx = np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1, 1]], dtype=np.uint8)

    def app1(st: np.ndarray, g: np.ndarray, q: int, nq: int) -> np.ndarray:
        return np.moveaxis(np.tensordot(g, st.reshape([2] * nq), axes=([1], [q])), 0, q).reshape(-1)

    def app_ctrl(st: np.ndarray, g: np.ndarray, ctrl: int, targ: int, nq: int) -> np.ndarray:
        s = st.reshape([2] * nq).copy()
        idx = [slice(None)] * nq; idx[ctrl] = 1
        t_ax = targ - 1 if targ > ctrl else targ
        s[tuple(idx)] = np.moveaxis(np.tensordot(g, s[tuple(idx)], axes=([1], [t_ax])), 0, t_ax)
        return s.reshape(-1)

    def app_cx(st: np.ndarray, ctrl: int, targ: int, nq: int) -> np.ndarray:
        s = st.reshape([2] * nq).copy()
        idx = [slice(None)] * nq; idx[ctrl] = 1
        t_ax = targ - 1 if targ > ctrl else targ
        s[tuple(idx)] = np.flip(s[tuple(idx)], axis=t_ax)
        return s.reshape(-1)

    cw = np.zeros((8, 7), dtype=np.uint8)
    for m in range(8):
        v = np.zeros(7, dtype=np.uint8)
        for r in range(3):
            if (m >> r) & 1:
                v ^= hx[r]
        cw[m] = v
    psi_0 = np.zeros(128, dtype=np.complex128)
    psi_1 = np.zeros(128, dtype=np.complex128)
    for v in cw:
        i0 = sum(int(v[q]) << (6 - q) for q in range(7))
        i1 = sum(int(1 - v[q]) << (6 - q) for q in range(7))
        psi_0[i0] = 1.0 / math.sqrt(8.0)
        psi_1[i1] = 1.0 / math.sqrt(8.0)
    psi_T = (psi_0 + np.exp(1j * math.pi / 4.0) * psi_1) / math.sqrt(2.0)

    def proj_steane(st7: np.ndarray) -> tuple[float, np.ndarray]:
        st = st7.copy()
        for row in hx:
            tmp = st
            for q in np.where(row == 1)[0]:
                tmp = app1(tmp, X, int(q), 7)
            st = 0.5 * (st + tmp)
        for row in hx:
            tmp = st
            for q in np.where(row == 1)[0]:
                tmp = app1(tmp, Z, int(q), 7)
            st = 0.5 * (st + tmp)
        pr = float(np.real(np.vdot(st, st)))
        return pr, (st / math.sqrt(pr) if pr > 1e-14 else st)

    orders = [[0, 3, 5, 6, 1, 2, 4], [4, 2, 1, 6, 5, 3, 0]]
    ket_plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    ket_0 = np.array([1.0, 0.0], dtype=np.complex128)
    non_id_2q = [(a, b) for a in range(4) for b in range(4) if (a, b) != (0, 0)]

    def run_seq(faults_2q: dict[tuple[int, int], tuple[int, int]], *, in_f=None, prep_f=None, flag_cx_f=None, idle_f=None, meas_f=None) -> tuple[float, np.ndarray]:
        st7 = psi_T.copy()
        if in_f is not None:
            st7 = app1(st7, paulis[in_f[1]], in_f[0], 7)
        ptot = 1.0
        for ci, order in enumerate(orders):
            st = np.kron(np.kron(st7, ket_plus), ket_0)
            if prep_f is not None and prep_f[0] == ci:
                st = app1(st, paulis[prep_f[2]], prep_f[1], 9)
            if idle_f is not None and idle_f[0] == ci and idle_f[1] == -1:
                st = app1(st, paulis[idle_f[3]], idle_f[2], 9)
            st = app_cx(st, 7, 8, 9)
            if flag_cx_f is not None and flag_cx_f[0] == ci and flag_cx_f[1] == 0:
                if flag_cx_f[2]: st = app1(st, paulis[flag_cx_f[2]], 7, 9)
                if flag_cx_f[3]: st = app1(st, paulis[flag_cx_f[3]], 8, 9)
            if idle_f is not None and idle_f[0] == ci and idle_f[1] == -2:
                st = app1(st, paulis[idle_f[3]], idle_f[2], 9)
            for si, dq in enumerate(order):
                st = app_ctrl(st, H_xy, 7, dq, 9)
                f = faults_2q.get((ci, si))
                if f is not None:
                    if f[0]: st = app1(st, paulis[f[0]], dq, 9)
                    if f[1]: st = app1(st, paulis[f[1]], 7, 9)
                if idle_f is not None and idle_f[0] == ci and idle_f[1] == si:
                    st = app1(st, paulis[idle_f[3]], idle_f[2], 9)
                if si == 5:
                    st = app_cx(st, 7, 8, 9)
                    if flag_cx_f is not None and flag_cx_f[0] == ci and flag_cx_f[1] == 1:
                        if flag_cx_f[2]: st = app1(st, paulis[flag_cx_f[2]], 7, 9)
                        if flag_cx_f[3]: st = app1(st, paulis[flag_cx_f[3]], 8, 9)
                    if idle_f is not None and idle_f[0] == ci and idle_f[1] == -3:
                        st = app1(st, paulis[idle_f[3]], idle_f[2], 9)
            if idle_f is not None and idle_f[0] == ci and idle_f[1] == -4:
                st = app1(st, paulis[idle_f[3]], idle_f[2], 9)
            if meas_f is not None and meas_f[0] == ci:
                st = app1(st, paulis[meas_f[2]], meas_f[1], 9)
            st = st.reshape(128, 2, 2)
            st_a = (st[:, 0, 0] + st[:, 1, 0]) / math.sqrt(2.0)
            p_acc = float(np.real(np.vdot(st_a, st_a)))
            if p_acc <= 1e-14:
                return 0.0, np.zeros(128, dtype=np.complex128)
            ptot *= p_acc
            st7 = st_a / math.sqrt(p_acc)
        p_c, st_p = proj_steane(st7)
        return ptot * p_c, st_p

    all_locs = [(ci, si) for ci in range(2) for si in range(7)]
    w1_tot = w1_leaks = 0
    c1_rej = 0.0

    def acc1(wt: float, pt: float, sp: np.ndarray) -> None:
        nonlocal w1_tot, w1_leaks, c1_rej
        w1_tot += 1
        c1_rej += wt * (1.0 - pt)
        if pt > 1e-12 and (1.0 - float(abs(np.vdot(psi_T, sp)) ** 2)) > 1e-9:
            w1_leaks += 1

    for loc in all_locs:
        for f2 in non_id_2q:
            acc1(1.0 / 15.0, *run_seq({loc: f2}))
    for dq in range(7):
        for pp in (1, 2, 3):
            acc1(1.0 / 3.0, *run_seq({}, in_f=(dq, pp)))
    for ci, order in enumerate(orders):
        acc1(1.0, *run_seq({}, prep_f=(ci, 7, 3)))
        acc1(1.0, *run_seq({}, prep_f=(ci, 8, 1)))
        for iq in range(7):
            for pp in (1, 2, 3):
                acc1(1.0 / 3.0, *run_seq({}, idle_f=(ci, -1, iq, pp)))
        for oc, islot in ((0, -2), (1, -3)):
            for p7, p8 in non_id_2q:
                acc1(1.0 / 15.0, *run_seq({}, flag_cx_f=(ci, oc, p7, p8)))
            for iq in range(7):
                for pp in (1, 2, 3):
                    acc1(1.0 / 3.0, *run_seq({}, idle_f=(ci, islot, iq, pp)))
        for si, dq in enumerate(order):
            for iq in list(range(7)) + [8]:
                if iq == dq:
                    continue
                for pp in (1, 2, 3):
                    acc1(1.0 / 3.0, *run_seq({}, idle_f=(ci, si, iq, pp)))
        for iq in range(7):
            for pp in (1, 2, 3):
                acc1(1.0 / 3.0, *run_seq({}, idle_f=(ci, -4, iq, pp)))
        acc1(1.0, *run_seq({}, meas_f=(ci, 7, 3)))
        acc1(1.0, *run_seq({}, meas_f=(ci, 8, 1)))

    w2_pairs = w2_leaks = 0
    w2_inf_w = 0.0
    if full_2f:
        for i1 in range(len(all_locs)):
            for i2 in range(i1 + 1, len(all_locs)):
                for f1 in non_id_2q:
                    for f2 in non_id_2q:
                        w2_pairs += 1
                        pt, sp = run_seq({all_locs[i1]: f1, all_locs[i2]: f2})
                        if pt > 1e-12:
                            inf = max(0.0, 1.0 - float(abs(np.vdot(psi_T, sp)) ** 2))
                            if inf > 1e-9:
                                w2_leaks += 1
                                w2_inf_w += pt * inf
    c2_2q = w2_inf_w / 225.0 if full_2f else None
    return {
        "w1_total": w1_tot,
        "w1_leaks": w1_leaks,
        "c1_reject": round(c1_rej, 4),
        "est_core_accept_rate": round(math.exp(-c1_rej * p_phys), 6),
        "w2_pairs": w2_pairs,
        "w2_leaks": w2_leaks,
        "c2_2q": round(c2_2q, 6) if c2_2q is not None else None,
        "infid_lb_2q": (c2_2q * p_phys * p_phys) if c2_2q is not None else None,
    }


# ---------------------------------------------------------------------------
# 3. Full 100%-Noisy Circuit-Level 3Z->3X JIT Hand-Off + 24 Rd-0 Dets + Hybrid Decoder
# ---------------------------------------------------------------------------

def build_noisy_handoff_circuit(
    code: dict[str, Any],
    layers: list[list[tuple[str, int, int]]],
    uv_x: list[tuple[list[int], list[int]]],
    uv_z: list[tuple[list[int], list[int]]],
    *,
    rounds: int = 3,
    p_depol: float = 1e-3,
    basis: str = "Z",
) -> tuple[stim.Circuit, dict[str, Any]]:
    """Build BB56 (d=6 or d=7) with 100% noisy 3Z->3X JIT Steane hand-off + ALL 24 Rd0 dets.

    Note on active qubit accounting: Stage-A uses 48 temporary flag ancillas (qubits 112..159)
    which are measured and freed to the cultivation bank before Stage B begins; Stage B runs on
    112 active qubits (56 data + 56 BB ancillas).
    """
    h_cyc = np.array([np.roll([1, 0, 1, 1, 1, 0, 0], r) for r in range(3)], dtype=np.uint8)
    n, mx, mz = 56, 28, 28
    x_anc = list(range(n, n + mx))
    z_anc = list(range(n + mx, n + mx + mz))
    sx_anc, sz_anc = x_anc[:24], z_anc[:24]
    fx_anc, fz_anc = list(range(112, 136)), list(range(136, 160))
    all_data = list(range(n))
    all_bb = list(range(n + mx + mz))
    c = stim.Circuit(); mc = 0; dc = 0
    x_hist: list[list[int]] = []; z_hist: list[list[int]] = []
    steane_dets: list[int] = []
    round_open_groups: list[list[int]] = [[] for _ in range(rounds)]
    final_dets: list[int] = []
    round_end_ticks: list[int] = []
    b_up = basis.upper()

    mpp_recs: list[int] = []
    if b_up == "Z":
        c.append("R", all_data)
        for bi in range(8):
            for r in range(3):
                qs = [7 * bi + int(q) for q in np.where(h_cyc[r] == 1)[0]]
                c.append("MPP", stim.target_combined_paulis([stim.target_x(q) for q in qs]))
                mpp_recs.append(mc); mc += 1
    else:
        c.append("RX", all_data)
        for bi in range(8):
            for r in range(3):
                qs = [7 * bi + int(q) for q in np.where(h_cyc[r] == 1)[0]]
                c.append("MPP", stim.target_combined_paulis([stim.target_z(q) for q in qs]))
                mpp_recs.append(mc); mc += 1
    c.append("TICK")

    # Stage-A noisy flagged 3Z -> 3X verification round with just-in-time 3X ancilla reset
    blk_sched = [[(0, 0), (1, 1), (2, 2)], [(0, 2), (1, 3), (2, 4)], [(0, 3), (1, 4), (2, 5)], [(0, 4), (1, 5), (2, 6)]]
    c.append("R", sz_anc); c.append("RX", fz_anc)
    if p_depol > 0:
        c.append("X_ERROR", sz_anc, p_depol); c.append("Z_ERROR", fz_anc, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
    c.append("TICK")
    for step_i in range(4):
        if step_i == 1:
            cx_f = [q for bi in range(8) for r in range(3) for q in (fz_anc[3 * bi + r], sz_anc[3 * bi + r])]
            c.append("CX", cx_f)
            if p_depol > 0:
                c.append("DEPOLARIZE2", cx_f, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
            c.append("TICK")
        cx_d = []; act = set()
        for bi in range(8):
            for r, dq in blk_sched[step_i]:
                a, d = sz_anc[3 * bi + r], 7 * bi + dq
                cx_d.extend([d, a]); act.add(a); act.add(d)
        c.append("CX", cx_d)
        if p_depol > 0:
            c.append("DEPOLARIZE2", cx_d, p_depol)
            c.append("DEPOLARIZE1", [q for q in all_data + sz_anc + fz_anc if q not in act], p_depol)
        c.append("TICK")
        if step_i == 2:
            cx_f = [q for bi in range(8) for r in range(3) for q in (fz_anc[3 * bi + r], sz_anc[3 * bi + r])]
            c.append("CX", cx_f)
            if p_depol > 0:
                c.append("DEPOLARIZE2", cx_f, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
            c.append("TICK")
    if p_depol > 0:
        c.append("X_ERROR", sz_anc, p_depol); c.append("Z_ERROR", fz_anc, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
    c.append("M", sz_anc); szc = list(range(mc, mc + 24)); mc += 24
    c.append("MX", fz_anc); fzc = list(range(mc, mc + 24)); mc += 24
    c.append("RX", sx_anc); c.append("R", fx_anc)
    if p_depol > 0:
        c.append("Z_ERROR", sx_anc, p_depol); c.append("X_ERROR", fx_anc, p_depol)
    c.append("TICK")
    for step_i in range(4):
        if step_i == 1:
            cx_f = [q for bi in range(8) for r in range(3) for q in (sx_anc[3 * bi + r], fx_anc[3 * bi + r])]
            c.append("CX", cx_f)
            if p_depol > 0:
                c.append("DEPOLARIZE2", cx_f, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
            c.append("TICK")
        cx_d = []; act = set()
        for bi in range(8):
            for r, dq in blk_sched[step_i]:
                a, d = sx_anc[3 * bi + r], 7 * bi + dq
                cx_d.extend([a, d]); act.add(a); act.add(d)
        c.append("CX", cx_d)
        if p_depol > 0:
            c.append("DEPOLARIZE2", cx_d, p_depol)
            c.append("DEPOLARIZE1", [q for q in all_data + sx_anc + fx_anc if q not in act], p_depol)
        c.append("TICK")
        if step_i == 2:
            cx_f = [q for bi in range(8) for r in range(3) for q in (sx_anc[3 * bi + r], fx_anc[3 * bi + r])]
            c.append("CX", cx_f)
            if p_depol > 0:
                c.append("DEPOLARIZE2", cx_f, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
            c.append("TICK")
    if p_depol > 0:
        c.append("Z_ERROR", sx_anc, p_depol); c.append("X_ERROR", fx_anc, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
    c.append("MX", sx_anc); sxc = list(range(mc, mc + 24)); mc += 24
    c.append("M", fx_anc); fxc = list(range(mc, mc + 24)); mc += 24
    c.append("TICK")

    for k_i in range(24):
        if b_up == "Z":
            c.append("DETECTOR", [stim.target_rec(sxc[k_i] - mc), stim.target_rec(mpp_recs[k_i] - mc)], [k_i, -1, 0]); steane_dets.append(dc); dc += 1
            c.append("DETECTOR", [stim.target_rec(szc[k_i] - mc)], [k_i, -1, 1]); steane_dets.append(dc); dc += 1
        else:
            c.append("DETECTOR", [stim.target_rec(sxc[k_i] - mc)], [k_i, -1, 0]); steane_dets.append(dc); dc += 1
            c.append("DETECTOR", [stim.target_rec(szc[k_i] - mc), stim.target_rec(mpp_recs[k_i] - mc)], [k_i, -1, 1]); steane_dets.append(dc); dc += 1
        c.append("DETECTOR", [stim.target_rec(fxc[k_i] - mc)], [k_i, -1, 2]); steane_dets.append(dc); dc += 1
        c.append("DETECTOR", [stim.target_rec(fzc[k_i] - mc)], [k_i, -1, 3]); steane_dets.append(dc); dc += 1

    # Stage B: r=3 rounds of in-place BB56 with ALL 24 Rd0 switching detectors XORed against noisy szc/sxc
    ticks_b = 0
    for rnd in range(rounds):
        c.append("RX", x_anc); c.append("R", z_anc)
        if p_depol > 0:
            c.append("Z_ERROR", x_anc, p_depol); c.append("X_ERROR", z_anc, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
        c.append("TICK"); ticks_b += 1
        for layer in layers:
            cxp = []; act_b = set()
            for kind, r_idx, d_idx in layer:
                ct, tg = (x_anc[r_idx], d_idx) if kind == "X" else (d_idx, z_anc[r_idx])
                cxp.extend([ct, tg]); act_b.add(ct); act_b.add(tg)
            c.append("CX", cxp)
            if p_depol > 0:
                c.append("DEPOLARIZE2", cxp, p_depol)
                idle = [q for q in all_bb if q not in act_b]
                if idle: c.append("DEPOLARIZE1", idle, p_depol)
            c.append("TICK"); ticks_b += 1
        if p_depol > 0:
            c.append("Z_ERROR", x_anc, p_depol); c.append("X_ERROR", z_anc, p_depol); c.append("DEPOLARIZE1", all_data, p_depol)
        c.append("MX", x_anc); xc = list(range(mc, mc + mx)); mc += mx
        c.append("M", z_anc); zc = list(range(mc, mc + mz)); mc += mz
        c.append("TICK"); ticks_b += 1
        round_end_ticks.append(ticks_b)

        if rnd == 0:
            for ui, (u_rows, v_rows) in enumerate(uv_z):
                recs = [stim.target_rec(zc[j] - mc) for j in u_rows] + [stim.target_rec(szc[kv] - mc) for kv in v_rows]
                c.append("DETECTOR", recs, [ui, 0, 10]); round_open_groups[0].append(dc); dc += 1
            for ui, (u_rows, v_rows) in enumerate(uv_x):
                recs = [stim.target_rec(xc[j] - mc) for j in u_rows] + [stim.target_rec(sxc[kv] - mc) for kv in v_rows]
                c.append("DETECTOR", recs, [ui, 0, 11]); round_open_groups[0].append(dc); dc += 1
        else:
            px_r, pz_r = x_hist[-1], z_hist[-1]
            for i in range(mx):
                c.append("DETECTOR", [stim.target_rec(xc[i] - mc), stim.target_rec(px_r[i] - mc)], [i, rnd, 0]); round_open_groups[rnd].append(dc); dc += 1
            for i in range(mz):
                c.append("DETECTOR", [stim.target_rec(zc[i] - mc), stim.target_rec(pz_r[i] - mc)], [i, rnd, 1]); round_open_groups[rnd].append(dc); dc += 1
        x_hist.append(xc); z_hist.append(zc)

    # Benchmark-only noisy single-shot terminal final_M (strictly disjoint from open-boundary postselection!)
    if b_up == "Z":
        if p_depol > 0: c.append("X_ERROR", all_data, p_depol)
        c.append("M", all_data); dmeas = list(range(mc, mc + n)); mc += n
        last_z = z_hist[-1]
        for i in range(mz):
            supp = np.where(code["hz"][i] == 1)[0]
            recs = [stim.target_rec(dmeas[int(q)] - mc) for q in supp] + [stim.target_rec(last_z[i] - mc)]
            c.append("DETECTOR", recs, [i, rounds, 2]); final_dets.append(dc); dc += 1
        for li in range(8):
            supp = np.where(code["lz"][li] == 1)[0]
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dmeas[int(q)] - mc) for q in supp], li)
    else:
        if p_depol > 0: c.append("Z_ERROR", all_data, p_depol)
        c.append("MX", all_data); dmeas = list(range(mc, mc + n)); mc += n
        last_x = x_hist[-1]
        for i in range(mx):
            supp = np.where(code["hx"][i] == 1)[0]
            recs = [stim.target_rec(dmeas[int(q)] - mc) for q in supp] + [stim.target_rec(last_x[i] - mc)]
            c.append("DETECTOR", recs, [i, rounds, 2]); final_dets.append(dc); dc += 1
        for li in range(8):
            supp = np.where(code["lx"][li] == 1)[0]
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dmeas[int(q)] - mc) for q in supp], li)

    all_open = set(steane_dets) | {d for g in round_open_groups for d in g}
    assert len(all_open & set(final_dets)) == 0 and len(all_open) + len(final_dets) == dc
    return c, {"total_ticks_B": ticks_b, "round_end_ticks_B": round_end_ticks, "steane_dets": steane_dets, "round_open_groups": round_open_groups, "final_dets": final_dets}


def dem_to_matrices(circ: stim.Circuit) -> tuple[sparse.csc_matrix, sparse.csc_matrix, np.ndarray]:
    dem = circ.detector_error_model(decompose_errors=False).flattened()
    n_det, n_obs = dem.num_detectors, dem.num_observables
    h_r, h_c, l_r, l_c, pri = [], [], [], [], []
    col = 0
    for inst in dem:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        ds, os_ = [], []
        for tg in inst.targets_copy():
            if tg.is_relative_detector_id(): ds.append(int(tg.val))
            elif tg.is_logical_observable_id(): os_.append(int(tg.val))
        if not ds and not os_:
            continue
        for d in ds: h_r.append(d); h_c.append(col)
        for o in os_: l_r.append(o); l_c.append(col)
        pri.append(p); col += 1
    H = sparse.csc_matrix((np.ones(len(h_r), dtype=np.uint8), (h_r, h_c)), shape=(n_det, col))
    L = sparse.csc_matrix((np.ones(len(l_r), dtype=np.uint8), (l_r, l_c)), shape=(n_obs, col))
    return H, L, np.asarray(pri, dtype=np.float64)


def _h2h_worker(task: dict[str, Any]) -> dict[str, Any]:
    circ = stim.Circuit(task["circuit_str"])
    chunks: list[tuple[int, int]] = task["chunks"]
    groups = task["groups"]
    final_dets = task["final_dets"]
    H, L, pri = dem_to_matrices(circ)
    n_det, n_col = H.shape
    pri_clip = np.clip(pri, 1e-15, 0.499999)
    nll_w = np.log((1.0 - pri_clip) / pri_clip)

    # Exact open0 wt<=3 minimum-NLL hash table (zero-oracle; checked in O(1) on every fnz syndrome!)
    open_set = {d for g in groups for d in g}
    f_pos = {d: i for i, d in enumerate(final_dets)}
    o0, o0_m, o0_n = [], [], []
    for j in range(n_col):
        rows = H.indices[H.indptr[j] : H.indptr[j + 1]]
        if not any(int(r) in open_set for r in rows):
            mk = 0
            for r in rows: mk |= (1 << f_pos[int(r)])
            o0.append(j); o0_m.append(mk); o0_n.append(float(nll_w[j]))
    open0_tbl: dict[int, tuple[float, tuple[int, ...]]] = {}
    for a in range(len(o0)):
        mk, nl = o0_m[a], o0_n[a]
        if mk not in open0_tbl or nl < open0_tbl[mk][0]: open0_tbl[mk] = (nl, (o0[a],))
    for a in range(len(o0)):
        ma, na = o0_m[a], o0_n[a]
        for b in range(a + 1, len(o0)):
            mk, nl = ma ^ o0_m[b], na + o0_n[b]
            if mk not in open0_tbl or nl < open0_tbl[mk][0]: open0_tbl[mk] = (nl, (o0[a], o0[b]))
    for a in range(len(o0)):
        ma, na = o0_m[a], o0_n[a]
        for b in range(a + 1, len(o0)):
            mab, nab = ma ^ o0_m[b], na + o0_n[b]
            for ci in range(b + 1, len(o0)):
                mk, nl = mab ^ o0_m[ci], nab + o0_n[ci]
                if mk not in open0_tbl or nl < open0_tbl[mk][0]: open0_tbl[mk] = (nl, (o0[a], o0[b], o0[ci]))

    dec_ms625 = BpOsdDecoder(H, error_channel=pri.tolist(), max_iter=200, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=10)
    dec_ms500 = BpOsdDecoder(H, error_channel=pri.tolist(), max_iter=200, bp_method="minimum_sum", ms_scaling_factor=0.5, osd_method="osd_cs", osd_order=10)
    dec_ms800 = BpOsdDecoder(H, error_channel=pri.tolist(), max_iter=200, bp_method="minimum_sum", ms_scaling_factor=0.8, osd_method="osd_cs", osd_order=10)
    dec_ps = BpOsdDecoder(H, error_channel=pri.tolist(), max_iter=200, bp_method="product_sum", osd_method="osd_cs", osd_order=10)

    H_csr = H.tocsr()
    row_degs = np.asarray(H_csr.sum(axis=1)).ravel().astype(int)
    milp_A = sparse.hstack([H_csr.astype(float), sparse.diags(-2.0 * np.ones(n_det), format="csr")], format="csc")
    milp_c = np.concatenate([nll_w, np.zeros(n_det)])
    milp_int = np.ones(n_col + n_det, dtype=int)
    milp_bounds = Bounds(np.zeros(n_col + n_det), np.concatenate([np.ones(n_col), np.maximum(1.0, (row_degs // 2).astype(float))]))

    ab_cnt = [0] * len(groups)
    acc = f0 = fnz = blk = bf0 = bfnz = merr = milp_swaps = 0
    mhist = [0] * 9
    for chunk_shots, chunk_seed in chunks:
        det, obs = circ.compile_detector_sampler(seed=chunk_seed).sample(shots=chunk_shots, separate_observables=True)
        alive = np.ones(chunk_shots, dtype=bool)
        for gi, g in enumerate(groups):
            ok_g = ~np.any(det[:, g], axis=1)
            ab_cnt[gi] += int((alive & (~ok_g)).sum())
            alive &= ok_g
        ai = np.where(alive)[0]
        if len(ai) == 0:
            continue
        acc += len(ai)
        det_a, obs_a = det[ai], obs[ai]
        nz = np.any(det_a[:, final_dets], axis=1)
        f0_m = ~nz
        if np.any(f0_m):
            of0 = obs_a[f0_m]; f0 += int(of0.shape[0])
            fl = of0.sum(axis=1); bd_m = fl > 0
            if np.any(bd_m):
                nb = int(bd_m.sum()); blk += nb; bf0 += nb; merr += int(fl.sum())
                for kf in fl[bd_m]: mhist[int(kf)] += 1
        nzl = np.where(nz)[0]
        if len(nzl) > 0:
            fnz += len(nzl)
            for j in range(len(nzl)):
                syn_j, obs_j = det_a[nzl[j]], obs_a[nzl[j]]
                best_e = dec_ms625.decode(syn_j)
                conv1 = bool(dec_ms625.converge)
                best_valid = bool(np.all(((H @ best_e) % 2) == syn_j))
                best_nll = float(np.dot(best_e, nll_w)) if best_valid else float("inf")

                # Always check exact open0 wt<=3 table in O(1) (eliminates rare converged wt=2/3 NLL misses!)
                mk = 0
                for i, d in enumerate(final_dets):
                    if syn_j[d]: mk |= (1 << i)
                hit = open0_tbl.get(mk)
                if hit is not None and hit[0] < best_nll - 1e-12:
                    eh = np.zeros(n_col, dtype=np.uint8)
                    for qi in hit[1]: eh[qi] = 1
                    best_e, best_nll, best_valid = eh, hit[0], True

                if (not conv1) or (not best_valid) or int(best_e.sum()) >= 4:
                    for dec_k in (dec_ps, dec_ms500, dec_ms800):
                        ek = dec_k.decode(syn_j)
                        if not np.all(((H @ ek) % 2) == syn_j):
                            continue
                        nlk = float(np.dot(ek, nll_w))
                        if nlk < best_nll - 1e-12:
                            best_e, best_nll, best_valid = ek, nlk, True
                    if (not best_valid) or int(best_e.sum()) >= 4:
                        res = milp(c=milp_c, integrality=milp_int, bounds=milp_bounds,
                                   constraints=LinearConstraint(milp_A, syn_j.astype(float), syn_j.astype(float)),
                                   options={"time_limit": 2.0, "mip_rel_gap": 1e-4})
                        if res.x is not None:
                            em = np.round(res.x[:n_col]).astype(np.uint8)
                            if np.all(((H @ em) % 2) == syn_j) and float(np.dot(em, nll_w)) < best_nll - 1e-12:
                                best_e = em; milp_swaps += 1
                kf = int((((L @ best_e) % 2) != obs_j).sum())
                if kf > 0:
                    blk += 1; bfnz += 1; merr += kf; mhist[kf] += 1
    return {"ab": ab_cnt, "acc": acc, "f0": f0, "fnz": fnz, "blk": blk, "bf0": bf0, "bfnz": bfnz, "merr": merr, "mhist": mhist, "milp_swaps": milp_swaps}


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = (z / den) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    lo = 0.0 if k == 0 else max(0.0, ctr - rad)
    hi = 1.0 if k == n else min(1.0, ctr + rad)
    return (lo, hi)


def block_bootstrap_marg_ci95(mhist: list[int], acc: int, *, n_boot: int = 10_000, seed: int = 20261223) -> tuple[float, float]:
    """Correlation-aware shot-level bootstrap 95% CI for marginal LER (falls back to block Wilson when blk==0)."""
    blk = sum(mhist[1:])
    if acc <= 0:
        return (0.0, 1.0)
    if blk == 0:
        # Rare-event conservative upper bound when 0 errors observed
        return wilson_ci_95(0, acc)
    probs = np.array([acc - blk] + list(mhist[1:]), dtype=np.float64) / float(acc)
    weights = np.arange(9, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(acc, probs, size=n_boot)
    rates = (draws @ weights) / float(acc * 8)
    lo, hi = np.quantile(rates, [0.025, 0.975])
    return (float(lo), float(hi))


def run_h2h_one(code: dict[str, Any], layers, uv_x, uv_z, *, shots_per_basis: int, workers: int, seed: int) -> dict[str, Any]:
    inf_a_real = 2.35e-7
    chunk_sz = 50_000
    w_eff = max(1, min(workers, max(1, (shots_per_basis + chunk_sz - 1) // chunk_sz)))
    per_b = {}
    for basis in ("Z", "X"):
        c0, _ = build_noisy_handoff_circuit(code, layers, uv_x, uv_z, rounds=3, p_depol=0.0, basis=basis)
        d0, o0 = c0.compile_detector_sampler(seed=0).sample(shots=32, separate_observables=True)
        assert int(d0.sum()) == 0 and int(o0.sum()) == 0
        circ, meta = build_noisy_handoff_circuit(code, layers, uv_x, uv_z, rounds=3, p_depol=1e-3, basis=basis)

        # Worker-count-independent deterministic fixed-size chunk seeds
        all_chunks: list[tuple[int, int]] = []
        rem_shots = shots_per_basis
        ci = 0
        while rem_shots > 0:
            cs = min(chunk_sz, rem_shots)
            c_seed = seed + (0 if basis == "Z" else 50_000_000) + ci * 104729
            all_chunks.append((cs, c_seed))
            rem_shots -= cs
            ci += 1
        worker_chunks = [all_chunks[wi::w_eff] for wi in range(w_eff)]
        tasks = [{
            "circuit_str": str(circ),
            "chunks": wc,
            "groups": [meta["steane_dets"]] + meta["round_open_groups"],
            "final_dets": meta["final_dets"],
        } for wc in worker_chunks if wc]
        if len(tasks) == 1:
            parts = [_h2h_worker(tasks[0])]
        else:
            # Always use 'spawn' to prevent Linux fork()-after-HiGHS-threads deadlocks
            with ProcessPoolExecutor(max_workers=len(tasks), mp_context=multiprocessing.get_context("spawn")) as ex:
                parts = list(ex.map(_h2h_worker, tasks))
        ab_all = [sum(p["ab"][i] for p in parts) for i in range(4)]
        entered = shots_per_basis - ab_all[0]
        acc = sum(p["acc"] for p in parts)
        f0 = sum(p["f0"] for p in parts); fnz = sum(p["fnz"] for p in parts)
        blk = sum(p["blk"] for p in parts); bf0 = sum(p["bf0"] for p in parts); bfnz = sum(p["bfnz"] for p in parts)
        merr = sum(p["merr"] for p in parts)
        mhist = [sum(p["mhist"][k] for p in parts) for k in range(9)]
        p_acc_b = acc / entered
        r_t = meta["round_end_ticks_B"]
        mean_T_b = (sum(ab_all[1 + i] * r_t[i] for i in range(3)) + acc * meta["total_ticks_B"]) / entered
        st700 = (112.0 * mean_T_b) / (8.0 * p_acc_b) + 700.0 / p_acc_b
        per_b[basis] = {
            "passed_stage_a": entered, "p_pass_a_8blk": entered / shots_per_basis,
            "acc": acc, "p_acc_b": p_acc_b, "f0": f0, "fnz": fnz,
            "blk": blk, "bf0": bf0, "bfnz": bfnz, "merr": merr, "m_trials": acc * 8,
            "ler_marg": merr / (acc * 8), "mhist": mhist, "ST_ea_A700": round(st700, 1),
            "milp_swaps": sum(p["milp_swaps"] for p in parts),
        }
    rz, rx = per_b["Z"], per_b["X"]
    ap = rz["acc"] + rx["acc"]; bp = rz["blk"] + rx["blk"]; mp = rz["merr"] + rx["merr"]
    mhist_p = [rz["mhist"][k] + rx["mhist"][k] for k in range(9)]
    t_b = rx["ler_marg"] + 0.5 * rz["ler_marg"]
    return {
        "name": code["name"], "per_basis": per_b,
        "pooled_acc": ap, "pooled_fnz": rz["fnz"] + rx["fnz"],
        "pooled_blk": bp, "pooled_bf0": rz["bf0"] + rx["bf0"], "pooled_bfnz": rz["bfnz"] + rx["bfnz"],
        "pooled_blk_ci95_wilson": list(wilson_ci_95(bp, ap)),
        "pooled_marg": mp, "pooled_marg_rate": mp / (ap * 8),
        "pooled_marg_ci95_block_boot": list(block_bootstrap_marg_ci95(mhist_p, ap)),
        "pooled_marg_ci95_naive_iid": list(wilson_ci_95(mp, ap * 8)),
        "T_B_rx_plus_05rz": t_b, "T_realA_plus_2.35e-7": inf_a_real + t_b,
        "avg_ST_ea_A700": round(0.5 * (rz["ST_ea_A700"] + rx["ST_ea_A700"]), 1),
    }


def run_trapping_cliff_demo(c1: dict[str, Any], layers_c1, uvx_c1, uvz_c1, *, shots: int = 500_000, seed: int = 202612) -> dict[str, Any]:
    """Demonstrate the C1 Z-basis BP+OSD trapping-set cliff (undamped ms=0.0 vs damped ms=0.625)."""
    circ, meta = build_noisy_handoff_circuit(c1, layers_c1, uvx_c1, uvz_c1, rounds=3, p_depol=1e-3, basis="Z")
    H, L, pri = dem_to_matrices(circ)
    dec_ms0 = BpOsdDecoder(H, error_channel=pri.tolist(), max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.0, osd_method="osd_cs", osd_order=7)
    dec_ms625 = BpOsdDecoder(H, error_channel=pri.tolist(), max_iter=200, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=10)
    groups = [meta["steane_dets"]] + meta["round_open_groups"]
    final_dets = meta["final_dets"]
    det, obs = circ.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    alive = np.ones(shots, dtype=bool)
    for g in groups:
        alive &= ~np.any(det[:, g], axis=1)
    det_a, obs_a = det[alive], obs[alive]
    nz = np.any(det_a[:, final_dets], axis=1)
    dn, on = det_a[nz], obs_a[nz]
    fail_ms0 = fail_ms625 = rescued_by_ms625 = 0
    for j in range(dn.shape[0]):
        e0 = dec_ms0.decode(dn[j])
        bad0 = bool((((L @ e0) % 2) != on[j]).any())
        if bad0:
            fail_ms0 += 1
            e6 = dec_ms625.decode(dn[j])
            bad6 = bool((((L @ e6) % 2) != on[j]).any())
            if not bad6:
                rescued_by_ms625 += 1
            else:
                fail_ms625 += 1
    return {
        "shots_C1_Z": shots,
        "accepted": int(det_a.shape[0]),
        "fnz_decoded": int(dn.shape[0]),
        "fail_undamped_ms0_osd7": fail_ms0,
        "fail_damped_ms625_osd10_on_ms0_fails": fail_ms625,
        "rescued_by_ms625": rescued_by_ms625,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone verification for Vitruvian Labs Paper #1 (C1 [[56, 8, 7]]).")
    ap.add_argument("--mode", choices=["algebraic", "stage_a", "h2h", "trapping_cliff", "all"], default="all")
    ap.add_argument("--shots", type=int, default=200_000, help="Total raw shots per code (split 50/50 Z+X) for --mode h2h.")
    ap.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 2, 8)))
    ap.add_argument("--skip-2f", action="store_true", help="Skip full 20,475-pair 2-fault Stage-A scan for faster smoke test.")
    args = ap.parse_args()
    workers = max(1, int(args.workers))

    # Exact 8-tuple definitions on Z_4 x Z_7 (H_X = [A | B], H_Z = [B^T | A^T])
    a_yale = [(0, 0), (0, 3), (1, 5), (1, 6)]
    b_yale = [((-px) % 4, (-py) % 7) for px, py in a_yale]  # A_Y^T -> self-dual H_X == H_Z
    sched_yale = ([0, 4, 7, 3], [5, 1, 6, 2], [2, 5, 1, 6], [7, 4, 0, 3])

    a_c1 = [(0, 0), (0, 4), (1, 5), (1, 3)]
    b_c1 = [(0, 0), (0, 6), (3, 6), (3, 2)]
    sched_c1 = ([0, 7, 3, 4], [2, 1, 5, 6], [5, 6, 1, 2], [7, 0, 4, 3])

    yale = build_bb56("Yale Self-Dual BB [[56, 8, 6]]", a_yale, b_yale)
    c1 = build_bb56("Vitruvian Non-Self-Dual C1 [[56, 8, 7]]", a_c1, b_c1)
    need_dsw = args.mode in ("algebraic", "all")
    uvx_y, dsw_xy = extract_steane_switch_basis(yale["hx"], compute_d_switch=need_dsw)
    uvz_y, dsw_zy = extract_steane_switch_basis(yale["hz"], compute_d_switch=need_dsw)
    uvx_c1, dsw_xc1 = extract_steane_switch_basis(c1["hx"], compute_d_switch=need_dsw)
    uvz_c1, dsw_zc1 = extract_steane_switch_basis(c1["hz"], compute_d_switch=need_dsw)
    layers_y = expand_bb_layers(a_yale, b_yale, sched_yale)
    layers_c1 = expand_bb_layers(a_c1, b_c1, sched_c1)

    report: dict[str, Any] = {}

    if args.mode in ("algebraic", "all"):
        t0 = time.perf_counter()
        dx_y = exact_css_distance_milp(yale["hz"], yale["lz"])
        dz_y = exact_css_distance_milp(yale["hx"], yale["lx"])
        dx_c1 = exact_css_distance_milp(c1["hz"], c1["lz"])
        dz_c1 = exact_css_distance_milp(c1["hx"], c1["lx"])
        assert (dx_y, dz_y) == (6, 6), f"Yale distance mismatch: {(dx_y, dz_y)}"
        assert (dx_c1, dz_c1) == (7, 7), f"C1 distance mismatch: {(dx_c1, dz_c1)}"
        assert (dsw_xy, dsw_zy) == (3, 3) and (dsw_xc1, dsw_zc1) == (3, 3)
        dcirc: dict[str, Any] = {}
        for tag, code, lay, ux, uz in (("yale_d6", yale, layers_y, uvx_y, uvz_y), ("c1_d7", c1, layers_c1, uvx_c1, uvz_c1)):
            dcirc[tag] = {}
            for b in ("Z", "X"):
                c0, _ = build_noisy_handoff_circuit(code, lay, ux, uz, rounds=3, p_depol=0.0, basis=b)
                d0, o0 = c0.compile_detector_sampler(seed=0).sample(shots=64, separate_observables=True)
                assert int(d0.sum()) == 0 and int(o0.sum()) == 0, "Noiseless determinism failed!"
                circ, _ = build_noisy_handoff_circuit(code, lay, ux, uz, rounds=3, p_depol=1e-3, basis=b)
                n_cols, wt1_log, wt2_log = exact_check_no_wt1_wt2_logical_errors(circ)
                assert wt1_log == 0 and wt2_log == 0, f"Found wt<=2 logical error on {tag} {b}!"
                ee = circ.search_for_undetectable_logical_errors(
                    dont_explore_detection_event_sets_with_size_above=3,
                    dont_explore_edges_with_degree_above=3,
                    dont_explore_edges_increasing_symptom_degree=False,
                    canonicalize_circuit_errors=True,
                )
                assert len(ee) == 3
                dcirc[tag][b] = {"exact_d_circ": 3, "dem_cols_checked": n_cols, "wt1_log": wt1_log, "wt2_log": wt2_log}
        report["algebraic"] = {
            "yale_BB56": {"n": 56, "k": 8, "d_X": dx_y, "d_Z": dz_y, "d_switch": [dsw_xy, dsw_zy], "d_circ": dcirc["yale_d6"]},
            "c1_BB56": {"n": 56, "k": 8, "d_X": dx_c1, "d_Z": dz_c1, "d_switch": [dsw_xc1, dsw_zc1], "d_circ": dcirc["c1_d7"]},
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print("[PASS] ALGEBRAIC & EXACT d_circ PROOF:", json.dumps(report["algebraic"], indent=2))

    if args.mode in ("stage_a", "all"):
        t0 = time.perf_counter()
        sa = run_stage_a_exact(p_phys=1e-3, full_2f=(not args.skip_2f))
        assert sa["w1_total"] == 761 and sa["w1_leaks"] == 0
        if not args.skip_2f:
            assert sa["w2_pairs"] == 20475 and sa["w2_leaks"] == 34
        sa["elapsed_s"] = round(time.perf_counter() - t0, 2)
        report["stage_a"] = sa
        print("[PASS] STAGE-A EXACT |T_L> PROOF:", json.dumps(sa, indent=2))

    if args.mode == "trapping_cliff":
        t0 = time.perf_counter()
        tc = run_trapping_cliff_demo(c1, layers_c1, uvx_c1, uvz_c1, shots=max(50_000, args.shots))
        tc["elapsed_s"] = round(time.perf_counter() - t0, 2)
        print("[PASS] TRAPPING-SET CLIFF DEMO:", json.dumps(tc, indent=2))

    if args.mode in ("h2h", "all"):
        t0 = time.perf_counter()
        spb = max(100, args.shots // 2)
        res_y = run_h2h_one(yale, layers_y, uvx_y, uvz_y, shots_per_basis=spb, workers=workers, seed=720_000_001)
        res_c = run_h2h_one(c1, layers_c1, uvx_c1, uvz_c1, shots_per_basis=spb, workers=workers, seed=820_000_001)
        _, p_fnz = fisher_exact([[res_y["pooled_bfnz"], res_y["pooled_fnz"] - res_y["pooled_bfnz"]],
                                 [res_c["pooled_bfnz"], res_c["pooled_fnz"] - res_c["pooled_bfnz"]]])
        report["h2h"] = {
            "shots_per_code": 2 * spb,
            "yale_d6": res_y,
            "c1_d7": res_c,
            "fnz_exact_fisher_p_2sided": float(p_fnz),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print("[PASS] NOISY H2H SIMULATION:", json.dumps(report["h2h"], indent=2))


if __name__ == "__main__":
    main()
