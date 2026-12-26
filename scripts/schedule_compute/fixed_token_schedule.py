"""Fixed tokens-per-step (n_t * s_t = C) sequence-length schedule.

Choose at most K executable stages that preserve n_k * L_k = C and the compute budget.
Use --discrete-only to solve directly on the length grid for nondecreasing weights,
without computing the continuous reference curve.

Key theoretical properties:
  - Noise term V = (sigma^2 * h / (2 C)) * sum_t a_t is constant across all schedules,
    so the problem reduces directly to minimizing the exact truncation term J(s) = sum_t bb_t * phi_H(s_t)
    without minimax normalization or convex relaxation.
  - Under a same-model reference budget (c2 > 0), F(s) <= F_ref is strictly equivalent to
    mean(s) <= s_ref, independent of c1, c2, and c2/c1. Thus --c1 and --c2 are optional
    when using --ref-len.
  - When c2 = 0 (pure token budget), F(s) = T * C * c1 is schedule-independent; if feasible,
    s_t = H (n_t = C / H) everywhere is uniquely optimal with J = 0.

Example (Llama3-1B, linear warmup + linear decay, 5 stages, batch multiple of 64):
    python3 fixed_token_schedule.py --discrete-only --T 19200 --warmup 960 --decay-ratio 0.95 \
        --s-lo 1024 --H 16384 --ref-len 4096 --ref-batch 256 \
        --batch-multiple 64 --K 5 --qs 32 --out schedule.json
"""
import argparse
import itertools
import json
import math
import sys

import numpy as np


# ----------------------------------------------------------------------------- LR shape & weights
def torchtitan_lr_factors(T, warmup_steps, decay_ratio, min_lr_factor=0.0):
    """Copy of torchtitan linear_warmup_stable_decay with linear decay; factor at 0-indexed update u."""
    w = min(int(warmup_steps), T)
    if decay_ratio is not None:
        d = round(T * decay_ratio)
        if w + d > T:
            d = T - w
    else:
        d = T - w
    ws = w + (T + 1 - w - d)
    out = []
    for u in range(T):
        if u < w:
            f = (u + 1) / w
        elif u < ws:
            f = 1.0
        else:
            f = 1 - (u + 1 - ws) / d
            f = min_lr_factor + (1 - min_lr_factor) * f
        out.append(f)
    return np.array(out, float)


def weights(f):
    """Per-step weights from LR shape f_t (any positive scale).
    Gamma_t = f_{T-1} + sum_{j>=t} f_j ; a_t = f_t^2 / Gamma_{t+1} ; bb_t = f_t / Gamma_t."""
    f = np.maximum(np.asarray(f, float), 1e-12)
    P = np.concatenate([np.cumsum(f[::-1])[::-1], [0.0]])
    G = f[-1] + P
    return f ** 2 / G[1:], f / G[:-1]


def phi_H(s, H):
    return np.sqrt(np.maximum(H / np.asarray(s, float) - 1.0, 0.0))


def final_H_start(s, H):
    """Index where the final all-H interval starts (None if the schedule does not end at H)."""
    if s[-1] < H - 1e-6:
        return None
    j = len(s) - 1
    while j > 0 and s[j - 1] >= H - 1e-6:
        j -= 1
    return j


# ----------------------------------------------------------------------------- continuous global solver
def _g1(u):
    """Dimensionless marginal truncation slope -phi_1'(u) = 1 / (2 u^(3/2) sqrt(1 - u)) on (0, 3/4]."""
    return 1.0 / (2.0 * (u ** 1.5) * np.sqrt(1.0 - u))


def _inv_g1_vec(y, u_lo, u_hi=0.75):
    """Vectorized inversion of _g1(u) = y clipped to [u_lo, u_hi] (strictly decreasing on (0, 3/4])."""
    y = np.asarray(y, dtype=float)
    g_lo = _g1(u_hi)
    g_hi = _g1(u_lo)
    out = np.empty_like(y, dtype=float)
    low_m = y <= g_lo
    hi_m = y >= g_hi
    mid_m = ~(low_m | hi_m)
    out[low_m] = u_hi
    out[hi_m] = u_lo
    if np.any(mid_m):
        ym = y[mid_m]
        log_ym = np.log(ym)
        a = np.full_like(ym, u_lo)
        b = np.full_like(ym, u_hi)
        # Safeguarded Newton on F(u) = log(g1(u)) - log(y); F'(u) = (4u - 3) / (2u(1 - u)) < 0
        u = np.clip((2.0 * ym) ** (-2.0 / 3.0), u_lo + 1e-12, u_hi - 1e-12)
        for _ in range(16):
            Fu = -math.log(2.0) - 1.5 * np.log(u) - 0.5 * np.log(1.0 - u) - log_ym
            a = np.where(Fu > 0.0, u, a)
            b = np.where(Fu <= 0.0, u, b)
            dF = (4.0 * u - 3.0) / (2.0 * u * (1.0 - u))
            un = u - Fu / np.minimum(dF, -1e-15)
            bad = (un <= a) | (un >= b) | ~np.isfinite(un)
            u = np.where(bad, 0.5 * (a + b), un)
            if np.max(b - a) < 1e-14:
                break
        out[mid_m] = u
    return out


def fixed_token_continuous(bb, s_lo, H, B_s, tol=1e-10):
    """Globally optimal continuous schedule minimizing sum_t bb_t * sqrt(H / s_t - 1)
    subject to s_t in [s_lo, H] and sum_t s_t <= B_s (c2 > 0).

    Uses exact convex-envelope Lagrangian certification when duality gap is zero, and falls back
    to the exact Theorem 2 decomposition (inflection point 3H/4, convex KKT + 1D monotone branch-and-bound)
    accelerated by prefix-sum Lagrangian lower-bound pruning when the multiplier crosses a jump.
    """
    bb = np.asarray(bb, dtype=float)
    T = len(bb)
    if B_s < T * s_lo - 1e-9:
        raise ValueError('infeasible: even s = s_lo everywhere exceeds the budget')
    if B_s <= T * s_lo + 1e-9:
        return np.full(T, float(s_lo))
    if B_s >= T * H - 1e-9:
        return np.full(T, float(H))

    u_lo = float(s_lo) / float(H)
    B_u = float(B_s) / float(H)
    order = np.argsort(bb, kind='mergesort')
    w = bb[order]

    # Case A: all-concave regime (s_lo >= 3H/4) — exact closed form via Euclidean division
    if u_lo >= 0.75 - 1e-15:
        mH = max(0, min(T - 1, int(math.floor((B_u - T * u_lo) / (1.0 - u_lo)))))
        rem = (B_u - T * u_lo) - mH * (1.0 - u_lo)
        u_sol = np.full(T, u_lo)
        if mH > 0:
            u_sol[T - mH:] = 1.0
        if rem > 0.0 and T - mH - 1 >= 0:
            u_sol[T - mH - 1] = min(1.0, u_lo + rem)
        s = np.empty(T)
        s[order] = u_sol * H
        return s

    # Case B: inflection-crossing regime (s_lo < 3H/4 < H)
    # Exact convex-envelope threshold y_c: tangent from (1, 0) touches phi_1 at u = 1/2 with slope -2
    yc = 2.0 if u_lo <= 0.5 else 1.0 / math.sqrt(u_lo * (1.0 - u_lo))

    def lag_u(lam):
        y = lam / w
        return np.where(y < yc, 1.0, _inv_g1_vec(y, u_lo, 0.75))

    lo = 0.0
    hi = float(w[-1] * max(yc, _g1(u_lo))) * 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if np.sum(lag_u(mid)) > B_u:
            lo = mid
        else:
            hi = mid

    u_hi = lag_u(hi)
    # Zero duality gap certificate: sum(u_hi) == B_u directly proves global optimality
    if abs(float(np.sum(u_hi)) - B_u) <= 1e-9 * max(1.0, B_u):
        s = np.empty(T)
        s[order] = u_hi * H
        return s

    # Multiplier crossed a jump: use O(T) prefix-sum Lagrangian pruning + exact Theorem 2 solver
    lam_star = 0.5 * (lo + hi)
    u_conv_star = _inv_g1_vec(lam_star / w, u_lo, 0.75)
    dual_term = np.minimum(w * np.sqrt(np.maximum(1.0 / u_conv_star - 1.0, 0.0)) + lam_star * u_conv_star, lam_star)
    P_dual = np.concatenate([[0.0], np.cumsum(dual_term)])
    mH_arr = np.arange(T)
    LB_mH = P_dual[T - mH_arr] + lam_star * mH_arr - lam_star * B_u

    def solve_convex(w_sub, S_u):
        p = len(w_sub)
        if p == 0:
            return 0.0, np.empty(0)
        if S_u <= p * u_lo + 1e-13:
            return float(np.sum(w_sub) * math.sqrt(1.0 / u_lo - 1.0)), np.full(p, u_lo)
        if S_u >= p * 0.75 - 1e-13:
            return float(np.sum(w_sub) * math.sqrt(1.0 / 0.75 - 1.0)), np.full(p, 0.75)
        l_lo = float(w_sub[0] * _g1(0.75))
        l_hi = float(w_sub[-1] * _g1(u_lo))
        for _ in range(55):
            mid = 0.5 * (l_lo + l_hi)
            if np.sum(_inv_g1_vec(mid / w_sub, u_lo, 0.75)) > S_u:
                l_lo = mid
            else:
                l_hi = mid
        u_opt = _inv_g1_vec(0.5 * (l_lo + l_hi) / w_sub, u_lo, 0.75)
        return float(np.sum(w_sub * np.sqrt(np.maximum(1.0 / u_opt - 1.0, 0.0)))), u_opt

    best_v = math.inf
    best_u = None
    for mH in np.argsort(LB_mH):
        mH = int(mH)
        if LB_mH[mH] > best_v + tol:
            break
        S_rem = B_u - mH
        if S_rem < (T - mH) * u_lo - 1e-12:
            continue

        # Candidate 1: no concave interior coordinate
        p1 = T - mH
        if p1 * u_lo - 1e-12 <= S_rem <= p1 * 0.75 + 1e-12:
            v1, u1 = solve_convex(w[:p1], min(max(S_rem, p1 * u_lo), p1 * 0.75))
            if v1 < best_v:
                best_v, best_u = v1, np.concatenate([u1, np.ones(mH)])

        # Candidate 2: one concave interior coordinate xi in I_{mH}
        p2 = T - mH - 1
        if p2 >= 0:
            I_lo = max(0.75, S_rem - p2 * 0.75)
            I_hi = min(1.0, S_rem - p2 * u_lo)
            if I_lo <= I_hi + 1e-12:
                I_lo = min(I_lo, I_hi)

                def eval_xi(xi):
                    vp, _ = solve_convex(w[:p2], S_rem - xi)
                    return float(w[p2] * math.sqrt(max(1.0 / xi - 1.0, 0.0))) + vp

                ub = best_v
                best_xi = None
                for pt in (I_lo, I_hi):
                    v_pt = eval_xi(pt)
                    if v_pt < ub:
                        ub, best_xi = v_pt, pt
                if I_hi - I_lo > 1e-12:
                    def lb_seg(a, b):
                        va, _ = solve_convex(w[:p2], S_rem - a)
                        return float(w[p2] * math.sqrt(max(1.0 / b - 1.0, 0.0))) + va

                    active = [(lb_seg(I_lo, I_hi), I_lo, I_hi)]
                    while active:
                        active.sort(key=lambda x: x[0])
                        cur_lb, a, b = active.pop(0)
                        if cur_lb >= ub - tol:
                            break
                        mid = 0.5 * (a + b)
                        vm = eval_xi(mid)
                        if vm < ub:
                            ub, best_xi = vm, mid
                        for seg in ((a, mid), (mid, b)):
                            ls = lb_seg(seg[0], seg[1])
                            if ls < ub - tol:
                                active.append((ls, seg[0], seg[1]))
                if best_xi is not None and ub < best_v:
                    _, u2 = solve_convex(w[:p2], S_rem - best_xi)
                    best_v, best_u = ub, np.concatenate([u2, [best_xi], np.ones(mH)])

    s = np.empty(T)
    s[order] = best_u * H
    return s


# ----------------------------------------------------------------------------- stage discretization
def _stage_dp_coarse(zv, w, K, forced, max_blocks=1000):
    """Weighted SSE partition of zv into at most K intervals, coarsening into <= max_blocks
    blocks when T is large so runtime stays sub-second; exact boundaries are refined later."""
    T = len(zv)
    forced_pts = sorted(p for p in forced if 0 < p < T)
    if T <= max_blocks:
        edges = list(range(T + 1))
    else:
        step = max(1, T // max_blocks)
        pts = set(range(0, T + 1, step))
        pts.add(T)
        pts.update(forced_pts)
        edges = sorted(pts)

    M = len(edges) - 1
    bw = np.empty(M)
    bz = np.empty(M)
    bz2 = np.empty(M)
    for idx in range(M):
        a, b = edges[idx], edges[idx + 1]
        wi = w[a:b]
        zi = zv[a:b]
        bw[idx] = np.sum(wi)
        bz[idx] = np.sum(wi * zi)
        bz2[idx] = np.sum(wi * zi * zi)

    W = np.concatenate([[0.0], np.cumsum(bw)])
    WZ = np.concatenate([[0.0], np.cumsum(bz)])
    WZ2 = np.concatenate([[0.0], np.cumsum(bz2)])
    edge_idx = {e: idx for idx, e in enumerate(edges)}
    fpos = np.array(sorted(edge_idx[p] for p in forced_pts), int)

    D = np.full((K + 1, M + 1), np.inf)
    D[0, 0] = 0.0
    arg = np.zeros((K + 1, M + 1), int)
    for k in range(1, min(K, M) + 1):
        for j in range(k, M + 1):
            i = np.arange(k - 1, j)
            sw = W[j] - W[i]
            sz = WZ[j] - WZ[i]
            e = D[k - 1, i] + (WZ2[j] - WZ2[i]) - sz * sz / np.maximum(sw, 1e-300)
            if len(fpos):
                idx = np.searchsorted(fpos, i, side='right')
                e = np.where((idx < len(fpos)) & (fpos[idx.clip(max=len(fpos) - 1)] < j), np.inf, e)
            m = int(np.argmin(e))
            D[k, j] = e[m]
            arg[k, j] = i[m]

    kbest = int(np.argmin(D[1:min(K, M) + 1, M])) + 1
    out, j, k = [], M, kbest
    while k > 0:
        i = int(arg[k, j])
        out.append((edges[i], edges[j]))
        j = i
        k -= 1
    return out[::-1]


def feasible_lengths(C, s_lo, H, qs, n_min, g):
    """Feasible discrete sequence lengths L in [s_lo, H] (multiples of qs) satisfying n = C / L >= n_min
    and (when g > 0) integer batch n divisible by g."""
    if g == 0:
        return [s for s in range(s_lo, H + 1, qs) if C / s >= n_min - 1e-12]
    return [s for s in range(s_lo, H + 1, qs) if C % s == 0 and (C // s) >= n_min and (C // s) % g == 0]


def _optimal_cuts(bb, prefix, levels, H, budget):
    """Minimize J over ordered integer boundaries for one ordered set of lengths.

    Cut x[i] counts updates at or below levels[i]. Starting from all updates at the
    largest length, moving cut i right by one saves d[i] units of length and adds
    drop[i] * bb[x[i]] to J. Equal cuts allow a length to be skipped.
    """
    T = len(bb)
    phi = phi_H(levels, H).astype(np.longdouble)
    d = np.diff(levels)
    drop = -np.diff(phi)
    base = phi[-1] * prefix[-1]
    required = T * int(levels[-1]) - budget
    if required <= 0:
        return base, [0] * len(d)

    # Every saving is a multiple of this gcd. Round the requirement up exactly.
    unit = int(np.gcd.reduce(d))
    d //= unit
    required = (required + unit - 1) // unit

    # Relax cut ordering and allow fractional moves. Costs within each cut are
    # nondecreasing, so taking moves in cost/saving order solves the relaxation.
    # Stable sorting keeps each cut's moves in prefix order even for tied weights.
    prices = (drop / d)[:, None] * bb
    cut, step = np.divmod(np.argsort(prices, axis=None, kind='stable'), T)
    best_cuts = np.full(len(d), T, dtype=int)
    best = base + drop @ prefix[best_cuts]
    stack = [(np.zeros(len(d), dtype=int), best_cuts)]
    while stack:
        lo, hi = stack.pop()
        if d @ hi < required:
            continue
        remaining = required - int(d @ lo)
        x = lo.copy()
        if remaining <= 0:
            value = base + drop @ prefix[x]
            if value < best:
                best, best_cuts = value, x
            continue
        active = (lo[cut] <= step) & (step < hi[cut])
        savings = np.cumsum(np.where(active, d[cut], 0))
        last = np.searchsorted(savings, remaining)
        x += np.bincount(cut[:last][active[:last]], minlength=len(d))
        i = cut[last]
        # Round up the last fractional move for a candidate. Subtract the
        # rounded surplus to recover the fractional optimum as a lower bound.
        x[i] += 1
        excess = int(d @ x) - required
        lower = base + drop @ prefix[x] - excess * prices[i, x[i] - 1]
        if lower >= best:
            continue

        # Propagating a cut to the right restores ordering and only saves more.
        ordered = np.maximum.accumulate(x)
        value = base + drop @ prefix[ordered]
        if value < best:
            best, best_cuts = value, ordered

        violations = np.flatnonzero(x[:-1] > x[1:])
        if len(violations):
            i = violations[0]
            split = (x[i] + x[i + 1]) // 2
        elif excess:
            split = x[i] - 1
        else:
            # The relaxed minimizer is already integral and ordered.
            continue

        # Every feasible schedule has x[i] <= split or x[i] >= split + 1.
        # Propagate the two bounds to keep both boxes ordered.
        left = hi.copy()
        left[:i + 1] = np.minimum(left[:i + 1], split)
        right = lo.copy()
        right[i:] = np.maximum(right[i:], split + 1)
        stack.extend(((lo, left), (right, hi)))

    return best, best_cuts.tolist()


def exact_fixed_token_stages(bb, L_cand, H, B_s, K):
    """Solve the discrete fixed-token problem without a continuous initialization.

    For nondecreasing bb, sorting any feasible schedule by length cannot increase
    J (phi decreases with length), the budget or the number of stages. Search
    ordered boundaries for each possible set of min(K, number of levels) lengths.
    The subset count can be large when K is smaller than a dense grid.
    """
    bb = np.asarray(bb, dtype=float)
    levels = sorted(set(L_cand))
    if any(int(L) != L for L in levels):
        raise ValueError('expected integer candidate lengths')
    levels = list(map(int, levels))
    T = len(bb)
    budget = math.floor(B_s)
    if not T or K < 1 or not levels or levels[0] <= 0 or levels[-1] > H:
        raise ValueError('need positive T, K and candidate lengths in (0, H]')
    if not np.all(np.isfinite(bb)) or np.any(bb < 0):
        raise ValueError('expected finite nonnegative weights')
    if T * levels[0] > budget:
        raise ValueError('infeasible: minimum feasible discrete sequence length exceeds budget')
    if K == 1 or T * levels[-1] <= budget:
        return [[0, T, max(L for L in levels if T * L <= budget)]]
    if np.any(np.diff(bb) < 0):
        raise ValueError('exact discrete solver requires nondecreasing truncation weights')

    prefix = np.concatenate(([0.0], np.cumsum(bb, dtype=np.longdouble)))
    best = np.inf
    for subset in itertools.combinations(levels, min(K, len(levels))):
        if T * subset[0] > budget:
            break
        value, cuts = _optimal_cuts(bb, prefix, subset, H, budget)
        if value < best:
            best = value
            edges = [0, *cuts, T]
            stages = [[a, b, L] for a, b, L in zip(edges, edges[1:], subset) if a < b]
    return stages


def _use_exact_solver(bb, L_cand, K):
    # Avoid combinatorial subset enumeration on dense grids in automatic mode.
    n = len(L_cand)
    max_subsets = 128
    return K == 1 or (np.all(np.diff(bb) >= 0) and math.comb(n, min(n, K)) <= max_subsets)


def fixed_token_stages(bb, s_cont, L_cand, H, B_s, K):
    """Use the exact discrete solver on small monotone problems, else use local search."""
    if K < 1:
        raise ValueError('need K > 0')
    if _use_exact_solver(bb, L_cand, K):
        return exact_fixed_token_stages(bb, L_cand, H, B_s, K)

    bb = np.asarray(bb, dtype=float)
    T = len(bb)
    L_arr = np.array(sorted(L_cand), dtype=int)
    if len(L_arr) == 0:
        raise ValueError('no feasible discrete sequence length satisfies divisibility/alignment constraints')
    if T * int(L_arr[0]) > B_s + 1e-9:
        raise ValueError('infeasible: minimum feasible discrete sequence length exceeds budget')
    if T * int(L_arr[-1]) <= B_s + 1e-9:
        return [[0, T, int(L_arr[-1])]]

    P_bb = np.concatenate([[0.0], np.cumsum(bb)])
    phi_map = {int(L): float(phi_H(L, H)) for L in L_arr}
    idx_of = {int(L): idx for idx, L in enumerate(L_arr)}

    def eval_stages(st):
        c = sum((j - i) * L for i, j, L in st)
        if c > B_s + 1e-9:
            return math.inf, c
        v = sum((P_bb[j] - P_bb[i]) * phi_map[L] for i, j, L in st)
        return v, c

    def make_feasible(st, preserve_levels=False):
        st = [list(x) for x in st]
        if preserve_levels and len(st) >= 2:
            # First shift boundaries right (increasing shorter stages, shrinking longer stages) to meet budget
            for idx_s in range(len(st) - 1, 0, -1):
                excess = sum((j - i) * L for i, j, L in st) - B_s
                if excess <= 1e-9:
                    break
                dL = st[idx_s][2] - st[idx_s - 1][2]
                if dL <= 0:
                    continue
                max_shift = (st[idx_s][1] - st[idx_s][0]) - 1
                shift = min(max_shift, int(math.ceil(excess / dL)))
                if shift > 0:
                    st[idx_s - 1][1] += shift
                    st[idx_s][0] += shift
        while sum((j - i) * L for i, j, L in st) > B_s + 1e-9:
            best_drop = None
            for idx_s, (i, j, L) in enumerate(st):
                p = idx_of[L]
                if p == 0:
                    continue
                L_prev = int(L_arr[p - 1])
                dc = (j - i) * (L - L_prev)
                dj = (P_bb[j] - P_bb[i]) * (phi_map[L_prev] - phi_map[L])
                ratio = dj / dc
                if best_drop is None or ratio < best_drop[0]:
                    best_drop = (ratio, idx_s, L_prev)
            if best_drop is None:
                return None
            st[best_drop[1]][2] = best_drop[2]
        return st

    def local_optimize(st, preserve_levels=False):
        st = make_feasible(st, preserve_levels=preserve_levels)
        if st is None:
            return math.inf, []
        cur_v, cur_c = eval_stages(st)

        step_sizes = []
        d = 1
        while d < T:
            step_sizes.append(d)
            d *= 2
        step_sizes.reverse()

        for _ in range(40):
            improved = False
            # (a) Greedy single-stage level upgrades while budget permits
            while True:
                rem = B_s - cur_c
                best_up = None
                for idx_s, (i, j, L) in enumerate(st):
                    p = idx_of[L]
                    if p + 1 >= len(L_arr):
                        continue
                    L_next = int(L_arr[p + 1])
                    dc = (j - i) * (L_next - L)
                    if dc <= rem + 1e-9:
                        dj = (P_bb[j] - P_bb[i]) * (phi_map[L_next] - phi_map[L])
                        if dj < -1e-14 and (best_up is None or dj / dc < best_up[0]):
                            best_up = (dj / dc, idx_s, L_next, dj, dc)
                if best_up is None:
                    break
                _, idx_s, L_next, dj, dc = best_up
                st[idx_s][2] = L_next
                cur_v += dj
                cur_c += dc
                improved = True

            # (b) Multi-scale single-boundary and paired-boundary local search
            nb = len(st) - 1
            if nb >= 1:
                for step in step_sizes:
                    moved = True
                    while moved:
                        moved = False
                        for b_idx in range(nb):
                            i0, j0, L0 = st[b_idx]
                            _, j1, L1 = st[b_idx + 1]
                            if L0 == L1:
                                continue
                            for delta in (step, -step):
                                nb_pos = j0 + delta
                                if not (i0 < nb_pos < j1):
                                    continue
                                dc = delta * (L0 - L1)
                                if cur_c + dc > B_s + 1e-9:
                                    continue
                                dj = (P_bb[nb_pos] - P_bb[j0]) * (phi_map[L0] - phi_map[L1])
                                if dj < -1e-12:
                                    st[b_idx][1] = nb_pos
                                    st[b_idx + 1][0] = nb_pos
                                    cur_v += dj
                                    cur_c += dc
                                    moved = True
                                    improved = True
                                    break
                        if nb >= 2:
                            for b1 in range(nb):
                                dL1 = st[b1][2] - st[b1 + 1][2]
                                if dL1 == 0:
                                    continue
                                for b2 in range(b1 + 1, nb):
                                    dL2 = st[b2][2] - st[b2 + 1][2]
                                    if dL2 == 0:
                                        continue
                                    for d1 in (step, -step):
                                        p1_new = st[b1][1] + d1
                                        if not (st[b1][0] < p1_new < st[b1 + 1][1]):
                                            continue
                                        need2 = B_s - (cur_c + d1 * dL1)
                                        d2 = int(math.floor(need2 / dL2)) if dL2 > 0 else int(math.ceil(need2 / dL2))
                                        if d2 == 0:
                                            continue
                                        p2_new = st[b2][1] + d2
                                        lo2 = p1_new if b2 == b1 + 1 else st[b2][0]
                                        hi2 = st[b2 + 1][1]
                                        if not (lo2 < p2_new < hi2):
                                            continue
                                        dc = d1 * dL1 + d2 * dL2
                                        if cur_c + dc > B_s + 1e-9:
                                            continue
                                        dj = (
                                            (P_bb[p1_new] - P_bb[st[b1][1]]) * (phi_map[st[b1][2]] - phi_map[st[b1 + 1][2]])
                                            + (P_bb[p2_new] - P_bb[st[b2][1]]) * (phi_map[st[b2][2]] - phi_map[st[b2 + 1][2]])
                                        )
                                        if dj < -1e-12:
                                            st[b1][1] = p1_new
                                            st[b1 + 1][0] = p1_new
                                            st[b2][1] = p2_new
                                            st[b2 + 1][0] = p2_new
                                            cur_v += dj
                                            cur_c += dc
                                            moved = True
                                            improved = True
                                            break

            # (c) Try +/-1 discrete level change on any stage (re-optimizing boundaries if feasible)
            best_swap = None
            for idx_s, (i, j, L) in enumerate(st):
                p = idx_of[L]
                for dp in (-1, 1):
                    np_ = p + dp
                    if not (0 <= np_ < len(L_arr)):
                        continue
                    L_new = int(L_arr[np_])
                    dc = (j - i) * (L_new - L)
                    if cur_c + dc <= B_s + 1e-9:
                        dj = (P_bb[j] - P_bb[i]) * (phi_map[L_new] - phi_map[L])
                        if dj < -1e-12 and (best_swap is None or dj < best_swap[0]):
                            best_swap = (dj, idx_s, L_new, dc)
            if best_swap is not None:
                dj, idx_s, L_new, dc = best_swap
                st[idx_s][2] = L_new
                cur_v += dj
                cur_c += dc
                improved = True

            if not improved:
                break

        merged = []
        for i, j, L in st:
            if merged and merged[-1][2] == L:
                merged[-1][1] = j
            else:
                merged.append([int(i), int(j), int(L)])
        return cur_v, merged

    def snap_segs(segs):
        st = []
        for i, j in segs:
            ms = float(np.mean(s_cont[i:j]))
            pos = int(np.searchsorted(L_arr, ms, side='right')) - 1
            pos = max(0, min(len(L_arr) - 1, pos))
            if ms >= H - 1e-6 and L_arr[-1] == H:
                pos = len(L_arr) - 1
            st.append([int(i), int(j), int(L_arr[pos])])
        return st

    forced = set()
    jH = final_H_start(s_cont, H)
    if jH:
        forced.add(jH)

    candidates = [
        (snap_segs(_stage_dp_coarse(np.log(s_cont), s_cont, K, forced)), False),
        (snap_segs(_stage_dp_coarse(np.log(s_cont), np.ones(T), K, forced)), False),
    ]

    # Additional start: quantize s_cont directly onto nearest discrete level in log-space
    # (captures narrow high-length levels like 8192 when L_cand is sparse)
    if len(L_arr) <= K:
        log_L = np.log(L_arr.astype(float))
        nearest = np.argmin(np.abs(np.log(s_cont)[:, None] - log_L[None, :]), axis=1)
        q_st = []
        start = 0
        for t in range(1, T):
            if nearest[t] != nearest[start]:
                q_st.append([start, t, int(L_arr[nearest[start]])])
                start = t
        q_st.append([start, T, int(L_arr[nearest[start]])])
        if len(q_st) <= K:
            candidates.append((q_st, True))

        # Also start with all levels of L_arr present in chronological order if bb is non-decreasing
        if np.all(np.diff(bb) >= -1e-15) and T >= len(L_arr):
            m = len(L_arr)
            # Place initial boundaries at midpoints between log(L_arr) on s_cont (or evenly if absent)
            bnds = []
            prev = 0
            for idx_l in range(m - 1):
                thresh = math.sqrt(float(L_arr[idx_l]) * float(L_arr[idx_l + 1]))
                pos = int(np.searchsorted(s_cont, thresh))
                pos = max(prev + 1, min(T - (m - 1 - idx_l), pos))
                bnds.append(pos)
                prev = pos
            edges = [0] + bnds + [T]
            candidates.append(([[edges[k], edges[k + 1], int(L_arr[k])] for k in range(m)], True))

    best_v, best_st = math.inf, None
    for st0, keep_lvl in candidates:
        v, st = local_optimize(st0, preserve_levels=keep_lvl)
        if v < best_v:
            best_v, best_st = v, st
    return best_st


# ----------------------------------------------------------------------------- CLI driver
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--T', type=int, required=True, help='number of optimizer steps')
    lr = ap.add_mutually_exclusive_group(required=True)
    lr.add_argument('--const-lr', action='store_true', help='constant LR, no warmup')
    lr.add_argument('--decay-ratio', type=float, help='torchtitan decay_ratio (fraction of steps in linear decay)')
    lr.add_argument('--lr-file', help='JSON list of T per-step LR values (any positive scale)')
    ap.add_argument('--warmup', type=int, default=0, help='warmup steps (with --decay-ratio)')
    ap.add_argument('--min-lr-factor', type=float, default=0.0, help='torchtitan min_lr_factor (with --decay-ratio)')
    ap.add_argument('--H', type=int, required=True, help='target (maximum) sequence length')
    ap.add_argument('--s-lo', type=int, required=True, help='minimum sequence length')
    ap.add_argument('--tokens-per-step', type=int, default=None,
                    help='fixed tokens per step C = n_t * s_t (default: ref-len * ref-batch)')
    ap.add_argument('--ref-len', type=int, default=4096,
                    help='reference constant length s_ref; for c2 > 0, budget is mean(s) <= ref-len')
    ap.add_argument('--ref-batch', type=int, default=256,
                    help='reference batch size (used for default C = ref-len * ref-batch and FLOPs reporting)')
    ap.add_argument('--c1', type=int, default=None,
                    help='optional linear FLOP coeff per token (required only with --budget-flops or --c2 0)')
    ap.add_argument('--c2', type=int, default=None,
                    help='optional quadratic FLOP coeff (omit for c2 > 0 reference budget; set 0 for pure token budget)')
    ap.add_argument('--budget-flops', type=int, default=None,
                    help='override reference budget with an absolute FLOPs budget F_0 (requires --c1 and --c2)')
    ap.add_argument('--n-min', type=float, default=1.0, help='minimum global batch size (must satisfy C / H >= n_min)')
    ap.add_argument('--batch-multiple', type=int, default=1,
                    help='stage batches are multiples of this integer; 0 = allow real-valued batches C / L')
    ap.add_argument('--K', type=int, default=5, help='maximum number of stages')
    ap.add_argument('--discrete-only', action='store_true',
                    help='run the exact integer search only (requires nondecreasing weights). '
                         'Skips continuous diagnostics. Large length grids with K below the '
                         'number of lengths can require many subsets.')
    ap.add_argument('--qs', type=int, default=32, help='stage sequence lengths are multiples of this')
    ap.add_argument('--out', default=None, help='write the result JSON here')
    A_ = ap.parse_args(argv)

    T, H, s_lo, qs = A_.T, A_.H, A_.s_lo, A_.qs
    if T <= 0 or A_.K <= 0 or qs <= 0:
        sys.exit('need T, K and qs > 0')
    if A_.batch_multiple < 0:
        sys.exit('need --batch-multiple >= 0')
    if not (0 < s_lo < H):
        sys.exit('need 0 < s_lo < H')
    if s_lo % qs or H % qs:
        sys.exit('s_lo and H must be multiples of qs')

    C_tok = A_.tokens_per_step if A_.tokens_per_step is not None else A_.ref_len * A_.ref_batch
    if C_tok <= 0:
        sys.exit('tokens-per-step C must be positive')
    if C_tok / H < A_.n_min - 1e-12:
        sys.exit(f'need C / H >= n_min so H is feasible (got C/H={C_tok / H:.4g}, n_min={A_.n_min})')

    if A_.const_lr:
        f = np.ones(T)
    elif A_.lr_file:
        f = np.array(json.load(open(A_.lr_file)), float)
        if len(f) != T:
            sys.exit(f'--lr-file has {len(f)} values, expected T={T}')
        if np.any(f <= 0):
            sys.exit('LR values must be > 0')
    else:
        f = torchtitan_lr_factors(T, A_.warmup, A_.decay_ratio, A_.min_lr_factor)

    _, bb = weights(f)
    c1, c2 = A_.c1, A_.c2
    if A_.budget_flops is not None and (c1 is None or c2 is None):
        sys.exit('--budget-flops requires both --c1 and --c2')
    if c1 is not None and c1 <= 0:
        sys.exit('--c1 must be > 0')
    if c2 is not None and c2 < 0:
        sys.exit('--c2 must be >= 0')

    L_cand = feasible_lengths(C_tok, s_lo, H, qs, A_.n_min, A_.batch_multiple)
    if not L_cand:
        sys.exit('no feasible discrete sequence length satisfies C % s == 0 and batch alignment constraints')

    F_budget = None
    if c1 is not None and c2 is not None:
        F_budget = A_.budget_flops if A_.budget_flops is not None else T * C_tok * (c1 + c2 * A_.ref_len)

    s_cont = None
    # Branch 1: pure token budget (c2 == 0)
    if c2 == 0:
        if F_budget is not None and T * C_tok * c1 > F_budget:
            sys.exit(f'ERROR: infeasible pure token budget (T*C*c1={T * C_tok * c1} > budget_flops={F_budget})')
        if not A_.discrete_only:
            s_cont = np.full(T, float(H))
        L_max = int(L_cand[-1])
        raw_stages = [[0, T, L_max]]
        B_s = discrete_budget = T * H
        regime = 'pure_token_budget_c2_eq_0'
        stage_solver = 'max_feasible_length'
    else:
        # Branch 2: c2 > 0 (or omitted, since reference budget is independent of c1, c2)
        if A_.budget_flops is not None:
            available = A_.budget_flops - T * C_tok * c1
            B_s = available / (C_tok * c2)
            discrete_budget = available // (C_tok * c2)
            regime = 'absolute_flops_budget'
        else:
            B_s = discrete_budget = T * A_.ref_len
            regime = 'reference_budget_r_invariant'
        if A_.discrete_only:
            raw_stages = exact_fixed_token_stages(bb, L_cand, H, discrete_budget, A_.K)
            stage_solver = 'exact_discrete'
        else:
            s_cont = fixed_token_continuous(bb, s_lo, H, B_s)
            raw_stages = fixed_token_stages(bb, s_cont, L_cand, H, discrete_budget, A_.K)
            stage_solver = 'exact_discrete' if _use_exact_solver(bb, L_cand, A_.K) else 'local_search'

    stages = []
    for i, j, L in raw_stages:
        b = (C_tok // L) if A_.batch_multiple > 0 else (float(C_tok) / float(L))
        stages.append(dict(start=int(i), end=int(j), seq_len=int(L), batch=b))

    # ---- strict checks on the executable schedule ----
    assert 1 <= len(stages) <= A_.K and all(x['start'] < x['end'] for x in stages)
    assert stages[0]['start'] == 0 and stages[-1]['end'] == T
    assert all(x['end'] == y['start'] for x, y in zip(stages, stages[1:]))
    assert all(s_lo <= x['seq_len'] <= H and x['seq_len'] % qs == 0 for x in stages)
    if A_.batch_multiple > 0:
        assert all(x['seq_len'] * x['batch'] == C_tok and x['batch'] >= A_.n_min and x['batch'] % A_.batch_multiple == 0
                   for x in stages)
    else:
        assert all(abs(x['seq_len'] * x['batch'] - C_tok) <= 1e-6 * C_tok and x['batch'] >= A_.n_min - 1e-9
                   for x in stages)

    sum_len_used = sum((x['end'] - x['start']) * x['seq_len'] for x in stages)
    if sum_len_used > discrete_budget:
        sys.exit(f'BUG: schedule mean length {sum_len_used / T:.6f} exceeds budget {B_s / T:.6f}')

    J_cont = float(np.sum(bb * phi_H(s_cont, H))) if s_cont is not None else None
    J_stage = float(sum(float(np.sum(bb[x['start']:x['end']])) * float(phi_H(x['seq_len'], H)) for x in stages))
    J_ref = float(np.sum(bb) * float(phi_H(A_.ref_len, H))) if s_lo <= A_.ref_len <= H else None

    res = dict(
        mode='fixed_tokens',
        regime=regime,
        stage_solver=stage_solver,
        inputs=vars(A_),
        tokens_per_step=int(C_tok),
        total_tokens=int(T * C_tok),
        feasible_lengths=(L_cand if len(L_cand) <= 20 else f'{len(L_cand)} values in [{L_cand[0]}, {L_cand[-1]}]'),
        budget_mean_seq_len=float(B_s / T),
        mean_seq_len=float(sum_len_used / T),
        stages=stages,
        continuous=None if s_cont is None else dict(
            H_start_step=final_H_start(s_cont, H),
            s_first=float(s_cont[0]),
            s_mid=float(s_cont[T // 2]),
            s_last=float(s_cont[-1]),
            mean_seq_len=float(np.mean(s_cont)),
        ),
        truncation_objective=dict(
            J_continuous=J_cont,
            J_stage=J_stage,
            J_ref_const=J_ref,
            stage_gap_pct=None if J_cont is None else (
                max(0.0, 100.0 * (J_stage / J_cont - 1.0)) if J_cont > 0 else 0.0
            ),
        ),
    )

    if F_budget is not None:
        used_flops = sum((x['end'] - x['start']) * C_tok * (c1 + c2 * x['seq_len']) for x in stages)
        if used_flops > F_budget:
            sys.exit(f'BUG: schedule uses {used_flops / F_budget:.6f} of FLOPs budget')
        res.update(
            r=float(c2 / c1),
            budget_flops=F_budget,
            flops_used=used_flops,
            budget_fraction_used=float(used_flops / F_budget),
        )

    if A_.out:
        output = dict(res)
        if s_cont is not None:
            output.update(s_continuous=s_cont.tolist(), n_continuous=(C_tok / s_cont).tolist())
        with open(A_.out, 'w') as fp:
            json.dump(output, fp)
    print(json.dumps({k: v for k, v in res.items() if k != 'inputs'}, indent=1))
    return res


if __name__ == '__main__':
    try:
        main()
    except ValueError as e:
        sys.exit(f'ERROR: {e}')
