"""rho-free (max-method) sequence-length schedule: fixed batch size, or joint batch size + sequence length.

See README.md for usage and flops_budget_eq38.md for the FLOP coefficients.

Example (Llama3-1B, linear decay, joint, 5 stages, batch multiple of 8):
    python3 minimax_schedule.py --mode joint --c1 7414710272 --c2 229376 --T 19200 \
        --warmup 960 --decay-ratio 0.95 --H 16384 --s-lo 1024 --ref-len 4096 --ref-batch 256 \
        --n-min 8 --batch-multiple 8 --K 5 --qs 32 --out schedule.json
"""
import argparse, json, math, sys
import numpy as np


# ----------------------------------------------------------------------------- LR shape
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
    """Per-step weights from the LR shape f_t (any positive scale).
    Gamma_t = f_{T-1} + sum_{j>=t} f_j ;  a_t = f_t^2 / Gamma_{t+1} (noise) ;  bb_t = f_t / Gamma_t (truncation, rho excluded)."""
    f = np.maximum(np.asarray(f, float), 1e-12)
    P = np.concatenate([np.cumsum(f[::-1])[::-1], [0.0]])
    G = f[-1] + P
    return f ** 2 / G[1:], f / G[:-1]


# ----------------------------------------------------------------------------- basics
def cost(s, r):
    return s + r * s * s


def phi(s, H):
    return np.sqrt(np.maximum(H / np.asarray(s, float) - 1.0, 0.0))


def u_of(s, H, s_lo):
    """normalised 1/s: 0 at s=H, 1 at s=s_lo; phi_H(s)/phi_H(s_lo) = sqrt(u)."""
    return (1.0 / np.asarray(s, float) - 1.0 / H) / (1.0 / s_lo - 1.0 / H)


def bisect_log(too_small, lo=1e-30, hi=1e12, it=200):
    """too_small(x) True -> answer is larger than x. Returns the upper end (the feasible side)."""
    for _ in range(it):
        m = math.sqrt(lo * hi)
        if too_small(m):
            lo = m
        else:
            hi = m
    return hi


def solve_cubic(y, r, H, s_lo):
    """per-step root of s^2 (1 + 2 r s) = y, clipped to [s_lo, H]. g(s)=s^2+2rs^3 is increasing and convex,
    so Newton started from H (above the root) decreases monotonically to the root."""
    g = lambda s: s * s * (1 + 2 * r * s)
    s = np.full_like(y, float(H))
    for _ in range(100):
        s = np.maximum(s - (g(s) - y) / (2 * s + 6 * r * s * s), s_lo)
    s = np.where(g(H) <= y, float(H), s)
    s = np.where(g(s_lo) >= y, float(s_lo), s)
    return np.clip(s, s_lo, H)


# ----------------------------------------------------------------------------- fixed batch
def fixed_continuous(f, H, s_lo, r, Bn):
    """max method, fixed batch. Bn = budget expressed as sum_t c(s_t).  Returns s (T,), theta, w (T,)."""
    a, bb = weights(f)
    alpha = a / a.sum()
    p = np.sqrt(a) / np.sqrt(a).sum()
    q = bb / bb.sum()
    k = q ** 2 / p
    T = len(a)
    if T * cost(s_lo, r) > Bn * (1 + 1e-12):
        raise ValueError('infeasible: even s = s_lo everywhere exceeds the budget')
    if T * cost(H, r) <= Bn:
        return np.full(T, float(H)), None, alpha

    def solve_w(w):
        s_of = lambda lam: solve_cubic(w / lam, r, H, s_lo)
        lam = bisect_log(lambda m: np.sum(cost(s_of(m), r)) > Bn)
        return s_of(lam)

    RV = lambda s: float(np.sum(alpha * u_of(s, H, s_lo)))
    sZB = lambda s: float(np.sqrt(np.sum(k * u_of(s, H, s_lo))))
    s0 = solve_w(k)                      # theta = 0: truncation only
    if RV(s0) <= sZB(s0):
        return s0, 0.0, k
    s1 = solve_w(alpha)                  # theta = 1: noise only
    if RV(s1) >= sZB(s1):
        return s1, 1.0, alpha
    lo, hi = 0.0, 1.0
    for _ in range(50):
        th = 0.5 * (lo + hi)
        s = solve_w(th * alpha + (1 - th) * k)
        if RV(s) > sZB(s):
            lo = th
        else:
            hi = th
    th = hi
    w = th * alpha + (1 - th) * k
    return solve_w(w), th, w


def stage_dp(zv, w, K, forced):
    """min weighted SSE partition of steps into <= K intervals; forced = step indices that must start a stage."""
    T = len(zv)
    W = np.concatenate([[0], np.cumsum(w)])
    WZ = np.concatenate([[0], np.cumsum(w * zv)])
    WZ2 = np.concatenate([[0], np.cumsum(w * zv * zv)])
    fpos = np.array(sorted(forced), int)
    D = np.full((K + 1, T + 1), np.inf); D[0, 0] = 0
    arg = np.zeros((K + 1, T + 1), int)
    for k in range(1, K + 1):
        for j in range(k, T + 1):
            i = np.arange(k - 1, j)
            sw = W[j] - W[i]; sz = WZ[j] - WZ[i]
            e = D[k - 1, i] + (WZ2[j] - WZ2[i]) - sz * sz / np.maximum(sw, 1e-300)
            if len(fpos):
                idx = np.searchsorted(fpos, i, side='right')
                e = np.where((idx < len(fpos)) & (fpos[idx.clip(max=len(fpos) - 1)] < j), np.inf, e)
            m = int(np.argmin(e)); D[k, j] = e[m]; arg[k, j] = i[m]
    kbest = int(np.argmin(D[1:, T])) + 1
    out, j, k = [], T, kbest
    while k > 0:
        i = arg[k, j]; out.append((i, j)); j = i; k -= 1
    return out[::-1]


def jump_boundaries(s, rjump=0.12, mwin=3):
    out, ls = [], np.log(s)
    for j in range(1, len(s)):
        if abs(ls[j] - ls[j - 1]) > rjump:
            if abs(np.log(np.median(s[j:j + mwin]) / np.median(s[max(0, j - mwin):j]))) > rjump:
                out.append(j)
    return out


def final_H_start(s, H):
    """index where the final all-H interval starts (None if the schedule does not end at H)."""
    if s[-1] < H - 1e-6:
        return None
    j = len(s) - 1
    while j > 0 and s[j - 1] >= H - 1e-6:
        j -= 1
    return j


def fixed_stages(s_hat, w, H, s_lo, r, Bn, K, qs):
    """5-stage version of a fixed-batch schedule (paper H.9): DP on log s with weights c(s); stage length keeps the
    stage's FLOPs (eq. 91), floored to qs; then spend leftover budget by +qs on the stage with the best
    d(relaxed objective)/d(cost); merge equal neighbours. Relaxed objective = sum_t w_t / s_t."""
    T = len(s_hat)
    forced = set(jump_boundaries(s_hat))
    jH = final_H_start(s_hat, H)
    if jH:
        forced.add(jH)
    forced.discard(0)
    stages = []
    for i, j in stage_dp(np.log(s_hat), cost(s_hat, r), K, forced):
        mc = np.mean(cost(s_hat[i:j], r))
        L = (-1 + math.sqrt(1 + 4 * r * mc)) / (2 * r) if r > 0 else mc
        L = min(H, max(s_lo, L))
        stages.append([int(i), int(j), max(s_lo, int(math.floor(L / qs + 1e-9)) * qs)])
    total = lambda: sum((j - i) * cost(float(L), r) for i, j, L in stages)
    Qst = lambda i, j, L: float(np.sum(w[i:j]) / L)
    while True:
        rem, best = Bn - total(), None
        for idx, (i, j, L) in enumerate(stages):
            if L + qs > H:
                continue
            dc = (j - i) * (cost(float(L + qs), r) - cost(float(L), r))
            if dc > rem + 1e-6:
                continue
            dq = Qst(i, j, L + qs) - Qst(i, j, L)
            if dq < 0 and (best is None or dq / dc < best[0]):
                best = (dq / dc, idx)
        if best is None:
            break
        stages[best[1]][2] += qs
    merged = []
    for st in stages:
        if merged and merged[-1][2] == st[2]:
            merged[-1][1] = st[1]
        else:
            merged.append(list(st))
    return merged


def fixed_stages_opt(f, s_hat, w, H, s_lo, r, Bn, K, qs, max_solves=3000, exact_tokens=False):
    """K stages for the fixed-batch schedule, optimised on the stage score itself (same idea as joint_stages).
    1. initial boundaries: DP on log s with weights c(s), forced boundary at the all-H stage; and, as a second
       start, the boundaries of fixed_stages (H.9); step 2 runs from each and keeps the better result;
    2. for given boundaries, stage lengths minimise max(R_V, sqrt(R_B)) under the budget (SLSQP, log lengths);
       boundaries move by local search (steps 512 ... 1, at most max_solves solves);
    3. lengths floored to qs (H if within qs/2 of H), then +qs greedily on the stage with the largest score
       drop per unit cost while budget remains; merge equal neighbours;
    4. exact_tokens (token budget, c2 = 0): boundaries moved by a few updates so that the budget is used exactly
       (exact_token_budget)."""
    from scipy.optimize import minimize
    a, bb = weights(f)
    alpha = a / a.sum()
    p = np.sqrt(a) / np.sqrt(a).sum()
    q = bb / bb.sum()
    k = q ** 2 / p
    T = len(a)
    lo, hi = math.log(s_lo), math.log(H)
    score_s = lambda s: max(float(np.sum(alpha * u_of(s, H, s_lo))), math.sqrt(float(np.sum(k * u_of(s, H, s_lo)))))

    def solve(bnds, y0):
        idx = [0] + list(bnds)
        m = np.diff(idx + [T]).astype(float)
        Al, Kk = np.add.reduceat(alpha, idx), np.add.reduceat(k, idx)
        pr = lambda y: (np.sum(Al * u_of(np.exp(y), H, s_lo)), math.sqrt(max(np.sum(Kk * u_of(np.exp(y), H, s_lo)), 0.0)))
        if y0 is None or len(y0) != len(m):
            y0 = np.full(len(m), lo)
        x0 = np.append(y0, max(pr(y0)))
        cons = [{'type': 'ineq', 'fun': lambda x: x[-1] - pr(x[:-1])[0]},
                {'type': 'ineq', 'fun': lambda x: x[-1] - pr(x[:-1])[1]},
                {'type': 'ineq', 'fun': lambda x: (Bn - np.sum(m * cost(np.exp(x[:-1]), r))) / Bn}]
        res = minimize(lambda x: x[-1], x0, method='SLSQP', constraints=cons,
                       bounds=[(lo, hi)] * len(m) + [(0, None)], options={'maxiter': 500, 'ftol': 1e-12})
        y = np.clip(res.x[:-1], lo, hi)
        if np.sum(m * cost(np.exp(y), r)) > Bn * (1 + 1e-6):
            return math.inf, y
        return max(pr(y)), y

    forced = set()
    jH = final_H_start(s_hat, H)
    if jH:
        forced.add(jH)
    old = fixed_stages(s_hat, w, H, s_lo, r, Bn, K, qs)          # boundaries of the H.9 method as a second start
    starts = [([i for i, _ in stage_dp(np.log(s_hat), cost(s_hat, r), K, forced)][1:], None),
              ([x[0] for x in old][1:], np.log([float(x[2]) for x in old]))]
    solves, best = 0, None
    for b_, y_ in starts:
        v_, y_ = solve(b_, y_)
        solves += 1
        for d in [512, 128, 32, 8, 2, 1]:
            improved = True
            while improved and solves < max_solves:
                improved = False
                for i in range(len(b_)):
                    for step in (d, -d):
                        nb = list(b_); nb[i] += step
                        lo_ = nb[i - 1] if i else 0
                        hi_ = nb[i + 1] if i + 1 < len(nb) else T
                        if not (lo_ < nb[i] < hi_):
                            continue
                        v, yy = solve(nb, y_); solves += 1
                        if v < v_ - 1e-10:
                            v_, b_, y_, improved = v, nb, yy, True
        if best is None or v_ < best:
            best, bnds, y = v_, b_, y_
    idx = [0] + bnds + [T]
    L = np.exp(y)
    st = [[idx[j], idx[j + 1], int(H) if L[j] >= H - qs / 2 else max(s_lo, int(math.floor(L[j] / qs + 1e-9)) * qs)]
          for j in range(len(L))]

    def expand(st):
        s = np.empty(T)
        for i, j, Lx in st:
            s[i:j] = Lx
        return s

    total = lambda: sum((j - i) * cost(float(Lx), r) for i, j, Lx in st)
    while True:
        rem, cur, cand = Bn - total(), score_s(expand(st)), None
        for x in st:
            if x[2] + qs > H:
                continue
            dc = (x[1] - x[0]) * (cost(float(x[2] + qs), r) - cost(float(x[2]), r))
            if dc > rem + 1e-6:
                continue
            x[2] += qs; dv = score_s(expand(st)) - cur; x[2] -= qs
            if dv < 0 and (cand is None or dv / dc < cand[0]):
                cand = (dv / dc, x)
        if cand is None:
            break
        cand[1][2] += qs
    merged = []
    for x in st:
        if merged and merged[-1][2] == x[2]:
            merged[-1][1] = x[1]
        else:
            merged.append([int(x[0]), int(x[1]), int(x[2])])
    exact = None
    if exact_tokens:
        merged, exact = exact_token_budget(merged, int(round(Bn)), alpha, k, H, s_lo)
    sc = score_s(expand(merged))
    return merged, dict(stage_score=sc, continuous_score=score_s(s_hat), score_gap_pct=100 * (sc / score_s(s_hat) - 1),
                        real_stage_score=float(best), boundary_solves=solves, search_capped=solves >= max_solves,
                        exact_token_budget=exact)


def exact_token_budget(st, N, alpha, k, H, s_lo, max_shift=40, max_combos=2_000_000):
    """token budget (c2 = 0): move stage boundaries by at most max_shift updates so that sum (j-i) L_j == N exactly,
    and among those shifts take the one with the lowest max(R_V, sqrt(Z_B)). Lengths are unchanged. Returns
    (stages, info); the stages are unchanged when no exact shift exists or the schedule already uses N."""
    import itertools
    K = len(st)
    L = np.array([x[2] for x in st], dtype=np.int64)
    used = int(sum((x[1] - x[0]) * x[2] for x in st))
    if used == N:
        return st, dict(applied=False, reason='already exact')
    if K < 2:
        return st, dict(applied=False, reason='one stage')
    b0 = np.array([x[0] for x in st][1:], dtype=np.int64)
    T = st[-1][1]
    diff = L[1:] - L[:-1]                          # moving boundary i earlier by one update adds diff[i] tokens
    need = N - used
    while max_shift > 0 and (2 * max_shift + 1) ** (K - 2) > max_combos:
        max_shift //= 2
    rng = np.arange(-max_shift, max_shift + 1, dtype=np.int64)
    D = np.array(list(itertools.product(rng, repeat=K - 2)), dtype=np.int64).reshape(-1, K - 2)
    rest = need - D @ diff[:-1]
    ok = (diff[-1] != 0) & (rest % diff[-1] == 0)
    d_last = np.where(ok, rest // np.where(diff[-1] != 0, diff[-1], 1), 0)
    ok &= np.abs(d_last) <= max_shift
    D = np.concatenate([D[ok], d_last[ok][:, None]], 1)
    if len(D) == 0:
        return st, dict(applied=False, reason=f'no exact shift within {max_shift} updates', sum_len_used=used, sum_len_budget=N)
    B = b0[None, :] - D
    idx = np.concatenate([np.zeros((len(B), 1), np.int64), B, np.full((len(B), 1), T)], 1)
    valid = np.all(np.diff(idx, axis=1) > 0, axis=1)
    if not valid.any():
        return st, dict(applied=False, reason='no exact shift keeps every stage non-empty', sum_len_used=used, sum_len_budget=N)
    B, D, idx = B[valid], D[valid], idx[valid]
    cA = np.concatenate([[0.0], np.cumsum(alpha)]); cK = np.concatenate([[0.0], np.cumsum(k)])
    u = u_of(L.astype(float), H, s_lo)
    RV = (np.diff(cA[idx], axis=1) * u).sum(1)
    RB = np.sqrt(np.maximum((np.diff(cK[idx], axis=1) * u).sum(1), 0.0))
    m = int(np.argmin(np.maximum(RV, RB)))
    bn = [0] + [int(x) for x in B[m]] + [T]
    out = [[bn[i], bn[i + 1], int(L[i])] for i in range(K)]
    assert sum((x[1] - x[0]) * x[2] for x in out) == N
    return out, dict(applied=True, shifts=[int(x) for x in D[m]], sum_len_before=used, sum_len_budget=N)


# ----------------------------------------------------------------------------- joint batch + length
def joint_lengths(f, H, s_lo):
    """max method, joint: s_t = clip(C q_t/p_t), C chosen so that Z_V = sqrt(Z_B). Independent of r and budget."""
    a, bb = weights(f)
    p = np.sqrt(a) / np.sqrt(a).sum()
    q = bb / bb.sum()
    k = q ** 2 / p
    s_of = lambda C: np.clip(C * q / p, s_lo, H)
    ZV = lambda s: float(np.sum(p * (s - s_lo) / (H - s_lo)))
    sZB = lambda s: float(np.sqrt(np.sum(k * u_of(s, H, s_lo))))
    C = bisect_log(lambda c: ZV(s_of(c)) < sZB(s_of(c)))
    return s_of(C)


def batch_continuous(a, s, r, Bn, n_min):
    """optimal real batch for given lengths: n_t = max(n_min, sqrt(a_t / (lam s_t c(s_t)))), sum n_t c(s_t) = Bn."""
    if np.sum(n_min * cost(s, r)) > Bn * (1 + 1e-12):
        raise ValueError('infeasible: n = n_min everywhere already exceeds the budget')
    n_of = lambda lam: np.maximum(n_min, np.sqrt(a / (lam * s * cost(s, r))))
    lam = bisect_log(lambda m: np.sum(n_of(m) * cost(s, r)) > Bn)
    return n_of(lam)


def stage_dp2(Z, w, K, forced):
    """weighted SSE partition of the rows of Z (T x d) into at most K intervals (paper eq. 34); forced = boundaries."""
    T = len(Z)
    W = np.concatenate([[0], np.cumsum(w)])
    WZ = np.vstack([np.zeros(Z.shape[1]), np.cumsum(w[:, None] * Z, 0)])
    WZ2 = np.concatenate([[0], np.cumsum(w * (Z ** 2).sum(1))])
    fpos = np.array(sorted(forced), int)
    D = np.full((K + 1, T + 1), np.inf); D[0, 0] = 0
    arg = np.zeros((K + 1, T + 1), int)
    for k in range(1, K + 1):
        for j in range(k, T + 1):
            i = np.arange(k - 1, j)
            sw = W[j] - W[i]; sz = WZ[j] - WZ[i]
            e = D[k - 1, i] + (WZ2[j] - WZ2[i]) - (sz ** 2).sum(1) / np.maximum(sw, 1e-300)
            if len(fpos):
                idx = np.searchsorted(fpos, i, side='right')
                e = np.where((idx < len(fpos)) & (fpos[idx.clip(max=len(fpos) - 1)] < j), np.inf, e)
            m = int(np.argmin(e)); D[k, j] = e[m]; arg[k, j] = i[m]
    k = min(K, T); j = T; out = []
    while k > 0:
        i = arg[k, j]; out.append((i, j)); j = i; k -= 1
    return [x for x in out[::-1] if x[1] > x[0]]


class JointScore:
    """the joint stage score (paper eq. 37 with the eq. 23 normalisation), evaluated per stage.
    Stage j = steps [i, j) with one length L and one batch n. All sums are over the steps of a stage."""

    def __init__(self, f, H, s_lo, r, Bn):
        a, bb = weights(f)
        self.a, self.H, self.s_lo, self.r, self.Bn, self.T = a, H, s_lo, r, Bn, len(a)
        self.p = np.sqrt(a) / np.sqrt(a).sum()
        q = bb / bb.sum()
        self.k = q ** 2 / self.p
        self.sqa = np.sqrt(a)
        FVs = lambda L: (self.sqa.sum() * math.sqrt(1 + r * L)) ** 2 / Bn
        self.lo, self.span = FVs(s_lo), FVs(H) - FVs(s_lo)

    def agg(self, bnds):
        idx = [0] + list(bnds)
        g = lambda v: np.add.reduceat(v, idx)
        return np.diff(idx + [self.T]).astype(float), g(self.p), g(self.k), g(self.sqa), g(self.a)

    def parts(self, bnds, L, n=None):
        """(noise score, truncation score). n = None: batches at their best real values for these lengths."""
        H, s_lo, r = self.H, self.s_lo, self.r
        m, P, Kk, SQ, A = self.agg(bnds)
        RV = np.sum(P * (L - s_lo) / (H - s_lo))
        FVs = np.sum(SQ * np.sqrt(1 + r * L)) ** 2 / self.Bn
        FV = np.sum(np.sqrt(A * m * cost(L, r) / L)) ** 2 / self.Bn if n is None else np.sum(A / (n * L))
        return RV + (FV - FVs) / self.span, math.sqrt(max(np.sum(Kk * u_of(L, H, s_lo)), 0.0))

    def continuous(self, s):
        return max(float(np.sum(self.p * (s - self.s_lo) / (self.H - self.s_lo))),
                   math.sqrt(float(np.sum(self.k * u_of(s, self.H, self.s_lo)))))


def solve_stage_lengths(J, bnds, y0):
    """for fixed boundaries: minimise max(parts) over log stage lengths (epigraph form, SLSQP)."""
    from scipy.optimize import minimize
    lo, hi = math.log(J.s_lo), math.log(J.H)
    pr = lambda y: J.parts(bnds, np.exp(y))
    x0 = np.append(y0, max(pr(y0)))
    cons = [{'type': 'ineq', 'fun': lambda x: x[-1] - pr(x[:-1])[0]},
            {'type': 'ineq', 'fun': lambda x: x[-1] - pr(x[:-1])[1]}]
    res = minimize(lambda x: x[-1], x0, method='SLSQP', constraints=cons,
                   bounds=[(lo, hi)] * len(y0) + [(0, None)], options={'maxiter': 500, 'ftol': 1e-12})
    y = np.clip(res.x[:-1], lo, hi)
    v = max(pr(y))
    v0 = max(pr(np.clip(y0, lo, hi)))
    return (v, y) if v <= v0 else (v0, np.clip(y0, lo, hi))


def stage_batches(J, st, n_min, g):
    """batch per stage for given (start, end, length) stages, total cost <= Bn. g = 0: real batches
    n_j = max(n_min, sqrt(A_j/(lam m_j L_j c(L_j)))). g > 0: multiples of g, >= n_min, floored from the real
    values, then +g greedily on the stage with the largest drop of sum A_j/(n_j L_j) per unit cost."""
    r, Bn = J.r, J.Bn
    m = np.array([j - i for i, j, _ in st], float)
    L = np.array([x[2] for x in st], float)
    A = np.array([J.a[i:j].sum() for i, j, _ in st])
    cc = m * cost(L, r)
    n_lo = n_min if g == 0 else math.ceil(max(n_min, g) / g) * g
    if np.sum(n_lo * cc) > Bn * (1 + 1e-12):
        return None
    n_of = lambda lam: np.maximum(n_lo, np.sqrt(A / (lam * m * L * cost(L, r))))
    n = n_of(bisect_log(lambda x: np.sum(n_of(x) * cc) > Bn, it=150))
    if g == 0:
        return n
    n = np.maximum(n_lo, np.floor(n / g + 1e-9) * g)
    while np.sum(n * cc) > Bn:
        n[int(np.argmax(np.where(n > n_lo, n, 0)))] -= g
    while True:
        ok = g * cc <= Bn - np.sum(n * cc)
        if not ok.any():
            break
        gain = np.where(ok, A / L * (1 / n - 1 / (n + g)) / cc, -1)
        n[int(np.argmax(gain))] += g
    return n


def joint_stages(f, s, n, H, s_lo, r, Bn, n_min, g, K, qs, max_solves=3000):
    """K stages for the joint schedule; each stage has one length and one batch.
    1. initial boundaries: DP on (log s, log n) of the continuous solution, weighted (paper eq. 34) and
       equal-weight; steps 2 runs from each and keeps the better result;
    2. for given boundaries, stage lengths minimise the stage score with real batches eliminated;
       boundaries move by local search (steps 512 ... 1, at most max_solves solves in total);
    3. lengths floored to qs (H if within qs/2 of H), batches made integer (stage_batches), then
       lengths (+-qs) and boundaries (+-1 ... 64 steps) moved while the score with integer batches improves."""
    J = JointScore(f, H, s_lo, r, Bn)
    T = len(s)
    forced = set()
    jH = final_H_start(s, H)
    if jH:
        forced.add(jH)
    w = n * cost(s, r)
    Z = np.stack([np.log(s), np.log(n)], 1)
    solves = 0
    best = None
    # two starts: weighted DP (eq. 34) and equal-weight DP; the local search is run from each, the better result kept
    for segs in (stage_dp2(Z, w, K, forced), stage_dp2_unweighted(Z, K, forced)):
        b_ = [i for i, _ in segs][1:]
        y_ = np.array([float(np.sum(w[i:j] * np.log(s[i:j])) / w[i:j].sum()) for i, j in segs])
        v_, y_ = solve_stage_lengths(J, b_, y_)
        solves += 1
        for d in [512, 128, 32, 8, 2, 1]:
            improved = True
            while improved and solves < max_solves:
                improved = False
                for i in range(len(b_)):
                    for step in (d, -d):
                        nb = list(b_); nb[i] += step
                        lo_ = nb[i - 1] if i else 0
                        hi_ = nb[i + 1] if i + 1 < len(nb) else T
                        if not (lo_ < nb[i] < hi_):
                            continue
                        v, yy = solve_stage_lengths(J, nb, y_); solves += 1
                        if v < v_ - 1e-10:
                            v_, b_, y_, improved = v, nb, yy, True
        if best is None or v_ < best:
            best, bnds, y = v_, b_, y_
    idx = [0] + bnds + [T]
    L = np.exp(y)
    st = [[idx[k], idx[k + 1], float(H) if L[k] >= H - qs / 2 else max(float(s_lo), math.floor(L[k] / qs + 1e-9) * qs)]
          for k in range(len(L))]

    def score(st):
        n = stage_batches(J, st, n_min, g)
        if n is None:
            return None, None
        return max(J.parts([x[0] for x in st][1:], np.array([x[2] for x in st]), n)), n

    cur, nb_ = score(st)
    if cur is None:
        raise ValueError('infeasible after staging: n_min in every stage exceeds the budget')
    for _ in range(1000):
        cand = None
        trials = []
        for i in range(len(st)):
            for dL in (qs, -qs):
                if s_lo <= st[i][2] + dL <= H:
                    tr = [list(x) for x in st]; tr[i][2] += dL; trials.append(tr)
        for i in range(1, len(st)):
            for d in (64, 16, 4, 1, -1, -4, -16, -64):
                if st[i - 1][0] < st[i][0] + d < st[i][1]:
                    tr = [list(x) for x in st]; tr[i][0] += d; tr[i - 1][1] += d; trials.append(tr)
        for tr in trials:
            v, tb = score(tr)
            if v is not None and v < cur - 1e-12 and (cand is None or v < cand[0]):
                cand = (v, tr, tb)
        if cand is None:
            break
        cur, st, nb_ = cand
    out = []
    for (i, j, Lx), b in zip(st, nb_):
        b = int(round(b)) if g > 0 else float(b)
        if out and out[-1][2] == int(Lx) and out[-1][3] == b:
            out[-1][1] = j
        else:
            out.append([int(i), int(j), int(Lx), b])
    return out, dict(stage_score=float(cur), continuous_score=J.continuous(s),
                     score_gap_pct=100 * (cur / J.continuous(s) - 1), real_stage_score=float(best),
                     boundary_solves=solves, search_capped=solves >= max_solves)


# ----------------------------------------------------------------------------- older joint staging, used by rho_schedule.py
def stage_dp2_unweighted(Z, K, forced):
    """equal-weight SSE partition on several columns (log s, log n) into exactly K intervals (fewer if T < K)."""
    T = len(Z)
    W = np.arange(T + 1, dtype=float)
    WZ = np.vstack([np.zeros(Z.shape[1]), np.cumsum(Z, 0)])
    WZ2 = np.concatenate([[0], np.cumsum((Z ** 2).sum(1))])
    fpos = np.array(sorted(forced), int)
    D = np.full((K + 1, T + 1), np.inf); D[0, 0] = 0
    arg = np.zeros((K + 1, T + 1), int)
    for k in range(1, K + 1):
        for j in range(k, T + 1):
            i = np.arange(k - 1, j)
            sw = W[j] - W[i]; sz = WZ[j] - WZ[i]
            e = D[k - 1, i] + (WZ2[j] - WZ2[i]) - (sz ** 2).sum(1) / np.maximum(sw, 1e-300)
            if len(fpos):
                idx = np.searchsorted(fpos, i, side='right')
                e = np.where((idx < len(fpos)) & (fpos[idx.clip(max=len(fpos) - 1)] < j), np.inf, e)
            m = int(np.argmin(e)); D[k, j] = e[m]; arg[k, j] = i[m]
    k = min(K, T); j = T; out = []
    while k > 0:
        i = arg[k, j]; out.append((i, j)); j = i; k -= 1
    return [x for x in out[::-1] if x[1] > x[0]]


def joint_stages_dp(s, n, a, H, s_lo, r, Bn, n_min, K, qs):
    """stages for the joint schedule: DP on (log s, log n); stage length = FLOPs-weighted geometric mean of s,
    floored to qs (H if within qs of H); one real batch per stage (eq. 80) using the whole budget."""
    forced = set()
    jH = final_H_start(s, H)
    if jH:
        forced.add(jH)
    w = n * cost(s, r)
    st = []
    for i, j in stage_dp2_unweighted(np.stack([np.log(s), np.log(n)], 1), K, forced):
        g = math.exp(float(np.sum(w[i:j] * np.log(s[i:j])) / w[i:j].sum()))
        L = float(H) if g >= H - qs else max(float(s_lo), math.floor(g / qs) * qs)
        st.append([i, j, L])
    m = np.array([j - i for i, j, _ in st], float)
    Ls = np.array([x[2] for x in st])
    A = np.array([a[i:j].sum() for i, j, _ in st])
    if np.sum(m * n_min * cost(Ls, r)) > Bn * (1 + 1e-12):
        raise ValueError('infeasible after staging: n_min in every stage exceeds the budget')
    n_of = lambda lam: np.maximum(n_min, np.sqrt(A / (lam * m * Ls * cost(Ls, r))))
    lam = bisect_log(lambda x: np.sum(m * n_of(x) * cost(Ls, r)) > Bn)
    nj = n_of(lam)
    return [[int(i), int(j), int(L), float(b)] for (i, j, L), b in zip(st, nj)], A


def round_batches(stages, A, r, Bn, n_min, g):
    """batch -> multiple of g, >= n_min, total cost <= Bn; then add g greedily to the stage with the best
    d(sum A_j/(n_j s_j)) / d(cost)."""
    n_floor = int(math.ceil(max(n_min, g) / g) * g)
    out = [[i, j, L, max(n_floor, int(math.floor(b / g + 1e-9)) * g)] for i, j, L, b in stages]
    total = lambda: sum((j - i) * n * cost(float(L), r) for i, j, L, n in out)
    if total() > Bn * (1 + 1e-12):
        raise ValueError('infeasible after rounding batches: lower batch bound times stages exceeds the budget')
    while True:
        rem, best = Bn - total(), None
        for idx, (i, j, L, n) in enumerate(out):
            dc = (j - i) * g * cost(float(L), r)
            if dc > rem + 1e-6:
                continue
            dq = A[idx] / L * (1.0 / (n + g) - 1.0 / n)
            if best is None or dq / dc < best[0]:
                best = (dq / dc, idx)
        if best is None:
            break
        out[best[1]][3] += g
    return out


# ----------------------------------------------------------------------------- driver
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['fixed', 'joint'], required=True)
    ap.add_argument('--c1', type=int, required=True, help='linear FLOP coefficient per token')
    ap.add_argument('--c2', type=int, required=True, help='quadratic FLOP coefficient')
    ap.add_argument('--T', type=int, required=True, help='number of optimizer steps')
    lr = ap.add_mutually_exclusive_group(required=True)
    lr.add_argument('--const-lr', action='store_true', help='constant LR, no warmup')
    lr.add_argument('--decay-ratio', type=float, help='torchtitan decay_ratio (fraction of steps in linear decay)')
    lr.add_argument('--lr-file', help='JSON list of T per-step LR values (any scale)')
    ap.add_argument('--warmup', type=int, default=0, help='warmup steps (with --decay-ratio)')
    ap.add_argument('--min-lr-factor', type=float, default=0.0, help='torchtitan min_lr_factor (with --decay-ratio)')
    ap.add_argument('--H', type=int, required=True, help='target (maximum) sequence length')
    ap.add_argument('--s-lo', type=int, required=True, help='minimum sequence length (also the normalisation end point)')
    ap.add_argument('--ref-len', type=int, default=4096, help='budget = T * ref_batch * C(ref_len)')
    ap.add_argument('--ref-batch', type=int, default=256)
    ap.add_argument('--budget-flops', type=int, default=None, help='override the budget (FLOPs)')
    ap.add_argument('--batch', type=int, default=None, help='fixed mode: the fixed batch size (default ref-batch)')
    ap.add_argument('--n-min', type=float, default=1.0, help='joint mode: minimum batch size')
    ap.add_argument('--batch-multiple', type=int, default=1, help='joint mode: stage batches are multiples of this; 0 = keep real-valued')
    ap.add_argument('--K', type=int, default=5, help='number of stages')
    ap.add_argument('--qs', type=int, default=32, help='stage lengths are multiples of this')
    ap.add_argument('--out', default=None, help='write the result JSON here')
    A_ = ap.parse_args(argv)

    T, H, s_lo, qs = A_.T, A_.H, A_.s_lo, A_.qs
    if not (0 < s_lo < H):
        sys.exit('need 0 < s_lo < H')
    if s_lo % qs or H % qs:
        sys.exit('s_lo and H must be multiples of qs')
    if A_.const_lr:
        f = np.ones(T)
    elif A_.lr_file:
        f = np.array(json.load(open(A_.lr_file)), float)
        if len(f) != T:
            sys.exit(f'--lr-file has {len(f)} values, expected T={T}')
        if np.any(f < 0):
            sys.exit('LR values must be >= 0')
    else:
        f = torchtitan_lr_factors(T, A_.warmup, A_.decay_ratio, A_.min_lr_factor)
    c1, c2 = A_.c1, A_.c2
    r = c2 / c1
    C = lambda s: c1 * s + c2 * s * s                               # exact integer FLOPs per sequence
    F = A_.budget_flops if A_.budget_flops is not None else T * A_.ref_batch * C(A_.ref_len)
    a, bb = weights(f)
    res = dict(mode=A_.mode, inputs=vars(A_), r=r, budget_flops=F)
    warnings = []
    if A_.mode == 'joint' and c2 == 0:
        warnings.append('c2 = 0 (token budget): longer sequences cost nothing extra, the noise score has zero range and the '
                        'normalisation is undefined. The lengths below have no basis; do not deliver them.')
    res['warnings'] = warnings

    if A_.mode == 'fixed':
        n = A_.batch or A_.ref_batch
        Bn = F / (n * c1)                                          # budget as sum_t c(s_t)
        s, th, w = fixed_continuous(f, H, s_lo, r, Bn)
        stages, info = fixed_stages_opt(f, s, w, H, s_lo, r, Bn, A_.K, qs, exact_tokens=(c2 == 0))
        stages = [dict(start=int(i), end=int(j), seq_len=int(L), batch=int(n)) for i, j, L in stages]
        res.update(theta=th, theta_meaning='1 = noise only, 0 = truncation only', stage_quality=info)
    else:
        Bn = F / c1                                                # budget as sum_t n_t c(s_t)
        s = joint_lengths(f, H, s_lo)
        n = batch_continuous(a, s, r, Bn, A_.n_min)
        st, info = joint_stages(f, s, n, H, s_lo, r, Bn, A_.n_min, A_.batch_multiple, A_.K, qs)
        stages = [dict(start=i, end=j, seq_len=L, batch=b) for i, j, L, b in st]
        res.update(n_min_active_fraction=float(np.mean(n <= A_.n_min * (1 + 1e-9))), stage_quality=info)

    # ---- checks on the executable schedule (exact FLOPs) ----
    assert stages[0]['start'] == 0 and stages[-1]['end'] == T
    assert all(x['end'] == y['start'] for x, y in zip(stages, stages[1:]))
    assert all(s_lo <= x['seq_len'] <= H and x['seq_len'] % qs == 0 for x in stages)
    used = sum((x['end'] - x['start']) * x['batch'] * C(x['seq_len']) for x in stages)
    res.update(stages=stages, flops_used=float(used), budget_fraction_used=float(used / F))
    jH = final_H_start(s, H)
    res.update(continuous=dict(H_start_step=jH, s_first=float(s[0]), s_mid=float(s[T // 2]), s_last=float(s[-1])))
    if used > F * (1 + 1e-9):
        sys.exit(f'BUG: schedule uses {used / F:.6f} of the budget')
    if A_.out:
        json.dump(dict(res, s_continuous=s.tolist(), n_continuous=(n.tolist() if A_.mode == 'joint' else None)), open(A_.out, 'w'))
    print(json.dumps({k: v for k, v in res.items() if k != 'inputs'}, indent=1))
    return res


if __name__ == '__main__':
    try:
        main()
    except ValueError as e:
        sys.exit(f'ERROR: {e}')
