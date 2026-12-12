"""Track 2 (GPT-2 medium, record 2025-12-31, upstream PR #188): rho-based attention-window schedule (schedule A).

Compute-optimal context rule of "Sequence-Length Scheduling" (eq. 13; Sec. 3.1, App. C.3, H.5), specialized to
the record's fixed tokens per step. Per step t (tokens m_t, learning rate eta_t, Gamma_t = eps + sum_{j>=t} eta_j),
choose the long window s_t to minimize
    L_t(s) = [rho * eta_t^2 / (2 Gamma_{t+1} m_t) + lam * m_t] * s + (eta_t / Gamma_t) * sqrt(H/s - 1)
(variance-floor term v0 s/n with n = m/s sequences; attention cost m c2 s; truncation bias, kappa = 1).
lam is the smallest value that keeps sum_t m_t s_t at or below the record's attention budget. At rho = 3e-3 the
budget does not bind (lam = 0): the variance term alone shortens the windows, to ~0.5 x the record's budget.

Record schedule (track2/train_gpt_record.py, Hyperparameters, get_bs/get_ws/get_lr): 4700 scheduled + 40 extension
steps; tokens per step 131072, 262144, 393216, then 524288 (12 equal fractions; extension 524288); learning-rate
multiplier 1.0 / 1.52 / 1.73 / 2.0 by twelfths, 70 % linear cooldown to 0.1, 0.1 in the extension; long windows
(3, 7, 11, 13, 15, 17, 19, 21, 23, 23, 23, 23) blocks, 23 in the extension; validation window H = 27 blocks
(ws_validate_post_yarn_ext). One block = 128 tokens. Short window = min(11, long // 2), as the record.

usage: python opt_schedule_t2.py [out.json]      (prints the rho scan; schedule A = rho 3e-3)
"""
import json
import sys

import numpy as np

BLOCK = 128
H_BLOCKS = 27
H = H_BLOCKS * BLOCK                         # 3456 tokens
S_GRID = np.arange(2, H_BLOCKS + 1) * BLOCK  # allowed long windows 256..3456
NS, NE = 4700, 40                            # scheduled + extension steps
BS = (131072, 262144, 393216) + (524288,) * 9
BS_EXT = 524288
WS = (3, 7, 11, 13, 15, 17, 19, 21, 23, 23, 23, 23)
WS_FINAL = 23
N_STAGES = 8
RHO_A = 3e-3


def record_schedule(ns=NS):
    """-> m (tokens/step), lr (multiplier), ws (long window, blocks) for all ns + NE steps"""
    T = ns + NE
    m, lr, ws = np.zeros(T), np.zeros(T), np.zeros(T, int)
    for t in range(T):
        if t >= ns:
            m[t], lr[t], ws[t] = BS_EXT, 0.1, WS_FINAL
            continue
        x = t / ns
        i = int(12 * x)
        lm = 1.0 + 0.52 * (x > 1 / 12) + 0.21 * (x > 2 / 12) + 0.27 * (x > 3 / 12)
        if x >= 0.3:
            w = (1 - x) / 0.7
            lm = lm * w + (1 - w) * 0.1
        m[t], lr[t], ws[t] = BS[i], lm, WS[i]
    return m, lr, ws


def short_of(L):
    return min(11, L // 2)


def phi(s):
    return np.sqrt(np.maximum(H / s - 1.0, 0.0))


def solve(m, lr, rho, budget, eps):
    gam = eps + np.concatenate([np.cumsum(lr[::-1])[::-1], [0.0]])  # Gamma_0..Gamma_T
    mh = m / m.mean()
    var_w = lr ** 2 / (2 * gam[1:] * mh)       # eta^2 / (2 Gamma_{t+1} m)
    bias_w = lr / gam[:-1]                     # eta / Gamma_t
    S = S_GRID[None, :]

    def sched(lam):
        L = (rho * var_w[:, None] + lam * mh[:, None]) * S + bias_w[:, None] * phi(S)
        return S_GRID[np.argmin(L, axis=1)]

    lo, hi = 0.0, 1.0
    while (sched(hi) * m).sum() > budget:
        hi *= 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (sched(mid) * m).sum() > budget else (lo, mid)
    return sched(hi), hi


def stages_from(s, max_stages):
    """Piecewise-constant approximation (monotone non-decreasing, <= max_stages) by run merging."""
    s = np.maximum.accumulate(s)  # windows only grow (YaRN rescales on growth)
    runs = []
    for t, v in enumerate(s):
        if runs and runs[-1][2] == v:
            runs[-1][1] = t + 1
        else:
            runs.append([t, t + 1, int(v)])
    while len(runs) > max_stages:  # merge the adjacent pair with the smallest length gap
        j = min(range(len(runs) - 1), key=lambda i: (runs[i + 1][2] - runs[i][2]) * min(runs[i][1] - runs[i][0], runs[i + 1][1] - runs[i + 1][0]))
        a, b = runs[j], runs[j + 1]
        n1, n2 = a[1] - a[0], b[1] - b[0]  # keep the step-weighted length (rounded to blocks)
        v = int(round((a[2] * n1 + b[2] * n2) / (n1 + n2) / BLOCK)) * BLOCK
        runs[j:j + 2] = [[a[0], b[1], v]]
    return [(a, b, v) for a, b, v in runs]


def to_env(st, ns=NS):
    """stages (start, end, tokens) -> WS_SCHEDULE [[start fraction of ns, short, long], ...] (blocks)"""
    return [[round(a / ns, 4), short_of(v // BLOCK), v // BLOCK] for a, b, v in st if a < ns]


def expand_env(sched, ns=NS, ext_last=True):
    """WS_SCHEDULE -> long window (tokens) per step, exactly as get_ws of track2/train_gpt.py (WS_EXT_LAST=1)"""
    s = np.zeros(ns + NE)
    for t in range(ns + NE):
        if t >= ns:
            s[t] = (sched[-1][2] if ext_last else WS_FINAL) * BLOCK
        else:
            s[t] = [w for w in sched if w[0] <= t / ns][-1][2] * BLOCK
    return s


def main():
    m, lr, ws = record_schedule()
    s_rec = ws * BLOCK
    budget = float((s_rec * m).sum())
    out = {}
    for rho in [0.0, 1e-3, RHO_A, 1e-2, 3e-2]:
        s, lam = solve(m, lr, rho, budget, float(lr[-1]))
        env = to_env(stages_from(s, N_STAGES))
        used = float((expand_env(env) * m).sum() / budget)
        out[str(rho)] = dict(lam=lam, WS_SCHEDULE=env, attn_budget_vs_record=used)
        print(f"rho={rho:g} lam={lam:.3g} logRMSE vs record={np.sqrt(np.mean((np.log(s) - np.log(s_rec)) ** 2)):.3f} "
              f"staged attention budget / record = {used:.4f}")
        print("   ", env)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
