"""Compute-optimal context (attention window) schedule for the track-1 record, after
Sequence-Length Scheduling (Sec. 3.1 / App. C.3, H.5), specialized to fixed tokens per step.

Per step t (tokens m_t, lr eta_t, Gamma_t = eps + sum_{j>=t} eta_j), choose context s_t to minimize
    L_t(s) = [rho * eta_t^2 / (2 Gamma_{t+1} m_t) + lam * m_t] * s + (eta_t / Gamma_t) * sqrt(H/s - 1)
(variance-floor term v0*s/n with n = m/s sequences; attention cost m*c2*s; truncation bias, kappa = 1).
lam is set so sum_t m_t s_t equals the record's attention budget sum_t m_t s_t^rec.
"""
import json
import math
import sys
from itertools import accumulate

import numpy as np

BLOCK = 128
H = 2560  # validation long window (WS_POST_YARN_EXT * BLOCK)
S_GRID = np.arange(2, 21) * BLOCK  # allowed long windows 256..2560

# ---- record #360/#92 schedule (track_1_short/config.py) ----
N_BASE, GROWTH, N_EXT = 1122, 52, 20
DUR = [0.2854, 0.3209, 0.3931]
DUR = [d / sum(DUR) for d in DUR]
TAPER = 0.06
STAGES = [  # (duration, batch_tokens, (ws_short, ws_long) blocks, lr_mul)
    (DUR[0], 8 * 2048 * 8, (1, 3), 1.0),
    (DUR[1], 16 * 2048 * 8, (3, 7), 1.52),
    (DUR[2] - TAPER, 24 * 2048 * 8, (5, 11), 1.73),
    (TAPER, 20 * 2048 * 8, (5, 11), 1.73 * (20 / 24) ** 0.5),
    (None, 8 * 2048 * 8, (6, 13), 1.0),
]
COOLDOWN, FLOOR = 0.80, 0.30


def record_schedule():
    sched_its = N_BASE + GROWTH
    total = sched_its + N_EXT
    ends = [0, *[round(c * N_BASE) for c in accumulate(s[0] for s in STAGES[:-1])], total]
    ends[3:-1] = [e + GROWTH for e in ends[3:-1]]
    bounds = list(zip(ends[:-1], ends[1:]))
    m, lr, ws = np.zeros(total), np.zeros(total), np.zeros((total, 2), int)
    cd_start = int(sched_its * (1 - COOLDOWN))
    for i, (a, b) in enumerate(bounds):
        for t in range(a, b):
            _, bt, w, lm = STAGES[i]
            l = lm
            if t >= cd_start:
                f = min(1.0, (t - cd_start) / (sched_its - cd_start))
                l = l * (1 - f) + FLOOR * f
            m[t], lr[t], ws[t] = bt, l, w
    return m, lr, ws, bounds


def phi(s):
    return np.sqrt(np.maximum(H / s - 1.0, 0.0))


def solve(m, lr, rho, budget, eps):
    T = len(m)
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
        if (sched(mid) * m).sum() > budget:
            lo = mid
        else:
            hi = mid
    s = sched(hi)
    return s, hi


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
        # keep the token-weighted length (rounded to blocks), so the budget is ~unchanged
        n1, n2 = a[1] - a[0], b[1] - b[0]
        v = int(round((a[2] * n1 + b[2] * n2) / (n1 + n2) / BLOCK)) * BLOCK
        runs[j:j + 2] = [[a[0], b[1], v]]
    return [(a, b, v) for a, b, v in runs]


if __name__ == "__main__":
    m, lr, ws, bounds = record_schedule()
    s_rec = ws[:, 1] * BLOCK
    budget = (s_rec * m).sum()
    eps = lr[-1]
    print("stage bounds", bounds, "T", len(m))
    res = {}
    for rho in [0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0]:
        s, lam = solve(m, lr, rho, budget, eps)
        err = np.sqrt(np.mean((np.log(s) - np.log(s_rec)) ** 2))
        st = stages_from(s, 6)
        res[rho] = dict(err=float(err), lam=lam, stages=st)
        print(f"rho={rho:g} lam={lam:.3g} logRMSE vs record={err:.3f} stages={st}")
    json.dump({str(k): v for k, v in res.items()}, open(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", "w"))
