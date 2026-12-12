"""Track 2 attention-window schedule from the normalized minimax rule (paper Section 3.1, eqs. 15-21; Appendix C):
schedule B. It has no statistical coefficient (no rho, sigma, kappa).

Inputs are the same as schedule A (`opt_schedule_t2.py`, rho = 3e-3): the record's step plan (T = 4740, tokens
per step m_t, learning rate eta_t, eps = last eta), the validation window H = 27 blocks (3456 tokens), windows
in 128-token blocks from 2 to 27.

Mapping (as Track 1, `sched/opt_minimax_t1.py` of the Track 1 package). The attention window plays the role of
s_t and the record fixes tokens per step m_t, so n_t = m_t / s_t sequences and the attention cost of a step is
m_t (c1 + c2 s_t), linear in s_t. Then F_V = sum_t eta_t^2 / (m_t Gamma_{t+1}) does not depend on the windows,
V(s) - V(H) = 0, the weight nu of eq. (16) is 1 and max{R_V, R_B} = R_B (tau = 0 end of the scalar search,
Appendix C). With the upper bound R_B_hat of eq. (19):
    min_s  sum_t (beta_t^2 / p_t) u(s_t)   s.t.  sum_t m_t s_t <= budget,  s_min <= s_t <= H,
    u(s) = (1/s - 1/H) / (1/s_min - 1/H),
    beta_t = (eta_t / Gamma_t) / sum_j (eta_j / Gamma_j),  p_t = (eta_t / sqrt(Gamma_{t+1})) / sum_j (...).
Real solution: s_t = clip(sqrt(w_t / (lam m_t))); bisection on lam meets the budget.

Budget. The minimax rule needs a budget; we give it schedule A's (equal attention compute, so A and B differ
only in where the windows go). Stages (Appendix C.2): dynamic programming over boundaries minimizes the
cost-weighted squared deviation of log s_t; the final all-H stage is kept; each other stage takes the
token-weighted mean window, rounded down to a block. Rounding down leaves part of the budget unused, so the
solve budget is scaled up until the staged schedule uses schedule A's attention budget (closest match on a scan).
8 stages, as schedule A. Short window = min(11, long // 2), as the record and schedule A. The 40 extension steps
keep the last window (WS_EXT_LAST=1), as schedule A.

usage: python opt_minimax_t2.py [out.json]
"""
import json
import math
import sys

import numpy as np

from opt_schedule_t2 import (BLOCK, H, N_STAGES, NS, RHO_A, S_GRID, expand_env, record_schedule, short_of,
                             solve, stages_from, to_env)

S_MIN = float(S_GRID[0])
# FLOP ratio attention / dense per token and long-window token (scripts/flops_t2.py): dense 6 x 252.8M weights;
# attention 3 x 2 x 2 x 1024 per key, with 4 long-window layers + 12 short-window layers at ~half the window.
C2_C1 = (12 * 1024 * (4 + 12 * 0.5)) / (6 * 252_841_280)


def u(s):
    return (1.0 / s - 1.0 / H) / (1.0 / S_MIN - 1.0 / H)


def weights(m, lr, eps):
    T = len(m)
    gam = eps + np.concatenate([np.cumsum(lr[::-1])[::-1], [0.0]])  # Gamma_0..Gamma_T, Gamma_T = eps
    beta = lr / gam[:T]; beta /= beta.sum()
    p = lr / np.sqrt(gam[1:]); p /= p.sum()
    return beta ** 2 / p


def solve_real(w, m, budget):
    mh = m / m.mean()
    f = lambda lam: np.clip(np.sqrt(w / (lam * mh)), S_MIN, H)
    lo, hi = 1e-16, 1e4
    for _ in range(300):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if (f(mid) * m).sum() > budget else (lo, mid)
    return f(hi)


def stages_dp(s, m, k_total):
    """Appendix C.2: DP stage boundaries on log s (weights m_t C(s_t)), final all-H stage kept, round down."""
    T = len(s)
    jH = int(np.argmax(s >= H - 1e-6)) if (s >= H - 1e-6).any() else T
    n, k = jH, k_total - (jH < T)
    wt = m[:n] * (1 + C2_C1 * s[:n]); lg = np.log(s[:n])
    cw, cx, cxx = (np.concatenate([[0.0], np.cumsum(v)]) for v in (wt, wt * lg, wt * lg ** 2))
    E = np.full((k + 1, n + 1), np.inf); P = np.zeros((k + 1, n + 1), int); E[0, 0] = 0.0
    for kk in range(1, k + 1):
        for j in range(kk, n + 1):
            i = np.arange(kk - 1, j)  # last stage is [i, j)
            v = E[kk - 1, i] + (cxx[j] - cxx[i]) - (cx[j] - cx[i]) ** 2 / (cw[j] - cw[i])
            b = int(np.argmin(v)); E[kk, j] = v[b]; P[kk, j] = i[b]
    cuts = [n]
    for kk in range(k, 0, -1):
        cuts.append(P[kk, cuts[-1]])
    cuts = cuts[::-1]
    st = [(int(a), int(b), int((m[a:b] * s[a:b]).sum() / m[a:b].sum() // BLOCK)) for a, b in zip(cuts[:-1], cuts[1:])]
    if jH < T:
        st.append((jH, T, int(H // BLOCK)))
    return st


def env_of(st):
    """DP stages (start, end, blocks) -> WS_SCHEDULE; merges equal neighbours; the extension keeps the last window"""
    env = []
    for a, _, L in st:
        if a >= NS:
            continue
        if env and env[-1][2] == L:
            continue
        env.append([round(a / NS, 4), short_of(L), L])
    return env


def change_steps(env):
    """first step of each later stage: get_ws switches at the first t with t / NS >= start fraction"""
    return [math.ceil(f * NS - 1e-9) for f, _, _ in env[1:]]


def main():
    m, lr, ws = record_schedule()
    T = len(m)
    s_rec = (ws * BLOCK).astype(float)
    budget = float((s_rec * m).sum())
    eps = float(lr[-1])
    s_a_raw, _ = solve(m, lr, RHO_A, budget, eps)
    sched_a = to_env(stages_from(s_a_raw, N_STAGES))
    s_a = expand_env(sched_a)
    target = float((s_a * m).sum())
    w = weights(m, lr, eps)
    best = None
    for scale in np.linspace(0.9, 1.2, 151):
        env = env_of(stages_dp(solve_real(w, m, scale * target), m, N_STAGES))
        gap = abs((expand_env(env) * m).sum() / target - 1)
        if best is None or gap < best[0] - 1e-12:
            best = (gap, float(scale), env)
    _, scale, sched_b = best
    s_b = expand_env(sched_b)
    s_real = solve_real(w, m, target)
    score = lambda s: float(np.sqrt((w * u(s)).sum()))
    out = dict(method="normalized minimax, tau = 0 (R_B_hat), fixed tokens per step; budget = schedule A's", T=T,
               solve_budget_scale=scale, C2_C1=C2_C1, WS_SCHEDULE_A=sched_a, WS_SCHEDULE_B=sched_b,
               attn_budget_vs_record=dict(A=target / budget, B=float((s_b * m).sum() / budget)),
               R_B_hat=dict(real=score(s_real), B=score(s_b), A=score(s_a), record=score(s_rec)),
               change_steps=dict(A=change_steps(sched_a), B=change_steps(sched_b)))
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
