"""Track 1: joint batch-size and sequence-length schedule under a FLOP budget (paper App. C.4 / G.1-G.2),
variance model X(s) = v0 + v1/s (eq. 11, v0 > 0), FLOP cost C_F(s) = c1 s + c2 s^2 (eq. 2) for the
track-1 model, lr from the record's batch rule (lr_mul through (8,1.0), (16,1.52), (24,1.73) units).

Per step, for multiplier lam: n_t(s) = max(1, sqrt(eta^2 X(s) / (2 lam Gamma_{t+1} C(s)))),
F_t(s) = eta^2 X(s) / (2 Gamma_{t+1} n_t(s)) + K * eta/Gamma_t * phi_H(s) + lam * n_t(s) C(s);
s_t = argmin over the grid; lam set by sum_t n_t C(s_t) = F_record. eta_t depends on the batch n_t s_t
through the lr rule, so the solve is iterated to a fixed point.
Usage: python opt_joint_t1.py [xs.json]   (v0, v1 from the calibration; else the paper's illustrative ratio)
"""
import json
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from opt_schedule import record_schedule, BLOCK, H, COOLDOWN, FLOOR, N_BASE, GROWTH

UNIT = 2048 * 8
CAP_UNITS = 48
C1 = 6 * 94.2e6
C2 = 1.97e4
S = np.arange(2, 21) * BLOCK


def cost(s):
    return C1 * s + C2 * s * s


def lr_mul(units):
    """Record rule: log-log interpolation through (8,1.0), (16,1.52), (24,1.73); exponent 0.6 below, 0.5 above."""
    u = np.asarray(units, float)
    lu = np.log(u)
    pts_u, pts_m = np.log([8, 16, 24]), np.log([1.0, 1.52, 1.73])
    out = np.interp(lu, pts_u, pts_m)
    out = np.where(u < 8, 0.6 * (lu - pts_u[0]), out)
    out = np.where(u > 24, pts_m[2] + 0.5 * (lu - pts_u[2]), out)
    return np.exp(out)


m_rec, lr_rec, ws_rec, bounds = record_schedule()
T = len(m_rec)
sched_its = N_BASE + GROWTH
cd_start = int(sched_its * (1 - COOLDOWN))
frac = np.clip((np.arange(T) - cd_start) / (sched_its - cd_start), 0, 1)
ext = np.arange(T) >= bounds[-1][0]          # extension stage: lr sits at the floor


def eta_from_batch(units):
    e = lr_mul(units) * (1 - frac) + FLOOR * frac
    return np.where(ext, FLOOR, e)


w_rec = ws_rec[:, 1] * BLOCK
n_rec = m_rec / w_rec
F_REC = (n_rec * cost(w_rec)).sum()


def load_x(path):
    if path:
        d = json.load(open(path))
        s = np.array(sorted(int(k) for k in d["X"]))
        x = np.array([d["X"][str(k)] for k in s])
        A = np.stack([np.ones_like(s, dtype=float), 1.0 / s], 1)
        v0, v1 = np.linalg.lstsq(A, x, rcond=None)[0]
        return max(v0, 0.0), v1
    return 348.8252048967703, 393216.0       # paper App. H.10 illustrative values


def solve(K, v0, v1, iters=30):
    X = v0 + v1 / S
    C = cost(S)
    phi = np.sqrt(np.maximum(H / S - 1, 0))
    eta = lr_rec.copy()
    for _ in range(iters):
        gam = eta[-1] + np.concatenate([np.cumsum(eta[::-1])[::-1], [0.0]])
        A = eta ** 2 / (2 * gam[1:])
        b = K * eta / gam[:-1]

        def pick(lam):
            n = np.maximum(1.0, np.sqrt(A[:, None] * X[None] / (lam * C[None])))
            Fv = A[:, None] * X[None] / n + b[:, None] * phi[None] + lam * n * C[None]
            j = np.argmin(Fv, 1)
            return S[j], n[np.arange(T), j]

        lo, hi = 1e-30, 1e-10
        while (lambda r: (r[1] * cost(r[0])).sum())(pick(hi)) > F_REC:
            hi *= 4
        while (lambda r: (r[1] * cost(r[0])).sum())(pick(lo)) < F_REC:
            lo /= 4
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            s, n = pick(mid)
            if (n * cost(s)).sum() > F_REC:
                lo = mid
            else:
                hi = mid
        s, n = pick(hi)
        units = n * s / UNIT
        new_eta = eta_from_batch(units)
        if np.allclose(new_eta, eta, rtol=1e-4):
            break
        eta = 0.5 * eta + 0.5 * new_eta
    return s, n, units, eta


def stages(s, units, max_stages=8):
    """Monotone windows; piecewise-constant (window, batch units) runs, merged to <= max_stages."""
    s = np.maximum.accumulate(s)
    u = np.maximum(1, np.round(units)).astype(int)
    runs = []
    for t in range(T):
        key = (int(s[t]), int(u[t]))
        if runs and (runs[-1][1], runs[-1][2]) == key:
            continue
        runs.append([t, *key])
    return runs


if __name__ == "__main__":
    v0, v1 = load_x(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"v0={v0:.4g} v1={v1:.4g} floor crossover v1/v0={v1 / max(v0, 1e-30):.1f} tokens; c2/c1={C2 / C1:.3g}")
    units_rec = m_rec / UNIT
    for K in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3]:
        s, n, units, eta = solve(K, v0, v1)
        err = np.sqrt(np.mean((np.log(units) - np.log(units_rec)) ** 2))
        st = stages(s, units)
        print(f"K={K:g} batch logRMSE vs record={err:.3f} tokens/rec={(n * s).sum() / m_rec.sum():.3f} "
              f"stages={len(st)} {st[:3]} ... {st[-3:]}")


def solve_stages(K, v0, v1, iters=40, q=1.0):
    """App. G.3: one (s_j, n_j) per record stage j. A_j = sum eta^2/Gamma_{t+1}, B_j = sum eta/Gamma_t over the
    stage; n_j = max(1, sqrt(X(s) A_j / (2 lam m_j C(s)))), m_j = stage steps. Budget sum m_j n_j C(s_j) = F_REC."""
    X = v0 + v1 * S.astype(float) ** -q
    C = cost(S)
    phi = np.sqrt(np.maximum(H / S - 1, 0))
    mj = np.array([b - a for a, b in bounds], float)
    idx = np.concatenate([[j] * int(mj[j]) for j in range(len(bounds))])
    eta = lr_rec.copy()
    for _ in range(iters):
        gam = eta[-1] + np.concatenate([np.cumsum(eta[::-1])[::-1], [0.0]])
        Aj = np.bincount(idx, eta ** 2 / gam[1:])
        Bj = np.bincount(idx, eta / gam[:-1])

        def pick(lam):
            n = np.maximum(1.0, np.sqrt(Aj[:, None] * X[None] / (2 * lam * mj[:, None] * C[None])))
            n = np.minimum(n, CAP_UNITS * UNIT / S[None])   # one microbatch per step must fit in memory
            Fv = Aj[:, None] * X[None] / (2 * n) + K * Bj[:, None] * phi[None] + lam * mj[:, None] * n * C[None]
            j = np.argmin(Fv, 1)
            return S[j], n[np.arange(len(mj)), j]

        def spend(r):
            return (mj * r[1] * cost(r[0])).sum()
        lo, hi = 1e-30, 1e-10
        while spend(pick(hi)) > F_REC: hi *= 4
        while spend(pick(lo)) < F_REC: lo /= 4
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if spend(pick(mid)) > F_REC else (lo, mid)
        s, n = pick(hi)
        units = n * s / UNIT
        new_eta = eta_from_batch(units[idx])
        if np.allclose(new_eta, eta, rtol=1e-5):
            break
        eta = 0.5 * eta + 0.5 * new_eta
    return s, units, mj


def report_stages(v0, v1, Ks, q=1.0):
    rec_s = np.array([w_rec[a] for a, _ in bounds]); rec_u = np.array([m_rec[a] / UNIT for a, _ in bounds])
    print("record   s:", rec_s.tolist(), "units:", rec_u.tolist())
    for K in Ks:
        s, u, mj = solve_stages(K, v0, v1, q=q)
        toks = (mj * u).sum() / (mj * rec_u).sum()
        print(f"K={K:g}  s:", s.tolist(), "units:", np.round(u, 1).tolist(), f"tokens/rec={toks:.3f}")
