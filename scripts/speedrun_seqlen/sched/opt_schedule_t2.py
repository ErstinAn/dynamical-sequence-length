"""Track 2 (GPT-2 medium, record 2025-12-31): eq. (13) window schedule at fixed tokens per step.
Same solver as opt_schedule.py (track 1); only the record schedule, H and the grid change."""
import json, sys
import numpy as np
import opt_schedule as o

BLOCK = 128
o.H = 27 * BLOCK                      # ws_validate_post_yarn_ext
o.S_GRID = np.arange(2, int(__import__("os").environ.get("WMAX", 23)) + 1) * BLOCK
NS, NE = 4700, 40
BS = (131072, 262144, 393216) + (524288,) * 9
WS = (3, 7, 11, 13, 15, 17, 19, 21, 23, 23, 23, 23)


def record_schedule(ns=NS):
    T = ns + NE
    m, lr, ws = np.zeros(T), np.zeros(T), np.zeros(T, int)
    for t in range(T):
        if t >= ns:
            m[t], lr[t], ws[t] = 524288, 0.1, 23
            continue
        x = t / ns; i = int(12 * x)
        lm = 1.0 + 0.52 * (x > 1/12) + 0.21 * (x > 2/12) + 0.27 * (x > 3/12)
        if x >= 0.3:
            w = (1 - x) / 0.7; lm = lm * w + (1 - w) * 0.1
        m[t], lr[t], ws[t] = BS[i], lm, WS[i]
    return m, lr, ws


def to_env(st, ns=NS):
    return [[round(a / ns, 4), min(11, v // BLOCK // 2), v // BLOCK] for a, b, v in st if a < ns]


if __name__ == "__main__":
    m, lr, ws = record_schedule()
    s_rec = ws * BLOCK
    budget = (s_rec * m).sum()
    out = {}
    for rho in [0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]:
        s, lam = o.solve(m, lr, rho, budget, lr[-1])
        st = o.stages_from(s, 8)
        out[rho] = to_env(st)
        print(f"rho={rho:g} logRMSE={np.sqrt(np.mean((np.log(s)-np.log(s_rec))**2)):.3f} attn/rec={(o.stages_from(s,99) and (s*m).sum()/budget):.3f}")
        print("   ", out[rho])
    json.dump({str(k): v for k, v in out.items()}, open(__import__("os").environ.get("OUT", "t2_sched.json"), "w"))
