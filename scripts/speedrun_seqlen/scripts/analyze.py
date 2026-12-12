"""usage: python scripts/analyze.py $WORK t2x
Reads $WORK/runs/t2x_<arm>_r<K>.out (round K = TRAIN_SEED K; all four arms of a round run on one node, rounds may
run on different nodes, so time comparisons are paired by round). Attempts (*.attempt*) are listed, never counted. Prints per-arm
statistics and the checks, and writes $WORK/report/summary_t2x.json. No scipy needed (Student t via the regularized
incomplete beta)."""
import glob, json, math, os, re, statistics as st, sys

TARGET = 2.92
DIVERGED = 0.05  # loss > target + 0.05 (or non-finite) counts as diverged; it still counts in every statistic
NS = 4700
EXPECTED_STEPS = {"t2x_base": 4740, "t2x_A": 4740, "t2x_B": 4740, "t2x_cut": 4640}
PLAN = {"t2x_base": 8, "t2x_A": 8, "t2x_B": 8, "t2x_cut": 8}
# window-change steps of A and B (must match scripts/arms.sh): get_ws switches at the first step t with t/4700 >= f
SCHED = {
    "A": [[0.0, 1, 3], [0.1668, 2, 4], [0.25, 2, 5], [0.5406, 3, 6], [0.6419, 3, 7], [0.7106, 4, 8], [0.7955, 5, 11], [0.8751, 11, 27]],
    "B": [[0.0, 1, 3], [0.3598, 2, 4], [0.5036, 3, 6], [0.6247, 4, 8], [0.7251, 5, 11], [0.8068, 7, 15], [0.8715, 11, 22], [0.9211, 11, 27]],
}
CHANGE = {k: [math.ceil(f * NS - 1e-9) for f, _, _ in v[1:]] for k, v in SCHED.items()}
CHANGE["base"] = [math.ceil(NS * i / 12 - 1e-9) for i in range(1, 9)]  # record: long window grows at twelfths 1..8
RE = re.compile(r"^step:(\d+)/(\d+) (?:val_loss:(\S+) )?train_time:(\d+)ms")


def t_sf(t, df):
    """P(T > t), Student t with df degrees of freedom."""
    if t == 0:
        return 0.5
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    x = df / (df + t * t)
    a, b = df / 2, 0.5
    def cf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / (d if abs(d) > 1e-300 else 1e-300); h = d
        for m in range(1, 400):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 / (1 + aa * d); c = 1 + aa / c; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 / (1 + aa * d); c = 1 + aa / c; de = d * c; h *= de
            if abs(de - 1) < 1e-13: break
        return h
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    ib = math.exp(lb) * cf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - math.exp(lb) * cf(b, a, 1 - x) / b
    return ib / 2 if t > 0 else 1 - ib / 2


def parse(path):
    """-> dict(final=(loss, time_s, steps) or None, steps={step: time_ms}, vals={step: (loss, time_ms)}, gpu, node, exit,
    warm = the warmup sampling steps the trainer printed)"""
    steps, vals, final, gpu, node, ex, warm, seed = {}, {}, None, "", "", None, None, None
    for line in open(path, errors="ignore"):
        if line.startswith("gpu="):
            gpu = line.split(" host=")[0].strip()  # never keep host names
        elif line.startswith("node_id="):
            node = line.strip().split("=", 1)[1]
        elif line.startswith("arm=") and " TRAIN_SEED=" in line:
            seed = line.split(" TRAIN_SEED=", 1)[1].split(" ", 1)[0]
        elif line.startswith("Sampling steps ["):
            warm = [int(x) for x in line.split("[", 1)[1].split("]", 1)[0].split(",") if x.strip()]
        elif line.startswith("run_arm: exit="):
            ex = int(line.strip().split("=", 1)[1])
        m = RE.match(line)
        if not m:
            continue
        s, tot, vl, t = int(m[1]), int(m[2]), m[3], int(m[4])
        if vl is None:
            steps[s] = t
            continue
        try:
            v = float(vl)
        except ValueError:
            v = float("nan")
        vals[s] = (v, t)
        if s == tot:
            final = (v, t / 1000, tot)
    return dict(final=final, steps=steps, vals=vals, gpu=gpu, node=node, exit=ex, warm=warm, seed=seed)


def load(work, track):
    arms, attempts = {}, {}
    for f in sorted(glob.glob(os.path.join(work, "runs", f"{track}_*_r*.out"))):
        arm, tag = os.path.basename(f)[:-4].rsplit("_", 1)
        if not re.fullmatch(r"r\d+", tag):
            continue
        r = parse(f); r["file"] = os.path.basename(f); r["tag"] = tag
        arms.setdefault(arm, []).append(r)
    for f in sorted(glob.glob(os.path.join(work, "runs", f"{track}_*_r*.out.attempt*"))):
        arm = os.path.basename(f).split(".out")[0].rsplit("_", 1)[0]
        attempts.setdefault(arm, []).append(os.path.basename(f))
    return arms, attempts


def welch_p_less(a, b):
    """one-sided test of mean(a) < mean(b) -> (t, df, p); None if not computable"""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    diff = st.mean(b) - st.mean(a)
    if va + vb == 0:
        return (math.copysign(math.inf, diff) if diff else 0.0, float("nan"), 0.0 if diff > 0 else (1.0 if diff < 0 else 0.5))
    se = math.sqrt(va + vb)
    num, den = (va + vb) ** 2, ((va ** 2 / (len(a) - 1)) if va else 0) + ((vb ** 2 / (len(b) - 1)) if vb else 0)
    df = num / den
    t = diff / se
    return t, df, t_sf(t, df)


def paired(ra, rb):
    """b minus a over runs with the same tag (rK = round K, adjacent in time): mean, sd, paired t, two-sided p."""
    A = {r["tag"]: r["final"] for r in ra if r["final"]}
    B = {r["tag"]: r["final"] for r in rb if r["final"]}
    tags = sorted(set(A) & set(B), key=lambda t: int(t[1:]))
    out = dict(n_pairs=len(tags), tags=tags)
    for k, i in (("loss", 0), ("time_s", 1)):
        d = [B[t][i] - A[t][i] for t in tags]
        if len(d) < 2 or not all(math.isfinite(x) for x in d):
            continue
        m, sd = st.mean(d), st.stdev(d)
        tt = m / (sd / math.sqrt(len(d))) if sd > 0 else (math.copysign(math.inf, m) if m else 0.0)
        out[k] = dict(mean=m, sd=sd, t=tt, df=len(d) - 1, p_two_sided=min(1.0, 2 * t_sf(abs(tt), len(d) - 1)),
                      n_lower=sum(x < 0 for x in d), diffs=d)
    return out


def welch_two_sided(a, b):
    """two-sided Welch test, mean(a) - mean(b) -> dict(diff, t, df, p_two_sided); None if not computable"""
    w = welch_p_less(a, b)
    if not w:
        return None
    t, df, p_less = w
    return dict(diff=st.mean(a) - st.mean(b), t=-t, df=df, p_two_sided=min(1.0, 2 * min(p_less, 1 - p_less)))


def summarize(work):
    arms, attempts = load(work, "t2x")
    S = {"track": "t2x", "target": TARGET, "arms": {}}
    for arm, rs in sorted(arms.items()):
        ok = [r for r in rs if r["final"]]
        d = dict(n_started=len(rs), n=len(ok), unfinished=[r["file"] for r in rs if not r["final"]],
                 attempts=attempts.get(arm, []), gpu=sorted({r["gpu"] for r in rs if r["gpu"]}),
                 nodes=sorted({r["node"] for r in rs if r["node"]}),
                 nonzero_exit=[r["file"] for r in ok if r["exit"] not in (0, None)],
                 wrong_steps=[r["file"] for r in ok if EXPECTED_STEPS.get(arm) and r["final"][2] != EXPECTED_STEPS[arm]])
        k = arm.split("_", 1)[1]
        exp = CHANGE.get(k if k in CHANGE else "base")
        d["wrong_seed"] = [r["file"] for r in rs if r["seed"] != r["tag"][1:]]
        d["wrong_schedule"] = [r["file"] for r in rs if r["warm"] is None or not set(exp if k != "cut" else []) <= set(r["warm"])]
        if ok:
            L = [r["final"][0] for r in ok]; T = [r["final"][1] for r in ok]
            finite = all(math.isfinite(x) for x in L)
            d.update(steps=ok[0]["final"][2], losses=L, times=T, tags=[r["tag"] for r in ok], time_mean=st.mean(T),
                     time_sd=st.stdev(T) if len(T) > 1 else None, loss_finite=finite,
                     loss_mean=st.mean(L) if finite else float("nan"),
                     loss_sd=(st.stdev(L) if len(L) > 1 else None) if finite else None,
                     diverged=[r["file"] for r in ok if not math.isfinite(r["final"][0]) or r["final"][0] > TARGET + DIVERGED])
            if finite and len(L) > 1:
                sd = d["loss_sd"]
                t = (TARGET - d["loss_mean"]) / (sd / math.sqrt(len(L))) if sd > 0 else math.copysign(math.inf, TARGET - d["loss_mean"])
                d.update(t_vs_target=t, p_below_target=t_sf(t, len(L) - 1))
        S["arms"][arm] = d
    A = S["arms"]; get = lambda k: A.get(k, {})
    chk = {}  # value: True (PASS) / False (FAIL) / None (not available)
    chk["plan_complete"] = all(get(k).get("n", 0) >= v for k, v in PLAN.items())
    S["plan"] = {k: f"{get(k).get('n', 0)}/{v}" for k, v in PLAN.items()}
    # node of every run, by round: a round (the block of the paired comparison) must not span two nodes
    by_round = {}
    for k in PLAN:
        for r in arms.get(k, []):
            by_round.setdefault(r["tag"], set()).add(r["node"])
    S["nodes_by_round"] = {t: sorted(v) for t, v in sorted(by_round.items(), key=lambda x: int(x[0][1:]))}
    S["n_nodes"] = len({n for v in by_round.values() for n in v})
    chk["each_round_on_one_node"] = all(len(v) == 1 for v in by_round.values()) if by_round else None
    gpus = {g for k in PLAN for g in get(k).get("gpu", [])}
    chk["same_gpu_and_driver_everywhere"] = len(gpus) == 1 if gpus else None
    chk["seeds_match_rounds"] = all(not get(k).get("wrong_seed") for k in PLAN) if A else None
    chk["all_runs_valid"] = all(not get(k).get("wrong_steps") and not get(k).get("nonzero_exit") and not get(k).get("unfinished")
                                for k in PLAN) if A else None
    chk["schedules_applied"] = all(not get(k).get("wrong_schedule") for k in PLAN) if A else None
    rb, ru = get("t2x_base"), get("t2x_cut")
    for x in ("A", "B"):
        d = get(f"t2x_{x}")
        chk[f"{x}_no_divergence"] = (len(d.get("diverged", [])) == 0) if d.get("n") else None
        chk[f"{x}_p_below_target<0.01"] = (d["p_below_target"] < 0.01) if "p_below_target" in d else None
        # time vs record: paired by round (same node, same seed), one-sided; Welch (unpaired) as a secondary number
        pr = paired(arms.get("t2x_base", []), arms.get(f"t2x_{x}", [])).get("time_s")
        w = welch_p_less(d["times"], rb["times"]) if d.get("n") and rb.get("n") else None
        if pr:
            p1 = t_sf(-pr["t"], pr["df"]) if math.isfinite(pr["t"]) else (0.0 if pr["t"] < 0 else 1.0)
            S[f"{x}_vs_record_time"] = dict(delta_s=d["time_mean"] - rb["time_mean"], rel=d["time_mean"] / rb["time_mean"] - 1,
                                            paired_mean=pr["mean"], paired_sd=pr["sd"], t=pr["t"], df=pr["df"], p=p1,
                                            n_pairs=pr["df"] + 1, n_faster=pr["n_lower"],
                                            welch_p=w[2] if w else None)
        chk[f"{x}_faster_than_record(p<0.01)"] = (S[f"{x}_vs_record_time"]["p"] < 0.01) if pr else None
        # step-cut control: the record's own loss-vs-time line through (cut) and (record), read at x's time.
        # x must lie below it (lower loss at equal time); otherwise a plain step cut is as good.
        ok = d.get("n") and rb.get("n") and ru.get("n") and all(z.get("loss_finite") for z in (d, rb, ru))
        if ok:
            (tb, lb), (tu, lu), tx = (rb["time_mean"], rb["loss_mean"]), (ru["time_mean"], ru["loss_mean"]), d["time_mean"]
            q = dict(cut_loss_minus_x=lu - d["loss_mean"], cut_time_minus_x=tu - tx)
            w2 = welch_p_less(d["losses"], ru["losses"])
            if w2:
                q.update(t=w2[0], df=w2[1], p_x_loss_below_cut=w2[2])
            if tu < tb:
                line = lu + (lb - lu) * (tx - tu) / (tb - tu)
                q.update(line_at_x_time=line, x_minus_line=d["loss_mean"] - line, extrapolated=not (tu <= tx <= tb),
                         # seconds the record line needs to reach x's loss, minus x's time (> 0: x is ahead)
                         x_time_gain_s=(tu + (d["loss_mean"] - lu) * (tb - tu) / (lb - lu) - tx) if lb != lu else None)
            S[f"{x}_vs_stepcut"] = q
            chk[f"{x}_below_stepcut_line"] = (q["x_minus_line"] < 0) if "x_minus_line" in q else None
        else:
            chk[f"{x}_below_stepcut_line"] = None
    S["B_minus_A_paired"] = paired(arms.get("t2x_A", []), arms.get("t2x_B", []))
    dA, dB = get("t2x_A"), get("t2x_B")
    if dA.get("n") and dB.get("n"):
        S["B_minus_A_welch"] = dict(loss=welch_two_sided(dB["losses"], dA["losses"]) if dA.get("loss_finite") and dB.get("loss_finite") else None,
                                    time_s=welch_two_sided(dB["times"], dA["times"]))
    S["checks"] = chk
    os.makedirs(os.path.join(work, "report"), exist_ok=True)
    json.dump(S, open(os.path.join(work, "report", "summary_t2x.json"), "w"), indent=1)
    return S, arms


def fmt_check(v):
    return "PASS" if v is True else ("FAIL" if v is False else "N/A")


def main():
    work = sys.argv[1]
    S, _ = summarize(work)
    f = lambda x, s: (s % x) if x is not None else "-"
    print(f"{'arm':10s} {'n':>3s} {'unf':>3s} {'att':>3s} {'steps':>5s} {'mean':>8s} {'sd':>7s} {'time_s':>8s} {'sd_t':>6s} {'div':>3s} {'p(<tgt)':>9s}")
    for arm, d in S["arms"].items():
        if not d["n"]:
            print(f"{arm:10s} {d['n_started']:3d} {len(d['unfinished']):3d} {len(d['attempts']):3d}  (no finished run)"); continue
        print(f"{arm:10s} {d['n']:3d} {len(d['unfinished']):3d} {len(d['attempts']):3d} {d['steps']:5d} {d['loss_mean']:8.4f} "
              f"{f(d['loss_sd'], '%7.4f'):>7s} {d['time_mean']:8.2f} {f(d['time_sd'], '%6.2f'):>6s} {len(d['diverged']):3d} "
              f"{f(d.get('p_below_target'), '%9.2e'):>9s}")
        for k in ("unfinished", "attempts", "nonzero_exit", "wrong_steps", "wrong_seed", "wrong_schedule", "diverged"):
            if d.get(k):
                print(f"   {k}: {', '.join(d[k])}")
    print("plan:", S["plan"])
    print("nodes by round:", S.get("nodes_by_round"))
    for k in ("A_vs_record_time", "B_vs_record_time", "A_vs_stepcut", "B_vs_stepcut", "B_minus_A_paired", "B_minus_A_welch"):
        if k in S: print(k, S[k])
    for k, v in S["checks"].items():
        print(f"CHECK {k}: {fmt_check(v)}")


if __name__ == "__main__":
    main()
