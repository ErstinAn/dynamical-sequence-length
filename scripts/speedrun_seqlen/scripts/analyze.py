"""usage: python scripts/analyze.py $WORK t1|t2
Reads $WORK/runs/<arm>_<tag>.out. Formal runs have tags r1, r2, ... (smoke runs and *.attempt* files are not
statistics, but attempts are listed). Prints per-arm statistics and the checks, and writes
$WORK/report/summary_<track>.json. No scipy needed (Student t via the regularized incomplete beta)."""
import glob, json, math, os, re, statistics as st, sys

TARGET = {"t1": 3.28, "t2": 2.92}
DIVERGED = 0.05  # loss > target + 0.05 (or non-finite) counts as diverged; it still counts in every statistic
EXPECTED_STEPS = {"t1_base": 1194, "t1_cand": 1175, "t1_cut": 1175, "t1_cvbase": 1194, "t1_cvcand": 1175,
                  "t2_base": 4740, "t2_cand": 4740, "t2_cut": 4640}
PLAN = {"t1": {"t1_base": 12, "t1_cand": 12, "t1_cut": 12}, "t2": {"t2_base": 12, "t2_cand": 12, "t2_cut": 6}}
# SEQLEN_PLAN="t1_base:5,t1_cand:5" replaces the plan of that track (minimum n per timed arm), e.g. the H100 budget plan.
if os.environ.get("SEQLEN_PLAN"):
    _p = dict((k, int(v)) for k, v in (x.split(":") for x in os.environ["SEQLEN_PLAN"].split(",")))
    PLAN[next(iter(_p)).split("_")[0]] = _p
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
    """-> dict(final=(loss, time_s, steps) or None, steps={step: time_ms}, vals={step: (loss, time_ms)}, gpu, node, exit)"""
    steps, vals, final, gpu, node, ex = {}, {}, None, "", "", None
    for line in open(path, errors="ignore"):
        if line.startswith("gpu="):
            gpu = line.split(" host=")[0].strip()  # never keep host names
        elif line.startswith("node_id="):
            node = line.strip().split("=", 1)[1]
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
    return dict(final=final, steps=steps, vals=vals, gpu=gpu, node=node, exit=ex)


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


def summarize(work, track):
    tgt = TARGET[track]
    arms, attempts = load(work, track)
    S = {"track": track, "target": tgt, "arms": {}}
    for arm, rs in sorted(arms.items()):
        ok = [r for r in rs if r["final"]]
        d = dict(n_started=len(rs), n=len(ok), unfinished=[r["file"] for r in rs if not r["final"]],
                 attempts=attempts.get(arm, []), gpu=sorted({r["gpu"] for r in rs if r["gpu"]}),
                 nodes=sorted({r["node"] for r in rs if r["node"]}),
                 nonzero_exit=[r["file"] for r in ok if r["exit"] not in (0, None)],
                 wrong_steps=[r["file"] for r in ok if EXPECTED_STEPS.get(arm) and r["final"][2] != EXPECTED_STEPS[arm]])
        if ok:
            L = [r["final"][0] for r in ok]; T = [r["final"][1] for r in ok]
            finite = all(math.isfinite(x) for x in L)
            d.update(steps=ok[0]["final"][2], losses=L, times=T, time_mean=st.mean(T),
                     time_sd=st.stdev(T) if len(T) > 1 else None, loss_finite=finite,
                     loss_mean=st.mean(L) if finite else float("nan"),
                     loss_sd=(st.stdev(L) if len(L) > 1 else None) if finite else None,
                     diverged=[r["file"] for r in ok if not math.isfinite(r["final"][0]) or r["final"][0] > tgt + DIVERGED])
            if finite and len(L) > 1:
                sd = d["loss_sd"]
                t = (tgt - d["loss_mean"]) / (sd / math.sqrt(len(L))) if sd > 0 else math.copysign(math.inf, tgt - d["loss_mean"])
                d.update(t_vs_target=t, p_below_target=t_sf(t, len(L) - 1))
        S["arms"][arm] = d
    A = S["arms"]; c, b, u = f"{track}_cand", f"{track}_base", f"{track}_cut"
    get = lambda k: A.get(k, {})
    chk = {}  # value: True (PASS) / False (FAIL) / None (not available)
    timed = [k for k in PLAN[track]]
    chk["plan_complete"] = all(get(k).get("n", 0) >= PLAN[track][k] for k in timed)
    S["plan"] = {k: f"{get(k).get('n', 0)}/{v}" for k, v in PLAN[track].items()}
    nodes = sorted({n for k in timed for n in get(k).get("nodes", [])})
    chk["single_node"] = len(nodes) == 1 if nodes else None
    chk["all_runs_valid"] = all(not get(k).get("wrong_steps") and not get(k).get("nonzero_exit") and not get(k).get("unfinished")
                                for k in timed) if A else None
    chk["cand_no_divergence"] = (len(get(c).get("diverged", [])) == 0) if get(c).get("n") else None
    chk["cand_p_below_target<0.01"] = (get(c)["p_below_target"] < 0.01) if "p_below_target" in get(c) else None
    if get(c).get("n") and get(b).get("n"):
        S["time_cand_vs_base"] = dict(delta_s=get(c)["time_mean"] - get(b)["time_mean"],
                                      rel=get(c)["time_mean"] / get(b)["time_mean"] - 1)
        w = welch_p_less(get(c)["times"], get(b)["times"])
        if w:
            S["time_cand_vs_base"].update(t=w[0], df=w[1], p=w[2])
        chk["cand_faster_than_base(p<0.01)"] = (w[2] < 0.01) if w else None
    else:
        chk["cand_faster_than_base(p<0.01)"] = None
    if get(c).get("n") and get(u).get("n") and get(c).get("loss_finite") and get(u).get("loss_finite"):
        S["loss_cand_vs_cut"] = dict(delta=get(c)["loss_mean"] - get(u)["loss_mean"])
        w = welch_p_less(get(c)["losses"], get(u)["losses"])
        if w:
            S["loss_cand_vs_cut"].update(t=w[0], df=w[1], p=w[2])
        if track == "t1":  # same step count: the candidate must reach a lower loss than the plain step cut
            chk["cand_loss_below_cut"] = get(c)["loss_mean"] < get(u)["loss_mean"]
        elif get(b).get("n") and get(b).get("loss_finite"):
            # t2: the record's own loss-vs-time line through (cut) and (base); compare at the candidate's time.
            (tb, lb_), (tu, lu) = (get(b)["time_mean"], get(b)["loss_mean"]), (get(u)["time_mean"], get(u)["loss_mean"])
            tc = get(c)["time_mean"]
            if tu < tb and tu <= tc <= tb:
                line = lu + (lb_ - lu) * (tc - tu) / (tb - tu)
                S["t2_stepcut_line_at_cand_time"] = line
                chk["cand_below_stepcut_line"] = get(c)["loss_mean"] < line
            else:  # would need extrapolation: inconclusive
                chk["cand_below_stepcut_line"] = None
    else:
        chk["cand_loss_below_cut" if track == "t1" else "cand_below_stepcut_line"] = None
    S["checks"] = chk
    os.makedirs(os.path.join(work, "report"), exist_ok=True)
    json.dump(S, open(os.path.join(work, "report", f"summary_{track}.json"), "w"), indent=1)
    return S, arms


def fmt_check(v):
    return "PASS" if v is True else ("FAIL" if v is False else "N/A")


def main():
    work, track = sys.argv[1], sys.argv[2]
    S, _ = summarize(work, track)
    f = lambda x, s: (s % x) if x is not None else "-"
    print(f"{'arm':10s} {'n':>3s} {'unf':>3s} {'att':>3s} {'steps':>5s} {'mean':>8s} {'sd':>7s} {'time_s':>8s} {'sd_t':>6s} {'div':>3s} {'p(<tgt)':>9s}")
    for arm, d in S["arms"].items():
        if not d["n"]:
            print(f"{arm:10s} {d['n_started']:3d} {len(d['unfinished']):3d} {len(d['attempts']):3d}  (no finished run)"); continue
        print(f"{arm:10s} {d['n']:3d} {len(d['unfinished']):3d} {len(d['attempts']):3d} {d['steps']:5d} {d['loss_mean']:8.4f} "
              f"{f(d['loss_sd'], '%7.4f'):>7s} {d['time_mean']:8.2f} {f(d['time_sd'], '%6.2f'):>6s} {len(d['diverged']):3d} "
              f"{f(d.get('p_below_target'), '%9.2e'):>9s}")
        for k in ("unfinished", "attempts", "nonzero_exit", "wrong_steps", "diverged"):
            if d.get(k):
                print(f"   {k}: {', '.join(d[k])}")
    print("plan:", S["plan"])
    for k in ("time_cand_vs_base", "loss_cand_vs_cut", "t2_stepcut_line_at_cand_time"):
        if k in S: print(k, S[k])
    for k, v in S["checks"].items():
        print(f"CHECK {k}: {fmt_check(v)}")


if __name__ == "__main__":
    main()
