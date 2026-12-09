"""usage: WORK=... python scripts/make_report.py [t1] [t2]
For each track: statistics (analyze.py), figures (val loss vs training time, val loss vs training FLOPs),
the comparison table, and $WORK/report/REPORT.md. Tracks with no formal runs are skipped.
Figures: $WORK/report/fig_<track>_time.png, fig_<track>_flops.png, table_<track>.png."""
import bisect, json, os, statistics as st, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze  # noqa: E402

WORK = os.environ["WORK"]
OUT = os.path.join(WORK, "report")


def _hw():
    """'8xH100' / '8xH200' from the gpu= header line that run_arm.sh writes into every run log"""
    import glob, re
    for f in sorted(glob.glob(os.path.join(WORK, "runs", "*.out"))):
        for line in open(f, errors="replace"):
            m = re.match(r"gpu=NVIDIA (H\d+)\S* .*x(\d+)", line)
            if m:
                return f"{m.group(2)}x{m.group(1)}"
    return "8xGPU"


HW = os.environ.get("HW_LABEL") or _hw()
# palette: categorical slots 1-2 of the reference palette + neutral gray for the control
C = {"cand": "#257de0", "base": "#f47230", "cut": "#8a8a8a"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = {"cand": "Ours: seq-len schedule", "base": "Current record", "cut": "Record, steps cut"}
INFO = {  # official record facts (upstream README), for the table only
    "t1": dict(title="Track 1 (GPT-2 small, target 3.28)", rec="#92 ANVIL2", rec_time="0.665 min = 39.9 s on 8xH100",
               fl=dict(base=(None, 1122), cand=("cand", 1103), cut=(None, 1103))),
    "t2": dict(title="Track 2 (GPT-2 medium, target 2.92)", rec="2025-12-31 BulkSmallTrackTransfer",
               rec_time="17.35 min on 8xH100", fl=None),
}


def flops_cum(track):
    """cumulative training FLOPs per step for base / cand / cut (index i = after step i)"""
    path = os.path.join(OUT, f"flops_{track}_cum.json")
    if not os.path.exists(path):
        env = dict(os.environ, FLOPS_OUT=path)
        subprocess.run([sys.executable, os.path.join(HERE, f"flops_{track}.py")], env=env, check=True,
                       stdout=subprocess.DEVNULL)
    return json.load(open(path))


def step_time_map(runs):
    """mean train_time (s) at every logged step across timed runs"""
    common = set.intersection(*[set(r["steps"]) | set(r["vals"]) for r in runs])
    def t(r, s):
        return (r["vals"][s][1] if s in r["vals"] else r["steps"][s]) / 1000
    m = {s: st.mean(t(r, s) for r in runs) for s in common}
    m[0] = 0.0
    return m


def interp(m, s):
    ks = sorted(m)
    i = bisect.bisect_left(ks, s)
    if i < len(ks) and ks[i] == s:
        return m[s]
    if i == 0 or i == len(ks):
        return None
    a, b = ks[i - 1], ks[i]
    return m[a] + (m[b] - m[a]) * (s - a) / (b - a)


def curves(track, arms):
    """{arm: [(step, time_s, loss)]} mean val-loss curve; the last point is the timed runs' final mean"""
    res = {}
    for arm in ("base", "cand", "cut"):
        timed = [r for r in arms.get(f"{track}_{arm}", []) if r["final"]]
        if not timed:
            continue
        tmap = step_time_map(timed)
        if track == "t1":  # intermediate val only in the (untimed) curve runs
            src = [r for r in arms.get(f"t1_cv{arm}", []) if r["final"]]
        else:              # Track 2 validates every 250 steps off the clock in the timed runs
            src = timed
        pts = []
        if src:
            steps = sorted(set.intersection(*[set(r["vals"]) for r in src]))
            last = timed[0]["final"][2]
            for s in steps:
                if 0 < s < last:
                    t = interp(tmap, s)
                    if t is not None:
                        pts.append((s, t, st.mean(r["vals"][s][0] for r in src)))
        L = [r["final"][0] for r in timed]; T = [r["final"][1] for r in timed]
        pts.append((timed[0]["final"][2], st.mean(T), st.mean(L)))
        res[arm] = dict(pts=pts, L=L, T=T)
    return res


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure(track, cv, fl, xkind):
    tgt = analyze.TARGET[track]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    unit = 1e15  # PFLOP
    def X(arm, s, t):
        return t if xkind == "time" else fl[arm][s - 1] / unit
    xlabel = f"Training time (s, {HW})" if xkind == "time" else "Training compute (PFLOP; matmul fwd+bwd, full-head estimate)"
    lo = None
    for arm in ("base", "cand"):
        if arm not in cv:
            continue
        p = cv[arm]["pts"]
        xs = [X(arm, s, t) for s, t, _ in p]; ys = [l for _, _, l in p]
        a1.plot(xs, ys, color=C[arm], lw=2, solid_capstyle="round", label=NAME[arm])
        a1.plot(xs[-1:], ys[-1:], "o", ms=7, color=C[arm], mec="white", mew=2)
        half = [l for (s, t, l) in p if s >= p[-1][0] * 0.4]
        lo = max(half) if lo is None else max(lo, max(half))
    a1.axhline(tgt, color=INK2, lw=1, ls=(0, (4, 3)))
    a1.text(a1.get_xlim()[0], tgt, f"  target {tgt}", va="bottom", ha="left", color=INK2, fontsize=9)
    if lo:
        a1.set_ylim(tgt - 0.03, min(lo + 0.05, tgt + 0.6))
    a1.set_xlabel(xlabel, color=INK2); a1.set_ylabel("Validation loss", color=INK2)
    a1.set_title("Validation loss during training", color=INK, fontsize=11, loc="left")
    a1.legend(frameon=False, fontsize=9, labelcolor=INK)
    style(a1)
    # right: final points, mean +- sd and every run
    for arm in ("base", "cut", "cand"):
        if arm not in cv:
            continue
        L, T = cv[arm]["L"], cv[arm]["T"]
        s_last = cv[arm]["pts"][-1][0]
        xs = T if xkind == "time" else [fl[arm][s_last - 1] / unit] * len(T)
        a2.scatter(xs, L, s=14, color=C[arm], alpha=0.35, lw=0)
        mx = st.mean(xs); sx = st.stdev(xs) if len(xs) > 1 else 0
        my = st.mean(L); sy = st.stdev(L) if len(L) > 1 else 0
        a2.errorbar([mx], [my], xerr=[sx], yerr=[sy], fmt="o", ms=8, color=C[arm], mec="white", mew=2,
                    elinewidth=1.5, capsize=0, label=f"{NAME[arm]} (n={len(L)})")
    a2.axhline(tgt, color=INK2, lw=1, ls=(0, (4, 3)))
    a2.set_xlabel(xlabel, color=INK2)
    a2.set_title("Final loss (each run, mean ± sd)", color=INK, fontsize=11, loc="left")
    a2.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=8, labelcolor=INK, loc="best")
    style(a2)
    fig.suptitle(INFO[track]["title"] + (": loss vs wall-clock time" if xkind == "time" else ": loss vs training FLOPs"),
                 x=0.01, ha="left", color=INK, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(OUT, f"fig_{track}_{xkind}.png")
    fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)
    return path


def table(track, S, fl):
    A = S["arms"]; rows = []
    base = A.get(f"{track}_base", {})
    fb = fl["base"][-1]
    for arm in ("base", "cand", "cut"):
        d = A.get(f"{track}_{arm}")
        if not d or not d.get("n"):
            continue
        dt = d["time_mean"] - base["time_mean"] if base.get("n") else None
        rows.append([NAME[arm], str(d["steps"]), str(d["n"]),
                     f"{d['loss_mean']:.4f} ± {d['loss_sd']:.4f}" if d.get("loss_sd") else f"{d['loss_mean']:.4f}",
                     f"{d['p_below_target']:.1e}" if d.get("p_below_target") is not None else "-",
                     f"{d['time_mean']:.2f} ± {d['time_sd']:.2f}" if d["time_sd"] else f"{d['time_mean']:.2f}",
                     "-" if arm == "base" or dt is None else f"{dt:+.2f} s ({dt / base['time_mean'] * 100:+.2f}%)",
                     f"{fl[arm][-1] / 1e15:,.1f} ({(fl[arm][-1] / fb - 1) * 100:+.1f}%)" if arm != "base" else f"{fb / 1e15:,.1f}",
                     str(len(d["diverged"]))])
    hdr = ["Run", "Steps", "n", "Val loss (mean ± sd)", "p (loss < target)", "Time s (mean ± sd)", "Δ time vs record",
           "Train PFLOP (Δ)", "Diverged"]
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "".join("| " + " | ".join(r) + " |\n" for r in rows)
    # PNG version for posting
    fig, ax = plt.subplots(figsize=(13, 0.5 + 0.42 * (len(rows) + 1))); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=hdr, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.5)
    tb.auto_set_column_width(list(range(len(hdr))))
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if i == 0:
            cell.set_text_props(color=INK, fontweight="bold"); cell.set_facecolor("#f5f5f5")
        elif rows[i - 1][0] == NAME["cand"]:
            cell.set_text_props(color=INK, fontweight="bold")
    ax.set_title(INFO[track]["title"] + f" — same {HW} node, interleaved runs", color=INK, fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"table_{track}.png"), dpi=200, facecolor="white"); plt.close(fig)
    return md


def section(track):
    S, arms = analyze.summarize(WORK, track)
    if not S["arms"].get(f"{track}_base", {}).get("n") or not S["arms"].get(f"{track}_cand", {}).get("n"):
        return f"## {INFO[track]['title']}\n\nNo finished formal runs yet.\n"
    fl = flops_cum(track)
    cv = curves(track, arms)
    figure(track, cv, fl, "time"); figure(track, cv, fl, "flops")
    md = table(track, S, fl)
    A = S["arms"]; c = A[f"{track}_cand"]; b = A[f"{track}_base"]
    tv = S.get("time_cand_vs_base", {})
    nan = float("nan")
    gpus = sorted({g for d in A.values() for g in d.get("gpu", [])})
    has_curve = {a: len(cv.get(a, {}).get("pts", [])) > 1 for a in ("base", "cand")}
    p_time = f"; one-sided Welch p = {tv['p']:.1e}" if "p" in tv else " (test needs n >= 2 per arm)"
    p_loss = f"{c['p_below_target']:.1e}" if c.get("p_below_target") is not None else "n/a"
    txt = [f"## {INFO[track]['title']}", "",
           f"Current record: {INFO[track]['rec']} ({INFO[track]['rec_time']}, official). All numbers below are our runs on one {HW} node, interleaved, every run counted.", "",
           md, "",
           f"- Time: {tv.get('delta_s', nan):+.2f} s ({tv.get('rel', nan) * 100:+.2f} %) vs the record on the same node{p_time}.",
           f"- Loss: ours {c['loss_mean']:.4f}, p(mean < {S['target']}) = {p_loss}; record {b['loss_mean']:.4f}.",
           f"- FLOPs (analytic matmul estimate): ours {fl['cand'][-1] / 1e15:,.1f} PFLOP vs record {fl['base'][-1] / 1e15:,.1f} PFLOP ({(fl['cand'][-1] / fl['base'][-1] - 1) * 100:+.1f} %).",
           f"- Planned vs finished runs: {S['plan']}."]
    if "loss_cand_vs_cut" in S:
        lc = S["loss_cand_vs_cut"]
        txt.append(f"- Step-cut control: ours minus cut = {lc['delta']:+.4f} loss" + (f" (one-sided p = {lc['p']:.1e})." if "p" in lc else "."))
    txt += ["", "Checks: " + ", ".join(f"{k} = {analyze.fmt_check(v)}" for k, v in S["checks"].items()), "",
            f"![loss vs time](fig_{track}_time.png)", "", f"![loss vs FLOPs](fig_{track}_flops.png)", "",
            f"GPU / driver: {'; '.join(gpus)}", ""]
    if track == "t1":
        if all(has_curve.values()):
            txt.append("Curve note: the intermediate points come from separate curve runs (VAL_LOSS_EVERY, raw weights); their x position uses the step times of the timed runs. The last point of each curve is the timed runs' final loss (tail-averaged weights).")
        else:
            txt.append(f"Curve note: curve runs missing for {[a for a, v in has_curve.items() if not v]}; those arms show the final point only.")
    else:
        txt.append("Curve note: points are the mean val loss of the timed runs every 250 steps (validation is off the clock).")
    return "\n".join(txt) + "\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    tracks = sys.argv[1:] or ["t1", "t2"]
    body = "\n".join(section(t) for t in tracks)
    open(os.path.join(OUT, "RESULTS_AUTO.md"), "w").write(
        "# Sequence-length scheduling on the modded-nanogpt speedrun: results (auto-generated)\n\n" + body)
    print(body)


if __name__ == "__main__":
    main()
