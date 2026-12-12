"""usage: WORK=... python scripts/report_t2x.py
Experiment T2X report: Track 2 record (2025-12-31) vs schedule A (rho-based eq. 13) vs schedule B (normalized minimax,
paper Sec. 3.1) vs the record cut to 4640 steps; 8 rounds on one node (runs $WORK/runs/t2x_*). Every timed run
validates every 250 steps off the clock, so the curves come from the timed runs themselves. Writes into $WORK/report/:
  fig_t2x_time.png, fig_t2x_flops.png  left: mean val loss during training (zoomed on the end); right: final runs
  fig_t2x_windows.png                  window schedules of the record, A and B
  table_t2x.png, RESULTS_T2X.md, summary_t2x.json, flops_t2x_cum.json"""
import bisect, glob, json, math, os, re, statistics as st, sys
from itertools import accumulate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze  # noqa: E402
import flops_t2  # noqa: E402

WORK = os.environ["WORK"]
OUT = os.path.join(WORK, "report")
TGT, BLOCK, H, NS = analyze.TARGET, 128, 27 * 128, analyze.NS
SCHED = analyze.SCHED
REC = [(0, 1, 3)] + [(s, w[0], w[1]) for s, w in zip(analyze.CHANGE["base"], [(3, 7), (5, 11), (6, 13), (7, 15), (8, 17), (9, 19), (10, 21), (11, 23)])]
# reference categorical palette: slot 1 blue (A), slot 2 orange (record), slot 3 aqua (B); neutral gray for the control
C = {"base": "#f47230", "A": "#257de0", "B": "#00b894", "cut": "#8a8a8a"}
MK = {"base": "D", "A": "o", "B": "s", "cut": "v"}
NAME = {"base": "Record (2025-12-31), T = 4740", "A": "A: ρ-based schedule (eq. 13, ρ = 3e-3), T = 4740",
        "B": "B: minimax schedule (Sec. 3.1, no ρ), T = 4740", "cut": "Record, steps cut to T = 4640"}
STEPS = {"base": 4740, "A": 4740, "B": 4740, "cut": 4640}
ORDER = ("base", "cut", "A", "B")
ZOOM = float(os.environ.get("ZOOM", "0.2"))  # left panel shows the last ZOOM fraction of the x range
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _hw():
    """'8xH100' from the gpu= header line that run_arm.sh writes into every run log"""
    for f in sorted(glob.glob(os.path.join(WORK, "runs", "t2x_*.out"))):
        for line in open(f, errors="replace"):
            m = re.match(r"gpu=NVIDIA (H\d+)\S* .*x(\d+)", line)
            if m:
                return f"{m.group(2)}x{m.group(1)}"
    return "8xGPU"


HW = os.environ.get("HW_LABEL") or _hw()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def step_time_map(runs):
    """mean train_time (s) at every logged step across timed runs"""
    common = set.intersection(*[set(r["steps"]) | set(r["vals"]) for r in runs])
    t = lambda r, s: (r["vals"][s][1] if s in r["vals"] else r["steps"][s]) / 1000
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


def flops_cum():
    path = os.path.join(OUT, "flops_t2x_cum.json")
    if os.path.exists(path):
        return json.load(open(path))
    spec = dict(base=(None, 4700, False), A=(flops_t2.SCHED_A, 4700, True), B=(flops_t2.SCHED_B, 4700, True),
                cut=(None, 4600, False))
    fl = {k: list(accumulate(flops_t2.per_step_flops(*v))) for k, v in spec.items()}
    json.dump(fl, open(path, "w"))
    return fl


def curves(arms):
    """{arm: dict(pts=[(step, time_s, mean loss)], L, T)}; the last point is the final mean (tail-averaged weights)"""
    res = {}
    for k in ORDER:
        timed = [r for r in arms.get(f"t2x_{k}", []) if r["final"]]
        if not timed:
            continue
        tmap = step_time_map(timed)
        last = timed[0]["final"][2]
        pts = []
        for s in sorted(set.intersection(*[set(r["vals"]) for r in timed])):
            if 0 < s < last:
                v = [r["vals"][s][0] for r in timed]
                if all(math.isfinite(x) for x in v):
                    pts.append((s, interp(tmap, s), st.mean(v)))
        L = [r["final"][0] for r in timed]; T = [r["final"][1] for r in timed]
        pts.append((last, st.mean(T), st.mean(L)))
        res[k] = dict(pts=pts, L=L, T=T)
    return res


def figure(cv, fl, xkind):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
    X = lambda k, s, t: t if xkind == "time" else fl[k][s - 1] / 1e18
    xlabel = f"Training time (s, {HW})" if xkind == "time" else "Training compute (EFLOP; matmul fwd+bwd estimate)"
    xmax = max(X(k, *c["pts"][-1][:2]) for k, c in cv.items())
    x0 = (1 - ZOOM) * xmax
    ys = []
    for k in ORDER:
        if k not in cv:
            continue
        p = [q for q in cv[k]["pts"] if q[1] is not None]
        xs = [X(k, s, t) for s, t, _ in p]; yv = [l for _, _, l in p]
        a1.plot(xs, yv, color=C[k], lw=2, ls=(0, (5, 2)) if k == "cut" else "-", solid_capstyle="round")
        a1.plot(xs[:-1], yv[:-1], MK[k], ms=4, color=C[k])
        a1.plot(xs[-1:], yv[-1:], MK[k], ms=8, color=C[k], mec="white", mew=1.5)
        ys += [y for x, y in zip(xs, yv) if x >= x0]
    a1.axhline(TGT, color=INK2, lw=1, ls=(0, (4, 3)))
    if ys:
        a1.set_xlim(x0, xmax * 1.01)
        a1.set_ylim(min(min(ys), TGT) - 0.003, min(max(ys), TGT + 0.08) + 0.003)
    a1.text(x0, TGT, f"  target {TGT}", va="bottom", ha="left", color=INK2, fontsize=9)
    a1.set_xlabel(xlabel, color=INK2); a1.set_ylabel("Validation loss (mean over runs)", color=INK2)
    a1.set_title(f"Validation loss during training (zoom: last {round(100 * ZOOM)} %)", color=INK, fontsize=11, loc="left")
    style(a1)
    for k in ORDER:
        if k not in cv:
            continue
        L, T = cv[k]["L"], cv[k]["T"]
        xs = T if xkind == "time" else [fl[k][-1] / 1e18] * len(T)
        a2.scatter(xs, L, s=16, color=C[k], marker=MK[k], alpha=0.35, lw=0)
        sx = st.stdev(xs) if len(xs) > 1 else 0; sy = st.stdev(L) if len(L) > 1 else 0
        a2.errorbar([st.mean(xs)], [st.mean(L)], xerr=[sx], yerr=[sy], fmt=MK[k], ms=8, color=C[k], mec="white", mew=1.5,
                    elinewidth=1.5, capsize=0)
    a2.axhline(TGT, color=INK2, lw=1, ls=(0, (4, 3)))
    a2.set_xlabel(xlabel, color=INK2)
    a2.set_title("Final loss (each run, mean ± sd)", color=INK, fontsize=11, loc="left")
    style(a2)
    fig.suptitle(f"Track 2 (GPT-2 medium, target {TGT}): " + ("loss vs wall-clock time" if xkind == "time" else "loss vs training FLOPs"),
                 x=0.01, ha="left", color=INK, fontsize=12.5, fontweight="bold")
    hs = [Line2D([], [], color=C[k], lw=2, ls=(0, (5, 2)) if k == "cut" else "-", marker=MK[k], ms=7, mec="white",
                 label=f"{NAME[k]} (n={len(cv[k]['L'])})") for k in ORDER if k in cv]
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(OUT, f"fig_t2x_{xkind}.png"), dpi=200, facecolor="white"); plt.close(fig)


def fig_windows():
    steps = lambda sch: [(math.ceil(f * NS - 1e-9), a, b) for f, a, b in sch]
    panels = [("base", REC), ("A", steps(SCHED["A"])), ("B", steps(SCHED["B"]))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (k, st_) in zip(axes, panels):
        T = 4740
        ext = (11, 23) if k == "base" else st_[-1][1:]
        st2 = st_ + [(NS, *ext)]
        xs = [s for s, _, _ in st2] + [T]
        for i, ls, lab in ((2, "-", "long window (layers 0, 4, 11, 15)"), (1, "--", "short window (other 12 layers)")):
            yv = [x[i] * BLOCK for x in st2]; yv.append(yv[-1])
            ax.step(xs, yv, where="post", color=C[k], lw=2, ls=ls, label=lab)
        ax.axhline(H, color=INK2, lw=1, ls=":"); ax.text(40, H + 50, f"validation window H = {H}", color=INK2, fontsize=9)
        ax.set_title(NAME[k], loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Training step", color=INK2); ax.set_xlim(0, T); style(ax)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=9)
    axes[0].set_ylabel("Attention window (tokens)", color=INK2)
    axes[0].set_yticks([0, 1024, 2048, 2944, 3456]); axes[0].set_ylim(0, 3800)
    fig.suptitle("Track 2 attention-window schedules (1 block = 128 tokens)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_t2x_windows.png"), dpi=160, facecolor="white"); plt.close(fig)


def table(S, fl):
    A = S["arms"]; base = A.get("t2x_base", {}); rows = []
    g = lambda v, f: (f % v) if v is not None else "-"
    for k in ("base", "A", "B", "cut"):
        d = A.get(f"t2x_{k}", {})
        if not d.get("n"):
            continue
        dt = d["time_mean"] - base["time_mean"] if base.get("n") and k != "base" else None
        rows.append([NAME[k], str(d["steps"]), str(d["n"]),
                     f"{d['loss_mean']:.4f} ± {g(d.get('loss_sd'), '%.4f')}", g(d.get("p_below_target"), "%.1e"),
                     f"{d['time_mean']:.2f} ± {g(d.get('time_sd'), '%.2f')}",
                     "-" if dt is None else f"{dt:+.2f} s ({100 * dt / base['time_mean']:+.2f}%)",
                     f"{fl[k][-1] / 1e18:.3f}" + ("" if k == "base" else f" ({100 * (fl[k][-1] / fl['base'][-1] - 1):+.1f}%)"),
                     str(len(d["diverged"]))])
    hdr = ["Run", "Steps", "n", "Val loss (mean ± sd)", f"p (loss < {TGT})", "Time s (mean ± sd)", "Δ time vs record",
           "Train EFLOP (Δ)", "Diverged"]
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "".join("| " + " | ".join(r) + " |\n" for r in rows)
    fig, ax = plt.subplots(figsize=(14, 0.6 + 0.42 * (len(rows) + 1))); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=hdr, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.5); tb.auto_set_column_width(list(range(len(hdr))))
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if i == 0:
            cell.set_text_props(color=INK, fontweight="bold"); cell.set_facecolor("#f5f5f5")
    ax.set_title(f"Track 2 — record vs ρ-based (A) vs minimax (B) vs step cut, {HW}, 8 rounds (round = node = seed)",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "table_t2x.png"), dpi=200, facecolor="white"); plt.close(fig)
    return md


def main():
    os.makedirs(OUT, exist_ok=True)
    S, arms = analyze.summarize(WORK)
    cv = curves(arms)
    fl = flops_cum()
    if cv:
        figure(cv, fl, "time"); figure(cv, fl, "flops")
    fig_windows()
    md = table(S, fl)
    txt = ["# Track 2: record vs ρ-based schedule (A) vs minimax schedule (B) vs step cut — auto-generated", "",
           f"8 rounds on {S.get('n_nodes', '?')} {HW} node(s); round r runs all four arms once on one node with TRAIN_SEED = r"
           " (same weight init for the four arms; the data order is fixed), the order rotates each round."
           " Time tests are paired by round (same node, same seed).", "", md]
    for x in ("A", "B"):
        q = S.get(f"{x}_vs_record_time")
        if q:
            txt.append(f"- {x} vs record, time: {q['delta_s']:+.2f} s ({100 * q['rel']:+.2f} %); paired by round: {q['paired_mean']:+.2f} s"
                       f" (sd {q['paired_sd']:.2f}), one-sided p = {q['p']:.1e}, faster in {q['n_faster']} of {q['n_pairs']} rounds"
                       + (f"; Welch (unpaired) p = {q['welch_p']:.1e}" if q.get("welch_p") is not None else "") + ".")
        c = S.get(f"{x}_vs_stepcut")
        if c:
            s = (f"- {x} vs step cut: cut loss − {x} loss = {c['cut_loss_minus_x']:+.5f}"
                 + (f" (one-sided Welch p = {c['p_x_loss_below_cut']:.1e})" if "p_x_loss_below_cut" in c else "")
                 + f", cut time − {x} time = {c['cut_time_minus_x']:+.2f} s.")
            if "line_at_x_time" in c:
                s += (f" Record step-cut line at {x}'s time: {c['line_at_x_time']:.4f}; {x} − line = {c['x_minus_line']:+.5f}"
                      + (" (extrapolated)" if c["extrapolated"] else "")
                      + (f"; {x} is {c['x_time_gain_s']:+.1f} s ahead of the line at equal loss" if c.get("x_time_gain_s") is not None else "")
                      + ".")
            txt.append(s)
    P = S.get("B_minus_A_paired", {})
    for k, lab in (("loss", "val loss"), ("time_s", "time (s)")):
        if k in P:
            q = P[k]
            txt.append(f"- B − A, {lab}, paired by round (node, seed) over {P['n_pairs']} rounds: {q['mean']:+.5f} (sd {q['sd']:.5f}), t = {q['t']:.2f}, "
                       f"two-sided p = {q['p_two_sided']:.2e}; B lower in {q['n_lower']} of {P['n_pairs']}.")
        w = (S.get("B_minus_A_welch") or {}).get(k)
        if w:
            txt.append(f"  Welch (unpaired): {w['diff']:+.5f}, two-sided p = {w['p_two_sided']:.2e}.")
    txt += ["", "Checks: " + ", ".join(f"{k} = {analyze.fmt_check(v)}" for k, v in S["checks"].items()), "",
            "![loss vs time](fig_t2x_time.png)", "", "![loss vs FLOPs](fig_t2x_flops.png)", "",
            "![windows](fig_t2x_windows.png)", "", "![table](table_t2x.png)", "",
            "Curves: mean over the timed runs of the validation every 250 steps (off the clock, raw weights); x = mean"
            " train_time at that step. The last point is the final mean.",
            "", "GPU / driver: " + ", ".join(sorted({x for d in S["arms"].values() for x in d.get("gpu", [])}))]
    open(os.path.join(OUT, "RESULTS_T2X.md"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
