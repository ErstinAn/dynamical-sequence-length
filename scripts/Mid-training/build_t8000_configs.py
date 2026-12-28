"""Build all 8 official T=8,000 Scheme-A (16xH100 HSDP, 1A+3A+4A, batch_multiple=32 Joint) schedules, configs, and plots."""

import json
import math
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "schedule_compute"))
sys.path.insert(0, str(ROOT))

import fixed_token_schedule as ft
import minimax_schedule as mm
from midtrain_progress import C1, C2, H, Progress, cost, lr_factors

INDIGO = "#483e8c"
BLUE = "#1b76d2"
CORAL = "#dc8969"
BLACK = "#000000"
GRAY = "#666666"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cccccc", alpha=0.8)


def solve_fixed_tps_grid(bb, L_cand, H_len, B_s, K_max, monotone=False):
    """Exact 3-stage search over L_cand (size 4) on coarse+fine grid."""
    bb = np.asarray(bb, dtype=float)
    n_steps = len(bb)
    u_lo = float(min(L_cand)) / float(H_len)
    B_u = float(B_s) / float(H_len)
    order = np.argsort(bb, kind="mergesort")
    w = bb[order]
    yc = 2.0 if u_lo <= 0.5 else 1.0 / math.sqrt(u_lo * (1.0 - u_lo))

    def lag_u(lam):
        y = lam / w
        return np.where(y < yc, 1.0, ft._inv_g1_vec(y, u_lo, 0.75))

    lo, hi = 0.0, float(w[-1] * max(yc, ft._g1(u_lo))) * 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if np.sum(lag_u(mid)) > B_u:
            lo = mid
        else:
            hi = mid
    s_cont = np.empty(n_steps)
    s_cont[order] = lag_u(hi) * H_len

    P_bb = np.concatenate([[0.0], np.cumsum(bb)])
    phi = {L: float(ft.phi_H(L, H_len)) for L in L_cand}

    best_v = math.inf
    best_st = None
    grid = list(range(0, n_steps + 1, 50))
    if grid[-1] != n_steps:
        grid.append(n_steps)
    g_arr = np.array(grid, dtype=int)
    G = len(g_arr)

    for L0 in L_cand:
        for L1 in L_cand:
            if monotone and L1 < L0:
                continue
            for L2 in L_cand:
                if monotone and L2 < L1:
                    continue
                if L0 == L1 == L2:
                    if n_steps * L0 <= B_s:
                        v = P_bb[n_steps] * phi[L0]
                        if v < best_v - 1e-12:
                            best_v, best_st = float(v), [[0, n_steps, L0]]
                    continue
                for idx1 in range(G):
                    b1 = int(g_arr[idx1])
                    b2s = g_arr[idx1:]
                    costs = b1 * L0 + (b2s - b1) * L1 + (n_steps - b2s) * L2
                    ok = costs <= B_s
                    if not np.any(ok):
                        continue
                    b2_ok = b2s[ok]
                    vals = (
                        P_bb[b1] * phi[L0]
                        + (P_bb[b2_ok] - P_bb[b1]) * phi[L1]
                        + (P_bb[n_steps] - P_bb[b2_ok]) * phi[L2]
                    )
                    m = int(np.argmin(vals))
                    if vals[m] < best_v + 1e-4:
                        b2 = int(b2_ok[m])
                        b1_lo, b1_hi = max(0, b1 - 60), min(n_steps, b1 + 60)
                        b2_lo, b2_hi = max(0, b2 - 60), min(n_steps, b2 + 60)
                        for fb1 in range(b1_lo, b1_hi + 1):
                            b2_start = max(fb1, b2_lo)
                            if b2_start > b2_hi:
                                continue
                            fb2s = np.arange(b2_start, b2_hi + 1)
                            fc = fb1 * L0 + (fb2s - fb1) * L1 + (n_steps - fb2s) * L2
                            fok = fc <= B_s
                            if not np.any(fok):
                                continue
                            fb2_ok = fb2s[fok]
                            fv = (
                                P_bb[fb1] * phi[L0]
                                + (P_bb[fb2_ok] - P_bb[fb1]) * phi[L1]
                                + (P_bb[n_steps] - P_bb[fb2_ok]) * phi[L2]
                            )
                            fm = int(np.argmin(fv))
                            if fv[fm] < best_v - 1e-12:
                                best_v = float(fv[fm])
                                raw = [
                                    [0, int(fb1), L0],
                                    [int(fb1), int(fb2_ok[fm]), L1],
                                    [int(fb2_ok[fm]), n_steps, L2],
                                ]
                                merged = []
                                for a_, b_, L_ in raw:
                                    if a_ == b_:
                                        continue
                                    if merged and merged[-1][2] == L_:
                                        merged[-1][1] = b_
                                    else:
                                        merged.append([a_, b_, L_])
                                best_st = merged
    J_cont = float(np.sum(bb * ft.phi_H(s_cont, H_len)))
    return best_st, best_v, J_cont, s_cont

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "legend.fontsize": 9.0,
    "legend.frameon": False,
})

T = 8000
C_TOK = 2097152
S_LO = 8192
K = 3
DP = 16
B_TOK = T * C_TOK
B_FLOP = 4000 * 64 * cost(32768) + 4000 * 32 * cost(65536)

SCHED_DIR = ROOT / "schedules"
CFG_DIR = ROOT / "configs"
FIG_DIR = ROOT / "figures"
BUNDLE_PATH = "/scratch/jhu/sma76/ext-kang/mid_training_assets/bundle"


def est_mem_hsdp8(s, mb):
    """Empirical H100 80GB HSDP8 (dp_shard=8, Full AC) peak memory fit from real FSDP4 probes."""
    alloc = 6.27 + 10.02 * (s * mb / 32768.0)
    rsv = alloc + 9.5
    return alloc, rsv


def pick_aggressive_micro_bs(s, batch, dp=DP, max_rsv_gib=66.5):
    """Pick the largest divisor of (batch // dp) whose estimated HSDP8 reserved VRAM <= max_rsv_gib."""
    assert batch % dp == 0, f"batch {batch} not divisible by dp {dp}"
    pg = batch // dp
    divs = [d for d in range(1, pg + 1) if pg % d == 0]
    safe = [d for d in divs if est_mem_hsdp8(s, d)[1] <= max_rsv_gib]
    return max(safe) if safe else 1


def normalize_stages(raw_stages, dp=DP):
    out = []
    for st in raw_stages:
        s = int(st.get("length", st.get("seq_len")))
        n = int(st["batch"])
        mb = pick_aggressive_micro_bs(s, n, dp=dp)
        out.append(dict(start=int(st["start"]), end=int(st["end"]), length=s, batch=n, micro_bs=mb))
    return out


def solve_minimax(lr_mode, mode, *, batch=None, n_min=None, batch_multiple=None, qs=1024):
    """Solve one SL-only or SL+BS Joint schedule in a temporary directory."""
    f = np.array(lr_factors(T, lr_mode), dtype=float)
    with tempfile.TemporaryDirectory() as tmp:
        lr_path = Path(tmp) / "lr.json"
        out_path = Path(tmp) / "out.json"
        lr_path.write_text(json.dumps(f.tolist()))
        argv = [
            "--mode", mode, "--c1", str(C1), "--c2", str(C2),
            "--T", str(T), "--lr-file", str(lr_path),
            "--s-lo", str(S_LO), "--H", str(H),
            "--budget-flops", str(B_FLOP),
            "--K", str(K), "--qs", str(qs), "--out", str(out_path),
        ]
        if batch is not None:
            argv += ["--batch", str(batch)]
        if n_min is not None:
            argv += ["--n-min", str(n_min)]
        if batch_multiple is not None:
            argv += ["--batch-multiple", str(batch_multiple)]
        mm.main(argv)
        return json.loads(out_path.read_text())


def build_all():
    SCHED_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sl1_raw = solve_minimax("two_stage_cosine", "fixed", batch=48, qs=256)
    jt1_raw = solve_minimax("two_stage_cosine", "joint", n_min=32, batch_multiple=32, qs=1024)
    sl2_raw = solve_minimax("single_cosine", "fixed", batch=48, qs=1024)
    jt2_raw = solve_minimax("single_cosine", "joint", n_min=32, batch_multiple=32, qs=256)

    L_cand = ft.feasible_lengths(C_TOK, S_LO, H, 1024, 16, 16)
    B_s = T * 49152
    f1 = np.array(lr_factors(T, "two_stage_cosine"), dtype=float)
    f2 = np.array(lr_factors(T, "single_cosine"), dtype=float)
    _, bb1 = mm.weights(f1)
    _, bb2 = mm.weights(f2)
    tps1_st, J1_st, J1_cont, s1_tps_cont = solve_fixed_tps_grid(bb1, L_cand, H, B_s, K, monotone=False)
    tps1_mono_st, J1_mono, _, _ = solve_fixed_tps_grid(bb1, L_cand, H, B_s, K, monotone=True)
    tps2_st, J2_st, J2_cont, s2_tps_cont = solve_fixed_tps_grid(bb2, L_cand, H, B_s, K, monotone=False)

    base_stages = normalize_stages([
        dict(start=0, end=4000, length=32768, batch=64),
        dict(start=4000, end=8000, length=65536, batch=32),
    ])

    specs = [
        ("track1_baseline", "two_stage_cosine", 2000000, [{"after": 4000, "rope_theta": 5000000}], True, base_stages),
        ("track1_sl_only", "two_stage_cosine", 5000000, [{"after": 4000, "rope_theta": 5000000}], True, normalize_stages(sl1_raw["stages"])),
        ("track1_joint", "two_stage_cosine", 5000000, [{"after": 4000, "rope_theta": 5000000}], True, normalize_stages(jt1_raw["stages"])),
        ("track1_fixed_tps", "two_stage_cosine", 5000000, [{"after": 4000, "rope_theta": 5000000}], True, normalize_stages([dict(start=i, end=j, length=L, batch=C_TOK // L) for i, j, L in tps1_st])),
        ("track2_baseline", "single_cosine", 5000000, [], False, base_stages),
        ("track2_sl_only", "single_cosine", 5000000, [], False, normalize_stages(sl2_raw["stages"])),
        ("track2_joint", "single_cosine", 5000000, [], False, normalize_stages(jt2_raw["stages"])),
        ("track2_fixed_tps", "single_cosine", 5000000, [], False, normalize_stages([dict(start=i, end=j, length=L, batch=C_TOK // L) for i, j, L in tps2_st])),
    ]

    summary = {"meta": dict(T=T, C_tok=C_TOK, s_lo=S_LO, H=H, K=K, dp=DP, C1=C1, C2=C2, B_tok=B_TOK, B_flop=B_FLOP), "runs": {}}
    print("=== OFFICIAL T=8,000 SCHEME-A RUNS (16xH100 HSDP, 1A+3A+4A, AGGRESSIVE HIGH-MFU micro_bs) ===")
    for name, lr_mode, rope_theta, transitions, reset_opt, stages in specs:
        plan = Progress(stages, "flops", B_FLOP, include_step_zero=False)
        sched_payload = dict(
            name=name,
            lr_scheduler_mode=lr_mode,
            stages=stages,
            **plan.summary(),
        )
        sched_file = SCHED_DIR / f"{name}.json"
        sched_file.write_text(json.dumps(sched_payload, indent=2) + "\n")

        cfg = dict(
            schedule=f"../schedules/{name}.json",
            bundle=BUNDLE_PATH,
            seed=123,
            lr_scheduler_mode=lr_mode,
            rope_theta=rope_theta,
            stage_transitions=transitions,
            reset_optimizer_on_transition=reset_opt,
            save_step_zero=False,
            peak_lr=2.0e-5,
            betas=[0.9, 0.95],
            eps=1.0e-8,
            weight_decay=0.1,
            clip=1.0,
            dp_replicate=2,
            dp_shard=8,
            context_parallel_degree=1,
            micro_bs=1,  # fallback only; per-stage micro_bs in schedule JSON takes precedence
            attention="flex",
            activation_checkpoint="full",
            validation_interval=400,
            wandb="online",
            entity="dynamic_seq_length",
            project="smollm3-long-context-cpt",
        )
        cfg_file = CFG_DIR / f"{name}.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False))

        summary["runs"][name] = sched_payload
        print(f"\n[{name}] lr={lr_mode} rope={rope_theta:.0e} reset_opt={reset_opt} | FLOPs={float(sched_payload['utilization_pct']):.3f}% | Tok={sched_payload['tokens']/1e9:.3f}B")
        for idx, st in enumerate(stages, 1):
            alloc, rsv = est_mem_hsdp8(st["length"], st["micro_bs"])
            acc = st["batch"] // (DP * st["micro_bs"])
            print(f"  Stage {idx} [{st['start']:4d},{st['end']:4d}): s={st['length']:5d}, bs={st['batch']:3d}, micro_bs={st['micro_bs']:2d} (tok/step={st['length']*st['micro_bs']//1024:3d}k, accum={acc:2d}, est alloc={alloc:.1f}G / rsv={rsv:.1f}G)")
        print(f"  10 ckpts (10%..100%): {list(plan.milestones.keys())}")

    # Re-render updated T=8,000 plots reflecting batch_multiple=32 Joint schedules
    def expand(stages):
        s = np.empty(T)
        b = np.empty(T)
        for st in stages:
            s[st["start"]:st["end"]] = st["length"]
            b[st["start"]:st["end"]] = st["batch"]
        return s, b

    x = np.arange(1, T + 1) / 1000.0
    s_base, _ = expand(base_stages)

    plot_bundle = {
        "track1": dict(
            lr=f1, bb=bb1, label="Track 1 (2-Stage Cosine, T=8,000)", stem="fig_a1_t8000_track1_schedules",
            sl_st=summary["runs"]["track1_sl_only"]["stages"], sl_cont=sl1_raw["s_continuous"],
            jt_st=summary["runs"]["track1_joint"]["stages"], jt_cont=jt1_raw["s_continuous"],
            tps_st=summary["runs"]["track1_fixed_tps"]["stages"], tps_cont=s1_tps_cont,
            tps_mono=[dict(start=i, end=j, length=L, batch=C_TOK // L) for i, j, L in tps1_mono_st],
        ),
        "track2": dict(
            lr=f2, bb=bb2, label="Track 2 (1-Stage Cosine, T=8,000)", stem="fig_a2_t8000_track2_schedules",
            sl_st=summary["runs"]["track2_sl_only"]["stages"], sl_cont=sl2_raw["s_continuous"],
            jt_st=summary["runs"]["track2_joint"]["stages"], jt_cont=jt2_raw["s_continuous"],
            tps_st=summary["runs"]["track2_fixed_tps"]["stages"], tps_cont=s2_tps_cont,
        ),
    }

    for tk, info in plot_bundle.items():
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8))
        fig.subplots_adjust(hspace=0.38, wspace=0.28, top=0.90, bottom=0.10, left=0.07, right=0.96)

        ax = axes[0, 0]
        style_ax(ax)
        ax.plot(x, info["lr"] * 100.0, color=INDIGO, linewidth=2.0, label="LR (% of peak)")
        ax.set_title(f"(a) {info['label']}")
        ax.set_xlabel("Optimizer step (thousands)")
        ax.set_ylabel("LR (% of peak)", color=INDIGO)
        ax.set_xlim(0, 8.0); ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_ylim(-5, 108); ax.set_yticks([0, 25, 50, 75, 100])
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(x, np.log10(np.maximum(info["bb"], 1e-12)), color=CORAL, linewidth=1.6, linestyle="--", label="log10(bb_t)")
        ax2.set_ylabel("Truncation weight log10(bb_t)", color=CORAL)
        ax2.tick_params(axis="y", colors=CORAL)
        ax2.set_ylim(-11, 0.5); ax2.set_yticks([-10, -8, -6, -4, -2, 0])
        l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower left")

        ax = axes[0, 1]
        style_ax(ax)
        s_sl, _ = expand(info["sl_st"])
        ax.plot(x, s_base / 1024.0, color=BLACK, linestyle="--", linewidth=1.5, label="Baseline (32k/64k)")
        ax.plot(x, np.array(info["sl_cont"]) / 1024.0, color=INDIGO, linewidth=1.7, alpha=0.85, label="Continuous")
        ax.plot(x, s_sl / 1024.0, color=BLUE, linewidth=2.2, label="SL-only K=3 (bs=48)")
        ax.set_title("(b) 1. SL-only (fixed_bs = 48, FLOPs budget)")
        ax.set_xlabel("Optimizer step (thousands)"); ax.set_ylabel("Sequence length (x1024 tokens)")
        ax.set_xlim(0, 8.0); ax.set_xticks([0, 2, 4, 6, 8]); ax.set_ylim(0, 70); ax.set_yticks([0, 8, 16, 32, 48, 64])
        ax.legend(loc="upper left")

        ax = axes[1, 0]
        style_ax(ax)
        s_jt, b_jt = expand(info["jt_st"])
        ax.plot(x, s_base / 1024.0, color=BLACK, linestyle="--", linewidth=1.4, label="Baseline SL")
        ax.plot(x, np.array(info["jt_cont"]) / 1024.0, color=INDIGO, linewidth=1.5, alpha=0.75, label="Continuous SL")
        ax.plot(x, s_jt / 1024.0, color=BLUE, linewidth=2.2, label="Joint K=3 SL")
        ax.set_title("(c) 2. SL+BS Joint (n_min=32, batch % 32 == 0)")
        ax.set_xlabel("Optimizer step (thousands)"); ax.set_ylabel("Sequence length (x1024)", color=BLUE)
        ax.set_xlim(0, 8.0); ax.set_xticks([0, 2, 4, 6, 8]); ax.set_ylim(0, 82); ax.set_yticks([0, 16, 32, 48, 64])
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(x, b_jt, color=CORAL, linewidth=2.0, linestyle="-.", label="Joint K=3 Batch Size")
        ax2.set_ylabel("Global batch size (sequences)", color=CORAL)
        ax2.tick_params(axis="y", colors=CORAL)
        ax2.set_ylim(0, 760); ax2.set_yticks([0, 160, 320, 480, 640])
        l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=2, fontsize=8.3)

        ax = axes[1, 1]
        style_ax(ax)
        s_tps, _ = expand(info["tps_st"])
        ax.plot(x, s_base / 1024.0, color=BLACK, linestyle="--", linewidth=1.5, label="Baseline (32k/64k)")
        ax.plot(x, np.array(info["tps_cont"]) / 1024.0, color=INDIGO, linewidth=1.5, alpha=0.8, label="Continuous")
        ax.plot(x, s_tps / 1024.0, color=BLUE, linewidth=2.2, label="Fixed TPS K=3 (optimal)")
        if "tps_mono" in info:
            s_m, _ = expand(info["tps_mono"])
            ax.plot(x, s_m / 1024.0, color=CORAL, linewidth=2.0, linestyle=":", label="Fixed TPS K=3 (monotone)")
        ax.set_title("(d) 3. Fixed TPS (2,097,152 tok/step, batch % 16 == 0)")
        ax.set_xlabel("Optimizer step (thousands)"); ax.set_ylabel("Sequence length (x1024 tokens)")
        ax.set_xlim(0, 8.0); ax.set_xticks([0, 2, 4, 6, 8]); ax.set_ylim(0, 70); ax.set_yticks([0, 8, 16, 32, 48, 64])
        ax.legend(loc="lower right")

        for ext in ("pdf", "png"):
            kw = dict(bbox_inches="tight", pad_inches=0.05)
            if ext == "png": kw["dpi"] = 300
            fig.savefig(FIG_DIR / f"{info['stem']}.{ext}", **kw)
        plt.close(fig)

    # Fig A3: 10 checkpoints + single-epoch tokens
    rows = [
        ("Baseline (T1 & T2)", summary["runs"]["track1_baseline"], BLACK),
        ("T1: SL-only (bs=48)", summary["runs"]["track1_sl_only"], INDIGO),
        ("T1: SL+BS Joint (g=32)", summary["runs"]["track1_joint"], CORAL),
        ("T1: Fixed TPS (U-opt)", summary["runs"]["track1_fixed_tps"], BLUE),
        ("T2: SL-only (bs=48)", summary["runs"]["track2_sl_only"], INDIGO),
        ("T2: SL+BS Joint (g=32)", summary["runs"]["track2_joint"], CORAL),
        ("T2: Fixed TPS", summary["runs"]["track2_fixed_tps"], BLUE),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.14, left=0.18, right=0.97, top=0.82, bottom=0.15)
    style_ax(ax1)
    y_pos = np.arange(len(rows))[::-1]
    for y, (label, entry, color) in zip(y_pos, rows):
        steps = [int(k) / 1000.0 for k in entry["milestones"].keys()]
        ax1.hlines(y, 0, 8.0, color="#dddddd", linewidth=1.2, zorder=1)
        ax1.scatter(steps, [y] * len(steps), color=color, s=36, zorder=3, edgecolors="#000000", linewidths=0.5)
    ax1.axvline(4.0, color=GRAY, linestyle=":", linewidth=1.2, label="Step 4,000 (midpoint)")
    ax1.set_yticks(y_pos); ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlim(0, 8.4); ax1.set_xticks([0, 2, 4, 6, 8])
    ax1.set_xlabel("Optimizer step (thousands)")
    ax1.set_title("(a) 10 Equal-FLOPs Checkpoint Steps (10% to 100%)", pad=22)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False)

    style_ax(ax2)
    toks_b = [entry["tokens"] / 1e9 for _, entry, _ in rows]
    bars = ax2.barh(y_pos, toks_b, height=0.60, color=[r[2] for r in rows], edgecolor="#000000", linewidth=0.7)
    ax2.axvline(31.0, color="#c34431", linestyle="--", linewidth=1.6, label="ProLong-64K size (~31B)")
    for bar, val in zip(bars, toks_b):
        ax2.text(val + 0.5, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}B", va="center", ha="left", fontsize=8.8)
    ax2.set_yticks(y_pos); ax2.set_yticklabels([""] * len(rows))
    ax2.set_xlim(0, 36); ax2.set_xticks([0, 10, 20, 30])
    ax2.set_xlabel("Total tokens consumed (billions)")
    ax2.set_title("(b) Single-Epoch Token Consumption (All <= 31B)", pad=22)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False)
    for ext in ("pdf", "png"):
        kw = dict(bbox_inches="tight", pad_inches=0.05)
        if ext == "png": kw["dpi"] = 300
        fig.savefig(FIG_DIR / f"fig_a3_t8000_checkpoints_and_tokens.{ext}", **kw)
    plt.close(fig)
    print("\nALL 8 OFFICIAL CONFIGS, SCHEDULES, AND FIGURES BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    build_all()
