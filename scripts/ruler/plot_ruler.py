"""Plot training schedules, compare two RULER summaries or verify SmolLM3 scores."""

import argparse
import csv
import math
import statistics
import textwrap
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from common import MODEL, RULER_LENGTHS, RULER_TASKS_13
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from summarize import FIELDS as CHECKPOINT_FIELDS
from summarize import REFERENCE, final_rows, write_csv

COLORS = ["#483e8c", "#1b76d2", "#dc8969", "#4e9658", "#8f4f9f", "#c34431"]
TICKS = list(range(0, 101, 20))
ZLAB_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "zlab_ryg", ["#c34431", "#d17350", "#e3a872", "#f6de94", "#b6c680", "#7bae6c", "#4e9658"]
)


def style(font=None):
    installed = Path.home() / ".local/share/fonts/corefonts/Arial.TTF"
    if font is None and installed.exists():
        font = installed
    if font:
        font_manager.fontManager.addfont(font)
    for family in ("Arial", "Helvetica"):
        try:
            path = font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        if Path(path).suffix.lower() == ".ttf":
            break
    else:
        raise RuntimeError("Install Arial or Helvetica TrueType, or specify --font PATH")
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": [family],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 11,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#000000",
            "text.color": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )
    print(f"Using {path}")


def check_fonts(pdf):
    from pypdf import PdfReader

    fonts = PdfReader(pdf).pages[0]["/Resources"]["/Font"].get_object()
    if not fonts:
        raise ValueError(f"Missing embedded fonts in {pdf}")
    for value in fonts.values():
        f = value.get_object()
        name = f["/BaseFont"]
        child = f["/DescendantFonts"][0].get_object()
        if (
            not any(family in name for family in ["Arial", "Helvetica"])
            or child["/Subtype"] != "/CIDFontType2"
            or "/FontFile2" not in child["/FontDescriptor"]
        ):
            raise ValueError(f"Unexpected PDF font {name}")
        print(f"{pdf}: {name} embedded TrueType")


def panel_sizes(page):
    """Measure open axes from the two adjoining spine strokes in the rendered PDF."""
    ops = page.get_contents().operations
    sizes = []
    for i, (origin, op) in enumerate(ops):
        if op != b"m" or [k for _, k in ops[i : i + 6]] != [b"m", b"l", b"S"] * 2:
            continue
        x, y = origin
        left, bottom = ops[i + 1][0], ops[i + 4][0]
        if ops[i + 3][0] == origin and left[0] == x and bottom[1] == y:
            sizes.append((float(bottom[0] - x), float(left[1] - y)))
    return sizes


def save(fig, path, caption):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=9.5, linespacing=1.35)
    for suffix in [".pdf", ".png"]:
        fig.savefig(path.with_suffix(suffix), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    check_fonts(path.with_suffix(".pdf"))


def lengths(ax):
    ax.set_xticks(range(4), [f"{n // 1024}k" for n in RULER_LENGTHS])
    ax.set_xlim(-0.15, 3.15)
    ax.set_xlabel("Evaluation context length")


def axes(ax):
    ax.set_ylim(0, 102)
    ax.set_yticks(TICKS)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#cccccc", alpha=0.55)


def compare(rows, mode, out, x="percent", synthetic=False):
    trajectory = mode == "trajectory"
    if not rows:
        raise ValueError("No checkpoint results")
    if not trajectory:
        rows = final_rows(rows)
    names = sorted({r["schedule_name"] for r in rows})
    for name in names:
        selected = [r for r in rows if r["schedule_name"] == name]
        for n in RULER_LENGTHS:
            group = [r for r in selected if int(r["max_seq_length"]) == n]
            if (
                not group
                or (not trajectory and len(group) != 1)
                or any(
                    r["mean"] in (None, "") or not math.isfinite(float(r["mean"])) for r in group
                )
            ):
                raise ValueError(f"Missing or invalid score for {name} at {n}")
    ncols = min(3, len(names))
    title = "Training progress" if trajectory else "Final checkpoints"
    if synthetic:
        title = "Synthetic Demonstration  /  " + title
    fig, axs = plt.subplots(
        2 if trajectory else 1,
        2 if trajectory else 1,
        figsize=(9.6, 6.9) if trajectory else (7.6, 5.2),
        squeeze=False,
    )
    fig.suptitle(title, y=0.99, fontsize=14)
    fig.subplots_adjust(
        left=0.105,
        right=0.972,
        bottom=0.18 if trajectory else 0.225,
        top=(0.84 if trajectory else 0.79) - 0.055 * ((len(names) - 1) // ncols),
        wspace=0.205,
        hspace=0.36,
    )
    for i, ax in enumerate(axs.flat):
        axes(ax)
        if trajectory:
            n = RULER_LENGTHS[i]
            ax.set_title(f"{n // 1024}k context", fontsize=11, pad=6)
            if x == "percent":
                ax.set_xticks(TICKS)
                ax.set_xlim(0, 102)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
        else:
            lengths(ax)
            ax.set_ylabel("Mean RULER score (%)")
        for j, name in enumerate(names):
            selected = [r for r in rows if r["schedule_name"] == name]
            if trajectory:
                pairs = sorted(
                    (float(r[x]), float(r["mean"]))
                    for r in selected
                    if int(r["max_seq_length"]) == n
                )
                if not pairs or len(set(p[0] for p in pairs)) != len(pairs):
                    raise ValueError(f"Missing or duplicate {x} at {n} for {name}")
            else:
                values = {int(r["max_seq_length"]): float(r["mean"]) for r in selected}
                pairs = [(k, values[n]) for k, n in enumerate(RULER_LENGTHS)]
            ax.plot(
                *zip(*pairs),
                label=name,
                color=COLORS[j % len(COLORS)],
                marker="os^DvP"[j % 6],
                linestyle=["-", "--", ":"][j // 6 % 3],
                markersize=4.6 if trajectory else 6,
                linewidth=1.8,
                clip_on=False,
            )
    if trajectory:
        fig.supylabel("Mean RULER score (%)", x=0.025, y=0.51, fontsize=11)
        fig.supxlabel(
            "Training progress (%)" if x == "percent" else "Training step", y=0.105, fontsize=11
        )
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=ncols,
        bbox_to_anchor=(0.5, 0.952 if trajectory else 0.935),
        fontsize=10,
    )
    caption = (
        "Each point averages 13 tasks at one checkpoint. Panels separate evaluation lengths."
        if trajectory
        else "Each point averages 13 tasks. Each line uses the last checkpoint of one schedule."
    )
    if synthetic:
        caption += "\nThe simulated schedules separate most at longer contexts."
    save(fig, out, caption)


def read_csv_rows(path, source="summary"):
    """Validate names and row widths before mapping CSV fields to values."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = [name.strip() for name in next(reader, [])]
            if not header:
                raise ValueError(f"{source}: Missing CSV header")
            if not all(header):
                raise ValueError(f"{source}: Blank CSV column name")
            duplicates = [name for name, count in Counter(header).items() if count > 1]
            if duplicates:
                raise ValueError(f"{source}: Duplicate CSV column(s): {', '.join(duplicates)}")
            rows = []
            for values in reader:
                if len(values) != len(header):
                    raise ValueError(
                        f"{source}: Ragged CSV row at line {reader.line_num}: "
                        f"expected {len(header)} fields, got {len(values)}"
                    )
                rows.append(dict(zip(header, values, strict=True)))
        except csv.Error as exc:
            raise ValueError(f"{source}: Invalid CSV at line {reader.line_num}: {exc}") from exc
    return rows


def _checkpoint_value(field, raw, source):
    value = "" if raw is None else str(raw).strip()
    if field == "tag" and not value:
        raise ValueError(f"{source}: Missing or blank checkpoint tag")
    if field != "rope_theta" or not value:
        return value
    # Compare equivalent decimal spellings without rounding distinct bases to one float.
    try:
        theta = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{source}: Invalid rope_theta") from exc
    if not theta.is_finite():
        raise ValueError(f"{source}: Invalid rope_theta")
    return theta


def comparison_rows(rows, source="summary"):
    """Require one complete checkpoint and return its scores in benchmark order."""
    by_length = {}
    try:
        for row in rows:
            length = row["max_seq_length"]
            if isinstance(length, str) and length.strip().isdecimal():
                length = int(length.strip())
            if type(length) is not int:
                raise ValueError("Expected an integer or a string of decimal digits")
            by_length[length] = row
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"{source}: Missing or invalid max_seq_length") from exc
    if len(rows) != len(RULER_LENGTHS) or set(by_length) != set(RULER_LENGTHS):
        raise ValueError(f"{source}: Expected one row per length in {RULER_LENGTHS}")
    for field in CHECKPOINT_FIELDS:
        values = {_checkpoint_value(field, row.get(field), source) for row in rows}
        if len(values) != 1:
            raise ValueError(f"{source}: Inconsistent checkpoint {field} across lengths")
    ordered = []
    for length in RULER_LENGTHS:
        try:
            scores = {key: float(by_length[length][key]) for key in (*RULER_TASKS_13, "mean")}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source}: Missing or invalid score at {length}") from exc
        if not all(0 <= value <= 100 for value in scores.values()):
            raise ValueError(f"{source}: Expected percentages in [0, 100] at {length}")
        mean = statistics.mean(scores[task] for task in RULER_TASKS_13)
        if not math.isclose(mean, scores["mean"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{source}: Inconsistent 13-task mean at {length}")
        ordered.append(scores)
    return ordered


def comparison(rows, reference, out, label, reference_label, title, caption):
    data = comparison_rows(rows, "--input")
    ref = comparison_rows(reference, "--reference_csv")
    caption = "\n".join(textwrap.fill(line, 132) for line in caption.splitlines())
    # Keep the panel dimensions fixed in inches when a caption needs more lines.
    height = 6.4 + 0.2 * max(0, caption.count("\n") - 1)
    fig, (ax, heat) = plt.subplots(
        1, 2, figsize=(12.1, height), gridspec_kw={"width_ratios": [1.7, 1]}
    )
    fig.suptitle(title, fontsize=15, y=1 - 0.12 / height)
    fig.subplots_adjust(
        left=0.067, right=0.985, top=1 - 1 / height, bottom=1 - 5.02 / height, wspace=0.44
    )
    axes(ax)
    lengths(ax)
    ax.set_ylim(-8, 108)
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylabel("Mean RULER score (%)")
    for series, name, color, marker in [
        (data, label, COLORS[0], "o"),
        (ref, reference_label, COLORS[1], "s"),
    ]:
        values = [row["mean"] for row in series]
        ax.plot(range(4), values, color=color, marker=marker, lw=2, ms=6, label=name)
        for i, value in enumerate(values):
            # Label close points on opposite sides, including identical means.
            delta = data[i]["mean"] - ref[i]["mean"]
            lower = data if delta <= 0 else ref
            below = abs(delta) < 10 and series is lower
            ax.annotate(
                f"{value:.4f}",
                (i, value),
                xytext=(0, -9 if below else 9),
                textcoords="offset points",
                ha="center",
                va="top" if below else "bottom",
                fontsize=10,
            )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=2, fontsize=10.5)

    matrix = [[row[task] for row in data] for task in RULER_TASKS_13]
    mesh = heat.pcolormesh(matrix, cmap=ZLAB_HEATMAP_CMAP, vmin=0, vmax=100, rasterized=False)
    heat.invert_yaxis()
    heat.set_title(f"{label} task scores (%)", pad=12)
    heat.set_xticks([i + 0.5 for i in range(4)], [f"{n // 1024}k" for n in RULER_LENGTHS])
    heat.set_yticks([i + 0.5 for i in range(len(matrix))], RULER_TASKS_13, fontsize=10)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            heat.text(
                j + 0.5,
                i + 0.5,
                str(value).removesuffix(".0"),
                ha="center",
                va="center",
                fontsize=10,
            )
    box = heat.get_position()
    bar = fig.colorbar(
        mesh,
        cax=fig.add_axes([box.x0, box.y0 - 0.58 / height, box.width, 0.13 / height]),
        orientation="horizontal",
        ticks=TICKS,
    )
    bar.solids.set_rasterized(False)
    bar.outline.set_edgecolor("#000000")
    bar.outline.set_linewidth(0.7)
    save(fig, out, caption)


def verification(rows, out):
    if len(rows) != 4 or any(r["ckpt_path"] != MODEL for r in rows):
        raise ValueError("Select one complete SmolLM3-3B-Base run")
    data = {int(r["max_seq_length"]): r for r in rows}
    means = [float(data[n]["mean"]) for n in RULER_LENGTHS]
    fig, (ax, heat) = plt.subplots(
        1, 2, figsize=(12.1, 6.4), gridspec_kw={"width_ratios": [1.8, 1]}
    )
    fig.suptitle("SmolLM3-3B-Base on RULER", fontsize=15, y=0.98)
    fig.subplots_adjust(bottom=0.24, top=0.855, left=0.065, right=0.985, wspace=0.47)
    axes(ax)
    # Keep five points of headroom and use round limits to separate the 64k markers.
    points = [*means, *REFERENCE.values()]
    low = max(0, 10 * math.floor((min(points) - 5) / 10))
    high = min(100, 10 * math.ceil((max(points) + 5) / 10))
    ax.set_yticks(range(low, high + 1, 5 if high - low <= 40 else 10))
    ax.set_ylim(low, high)
    lengths(ax)
    ax.set_ylabel("Mean RULER score (%)")
    ax.plot(range(4), means, color=COLORS[0], marker="o", ms=5, lw=2, label="Greedy evaluation")
    ax.scatter(
        [2, 3],
        list(REFERENCE.values()),
        marker="D",
        s=32,
        facecolor="white",
        edgecolor=COLORS[5],
        linewidth=1.35,
        zorder=4,
        label="Model card",
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, fontsize=10)
    mat = [[float(data[n][task]) for n in RULER_LENGTHS] for task in RULER_TASKS_13]
    cmap = LinearSegmentedColormap.from_list(
        "ruler", ["#c34431", "#d17350", "#e3a872", "#f6de94", "#b6c680", "#7bae6c", "#4e9658"]
    )
    im = heat.pcolormesh(
        [i - 0.5 for i in range(5)],
        [j - 0.5 for j in range(14)],
        mat,
        vmin=0,
        vmax=100,
        cmap=cmap,
        rasterized=False,
    )
    heat.invert_yaxis()
    heat.set_title("Task scores (%)")
    heat.set_xticks(range(4), [f"{n // 1024}k" for n in RULER_LENGTHS])
    heat.set_yticks(range(13), RULER_TASKS_13, fontsize=10)
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            heat.text(j, i, f"{v:g}", ha="center", va="center", fontsize=9.5)
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([heat.get_position().x0, 0.139, heat.get_position().width, 0.022]),
        orientation="horizontal",
        ticks=TICKS,
    )
    bar.solids.set_rasterized(False)
    delta = [float(data[n]["mean"]) - value for n, value in REFERENCE.items()]
    save(
        fig,
        out,
        "Each mean weights 13 tasks equally. The model card and this 8k to 64k study share two lengths, "
        "32k (76.35%) and 64k (67.85%).\n"
        f"Measured differences are {delta[0]:+.2f} and {delta[1]:+.2f} percentage points, respectively. "
        "The model card also reports 61.03% at 128k, outside this study.",
    )


def demo(out):
    rows = []
    for j, name in enumerate(["Constant 8k", "Linear growth", "Staged growth"]):
        for k in range(1, 11):
            for i, n in enumerate(RULER_LENGTHS):
                level = (
                    55
                    - 13 * i
                    + (30 + i * j * 4) * (1 - math.exp(-k / (3 + j * 0.5)))
                    + 2 * math.sin(k + i + j)
                )
                scores = {
                    t: round(min(100, max(0, level + 13 * math.sin(m * 5 + k / 5) - m * 0.6)), 2)
                    for m, t in enumerate(RULER_TASKS_13)
                }
                rows.append(
                    dict(
                        schedule_name=name,
                        tag=f"demo{j}-{k}",
                        step=k * 1000,
                        percent=k * 10,
                        max_seq_length=n,
                        mean=statistics.mean(scores.values()),
                        synthetic=True,
                        **scores,
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "demo.csv", rows, list(rows[0]))
    compare(rows, "trajectory", out / "demo_trajectory_10ckpt", synthetic=True)
    compare(rows, "final", out / "demo_final_comparison", synthetic=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["trajectory", "final", "verification", "comparison", "demo"],
        required=True,
    )
    p.add_argument("--input", type=Path)
    group = p.add_argument_group("comparison")
    group.add_argument("--reference_csv", type=Path, help="Second full four-length summary.csv")
    group.add_argument("--label", default="Input", help="Curve and heatmap label for --input")
    group.add_argument("--reference_label", default="Reference")
    group.add_argument("--title", default="RULER scores by context length")
    group.add_argument(
        "--caption",
        default="Each point averages 13 tasks equally. The heatmap shows the input task scores.",
    )
    p.add_argument("--out", type=Path, required=True, help="File stem, or directory in demo mode")
    p.add_argument("--x", choices=["percent", "step"], default="percent")
    p.add_argument("--font", type=Path)
    a = p.parse_args(argv)
    style(a.font)
    if a.mode == "demo":
        demo(a.out)
    else:
        if not a.input:
            p.error("Supply --input summary.csv")
        rows = read_csv_rows(a.input, source="--input")
        if a.mode == "verification":
            verification(rows, a.out)
        elif a.mode == "comparison":
            if not a.reference_csv:
                p.error("Supply --reference_csv for comparison")
            reference = read_csv_rows(a.reference_csv, source="--reference_csv")
            comparison(rows, reference, a.out, a.label, a.reference_label, a.title, a.caption)
        else:
            compare(rows, a.mode, a.out, a.x, any(r.get("synthetic") == "True" for r in rows))


if __name__ == "__main__":
    main()
