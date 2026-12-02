"""Regenerate one main figure and its plotted numerical values from portable inputs."""

import argparse
import csv
import hashlib
import json
import math
import os
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

os.environ["MPLBACKEND"] = "Agg"
os.environ["SOURCE_DATE_EPOCH"] = "1796169600"

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
INK, TEAL, RUST, GRAY, BLUE = "#263b47", "#14766e", "#a04c29", "#83929a", "#356783"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def table(name):
    with (DATA / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def config():
    return json.loads((DATA / "configs.json").read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def group(rows, key):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return result


def pct(values, p):
    a = sorted(values)
    i = (len(a) - 1) * p
    return a[math.floor(i)] + (i - math.floor(i)) * (a[math.ceil(i)] - a[math.floor(i)])


def spot():
    coords = table("spot_points.csv")
    paired = group(table("spot_counts.csv"), "backend")
    examples = group(coords, "backend")
    fig, axes = plt.subplots(
        1, 3, figsize=(10.7, 3.8), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.14]}
    )
    for i, backend in enumerate(("CPU", "KL720")):
        item = paired[backend][0]
        points = examples[backend]
        inside = sum(r["in_target"] == "True" for r in points)
        check(
            len(points) == int(item["crop_count"]) == 25 and inside == int(item["target_count"]),
            "Example endpoint differs",
        )
        for subset, color, mark, label in (
            (True, TEAL, "o", "In target"),
            (False, RUST, "x", "Outside"),
        ):
            selected = [r for r in points if (r["in_target"] == "True") == subset]
            axes[i].scatter(
                [float(r["x"]) for r in selected],
                [float(r["y"]) for r in selected],
                s=24,
                c=color,
                marker=mark,
                label=label,
            )
        axes[i].set(
            xlim=(-0.5, 127.5),
            ylim=(127.5, -0.5),
            aspect="equal",
            xticks=[0, 32, 64, 96, 127],
            yticks=[0, 32, 64, 96, 127],
            xlabel="Column (pixels)",
            ylabel="Row (pixels)" if i == 0 else "",
            title=f"{'AB'[i]}   {backend} · {inside}/25 in target",
        )
        axes[i].spines[["top", "right"]].set_visible(True)
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=2, frameon=False, fontsize=8
    )
    check(
        [r["item_id"] for r in paired["CPU"]] == [r["item_id"] for r in paired["KL720"]]
        and len(paired["CPU"]) == 47,
        "Expected the same 47 target nuclei on both backends",
    )
    shifts = [
        int(b["target_count"]) - int(a["target_count"])
        for a, b in zip(paired["CPU"], paired["KL720"])
    ]
    counts = Counter(shifts)
    x = sorted(counts)
    axes[2].bar(x, [counts[v] for v in x], color=[GRAY if v == 0 else TEAL for v in x], width=0.55)
    for n in x:
        axes[2].text(n, counts[n] + 0.8, str(counts[n]), ha="center")
    axes[2].set(
        xticks=x,
        ylim=(0, max(counts.values()) * 1.14),
        xlabel="KL720 − CPU spots in target",
        ylabel="Target nuclei",
        title="C   All 47 paired crops",
    )
    return fig, {
        "case": coords[0]["item_id"],
        "point_coordinates": coords,
        "paired_target_count_differences": shifts,
    }


def precision():
    nuclei = table("nucleus_pairs.csv")
    bags = table("bag_pairs.csv")
    contrasts = table("matched_contrasts.csv")
    fields = ("fp32", "standard_int8", "full_neural_int16")
    groups = group(nuclei, "sample_name")
    check(
        len(nuclei) == len({r["sample_id"] for r in nuclei}) == 2400
        and len(groups) == len(bags) == 24,
        "Development membership differs",
    )
    check(
        {r["source_name"] for r in nuclei} == {"BALBCF1", "C57BLF1"},
        "Unexpected development source",
    )
    lookup = {r["sample_name"]: r for r in bags}
    for sample, members in groups.items():
        for k in fields:
            check(
                math.isclose(
                    math.fsum(float(r[k]) for r in members) / len(members),
                    float(lookup[sample][k]),
                    abs_tol=2e-7,
                ),
                "Sample aggregation differs",
            )
    check(
        len(contrasts) == len({r["exposed_sample_name"] for r in contrasts}) == 12,
        "Unexpected contrast membership",
    )
    for r in contrasts:
        sham, exp = lookup[r["sham_sample_name"]], lookup[r["exposed_sample_name"]]
        for k in fields:
            check(
                math.isclose(float(exp[k]) - float(sham[k]), float(r[k]), abs_tol=2e-7),
                "Exposed-minus-sham subtraction differs",
            )
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), sharey=True, layout="constrained")
    result = {}
    for ax, data, title, key in zip(
        axes,
        (bags, contrasts),
        ("A   Sample means (24)", "B   Exposed − sham (12)"),
        ("samples", "contrasts"),
    ):
        result[key] = []
        for r in data:
            ys = [float(r[s]) - float(r["fp32"]) for s in fields[1:]]
            check(
                all(abs(v - float(r[s + "_minus_fp32"])) < 2e-7 for v, s in zip(ys, fields[1:])),
                "Displacement differs from archive",
            )
            result[key].append(
                {
                    "sample": r.get("sample_name", r.get("exposed_sample_name")),
                    "int8": ys[0],
                    "int16": ys[1],
                }
            )
            ax.plot([0, 1], ys, c="#a6b4ba", lw=0.9, zorder=1)
            ax.scatter([0, 1], ys, c=[RUST, TEAL], s=22, zorder=2)
        ax.axhline(0, c=INK, ls="--", lw=0.9)
        ax.set(
            xlim=(-0.17, 1.17),
            xticks=[0, 1],
            xticklabels=["Standard INT8", "Full-neural INT16"],
            title=title,
        )
    axes[0].set_ylabel("BIE minus original FP32 (foci per nucleus)")
    return fig, result


def hardware():
    rows = table("usb_calls.csv")
    references = table("usb_reference.csv")
    fig, ax = plt.subplots(figsize=(8.6, 3.9), layout="constrained")
    found = []
    labels = []
    for i, (r, count, unit) in enumerate(
        zip(references, (2058, 27, 63, 48, 48), ("nuclei", "windows", "crops", "nuclei", "nuclei"))
    ):
        selected = [t for t in rows if (t["route"], t["run"]) == (r["route"], r["run"])]
        check(
            len({t["item_id"] for t in selected}) == len(selected) == count,
            "Physical call membership differs",
        )
        samples = [float(t["send_receive_ms"]) for t in selected]
        m, p = median(samples), pct(samples, 0.95)
        check(
            abs(m - float(r["median_ms"])) < 1e-6 and abs(p - float(r["p95_ms"])) < 1e-6,
            "USB median or p95 differs from receipt",
        )
        found.append(
            {"route": r["route"], "run": r["run"], "n": count, "median_ms": m, "p95_ms": p}
        )
        label = r["route"] + (f" run {r['run']}" if r["route"] == "ResNet18" else "")
        labels.append(f"{label} · {count:,} {unit}")
        ax.hlines(i, m, p, lw=2, color=GRAY)
        ax.scatter(m, i, color=TEAL, s=35, label="Median" if i == 0 else None, zorder=3)
        ax.scatter(
            p,
            i,
            color=RUST,
            marker="|",
            s=100,
            label="95th percentile" if i == 0 else None,
            zorder=4,
        )
        ax.text(p + 3, i, f"{m:.3f} / {p:.3f}", va="center", fontsize=9)
    a, b = ([r for r in rows if r["route"] == "ResNet18" and r["run"] == n] for n in ("1", "2"))
    check(
        [(r["item_id"], r["output_digest"]) for r in a]
        == [(r["item_id"], r["output_digest"]) for r in b],
        "Repeat receive bytes differ",
    )
    ax.set(
        yticks=range(5),
        yticklabels=labels,
        ylim=(4.65, -0.65),
        xlim=(0, 151),
        xlabel="USB send through receive per neural input (ms)",
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncols=2)
    return fig, {"timings": found, "endpoints": config()["historical_endpoints"]}


def mission():
    hist = table("historical_schedule.csv")
    rec = config()["cpu_mission"]
    plan = table("physical_schedule.csv")
    traces = table("physical_missions.csv")
    check(
        len(hist) == 12
        and sum(r["status"] == "measured" for r in hist) == 11
        and not rec["physical_usb"],
        "Historical mission membership differs",
    )
    check(
        len(plan) == 6 and sum(r["available"] == "True" for r in plan) == 5 and len(traces) == 4,
        "Physical schedule differs",
    )
    for members in group(traces, "backend").values():
        check(
            len(members) == 2 and len({r["packet_sha256"] for r in members}) == 1,
            "Restart packet hashes differ",
        )
    fig = plt.figure(figsize=(9.3, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.1, 1), width_ratios=(1.05, 1))
    ax = fig.add_subplot(grid[0, 0])
    minutes = [float(r["simulated_arrival_min"]) for r in hist]
    for r, t in zip(hist, minutes):
        ok = r["status"] == "measured"
        ax.scatter(t, 1 if ok else 0, marker="o" if ok else "x", s=33, color=TEAL if ok else RUST)
    stop = rec["first_committed_slots"]
    ax.axvline(
        (minutes[stop - 1] + minutes[stop]) / 2, ls="--", lw=1, c=RUST, label="Restart boundary"
    )
    ax.set(
        yticks=[0, 1],
        yticklabels=["Missed", "Measured"],
        ylim=(-0.4, 1.45),
        xlabel="Simulated arrival (min)",
        title="A   Historical CPU-only schedule",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    b = fig.add_subplot(grid[0, 1])
    sizes = [
        rec[k] for k in ("raw_fluorescence_bytes", "supplied_target_mask_bytes", "packet_bytes")
    ]
    b.barh([2, 1, 0], sizes, color=[GRAY, BLUE, TEAL], height=0.48)
    for y, v in zip((2, 1, 0), sizes):
        b.text(v + 8500, y, f"{v:,}", va="center", fontsize=9)
    b.set(
        yticks=[2, 1, 0],
        yticklabels=["Fluorescence", "Target masks", "Local packet"],
        xlim=(0, 720000),
        xlabel="Bytes",
        title="B   Historical CPU-only data",
    )
    b.ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
    c = fig.add_subplot(grid[1, :])
    c.axis("off")
    c.set_title("C   Paced mixed-model replay on the workstation", pad=4)
    cells = []
    for r in traces:
        cells.append(
            [
                r["backend"].upper(),
                "Control" if r["mode"] == "complete" else "Restart",
                f"{r['submitted']}/{r['scheduled']}",
                f"{r['model_loads']} / {r['model_uploads']}",
                f"{float(r['through_packet_s']):.2f}",
                f"{int(r['packet_bytes']):,}",
            ]
        )
    plotted = c.table(
        cellText=cells,
        colLabels=[
            "Backend",
            "Trace",
            "Complete /\nscheduled",
            "Loads / USB\nuploads",
            "Through local\npacket (s)",
            "Packet (B)",
        ],
        cellLoc="center",
        bbox=(0, 0.16, 1, 0.79),
    )
    plotted.auto_set_font_size(False)
    plotted.set_fontsize(9.2)
    for (i, _), cell in plotted.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e9f2f1" if i == 0 else "#f1f4f5" if i % 2 else "white")
    c.text(
        0.01,
        0.03,
        "One planned missing frame per trace. Control and restart packets matched within each backend.",
        transform=c.transAxes,
        fontsize=9,
    )
    return fig, {
        "historical_slots": [(r["id"], r["status"], r["simulated_arrival_min"]) for r in hist],
        "historical_bytes": sizes,
        "first_committed_slots": stop,
        "paced_trace_rows": traces,
    }


def deployment():
    rows = table("deployment.csv")
    status = {r["component"]: r for r in rows}
    boxes = {
        "camera": (0.15, 3.63),
        "replay": (0.15, 1.62),
        "host": (3.25, 3.63),
        "accelerator": (6.35, 3.63),
        "results": (6.35, 1.62),
        "packet": (3.25, 1.62),
        "transfer": (3.25, 0.08),
    }
    check(set(boxes) == set(status), "Diagram components changed")
    fig, ax = plt.subplots(figsize=(9.4, 5.5), layout="constrained")
    ax.set(xlim=(0, 9.25), ylim=(-0.2, 5.75))
    ax.axis("off")
    ax.set_title("Proposed instrument-adjacent deployment", fontsize=14)
    for key, (x, y) in boxes.items():
        r = status[key]
        kind = r["evidence"]
        color = {"measured": TEAL, "replayed": BLUE, "proposed": RUST}[kind]
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                2.65,
                1.11,
                boxstyle="round,pad=.035,rounding_size=.055",
                edgecolor=color,
                linewidth=1.5,
                facecolor={"measured": "#e8f3ef", "replayed": "#edf4f8", "proposed": "#fff5e9"}[
                    kind
                ],
                linestyle="--" if kind == "proposed" else "-",
            )
        )
        ax.text(
            x + 0.12,
            y + 0.94,
            r["short_label"],
            color=color,
            weight="bold",
            fontsize=10.5,
            va="top",
        )
        ax.text(x + 0.12, y + 0.60, textwrap.fill(r["detail"], 34), fontsize=8.5, va="top")
    for start, end in [
        ((2.86, 4.19), (3.17, 4.19)),
        ((2.42, 2.77), (3.32, 3.58)),
        ((5.96, 4.19), (6.27, 4.19)),
        ((7.68, 3.55), (7.68, 2.82)),
        ((6.29, 2.17), (5.98, 2.17)),
        ((4.57, 1.55), (4.57, 1.27)),
    ]:
        ax.annotate(
            "", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.4}
        )
    ax.text(
        0.15,
        5.22,
        "Green · measured Windows and USB stages     Blue · paced file replay     Dashed · prospective instrument or link",
        fontsize=9.3,
    )
    ax.text(
        6.37,
        0.96,
        "Compact-host, optics, power and\nthermal qualification are prospective.",
        fontsize=9,
    )
    return fig, {"components": rows}


def performance():
    arms = table("performance_arms.csv")
    members = table("performance_membership.csv")
    check(
        len(arms) == len({r["trial_id"] for r in arms}) == 213
        and len({r["item_id"] for r in members}) == 25,
        "Campaign membership changed",
    )
    check(all(r["status"] == "complete" for r in arms), "Incomplete frozen schedule")
    models = (
        ("nasa-53bp1-r1-v2", "R1"),
        ("nasa-resnet18-female@neural16", "ResNet18"),
        ("spotiflow/general@full_int16_transport", "Spotiflow"),
        ("dnai-fiber-v3", "DNAi"),
    )
    primaries = [r for r in arms if r["condition"] == "primary"]
    check(len(primaries) == 128, "Expected all 64 primary pairs")
    fig = plt.figure(figsize=(10.2, 7.25), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.03))
    ratio_values = []
    for ix, (label, unit) in enumerate(
        (
            ("A   Verified throughput", "acquisitions/s"),
            ("B   Process-tree CPU cost", "core-s/acquisition"),
        )
    ):
        ax = fig.add_subplot(grid[0, ix])
        ax.axvline(1, c=INK, ls="--", lw=0.8)
        for j, (model, _) in enumerate(models):
            for bound, color, offset in (("fresh", TEAL, -0.13), ("resident", RUST, 0.13)):
                subset = [r for r in primaries if (r["model"], r["boundary"]) == (model, bound)]
                ratios = []
                pair_ids = []
                block_ids = []
                for pair_id, pair in group(subset, "pair_id").items():
                    check(
                        len(pair) == 2
                        and pair[0]["block"] == pair[1]["block"]
                        and pair[0]["membership_sha256"] == pair[1]["membership_sha256"],
                        "Different paired inputs",
                    )
                    pair_ids.append(pair_id)
                    block_ids.append(int(pair[0]["block"]))
                    v = {}
                    for r in pair:
                        n = int(r["completed"])
                        check(
                            n == int(r["inference_expected"])
                            and r["qualification"] == "contract_valid",
                            "Unqualified performance arm",
                        )
                        v[r["backend"]] = (
                            n / float(r["wall_s"]) if ix == 0 else float(r["tree_cpu_core_s"]) / n
                        )
                    ratios.append(v["kl720"] / v["cpu"])
                check(len(ratios) == 8, "Incomplete primary block series")
                ratio_values.append(
                    {
                        "unit": unit,
                        "model": model,
                        "boundary": bound,
                        "pair_ids": pair_ids,
                        "block_ids": block_ids,
                        "ratios": ratios,
                        "median": median(ratios),
                        "interval": [min(ratios), max(ratios)],
                    }
                )
                y = j + offset
                ax.plot([min(ratios), max(ratios)], [y, y], lw=1.2, c=color)
                ax.scatter(ratios, [y] * 8, color=color, alpha=0.48, s=15)
                ax.scatter(median(ratios), y, marker="D", c=color, s=32)
        ax.set_xscale("log")
        ticks = [0.2, 0.3, 0.5, 0.75, 1, 1.25] if ix == 0 else [0.5, 0.75, 1, 1.5, 2]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set(
            yticks=range(4),
            yticklabels=[n for _, n in models],
            ylim=(3.55, -0.6),
            xlabel="Within-block KL720 / CPU ratio",
            title=label,
        )
        ax.grid(axis="x", alpha=0.14)
        if ix == 0:
            ax.legend(
                handles=[
                    Line2D([0], [0], color=TEAL, marker="D", label="Fresh"),
                    Line2D([0], [0], color=RUST, marker="D", label="Resident"),
                ],
                loc="lower left",
                frameon=False,
                ncols=2,
                fontsize=8,
            )
    ax = fig.add_subplot(grid[1, :])
    tiny = []
    designs = [
        ("inference_alone", "cpu", "CPU\ninference"),
        ("inference_alone", "kl720", "KL720\ninference"),
        ("companion_alone", "cpu", "Preview\nalone"),
        ("inference_plus_companion", "cpu", "CPU +\npreview"),
        ("inference_plus_companion", "kl720", "KL720 +\npreview"),
    ]
    for i, (c, b, _) in enumerate(designs):
        subset = [r for r in arms if r["condition"] == c and r["backend"] == b]
        check(len(subset) == 3, "Expected three paced blocks per arm")
        for field, color, marker, off in (
            ("latency_p50_s", RUST, "o", -0.095),
            ("companion_latency_p50_s", BLUE, "s", 0.095),
        ):
            vals = [float(r[field]) for r in subset if r[field]]
            if vals:
                tiny.append(
                    {
                        "condition": c,
                        "backend": b,
                        "metric": field,
                        "blocks": [int(r["block"]) for r in subset if r[field]],
                        "trial_ids": [r["trial_id"] for r in subset if r[field]],
                        "block_p50_s": vals,
                    }
                )
                ax.scatter(
                    [i + off + (j - 1) * 0.036 for j in range(3)],
                    vals,
                    color=color,
                    marker=marker,
                    alpha=0.45,
                    s=22,
                )
                ax.scatter(i + off, median(vals), color=color, marker=marker, s=48)
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.15)
    ax.set(
        xticks=range(5),
        xticklabels=[label for _, _, label in designs],
        xlim=(-0.5, 4.5),
        ylabel="Within-session median latency (s)",
        title="C   Paced Spotiflow inference and concurrent TIFF previews",
    )
    ax.legend(
        handles=[
            Line2D([0], [0], c=RUST, marker="o", ls="", label="Inference"),
            Line2D([0], [0], c=BLUE, marker="s", ls="", label="Preview"),
        ],
        frameon=False,
        ncols=2,
        fontsize=8,
    )
    return fig, {
        "primary": ratio_values,
        "short_paced": tiny,
        "sign_interval_coverage": 1 - 2 / 2**8,
    }


FUNCTIONS = {1: spot, 2: precision, 3: hardware, 4: mission, 5: deployment, 6: performance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=int, choices=FUNCTIONS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads((HERE / "inputs.json").read_bytes())
    for name, stamp in inventory.items():
        check(
            hashlib.sha256((DATA / name).read_bytes()).hexdigest() == stamp,
            "Changed figure data: " + name,
        )
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.out / f"figure-{args.figure}"
    check(
        not any(base.with_suffix(s).exists() for s in (".png", ".pdf", ".json")),
        "Choose a new destination for this figure",
    )
    fig, values = FUNCTIONS[args.figure]()
    fig.savefig(
        base.with_suffix(".pdf"),
        metadata={
            "Creator": "Radiation Edge AI reader",
            "Producer": "Matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(
        base.with_suffix(".png"), dpi=220, metadata={"Software": "Radiation Edge AI reader"}
    )
    plt.close(fig)
    with base.with_suffix(".json").open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(values, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"Figure {args.figure} generated and numerical inputs verified")


if __name__ == "__main__":
    main()
