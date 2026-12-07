"""Plot a D1 native robustness receipt without importing the simulator."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


INK, MUTED, GRID = "#182d3b", "#536879", "#dce7ed"
FILLS = ("#137d72", "#3b61a1", "#b44e29")
PHYSICS_LABELS = {
    "nominal": "Nominal",
    "mass_-15pct": "Mass −15%",
    "mass_+15pct": "Mass +15%",
    "friction_0.45": "Friction 0.45",
    "friction_1.20": "Friction 1.20",
    "torque_0.85": "Torque ×0.85",
}


def bars(axis, cases, labels, title, color):
    rows = range(len(cases))
    axis.barh(rows, [1.] * len(cases), height=.64, color="#edf3f6")
    rates = [case["summary"]["pass_rate"] for case in cases]
    axis.barh(rows, rates, height=.64, color=color)
    for y, case, rate in zip(rows, cases, rates):
        stats = case["summary"]
        axis.text(.04, y, f"{stats['passes']}/{stats['total']}", va="center",
                  color="white" if rate >= .23 else INK, fontweight="bold", fontsize=11)
        axis.text(1.06, y, f"{stats['nonwheel_contact_steps']:,}", va="center", color=INK, fontsize=10)
    axis.text(1.06, -.72, "Non-wheel\nsteps", va="bottom", color=MUTED, fontsize=9, linespacing=1.05)
    axis.set(yticks=list(rows), yticklabels=labels, xlim=(0., 1.27), ylim=(len(cases) - .35, -1.02))
    axis.set_xticks([0., .5, 1.], ["0%", "50%", "100%"])
    axis.set_title(title, loc="left", fontweight="bold", fontsize=15, pad=18)
    axis.set_xlabel("Course pass rate", loc="left")
    axis.grid(axis="x", color=GRID, zorder=0)
    axis.set_axisbelow(True)


def degradation(axis, cases, level, title, color):
    x = [level(case["parameters"]) for case in cases]
    stats = [case["summary"] for case in cases]
    axis.plot(x, [row["pass_rate"] for row in stats], marker="o", color=color, linewidth=2.1, markersize=6)
    for position, row in zip(x, stats):
        axis.annotate(f"{row['passes']}/{row['total']}", (position, row["pass_rate"]), xytext=(0, 6),
                      textcoords="offset points", ha="center", color=color, fontsize=9, fontweight="bold")
    axis.set_xticks(x, [f"{v:g}\n{row['nonwheel_contact_steps']:,}" for v, row in zip(x, stats)])
    axis.set_yticks([0., .5, 1.], ["0%", "50%", "100%"])
    axis.set_ylim(-.06, 1.20)
    axis.margins(x=.12)
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=6)
    axis.grid(axis="y", color=GRID)
    axis.set_axisbelow(True)


def plot(source, output):
    receipt = json.loads(source.read_text())
    if receipt["status"] != "COMPLETE":
        raise ValueError("Plots require a complete robustness receipt")
    if output.exists():
        raise FileExistsError(output)
    results = receipt["results"]
    physics, push = results["T2"]["physics"], results["T3"]["push"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    figure = plt.figure(figsize=(17.5, 7.0), facecolor="white")
    grid = figure.add_gridspec(1, 3, width_ratios=(1., 1., 1.25), left=.105, right=.969, bottom=.14, top=.76, wspace=.43)
    figure.text(.056, .94, "D1 r4  /  Native robustness", fontsize=26, fontweight="bold")
    duration_ms = receipt["injection"]["push_duration_s"] * 1000
    figure.text(.056, .873, f"{receipt['trials']} trials   ·   seed {receipt['seed']}   ·   native MuJoCo "
                f"{receipt['runtime']['mujoco_version']}   ·   {duration_ms:g} ms push pulses", color=MUTED, fontsize=13)

    physics_labels = [PHYSICS_LABELS[case["parameters"]["name"]] for case in physics]
    push_labels = []
    for case in push:
        x, y, _ = case["parameters"]["force_n"]
        direction, value = ("Lateral", y) if y else ("Longitudinal", x)
        push_labels.append(f"{direction} {value:+g} N".replace("-", "−"))
    left, middle = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    bars(left, physics, physics_labels, "T2  Physical variation", FILLS[0])
    bars(middle, push, push_labels, "T3  Push recovery", FILLS[1])
    right = grid[0, 2].subgridspec(3, 1, hspace=1.13)
    axes = [figure.add_subplot(right[i, 0]) for i in range(3)]
    figure.text(axes[0].get_position().x0, .804, "T4  LiDAR degradation", fontweight="bold", fontsize=15)
    sweeps = (("latency", lambda p: p["total_delay_ms"], "Capture-to-fusion latency (ms)"),
              ("occlusion", lambda p: p["occlusion_fraction"] * 100, "Requested field-of-view mask (%)"),
              ("noise", lambda p: p["range_sigma_m"] * 1000, "Range noise σ (mm)"))
    for axis, (name, level, title), color in zip(axes, sweeps, FILLS):
        degradation(axis, results["T4"][name], level, title, color)
    for axis in (left, middle, *axes):
        axis.tick_params(length=0, pad=6)
    figure.text(.056, .054, "PASS = original course and safety rubric.  Numbers under the T4 levels show non-wheel contact steps.",
                color=MUTED, fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    plot(options.receipt, options.output)
