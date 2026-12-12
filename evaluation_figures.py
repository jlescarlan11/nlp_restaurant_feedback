"""Draw the evaluation figures for the notebook and the poster.

Importing this module applies its Matplotlib style to the session.
"""

from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as Outline

from evaluate_mams import BASELINE, SCORE_NAMES, SENTIMENTS, SYSTEM_NAMES
from parse_semeval import MAMS_ASPECTS


FIGURE_DIR = Path("poster/figures")
# Maroon and blue pass the colorblind-safety checks as a pair. Gray marks the baseline and correct results.
ACCENT, SECOND, MUTED, PALE = "#a3262a", "#257de0", "#8a8a8a", "#dcdcdc"
INK, SOFT_INK, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SHARE_COLORS = LinearSegmentedColormap.from_list("share", [SURFACE, "#f3d9d9", "#d98a8b", ACCENT, "#7b1113"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": SOFT_INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "xtick.color": SOFT_INK,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "figure.dpi": 110,
    "savefig.dpi": 220,
    "pdf.fonttype": 42,
})


def save_figure(figure, name):
    """Save a figure as a PDF for the poster. Leaving out the creation date keeps reruns identical."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / f"{name}.pdf", metadata={"CreationDate": None})


def save_results_table(report):
    """Write the test scores as a LaTeX table that the poster includes."""
    selected = report["selected_variant"]
    systems = (BASELINE, report["other_variant"], selected)
    names = {BASELINE: "Baseline", "unigram": "Unigrams", "unigram_bigram": "Uni+bigrams"}
    lines = [
        "% Written by results_and_evaluation.ipynb. Rerun the notebook to update this file.",
        r"\begin{tabular}{l c c c c}",
        r"  \toprule",
        r"  \textbf{Test score} & " + " & ".join(rf"\textbf{{{names[system]}}}" for system in systems)
        + r" & \textbf{95\% interval} \\",
        r"  \midrule",
    ]
    for score, name in SCORE_NAMES.items():
        if score == "exact_match":
            continue  # The poster table keeps to the scores named in the proposal.
        values = " & ".join(f"{report['systems'][system]['scores'][score]:.3f}" for system in systems)
        low, high = report["systems"][selected]["intervals"][score]
        lines.append(rf"  {name} & {values} & {low:.3f}--{high:.3f} \\")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    (FIGURE_DIR.parent / "results_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def data_units(axes, points):
    """Convert a length in points to x and y data units. Call after the axes limits and position are final."""
    position, figure = axes.get_position(), axes.figure
    x_low, x_high = axes.get_xlim()
    y_low, y_high = axes.get_ylim()
    return (
        points / 72 / (position.width * figure.get_figwidth()) * abs(x_high - x_low),
        points / 72 / (position.height * figure.get_figheight()) * abs(y_high - y_low),
    )


def rounded_box(axes, left, right, bottom, top, color, corners="right", radius=3):
    """Fill a box with rounded right corners, or with all corners rounded. The radius is in points."""
    x_radius, y_radius = data_units(axes, radius)
    x_radius = min(x_radius, (right - left) / (2 if corners == "all" else 1))
    y_radius = min(y_radius, (top - bottom) / 2)
    points = [
        (left, bottom), (right - x_radius, bottom), (right, bottom), (right, bottom + y_radius),
        (right, top - y_radius), (right, top), (right - x_radius, top), (left, top), (left, bottom),
    ]
    move, line, curve, close = Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CLOSEPOLY
    codes = [move, line, curve, curve, line, curve, curve, line, close]
    if corners == "all":
        points[-2:] = [
            (left + x_radius, top), (left, top), (left, top - y_radius),
            (left, bottom + y_radius), (left, bottom), (left + x_radius, bottom), (left + x_radius, bottom),
        ]
        points[0] = (left + x_radius, bottom)
        codes[-2:] = [line, curve, curve, line, curve, curve, close]
    axes.add_patch(PathPatch(Outline(points, codes), facecolor=color, edgecolor="none", zorder=2))


def score_axis(axes, left=0):
    """Format a horizontal 0-to-1 score axis with a light grid. A negative `left` leaves room for markers at 0."""
    axes.set_xlim(left, 1)
    axes.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    axes.grid(axis="x")
    axes.set_axisbelow(True)


def dot(axes, x, y, color):
    """Draw a marker with a ring in the surface color so it stays readable on top of lines."""
    axes.plot(x, y, "o", color=color, markersize=7.5, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)


def legend_dots(colors, selected):
    """Build legend entries for the systems in `colors`, marking the selected model."""
    return [
        Line2D([], [], marker="o", linestyle="none", color=color, markersize=6.5,
               label=SYSTEM_NAMES[system] + (" (selected)" if system == selected else ""))
        for system, color in colors.items()
    ]


def plot_scores(report):
    """Plot every summary score with its 95% bootstrap interval for the baseline and both models."""
    selected, other = report["selected_variant"], report["other_variant"]
    colors = {BASELINE: MUTED, other: SECOND, selected: ACCENT}
    offsets = {BASELINE: 0.25, other: 0, selected: -0.25}
    names = list(SCORE_NAMES)
    figure, axes = plt.subplots(figsize=(7.2, 4.1))
    figure.subplots_adjust(left=0.235, right=0.9, top=0.89, bottom=0.11)
    score_axis(axes, left=-0.02)
    axes.set_ylim(-0.6, len(names) - 0.4)
    for row, name in enumerate(reversed(names)):
        if row % 2:
            axes.axhspan(row - 0.5, row + 0.5, color="#f7f7f7", zorder=0)
        for system, color in colors.items():
            low, high = report["systems"][system]["intervals"][name]
            y = row + offsets[system]
            axes.plot([low, high], [y, y], color=color, linewidth=1.5, solid_capstyle="round", zorder=3)
            dot(axes, report["systems"][system]["scores"][name], y, color)
        axes.text(1.03, row, f"{report['systems'][selected]['scores'][name]:.3f}", va="center", ha="left",
                  transform=axes.get_yaxis_transform())
    axes.set_yticks(range(len(names)), [SCORE_NAMES[name] for name in reversed(names)])
    axes.set_xlabel("Score on the test split, with 95% bootstrap interval")
    axes.text(1.03, len(names) - 0.4, "Selected", va="bottom", ha="left", color=SOFT_INK, fontsize=8.5,
              transform=axes.get_yaxis_transform())
    figure.legend(handles=legend_dots(colors, selected), loc="upper left", bbox_to_anchor=(0.225, 1), ncols=3,
                  handletextpad=0.2, columnspacing=1.4)
    return figure


def plot_aspects(report, sentiment_accuracy):
    """Plot aspect detection F1 and sentiment accuracy for each aspect, ordered by annotated pairs.

    `sentiment_accuracy` maps the baseline and the selected model to `sentiment_accuracy_by_aspect` results.
    The number after each aspect is its count of annotated pairs.
    """
    selected = report["selected_variant"]
    scores = report["systems"][selected]["aspects"]
    aspects = sorted(MAMS_ASPECTS, key=lambda aspect: scores[aspect]["expected"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    figure.subplots_adjust(left=0.2, right=0.96, top=0.76, bottom=0.165, wspace=0.16)
    for axes in (left, right):
        score_axis(axes)
        axes.set_ylim(-0.6, len(aspects) - 0.4)
    left.set_yticks(range(len(aspects)), [f"{aspect}  ({scores[aspect]['expected']})" for aspect in aspects])
    for row, aspect in enumerate(aspects):
        value = scores[aspect]["f1"]
        rounded_box(left, 0, value, row - 0.26, row + 0.26, ACCENT)
        left.annotate(f"{value:.2f}", (value, row), xytext=(4, 0), textcoords="offset points", va="center")
        baseline = sentiment_accuracy[BASELINE][aspect]["accuracy"]
        model = sentiment_accuracy[selected][aspect]["accuracy"]
        right.plot([baseline, model], [row, row], color=AXIS, linewidth=1.5, zorder=3)
        dot(right, baseline, row, MUTED)
        dot(right, model, row, ACCENT)
        right.annotate(f"{model:.2f}", (max(model, baseline), row), xytext=(7, 0), textcoords="offset points", va="center")
    left.set_title("Aspect detection F1")
    right.set_title("Sentiment accuracy on annotated aspects")
    left.set_xlabel("F1 on the test split")
    right.set_xlabel("Accuracy on the test split")
    figure.legend(handles=legend_dots({BASELINE: MUTED, selected: ACCENT}, selected), loc="upper right",
                  bbox_to_anchor=(0.97, 1), ncols=2, handletextpad=0.2, columnspacing=1.4)
    return figure


def plot_confusion(report, system=None):
    """Plot annotated against predicted sentiment for the annotated aspects. Shade shows the share of each row."""
    system = system or report["selected_variant"]
    confusion = report["systems"][system]["sentiment_confusion"]
    figure, axes = plt.subplots(figsize=(3.9, 3.1))
    figure.subplots_adjust(left=0.3, right=0.97, top=0.8, bottom=0.05)
    shares = [[count / sum(row) if sum(row) else 0 for count in row] for row in confusion]
    axes.pcolormesh(shares, cmap=SHARE_COLORS, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=2)
    for row, counts in enumerate(confusion):
        for column, count in enumerate(counts):
            color = SURFACE if shares[row][column] > 0.45 else INK
            axes.text(column + 0.5, row + 0.42, f"{count}", ha="center", va="center", color=color, fontsize=12,
                      fontweight="bold")
            axes.text(column + 0.5, row + 0.68, f"{shares[row][column]:.0%}", ha="center", va="center", color=color,
                      fontsize=8.5)
    axes.invert_yaxis()
    axes.xaxis.tick_top()
    axes.xaxis.set_label_position("top")
    axes.set_xticks([0.5, 1.5, 2.5], SENTIMENTS)
    axes.set_yticks([0.5, 1.5, 2.5], [f"{sentiment}  ({sum(row)})" for sentiment, row in zip(SENTIMENTS, confusion)])
    axes.tick_params(axis="x", colors=INK)
    axes.set_xlabel("Predicted sentiment", labelpad=8)
    axes.set_ylabel("Annotated sentiment (pairs)", labelpad=8)
    axes.spines["bottom"].set_visible(False)
    return figure


def plot_outcomes(outcomes):
    """Plot what happened to the annotated pairs as one segmented bar: correct, wrong sentiment, or missed."""
    parts = [
        ("Correct pair", outcomes["correct"], PALE, INK),
        ("Right aspect, wrong sentiment", outcomes["wrong_sentiment"], ACCENT, SURFACE),
        ("Aspect missed", outcomes["missed"], SECOND, SURFACE),
    ]
    total = sum(count for _, count, _, _ in parts)
    figure, axes = plt.subplots(figsize=(7.2, 1.05))
    figure.subplots_adjust(left=0.01, right=0.99, top=0.58, bottom=0.18)
    axes.set_xlim(0, total)
    axes.set_ylim(0, 1)
    axes.axis("off")
    gap, _ = data_units(axes, 1.5)
    pad, _ = data_units(axes, 7)
    start = 0
    for _, count, color, ink in parts:
        rounded_box(axes, start + gap / 2, start + count - gap / 2, 0, 1, color, corners="all")
        axes.text(start + pad, 0.5, f"{count / total:.0%}", va="center", ha="left", color=ink, fontsize=10,
                  fontweight="bold")
        start += count
    figure.legend(handles=[Patch(facecolor=color, label=f"{name} ({count})") for name, count, color, _ in parts],
                  loc="upper left", bbox_to_anchor=(0, 1.02), ncols=3, handlelength=0.9, handleheight=0.9,
                  handletextpad=0.5, columnspacing=1.6)
    return figure


PIPELINE_STEPS = (
    ("Load and audit", "MAMS-ACSA XML splits", "IDs, labels, duplicates"),
    ("Prepare text", "Unicode, spacing, lowercase", "can't becomes can not"),
    ("TF-IDF features", "unigrams, or unigrams", "plus bigrams"),
    ("Detect aspects", "8 logistic regressions", "probability of 0.5 or more"),
    ("Classify sentiment", "one 3-class logistic", "regression per aspect"),
    ("Select and refit", "validation pair micro-F1,", "then train + validation"),
    ("Test once", "baseline, bootstrap", "intervals, error analysis"),
    ("Demo app", "pairs, confidence, and", "the words behind them"),
)


def plot_pipeline(steps=PIPELINE_STEPS, columns=4):
    """Draw the project pipeline as numbered boxes in rows, read left to right and top to bottom."""
    width, height, gap, row_gap = 1.56, 0.8, 0.3, 0.42
    rows = -(-len(steps) // columns)
    figure, axes = plt.subplots(figsize=(7.2, rows * height + (rows - 1) * row_gap + 0.1))
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    axes.set_xlim(0, 7.2)
    axes.set_ylim(0, rows * height + (rows - 1) * row_gap + 0.1)
    axes.axis("off")
    margin = (7.2 - columns * width - (columns - 1) * gap) / 2
    arrow = {"arrowstyle": "-|>", "color": ACCENT, "linewidth": 1.3, "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0}
    for index, (title, *details) in enumerate(steps):
        row, column = divmod(index, columns)
        left = margin + column * (width + gap)
        top = 0.05 + (rows - row) * height + (rows - 1 - row) * row_gap
        rounded_box(axes, left, left + width, top - height, top, "#f6ecec", corners="all", radius=5)
        axes.plot(left + 0.17, top - 0.19, "o", color=ACCENT, markersize=11, zorder=3)
        axes.text(left + 0.17, top - 0.195, str(index + 1), color=SURFACE, fontsize=7.5, fontweight="bold",
                  ha="center", va="center", zorder=4)
        axes.text(left + 0.34, top - 0.19, title, fontsize=9, fontweight="bold", va="center")
        for line, detail in enumerate(details):
            axes.text(left + 0.1, top - 0.45 - 0.17 * line, detail, fontsize=7.8, color="#3d3d3d", va="center")
        if index + 1 == len(steps):
            continue
        if column + 1 < columns:
            axes.annotate("", (left + width + gap - 0.03, top - height / 2), (left + width + 0.03, top - height / 2),
                          arrowprops=arrow)
        else:
            middle, lane = left + width / 2, top - height - row_gap / 2
            axes.plot([middle, middle, margin + width / 2], [top - height - 0.03, lane, lane], color=ACCENT,
                      linewidth=1.3, solid_joinstyle="round")
            axes.annotate("", (margin + width / 2, top - height - row_gap + 0.03), (margin + width / 2, lane),
                          arrowprops=arrow)
    return figure


if __name__ == "__main__":
    save_figure(plot_pipeline(), "pipeline")
    print(f"Pipeline diagram saved to {FIGURE_DIR / 'pipeline.pdf'}.")
