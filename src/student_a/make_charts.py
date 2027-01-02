"""
MAKE CHARTS - evaluates every method found in outputs/predictions/ and draws
presentation-ready charts for the report and the slides.

Run (from the root of the repository):
    python -m src.student_a.make_charts

Methods evaluated (only those whose file exists):
    random, uplift_model, normal_qwen2.5-3b, normal_qwen2.5-7b

Output:
    outputs/evaluation/summary_all_methods.csv   (updated, with the AI rows)
    outputs/evaluation/figures/*.png             (6 charts, 300 dpi)

Every chart title states the finding, computed from the results.
"""
import ast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.shared.paths import TEST_SET, PREDICTIONS_DIR, EVALUATION_DIR, GROUND_TRUTH_DIR
from src.student_a.customer_segments import add_segments
from src.student_a.evaluation import (evaluate, evaluate_random, predicted_group_effects,
                                      real_group_effects, REAL_EMAIL)

FIG_DIR = EVALUATION_DIR / "figures"

# One name and one fixed colour per method: the colour follows the method in every chart
METHODS = {
    "random":            {"name": "Random choice",    "color": "#a8a8a8"},
    "uplift_model":      {"name": "Uplift model",     "color": "#257de0"},
    "normal_qwen2.5-3b": {"name": "AI customers 3B",  "color": "#f47230"},
    "normal_qwen2.5-7b": {"name": "AI customers 7B",  "color": "#00b894"},
}
MENS, WOMENS = "#257de0", "#f47230"
INK, QUIET, GRID, REAL = "#191919", "#666666", "#e8e8e8", "#3d3d3d"
SOURCE = "Source: Kevin Hillstrom MineThatData e-mail A/B test (2008)"

plt.rcParams.update({"text.usetex": False, "text.parse_math": False, "font.size": 10, "axes.edgecolor": QUIET, "xtick.color": QUIET,
                     "ytick.color": QUIET, "axes.labelcolor": QUIET})


# ---------------------------------------------------------------------
# Shared layout: headline (the finding), subtitle (what is measured), source line
# ---------------------------------------------------------------------
def new_figure(width, height, headline, subtitle, source):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(top=0.80, bottom=0.16)
    fig.text(0.02, 0.955, headline, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.885, subtitle, fontsize=10, color=QUIET, va="top")
    fig.text(0.02, 0.02, source, fontsize=8, color=QUIET, va="bottom")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("  saved: outputs/evaluation/figures/" + name)


def names(methods):
    names_ = [METHODS[m]["name"] for m in methods]
    return names_[0] if len(names_) == 1 else ", ".join(names_[:-1]) + " and " + names_[-1]


# ---------------------------------------------------------------------
# Chart 1 - ground truth: which e-mail really brings more spending, per segment
# ---------------------------------------------------------------------
def chart_ground_truth():
    groups = [("bought", "WHAT THEY BOUGHT"), ("last_purchase", "LAST PURCHASE"),
              ("spent", "SPENT LAST YEAR")]
    rows, y, ypos, headers = [], 0, [], []
    for seg, header in groups:
        t = pd.read_csv(GROUND_TRUTH_DIR / f"Truth_Table_{seg}.csv")
        headers.append((y, header))
        y += 0.9
        for _, r in t.iterrows():
            rows.append({"label": str(r["group"]), "mens": r["mens_uplift"], "womens": r["womens_uplift"],
                         "mens_ci": ast.literal_eval(r["mens_interval"]),
                         "womens_ci": ast.literal_eval(r["womens_interval"])})
            ypos.append(y)
            y += 1
        y += 0.4
    df = pd.DataFrame(rows)
    df["y"] = ypos
    mens_wins = int((df["mens"] > df["womens"]).sum())

    fig, ax = new_figure(8.5, 7.2,
                         f"The men's e-mail brings more extra spending in {mens_wins} of {len(df)} segments",
                         "Extra spend per customer compared with no e-mail, real 2008 results (bar = average, line = 95% range)",
                         SOURCE + ", all 64,000 customers")
    h = 0.36
    for col, ci, color, label, shift in [("mens", "mens_ci", MENS, "Men's e-mail", -h / 2),
                                          ("womens", "womens_ci", WOMENS, "Women's e-mail", h / 2)]:
        ax.barh(df["y"] + shift, df[col], height=h, color=color, label=label, edgecolor="white", linewidth=1)
        for _, r in df.iterrows():
            lo, hi = r[ci]
            ax.plot([lo, hi], [r["y"] + shift] * 2, color=INK, linewidth=0.8, alpha=0.55)
            ax.text(max(hi, r[col]) + 0.05, r["y"] + shift, f"${r[col]:.2f}", va="center", fontsize=8.5,
                    color=INK)
    for yh, header in headers:
        ax.text(-1.05, yh + 0.1, header, fontsize=8.5, fontweight="bold", color=QUIET, va="center")
    ax.axvline(0, color=QUIET, linewidth=1)
    ax.set_yticks(df["y"])
    ax.set_yticklabels(df["label"], fontsize=10, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 4.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"-${-v:.0f}" if v < 0 else f"${v:.0f}"))
    ax.grid(axis="x", color=GRID)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    save(fig, "1_ground_truth_which_email_works.png")


# ---------------------------------------------------------------------
# Chart 2 - how often each method picks the right e-mail
# ---------------------------------------------------------------------
def chart_right_email(summary):
    df = summary.reset_index(drop=True)
    best = df["best_email_right"].max()
    winners = df.loc[np.isclose(df["best_email_right"], best), "method"].tolist()
    rand = df.loc[df["method"] == "random", "best_email_right"].iloc[0]
    who = names(winners) + " picks" if len(winners) == 1 else f"{len(winners)} methods pick"
    fig, ax = new_figure(8.5, 0.7 * len(df) + 2.4,
                         f"{who} the right e-mail in {best * 100:.0f}% of segments, vs {rand * 100:.0f}% for random",
                         "Share of segments where the method's best e-mail is the real best e-mail (line = 95% range)",
                         SOURCE + ", 19,200 test customers")
    y = np.arange(len(df))
    for i, r in df.iterrows():
        color = METHODS[r["method"]]["color"]
        ax.barh(i, r["best_email_right"] * 100, height=0.55, color=color)
        ax.plot([r["best_email_right_low"] * 100, r["best_email_right_high"] * 100], [i, i],
                color=INK, linewidth=0.9, alpha=0.55)
        ax.text(2, i, f"{r['best_email_right'] * 100:.0f}%", va="center", fontsize=11, fontweight="bold",
                color="white")
    ax.axvline(50, color=INK, linewidth=1, linestyle="--")
    ax.set_ylim(len(df) - 0.5, -1.0)
    ax.text(50.8, -0.72, "coin flip (50%)", fontsize=8.5, color=QUIET, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([METHODS[m]["name"] for m in df["method"]], fontsize=10.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.grid(axis="x", color=GRID)
    ax.spines["left"].set_visible(False)
    save(fig, "2_right_email_per_segment.png")


# ---------------------------------------------------------------------
# Chart 3 - money: real extra spend when each method chooses who to e-mail
# ---------------------------------------------------------------------
def chart_money(summary):
    df = summary.reset_index(drop=True)
    top = df.loc[df["policy_value"].idxmax()]
    others = df[df["method"] != top["method"]]
    clear_win = bool((top["policy_value_low"] > others["policy_value_high"]).all())
    headline = (f"{METHODS[top['method']]['name']} brings the most extra spend" if clear_win else
                "On money, no method is clearly ahead: the 95% ranges overlap")
    fig, ax = new_figure(8.5, 0.7 * len(df) + 2.4, headline,
                         "Extra spend per customer e-mailed when the method picks the top 30% "
                         "(line = 95% range)",
                         SOURCE + ", 19,200 test customers. Buyers are rare (about 1%), so the ranges are wide.")
    y = np.arange(len(df))
    for i, r in df.iterrows():
        color = METHODS[r["method"]]["color"]
        ax.barh(i, r["policy_value"], height=0.55, color=color)
        ax.plot([r["policy_value_low"], r["policy_value_high"]], [i, i], color=INK, linewidth=0.9, alpha=0.55)
        ax.text(max(r["policy_value_high"], r["policy_value"]) + 0.04, i,
                f"${r['policy_value']:.2f} per customer  (about ${r['policy_value'] * 10000:,.0f} per 10,000 e-mails)",
                va="center", fontsize=9, color=INK)
    ax.axvline(0, color=QUIET, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([METHODS[m]["name"] for m in df["method"]], fontsize=10.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    right = df["policy_value_high"].max()
    ax.set_xlim(min(0, df["policy_value_low"].min()) - 0.1, right + 2.6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"-${-v:.1f}" if v < 0 else f"${v:.1f}"))
    ax.grid(axis="x", color=GRID)
    ax.spines["left"].set_visible(False)
    save(fig, "3_money_extra_spend.png")


# ---------------------------------------------------------------------
# Chart 4 - calibration: predicted share of buyers vs reality
# ---------------------------------------------------------------------
def buy_rates(test, preds):
    real = test.assign(email=test["email"].map(REAL_EMAIL)).groupby("email")["conversion"].mean().mean()
    predicted = {m: p.groupby("email")["p_buy"].mean().mean() for m, p in preds.items()}
    return real, predicted


def chart_calibration(test, preds):
    real, predicted = buy_rates(test, preds)
    ai = {m: v for m, v in predicted.items() if m.startswith("normal_")}
    if ai:
        worst = max(ai, key=ai.get)
        headline = (f"The AI customers predict up to {ai[worst] / real:.0f} times more buyers than reality"
                    if ai[worst] / real >= 2 else "The AI customers predict about the right share of buyers")
    else:
        headline = "The uplift model predicts the right share of buyers"
    labels = ["Reality (2008)"] + [METHODS[m]["name"] for m in predicted]
    values = [real * 100] + [v * 100 for v in predicted.values()]
    colors = [REAL] + [METHODS[m]["color"] for m in predicted]

    fig, ax = new_figure(8.5, 0.7 * len(labels) + 2.4, headline,
                         "Predicted share of customers who buy, average of the 3 e-mail groups",
                         SOURCE + ", 19,200 test customers")
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.55, color=colors)
    for i, v in enumerate(values):
        note = "" if i == 0 else f"   x{v / values[0]:.1f} reality"
        ax.text(v + max(values) * 0.01, i, f"{v:.1f}%{note}", va="center", fontsize=9.5, color=INK,
                fontweight="bold" if i == 0 else "normal")
    ax.axvline(values[0], color=REAL, linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.35)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.grid(axis="x", color=GRID)
    ax.spines["left"].set_visible(False)
    save(fig, "4_predicted_vs_real_buyers.png")


# ---------------------------------------------------------------------
# Chart 5 - does each method rank the segments like reality? (one panel per method)
# ---------------------------------------------------------------------
def chart_effects(test, preds, summary):
    methods = [m for m in preds]
    real = real_group_effects(test)
    corr = summary.set_index("method")["correlation"]
    fig, axes = plt.subplots(1, len(methods), figsize=(3.3 * len(methods) + 0.6, 4.2))
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(top=0.72, bottom=0.2, wspace=0.35)
    best = corr.loc[methods].idxmax()
    spread = corr.loc[methods].max() - corr.loc[methods].min()
    headline = ("All methods rank customer segments about equally well" if spread < 0.1 else
                f"{METHODS[best]['name']} follows reality best when ranking customer segments")
    fig.text(0.02, 0.97, headline,
             fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.9, "Each dot = one segment and one e-mail. Effect on buying, in points of %. "
             "A rising cloud = good ranking.", fontsize=10, color=QUIET, va="top")
    fig.text(0.02, 0.02, SOURCE + ", 19,200 test customers", fontsize=8, color=QUIET)
    for ax, m in zip(axes, methods):
        table = predicted_group_effects(test, preds[m]).merge(real, on=["segment", "group"])
        xr = np.concatenate([table["real_mens"], table["real_womens"]]) * 100
        yp = np.concatenate([table["pred_mens"], table["pred_womens"]]) * 100
        ax.scatter(xr, yp, s=42, color=METHODS[m]["color"], edgecolor="white", linewidth=1.2, zorder=3)
        ax.axhline(0, color=GRID, linewidth=1)
        ax.axvline(0, color=GRID, linewidth=1)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.set_title(f"{METHODS[m]['name']}\nrank correlation {corr[m]:.2f}", loc="left", fontsize=10.5,
                     color=INK)
        ax.set_xlabel("Real effect", fontsize=9)
    axes[0].set_ylabel("Predicted effect", fontsize=9)
    save(fig, "5_segment_ranking_vs_reality.png")


# ---------------------------------------------------------------------
# Chart 6 - scorecard: all methods, all key numbers, one page
# ---------------------------------------------------------------------
def chart_scorecard(summary, test, preds):
    real, predicted = buy_rates(test, preds)
    df = summary.set_index("method")
    rows = list(df.index)
    cols = [("Right e-mail\nper segment", lambda m: df.loc[m, "best_email_right"], lambda v: f"{v * 100:.0f}%", max),
            ("Extra $ per\ncustomer e-mailed", lambda m: df.loc[m, "policy_value"], lambda v: f"${v:.2f}", max),
            ("Predicted share\nof buyers", lambda m: predicted.get(m, np.nan), lambda v: "-" if np.isnan(v) else f"{v * 100:.1f}%",
             lambda vs: min(vs, key=lambda v: abs(v - real) if not np.isnan(v) else 9)),
            ("Ranks segments\nlike reality", lambda m: df.loc[m, "correlation"], lambda v: f"{v:.2f}", max)]

    fig = plt.figure(figsize=(9, 0.62 * len(rows) + 2.6))
    fig.text(0.02, 0.95, "Scorecard: can AI customers replace a real A/B test?", fontsize=14,
             fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.87, f"Best value per column in bold. Real share of buyers: {real * 100:.1f}%.",
             fontsize=10, color=QUIET, va="top")
    fig.text(0.02, 0.02, SOURCE + ", 19,200 test customers. Money ranges overlap: see chart 3.",
             fontsize=8, color=QUIET)
    x0, colw, top_y, rowh = 0.30, 0.175, 0.74, 0.6 / (len(rows) + 1)
    for j, (title, _, _, _) in enumerate(cols):
        fig.text(x0 + j * colw + colw / 2, top_y, title, ha="center", va="center", fontsize=9.5,
                 fontweight="bold", color=QUIET)
    for i, m in enumerate(rows):
        yy = top_y - (i + 1) * rowh
        if i % 2 == 0:
            fig.patches.append(plt.Rectangle((0.02, yy - rowh / 2), 0.96, rowh, transform=fig.transFigure,
                                             color="#f5f5f5", zorder=0))
        fig.patches.append(plt.Rectangle((0.03, yy - 0.012), 0.012, 0.024, transform=fig.transFigure,
                                         color=METHODS[m]["color"]))
        fig.text(0.055, yy, METHODS[m]["name"], va="center", fontsize=10.5, color=INK)
        for j, (_, get, fmt, pick) in enumerate(cols):
            values = [get(r) for r in rows]
            valid = [v for v in values if not np.isnan(v)]
            v = get(m)
            is_best = (not np.isnan(v)) and valid and np.isclose(v, pick(valid))
            fig.text(x0 + j * colw + colw / 2, yy, fmt(v), ha="center", va="center", fontsize=11,
                     color=INK, fontweight="bold" if is_best else "normal")
    save(fig, "6_scorecard.png")


# ---------------------------------------------------------------------
if __name__ == "__main__":
    test = add_segments(pd.read_csv(TEST_SET))

    preds = {}
    for m in METHODS:
        if m == "random":
            continue
        file = PREDICTIONS_DIR / f"{m}_predictions.csv"
        if file.exists():
            preds[m] = pd.read_csv(file)
        else:
            print("  not found, skipped:", file.name)

    print("Evaluating every method (takes about a minute)...")
    results = [evaluate_random(test)] + [evaluate(m, test, p) for m, p in preds.items()]
    summary = pd.DataFrame(results)
    summary.to_csv(EVALUATION_DIR / "summary_all_methods.csv", index=False)

    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    print(summary[["method", "correlation", "same_sign", "best_email_right",
                   "policy_value", "policy_value_low", "policy_value_high"]].round(2).to_string(index=False))

    print("\nDrawing the charts...")
    chart_ground_truth()
    chart_right_email(summary)
    chart_money(summary)
    chart_calibration(test, preds)
    chart_effects(test, preds, summary)
    chart_scorecard(summary, test, preds)
    print("\nDone.")