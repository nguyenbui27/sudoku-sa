# plot_graphs.py
# reads the CSV files produced by sudoku_sa and makes the two graphs
# run: python3 plot_graphs.py

import csv
import os
import sys
from collections import defaultdict

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-sudoku-sa")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 12, "figure.dpi": 120})

colors = {
    "greedy":   "#d62728",
    "uniform":  "#9467bd",
    "weighted": "#8c564b",
    "restart":  "#e377c2",
    "reanneal": "#17becf",
    "hybrid":   "#bcbd22",
}


def read_rows(csv_file):
    with open(csv_file) as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ["trial", "size", "n", "max_iter", "max_attempts",
                    "final_energy", "solved", "attempts", "iterations", "seconds"]:
            if key in row:
                row[key] = float(row[key])
    return rows


def plot_graph2(csv_file="graph2_data.csv"):
    greedy, uniform, weighted = [], [], []
    with open(csv_file) as f:
        for row in csv.DictReader(f):
            greedy.append(int(row["greedy"]))
            uniform.append(int(row["sa_uniform"]))
            weighted.append(int(row["sa_weighted"]))

    labels = ["Greedy", "SA\nUniform", "SA\nWeighted"]
    data = [greedy, uniform, weighted]
    means = [np.mean(d) for d in data]
    stds  = [np.std(d)  for d in data]
    clrs  = [colors["greedy"], colors["uniform"], colors["weighted"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, means, yerr=stds, color=clrs, alpha=0.82,
                  capsize=7, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Mean final energy $E$ (±1 s.d.)")
    ax.set_title(f"Final Energy: 16×16 Sudoku")
    ax.grid(True, axis="y", alpha=0.3)

    # label each bar with its mean value
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(stds) * 0.1 + 0.2,
                f"{m:.1f}", ha="center", va="bottom", fontsize=11)

    plt.tight_layout()
    out = "graph2_final_energy.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved -> {out}")


def plot_graph5(csv_file="graph5_data.csv"):
    reE, raE, hyE = [], [], []
    with open(csv_file) as f:
        for row in csv.DictReader(f):
            reE.append(int(row["restart_E"]))
            raE.append(int(row["reanneal_E"]))
            hyE.append(int(row["hybrid_E"]))

    n = len(reE)
    labels = ["Full\nRestart", "Re-\nAnnealing", "Hybrid"]
    clrs   = [colors["restart"], colors["reanneal"], colors["hybrid"]]
    all_E  = [reE, raE, hyE]

    solve_rates = [sum(1 for e in E if e == 0) / n * 100 for E in all_E]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, solve_rates, color=clrs,
                  alpha=0.82, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Solve rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"Success Rate by Recovery Strategy\n16×16 Sudoku")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, r in zip(bars, solve_rates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{r:.0f}%", ha="center", va="bottom", fontsize=11)

    plt.tight_layout()
    out = "graph5_recovery_strategies.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved -> {out}")


def summarize_final(csv_file, out_file):
    rows = read_rows(csv_file)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["proposal"], row["recovery"])].append(row)

    with open(out_file, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["proposal", "recovery", "trials", "solve_rate",
                    "mean_final_energy", "sd_final_energy",
                    "mean_attempts", "mean_iterations", "mean_seconds"])
        for (proposal, recovery), vals in sorted(groups.items()):
            E = np.array([v["final_energy"] for v in vals], dtype=float)
            solved = np.array([v["solved"] for v in vals], dtype=float)
            attempts = np.array([v["attempts"] for v in vals], dtype=float)
            iterations = np.array([v["iterations"] for v in vals], dtype=float)
            seconds = np.array([v["seconds"] for v in vals], dtype=float)
            w.writerow([proposal, recovery, len(vals), solved.mean(),
                        E.mean(), E.std(ddof=1) if len(E) > 1 else 0.0,
                        attempts.mean(), iterations.mean(), seconds.mean()])
    print(f"saved -> {out_file}")


def write_latex_table(summary_csv, out_file, caption):
    rows = []
    with open(summary_csv) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    with open(out_file, "w") as f:
        f.write("\\begin{table}[ht]\n\\centering\n")
        f.write("\\begin{tabular}{llrrrr}\n")
        f.write("\\toprule\n")
        f.write("Proposal & Recovery & Trials & Solve rate & Mean $E$ & Mean seconds\\\\\n")
        f.write("\\midrule\n")
        for row in rows:
            f.write(
                f"{row['proposal']} & {row['recovery']} & "
                f"{int(float(row['trials']))} & "
                f"{100 * float(row['solve_rate']):.1f}\\% & "
                f"{float(row['mean_final_energy']):.2f} & "
                f"{float(row['mean_seconds']):.3f}\\\\\n"
            )
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write(f"\\caption{{{caption}}}\n")
        f.write("\\end{table}\n")
    print(f"saved -> {out_file}")


def plot_final_comparison(csv_file="final_comparison_16.csv"):
    rows = read_rows(csv_file)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["proposal"], row["recovery"])].append(row)

    labels, solve_rates, mean_E, mean_seconds = [], [], [], []
    order = [("uniform", "none"), ("uniform", "restart"),
             ("uniform", "reanneal"), ("uniform", "hybrid"),
             ("weighted", "none"), ("weighted", "restart"),
             ("weighted", "reanneal"), ("weighted", "hybrid")]
    for key in order:
        vals = groups.get(key, [])
        if not vals:
            continue
        labels.append(f"{key[0]}\n{key[1]}")
        solve_rates.append(100 * np.mean([v["solved"] for v in vals]))
        mean_E.append(np.mean([v["final_energy"] for v in vals]))
        mean_seconds.append(np.mean([v["seconds"] for v in vals]))

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, solve_rates, color="#4477aa", edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Solve rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Solve Rate by Proposal and Recovery Strategy")
    ax.grid(True, axis="y", alpha=0.25)
    for bar, rate in zip(bars, solve_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{rate:.0f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out = csv_file.replace(".csv", "_solve_rate.png")
    plt.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved -> {out}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, mean_E, color="#66c2a5", edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean final energy")
    ax.set_title("Mean Remaining Violations by Proposal and Recovery Strategy")
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    out = csv_file.replace(".csv", "_energy.png")
    plt.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved -> {out}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, mean_seconds, color="#fc8d62", edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean seconds")
    ax.set_title("Mean Computation Time by Proposal and Recovery Strategy")
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    out = csv_file.replace(".csv", "_time.png")
    plt.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved -> {out}")


def plot_sweep(csv_file, x_key, title, out):
    rows = read_rows(csv_file)
    groups = defaultdict(list)
    for row in rows:
        groups[int(row[x_key])].append(row)
    xs = sorted(groups)
    solve_rates = [100 * np.mean([r["solved"] for r in groups[x]]) for x in xs]
    mean_E = [np.mean([r["final_energy"] for r in groups[x]]) for x in xs]

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(xs, solve_rates, marker="o", color="#4477aa", label="solve rate")
    ax1.set_ylabel("Solve rate (%)", color="#4477aa")
    ax1.tick_params(axis="y", labelcolor="#4477aa")
    ax1.set_ylim(0, 105)
    ax2 = ax1.twinx()
    ax2.plot(xs, mean_E, marker="s", color="#cc6677", label="energy")
    ax2.set_ylabel("Mean final energy", color="#cc6677")
    ax2.tick_params(axis="y", labelcolor="#cc6677")
    ax1.set_xlabel("Iteration budget" if x_key == "max_iter" else "Board size")
    ax1.set_title(title)
    ax1.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved -> {out}")


def plot_paper_outputs():
    for csv_file in ["final_comparison_16.csv", "final_comparison_25.csv"]:
        if os.path.exists(csv_file):
            summary = csv_file.replace(".csv", "_summary.csv")
            summarize_final(csv_file, summary)
            size = "16x16" if "_16" in csv_file else "25x25"
            write_latex_table(summary, csv_file.replace(".csv", "_table.tex"),
                              f"Performance comparison for {size} puzzles.")
            plot_final_comparison(csv_file)
    if os.path.exists("budget_sweep_16.csv"):
        plot_sweep("budget_sweep_16.csv", "max_iter",
                   "Effect of Increasing the Iteration Budget (16x16)",
                   "budget_sweep_16.png")
    if os.path.exists("size_sweep.csv"):
        plot_sweep("size_sweep.csv", "size",
                   "Largest Board Sizes Attempted by Weighted Hybrid SA",
                   "size_sweep.png")


if __name__ == "__main__":
    if "--paper" in sys.argv:
        plot_paper_outputs()
    else:
        plot_graph2()
        plot_graph5()
