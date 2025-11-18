import sys
import pandas as pd

"""
Generate a LaTeX table for persona-level metrics and significance stars.

Usage:
    python make_table.py all_logs_summary.csv all_logs_summary_ttest.csv

Inputs:
    - all_logs_summary.csv: per-persona means and standard deviations,
      as produced by analyze_persona_results.py.
    - all_logs_summary_ttest.csv: Welch t-test results for persona pairs.

The script prints a LaTeX tabular environment to stdout. Redirect the
output into a .tex file or copy-paste it into the paper.
"""

# (metric_key, column_label, has_sd)
METRICS = [
    ("success_rate",             "Success rate",    True),
    ("complex_ratio",            "Complex ratio",   True),
    ("optional_ratio",           "Optional ratio",  True),
    ("recovery_delay",           "Recovery delay",  True),
    ("risk_avoidance_rate",      "Risk-avoidance",  True),
    ("failure_response_entropy", "Failure-entropy", True),
    ("volatility_index",         "Volatility",      False),
]


def star_from_p(p: float) -> str:
    """Map a p-value to significance stars."""
    if p < 0.001:
        return "\\textsuperscript{***}"
    if p < 0.01:
        return "\\textsuperscript{**}"
    if p < 0.05:
        return "\\textsuperscript{*}"
    return ""


def main():
    if len(sys.argv) < 3:
        print("Usage: python make_table.py all_logs_summary.csv all_logs_summary_ttest.csv")
        return

    summary_path = sys.argv[1]
    ttest_path = sys.argv[2]

    df = pd.read_csv(summary_path)
    df_t = pd.read_csv(ttest_path)

    # Row order in the final table:
    # O+/O-, C+/C-, N+/N-, Neutral baseline, Random baseline
    row_specs = [
        ("O_plus",  "O",     "High"),
        ("O_minus", "O",     "Low"),
        ("C_plus",  "C",     "High"),
        ("C_minus", "C",     "Low"),
        ("N_plus",  "N",     "High"),
        ("N_minus", "N",     "Low"),
        ("Neutral", "B^{1}", "N/A"),
        ("Random",  "B^{2}", "N/A"),
    ]

    # LaTeX header
    col_spec = "l l " + " ".join(["c"] * len(METRICS))
    print(f"\\begin{{tabular}}{{{col_spec}}}")
    print("\\toprule")
    metric_header = " & ".join(label for _, label, _ in METRICS)
    print(f" &  & {metric_header} \\\\")
    print("\\midrule")

    last_dim = None

    for persona, dim_label, level_label in row_specs:
        row = df[df["persona"] == persona]
        if row.empty:
            # If this persona is not present in the summary, skip it.
            continue
        row = row.iloc[0]

        # First column: trait label (e.g., "O", "C", "N") only on the first row
        # of each trait block. Baselines use B^{1}, B^{2}.
        dim_out = ""
        if dim_label != last_dim or level_label == "High" or level_label == "N/A":
            dim_out = dim_label
            last_dim = dim_label

        cells = [dim_out, level_label]

        for key, _, has_sd in METRICS:
            if has_sd:
                # Find the minimum p-value involving this persona and metric
                t_rows = df_t[
                    ((df_t["persona1"] == persona) | (df_t["persona2"] == persona))
                    & (df_t["metric"] == key)
                ]
                star = ""
                if not t_rows.empty:
                    p_min = t_rows["p"].min()
                    star = star_from_p(p_min)

                mean_val = row[f"{key}_mean"]
                sd_val = row[f"{key}_sd"]
                cell = f"\\textbf{{{mean_val:.3f}}}{star} ({sd_val:.3f})"
            else:
                # Volatility index: single value, no SD, no t-test
                mean_val = row[key]
                cell = f"\\textbf{{{mean_val:.3f}}}"

            cells.append(cell)

        print(" & ".join(cells) + " \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")


if __name__ == "__main__":
    main()
