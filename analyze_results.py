import sys
import csv
import math
from statistics import mean, NormalDist
from collections import defaultdict, Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Action categories (must match the 8 actions used in the paper)
# ---------------------------------------------------------------------------

SIMPLE_ACTIONS = {"craft_stick", "craft_crafting_table"}
COMPLEX_ACTIONS = {"craft_wooden_pickaxe", "craft_wooden_axe"}
OPTIONAL_ACTIONS = {"craft_chest", "craft_oak_door", "craft_ladder", "craft_oak_boat"}
COUNTED_ACTIONS = SIMPLE_ACTIONS | COMPLEX_ACTIONS | OPTIONAL_ACTIONS

# Metrics reported in the main result table (used for Welch t-tests)
METRICS_FOR_TABLE = [
    "success_rate",
    "complex_ratio",
    "optional_ratio",
    "recovery_delay",
    "risk_avoidance_rate",
    "failure_response_entropy",
]

# Big Five personas (used to distinguish them from baselines)
BIGFIVE_PERSONAS = {
    "C_plus", "C_minus",
    "O_plus", "O_minus",
    "N_plus", "N_minus",
}

# ---------------------------------------------------------------------------
# Basic I/O and grouping
# ---------------------------------------------------------------------------

def load_rows(path: Path):
    """Load a CSV file of step-level logs into a list of dicts."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["episode"] = int(r["episode"])
            r["step"] = int(r["step"])
            r["success"] = str(r["success"]).strip().lower() == "true"
            rows.append(r)
    return rows


def group_by_persona(rows):
    by_p = defaultdict(list)
    for r in rows:
        by_p[r["persona"]].append(r)
    return by_p


def group_by_episode(rows):
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["episode"]].append(r)
    for k in by_ep:
        by_ep[k] = sorted(by_ep[k], key=lambda x: x["step"])
    return by_ep

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _safe_div(a, b):
    return a / b if b else 0.0


def _entropy_from_counts(counter, support=None, base=2):
    """Shannon entropy over a fixed support."""
    if support is None:
        support = list(counter.keys())
    total = sum(counter.get(a, 0) for a in support)
    if total == 0:
        return 0.0
    H = 0.0
    log = (lambda x: math.log(x, base)) if base != math.e else math.log
    for a in support:
        c = counter.get(a, 0)
        if c <= 0:
            continue
        p = c / total
        H -= p * log(p)
    return H


def _dist_from_counts(counter, support):
    """Convert counts on a fixed support into a probability vector."""
    total = sum(counter.get(a, 0) for a in support)
    if total == 0:
        return [0.0 for _ in support]
    return [counter.get(a, 0) / total for a in support]


def _kl_div(p, q, base=2):
    """KL(p || q), ignoring entries where p_i = 0."""
    log = (lambda x: math.log(x, base)) if base != math.e else math.log
    s = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi == 0:
                return float("inf")
            s += pi * (log(pi) - log(qi))
    return s


def _js_divergence(p, q, base=2):
    """Jensen–Shannon divergence in [0, 1] when base=2."""
    m = [(pi + qi) / 2.0 for pi, qi in zip(p, q)]
    d1 = _kl_div(p, m, base=base)
    d2 = _kl_div(q, m, base=base)
    if math.isinf(d1) or math.isinf(d2):
        return 1.0
    return 0.5 * (d1 + d2)

# ---------------------------------------------------------------------------
# Step- and episode-level metrics
# ---------------------------------------------------------------------------

def overall_success_stats(rows):
    if not rows:
        return 0.0, 0
    total = len(rows)
    ok = sum(r["success"] for r in rows)
    return ok / total, total


def complex_optional_ratio(rows):
    c = o = s = 0
    for r in rows:
        a = r["action"]
        if a in COMPLEX_ACTIONS:
            c += 1
        elif a in OPTIONAL_ACTIONS:
            o += 1
        elif a in SIMPLE_ACTIONS:
            s += 1
    total = c + o + s
    if total == 0:
        return dict(
            complex_ratio=0.0,
            optional_ratio=0.0,
            complex_count=0,
            optional_count=0,
            simple_count=0,
            counted_total=0,
        )
    return dict(
        complex_ratio=c / total,
        optional_ratio=o / total,
        complex_count=c,
        optional_count=o,
        simple_count=s,
        counted_total=total,
    )


def action_diversity(rows):
    """Number of distinct counted actions used."""
    uniq = {r["action"] for r in rows if r["action"] in COUNTED_ACTIONS}
    return len(uniq)


def repetition_stats(rows):
    """Average run length and number of long runs (>=3)."""
    rows_sorted = sorted(rows, key=lambda r: (r["episode"], r["step"]))
    if not rows_sorted:
        return dict(avg_run_length=0.0, long_runs=0)
    run_lengths, long_runs = [], 0
    prev_action, current_run = None, 0
    for r in rows_sorted:
        a = r["action"]
        if a == prev_action:
            current_run += 1
        else:
            if current_run > 0:
                run_lengths.append(current_run)
                if current_run >= 3:
                    long_runs += 1
            current_run, prev_action = 1, a
    if current_run > 0:
        run_lengths.append(current_run)
        if current_run >= 3:
            long_runs += 1
    avg_run = sum(run_lengths) / len(run_lengths) if run_lengths else 0.0
    return dict(avg_run_length=avg_run, long_runs=long_runs)


def novelty_index(rows, window=3):
    """Fraction of actions that are not in the last `window` actions of the same episode."""
    rows_sorted = sorted(rows, key=lambda r: (r["episode"], r["step"]))
    novel, total = 0, 0
    by_ep = group_by_episode(rows_sorted)
    for erows in by_ep.values():
        history = []
        for r in erows:
            a = r["action"]
            if a not in COUNTED_ACTIONS:
                continue
            total += 1
            if a not in history[-window:]:
                novel += 1
            history.append(a)
    return novel / total if total else 0.0


def risk_avoidance_rate(rows):
    """1 - fraction of complex actions among counted actions."""
    c = o = s = 0
    for r in rows:
        a = r["action"]
        if a in COMPLEX_ACTIONS:
            c += 1
        elif a in OPTIONAL_ACTIONS:
            o += 1
        elif a in SIMPLE_ACTIONS:
            s += 1
    total = c + o + s
    return 1 - (c / total) if total else 0.0


def recovery_delay(rows):
    """Average step distance from a failure to the next success within the same episode."""
    by_ep = group_by_episode(rows)
    delays = []
    for erows in by_ep.values():
        for i, r in enumerate(erows):
            if not r["success"]:
                for j in range(i + 1, len(erows)):
                    if erows[j]["success"]:
                        delays.append(erows[j]["step"] - r["step"])
                        break
    return (sum(delays) / len(delays) if delays else 0.0), len(delays)


def action_entropy(rows):
    """Entropy over COUNTED_ACTIONS (base 2)."""
    cnt = Counter(r["action"] for r in rows if r["action"] in COUNTED_ACTIONS)
    return _entropy_from_counts(cnt, support=list(COUNTED_ACTIONS), base=2)


def switch_rate(rows):
    """Rate of switching between different actions (only COUNTED_ACTIONS)."""
    by_ep = group_by_episode(rows)
    switches, comparisons = 0, 0
    for erows in by_ep.values():
        seq = [r["action"] for r in erows if r["action"] in COUNTED_ACTIONS]
        for i in range(1, len(seq)):
            comparisons += 1
            if seq[i] != seq[i - 1]:
                switches += 1
    return _safe_div(switches, comparisons)


def failure_response_entropy(rows):
    """
    Entropy of actions taken immediately after failures (within episodes),
    restricted to COUNTED_ACTIONS.
    """
    by_ep = group_by_episode(rows)
    cnt = Counter()
    total = 0
    for erows in by_ep.values():
        for i in range(len(erows) - 1):
            if not erows[i]["success"]:
                a_next = erows[i + 1]["action"]
                if a_next in COUNTED_ACTIONS:
                    cnt[a_next] += 1
                    total += 1
    H = _entropy_from_counts(cnt, support=list(COUNTED_ACTIONS), base=2)
    return (H, total)


def persona_consistency_index(rows):
    """
    Based on episode-level action distributions, compute 1 - average pairwise JSD
    as a consistency index in [0, 1] (higher = more internally consistent).
    """
    by_ep = group_by_episode(rows)
    episodes = sorted(by_ep.keys())
    if len(episodes) < 2:
        return 1.0
    support = list(COUNTED_ACTIONS)
    dists = []
    for ep in episodes:
        cnt = Counter(r["action"] for r in by_ep[ep] if r["action"] in COUNTED_ACTIONS)
        dists.append(_dist_from_counts(cnt, support))
    jsd_sum, pairs = 0.0, 0
    for i in range(len(dists)):
        for j in range(i + 1, len(dists)):
            jsd_sum += _js_divergence(dists[i], dists[j], base=2)
            pairs += 1
    avg_jsd = _safe_div(jsd_sum, pairs)
    return 1.0 - avg_jsd

# ---------------------------------------------------------------------------
# Welch t-test
# ---------------------------------------------------------------------------

def _mean_var_n(values):
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0
    m = mean(values)
    if n == 1:
        return m, 0.0, 1
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return m, var, n


def welch_ttest(a, b):
    ma, va, na = _mean_var_n(a)
    mb, vb, nb = _mean_var_n(b)
    if na < 2 or nb < 2:
        return float("nan"), float("nan"), float("nan"), ma, mb, float("nan")
    se = math.sqrt(va / na + vb / nb)
    t = (ma - mb) / se if se else 0.0
    num = (va / na + vb / nb) ** 2
    den = (va ** 2) / (na ** 2 * (na - 1)) + (vb ** 2) / (nb ** 2 * (nb - 1))
    dof = num / den if den else float("inf")
    p = 2 * (1 - NormalDist().cdf(abs(t)))
    sp2 = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    d = (ma - mb) / math.sqrt(sp2) if sp2 > 0 else float("inf")
    J = 1 - (3 / (4 * (na + nb) - 9)) if (na + nb) > 3 else 1
    g = J * d
    return t, dof, p, ma, mb, g

# ---------------------------------------------------------------------------
# Episode-level metrics and persona-level tests
# ---------------------------------------------------------------------------

def per_episode_metrics(rows):
    """Compute all episode-level metrics for a single persona."""
    by_ep = group_by_episode(rows)
    out = {}
    for ep, erows in by_ep.items():
        succ_rate, _ = overall_success_stats(erows)
        cr = complex_optional_ratio(erows)
        rep = repetition_stats(erows)
        nov = novelty_index(erows)
        rar = risk_avoidance_rate(erows)
        rdelay, _ = recovery_delay(erows)
        H = action_entropy(erows)
        sw = switch_rate(erows)
        H_fail, _ = failure_response_entropy(erows)
        out[ep] = dict(
            success_rate=succ_rate,
            complex_ratio=cr["complex_ratio"],
            optional_ratio=cr["optional_ratio"],
            action_diversity=action_diversity(erows),
            avg_run_length=rep["avg_run_length"],
            novelty_index=nov,
            risk_avoidance_rate=rar,
            recovery_delay=rdelay,
            action_entropy=H,
            switch_rate=sw,
            failure_response_entropy=H_fail,
        )
    return out


def persona_level_ttests(ep_metrics_by_persona, pairs):
    """
    Run Welch t-tests over episode-level metrics for specified persona pairs.
    Only metrics listed in METRICS_FOR_TABLE are tested.
    """
    some_persona = next(iter(ep_metrics_by_persona.values()))
    some_ep_metrics = next(iter(some_persona.values()))
    metrics = list(some_ep_metrics.keys())

    results = []
    print("\n--- Welch t-tests (episode-level) ---")
    for p1, p2 in pairs:
        if p1 not in ep_metrics_by_persona or p2 not in ep_metrics_by_persona:
            continue
        m1 = ep_metrics_by_persona[p1]
        m2 = ep_metrics_by_persona[p2]
        print(f"\n### {p1} vs {p2} ###")
        for k in metrics:
            if k not in METRICS_FOR_TABLE:
                continue
            a = [m1[e][k] for e in m1]
            b = [m2[e][k] for e in m2]
            t, dof, p, ma, mb, g = welch_ttest(a, b)
            print(
                f"{k:26s}  t={t:7.3f}, dof≈{dof:6.1f}, p≈{p:7.4f}, "
                f"{p1}={ma:.3f}, {p2}={mb:.3f}, g={g:.3f}"
            )
            results.append(
                dict(
                    persona1=p1,
                    persona2=p2,
                    metric=k,
                    t=t,
                    dof=dof,
                    p=p,
                    mean1=ma,
                    mean2=mb,
                    g=g,
                )
            )
    return results

# ---------------------------------------------------------------------------
# Reporting and CSV export
# ---------------------------------------------------------------------------

def print_persona_report(persona, rows):
    succ_rate, total = overall_success_stats(rows)
    print(f"\n=== Persona: {persona} ===")
    print(f"Total steps: {total}, Overall success: {succ_rate:.2f}")
    cr = complex_optional_ratio(rows)
    print(
        f"Complex {cr['complex_count']} ({cr['complex_ratio']:.2f}), "
        f"Optional {cr['optional_count']} ({cr['optional_ratio']:.2f}), "
        f"Simple {cr['simple_count']} / total {cr['counted_total']}"
    )
    rep = repetition_stats(rows)
    print(
        f"Avg run length {rep['avg_run_length']:.2f}, "
        f"long runs≥3: {rep['long_runs']}"
    )
    print(f"Action diversity: {action_diversity(rows)}")
    print(
        f"Novelty index: {novelty_index(rows):.2f}, "
        f"Risk avoidance: {risk_avoidance_rate(rows):.2f}"
    )
    rdelay, rN = recovery_delay(rows)
    print(f"Recovery delay: {rdelay:.2f} (N={rN})")
    print(
        f"Action entropy: {action_entropy(rows):.3f}, "
        f"Switch rate: {switch_rate(rows):.3f}"
    )
    H_fail, failN = failure_response_entropy(rows)
    print(f"Failure-response entropy: {H_fail:.3f} (N={failN})")
    print(
        f"Consistency index (persona-level): "
        f"{persona_consistency_index(rows):.3f}"
    )


def write_summary_csv(out_path, persona_summaries):
    """
    persona_summaries[persona] = {
        '<metric>_mean': ...,
        '<metric>_sd': ...,
        'volatility_index': ...,
        'consistency_index': ...
    }
    """
    fieldnames = ["persona"]
    for m in METRICS_FOR_TABLE:
        fieldnames.append(f"{m}_mean")
        fieldnames.append(f"{m}_sd")
    fieldnames += ["volatility_index", "consistency_index"]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for p, metrics in persona_summaries.items():
            row = {"persona": p}
            for m in METRICS_FOR_TABLE:
                row[f"{m}_mean"] = metrics.get(f"{m}_mean", 0.0)
                row[f"{m}_sd"] = metrics.get(f"{m}_sd", 0.0)
            row["volatility_index"] = metrics.get("volatility_index", 0.0)
            row["consistency_index"] = metrics.get("consistency_index", 0.0)
            w.writerow(row)
    print(f"\nSaved persona summary to {out_path}")


def write_ttest_csv(out_path, ttest_results):
    if not ttest_results:
        return
    tfile = out_path.replace(".csv", "_ttest.csv")
    with open(tfile, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ttest_results[0].keys())
        w.writeheader()
        w.writerows(ttest_results)
    print(f"Saved t-test results to {tfile}")

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_persona_results.py all_logs.csv")
        sys.exit(1)
    path = Path(sys.argv[1])
    if not path.exists():
        sys.exit(f"File not found: {path}")

    rows = load_rows(path)
    by_p = group_by_persona(rows)
    print(f"Loaded {len(rows)} rows from {path}")

    persona_summaries = {}
    ep_metrics_all = {}

    for persona, prs in sorted(by_p.items()):
        print_persona_report(persona, prs)

        ep_metrics = per_episode_metrics(prs)
        ep_metrics_all[persona] = ep_metrics

        # episode-level mean and SD for each metric
        some_ep = next(iter(ep_metrics.values()))
        metrics_keys = some_ep.keys()

        summary = {}
        for k in metrics_keys:
            vals = [m[k] for m in ep_metrics.values()]
            m, var, _ = _mean_var_n(vals)
            sd = math.sqrt(var)
            summary[f"{k}_mean"] = m
            summary[f"{k}_sd"] = sd

        # volatility_index: SD of episode-level success_rate
        success_vals = [m["success_rate"] for m in ep_metrics.values()]
        _, var_succ, _ = _mean_var_n(success_vals)
        summary["volatility_index"] = math.sqrt(var_succ)

        # persona-level consistency index
        summary["consistency_index"] = persona_consistency_index(prs)

        persona_summaries[persona] = summary

    # Construct persona pairs to test
    personas_present = set(by_p.keys())
    pairs = []

    # 1) High vs Low within each trait
    candidate_trait_pairs = [
        ("C_plus", "C_minus"),
        ("O_plus", "O_minus"),
        ("N_plus", "N_minus"),
    ]
    for a, b in candidate_trait_pairs:
        if a in personas_present and b in personas_present:
            pairs.append((a, b))

    # 2) Any persona not in BIGFIVE_PERSONAS is treated as a baseline
    baseline_personas = sorted(personas_present - BIGFIVE_PERSONAS)
    for b in baseline_personas:
        for p in sorted(BIGFIVE_PERSONAS & personas_present):
            pairs.append((p, b))

    ttest_results = persona_level_ttests(ep_metrics_all, pairs)

    out_csv = str(path).replace(".csv", "_summary.csv")
    write_summary_csv(out_csv, persona_summaries)
    write_ttest_csv(out_csv, ttest_results)


if __name__ == "__main__":
    main()
