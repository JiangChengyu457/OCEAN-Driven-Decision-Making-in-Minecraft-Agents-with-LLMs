# Persona-Conditioned Experiments

This repository contains the code used to reproduce the persona-conditioned decision-making experiments described in the paper.  
The setup uses a deterministic mock crafting environment and eight high-level actions.

---

## 1. Environment

`env_wrapper.py` provides a minimal Python-only environment:

- fixed reset state  
- deterministic inventory updates  
- eight available actions  
- no navigation or perception  

Public API:

```python
reset_env()
run_action(action_name)  # returns {"success": bool}
````

This layer does not depend on Minecraft or external libraries.

---

## 2. Running experiments

`run_experiments.py` executes multiple episodes under different persona prompts
and logs step-level actions and outcomes:

```bash
python run_experiments.py --output logs/all_logs.csv
```

Output format:

```
persona, episode, step, action, success
```

---

## 3. Metric computation and statistical tests

`analyze_results.py` computes all metrics and Welch t-tests used in the paper.

```bash
python analyze_results.py logs/all_logs.csv
```

This produces two files:

* `logs/all_logs_summary.csv`
* `logs/all_logs_summary_ttest.csv`

---

## 4. Generating the LaTeX results table

`make_table.py` formats the summary and t-test results into a LaTeX tabular block.

```bash
python make_table.py logs/all_logs_summary.csv logs/all_logs_summary_ttest.csv
```

The table is printed to stdout.

---

## File overview

```
env_wrapper.py           Deterministic crafting environment
run_experiments.py       Persona-conditioned action runner
analyze_results.py       Metrics and statistical evaluation
make_table.py            LaTeX table generator
```

---

## Requirements

* Python 3.8+
* pandas

No additional dependencies are required.