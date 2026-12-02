import os
import sys
import argparse
import subprocess
import yaml
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PYTHON_EXEC = sys.executable


def get_existing_completed_runs(all_runs_csv):
    if not os.path.exists(all_runs_csv):
        return set()
    df = pd.read_csv(all_runs_csv, sep="\t", keep_default_na=False)
    completed = set()
    for _, row in df.iterrows():
        b_tag = str(row.get("budget_tag", row.get("n_target", "")))
        key = (
            str(row["target"]),
            str(row["source"]),
            str(row["strategy"]),
            b_tag,
            int(row["seed"])
        )
        completed.add(key)
    return completed


def main():
    parser = argparse.ArgumentParser(description="Run transfer learning experiments with C4F8 as Source gas.")
    parser.add_argument("--config", type=str, default=os.path.join(PROJECT_ROOT, "configs", "sweeps", "c4f8_source_transfer.yaml"),
                        help="Path to sweep config yaml")
    parser.add_argument("--all-budgets", action="store_true",
                        help="If set, runs across all 7 budgets [25..full] instead of only 'full'")
    parser.add_argument("--epochs", type=int, default=None, help="Epoch override")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        sweep_cfg = yaml.safe_load(f)

    pairs = sweep_cfg.get("pairs", [{"source": "C4F8", "target": "Ar"}, {"source": "C4F8", "target": "O2"}])
    strategies = sweep_cfg.get("strategies", ["S1", "S2", "S3"])
    budgets = [25, 50, 100, 200, 400, 800, "full"] if args.all_budgets else sweep_cfg.get("budgets", ["full"])
    seeds = sweep_cfg.get("seeds", [0, 1, 2])

    all_runs_csv = os.path.join(PROJECT_ROOT, "results", "all_runs.csv")
    completed_runs = get_existing_completed_runs(all_runs_csv)

    queue = []
    for pair in pairs:
        src = pair["source"]
        tgt = pair["target"]
        for strat in strategies:
            for b in budgets:
                for s in seeds:
                    key = (str(tgt), str(src), str(strat), str(b), int(s))
                    if key not in completed_runs:
                        queue.append((src, tgt, strat, str(b), int(s)))

    total_possible = len(pairs) * len(strategies) * len(budgets) * len(seeds)
    total_runs = len(queue)
    already_done = total_possible - total_runs

    print("=" * 80)
    print("TRANSFER EXPERIMENTS: SOURCE = C4F8 -> TARGET = Ar / O2")
    print(f"Transfer Pairs: {[(p['source'], p['target']) for p in pairs]}")
    print(f"Strategies: {strategies} (S1: Full FT, S2: Frozen Head, S3: Gradual Unfreeze)")
    print(f"Data Budgets: {budgets}")
    print(f"Seeds: {seeds}")
    print(f"Total Runs to Execute: {total_runs} (Already completed: {already_done})")
    print("=" * 80)

    for idx, (src, tgt, strat, b, s) in enumerate(queue):
        print(f"\n>>> [{idx + 1}/{total_runs}] Transfer: {src} -> {tgt} | Strategy={strat} | Budget={b} | Seed={s} <<<")
        cmd = [
            PYTHON_EXEC, os.path.join(SCRIPT_DIR, "run_transfer.py"),
            "--source", src,
            "--target", tgt,
            "--strategy", strat,
            "--n_target", str(b),
            "--seed", str(s)
        ]
        if args.epochs:
            cmd.extend(["--epochs", str(args.epochs)])

        res = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if res.returncode != 0:
            raise RuntimeError(f"Run failed for {src}->{tgt} strat={strat} budget={b} seed={s} with exit code {res.returncode}")

    print("\n" + "=" * 80)
    print("RUNS COMPLETED! UPDATING SUMMARIES, FIGURES & WORD REPORT...")
    print("=" * 80)

    # 1. Update analysis summaries
    subprocess.run([PYTHON_EXEC, os.path.join(SCRIPT_DIR, "analyse.py")], cwd=PROJECT_ROOT)

    # 2. Update figures
    subprocess.run([PYTHON_EXEC, os.path.join(SCRIPT_DIR, "make_figures.py")], cwd=PROJECT_ROOT)

    # 3. Update Word report
    subprocess.run([PYTHON_EXEC, os.path.join(SCRIPT_DIR, "generate_word_report.py")], cwd=PROJECT_ROOT)

    print("\nAll done! Check reports/Transfer_Learning_Progress_Report_Phases_0_1_2.docx for the updated Table 1.")


if __name__ == "__main__":
    main()
