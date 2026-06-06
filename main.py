import csv
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from collections import defaultdict
import time

from experiment_utils import run_trial
import visualization as viz

def summarize_results(results):
    summary = {}
    for r in results:
        key = (r["n_static"], r["n_dynamic"])
        if key not in summary:
            summary[key] = {
                "count": 0, "success": 0, "teb_success": 0,
                "plan_time": [], "teb_time": [], "length": [], "smooth": []
            }
        s = summary[key]
        s["count"] += 1
        s["success"] += r["success"]
        s["teb_success"] += r["teb_success"]
        if r["success"]:
            s["plan_time"].append(r["plan_time"])
            s["length"].append(r["path_length"])
            s["smooth"].append(r["smoothness"])
        if r["teb_success"]:
            s["teb_time"].append(r["teb_time"])

    print("\n===== SUMMARY =====")
    for (ns, nd), s in sorted(summary.items()):
        print(f"\nStatic={ns}, Dynamic={nd}")
        print(f"  Success Rate: {s['success'] / s['count']:.2f}")
        if s["plan_time"]:
            print(f"  Avg Plan Time: {np.mean(s['plan_time']):.3f}")
            print(f"  Avg Length: {np.mean(s['length']):.2f}")

def run_experiments(
    trials_per_setting=20,
    static_range=[2, 4, 6, 8],
    dynamic_range=[1, 2, 3],
    xlim=(0, 15),
    ylim=(0, 15),
    inflation=0.5,
    run_teb=True,
    csv_path="results.csv"
):
    all_tasks = []
    trial_id = 0
    for ns in static_range:
        for nd in dynamic_range:
            for _ in range(trials_per_setting):
                all_tasks.append((trial_id, ns, nd, xlim, ylim, inflation, run_teb))
                trial_id += 1

    print(f"Running {len(all_tasks)} trials on {cpu_count()} cores...")
    results = []
    worker_load = defaultdict(int)

    with Pool(processes=cpu_count()) as pool:
        with tqdm(total=len(all_tasks), desc="Experiments") as pbar:
            for r in pool.imap_unordered(run_trial, all_tasks):
                if r:
                    results.append(r)
                    worker_load[r["worker"]] += 1
                pbar.update(1)

    keys = ["trial", "worker", "n_static", "n_dynamic", "success", "teb_success", "plan_time", "teb_time", "path_length", "smoothness"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

    return results

if __name__ == "__main__":
    # Note: Using (-100, 100) for ylim to match xlim sampled range.
    results = run_experiments(
        trials_per_setting=30,
        static_range=[5*i for i in range(10)],
        dynamic_range=[5*i for i in range(5)],
        xlim=(-100, 100),
        ylim=(-100, 100),
        inflation=0.5,
        run_teb=True,
        csv_path="planner_benchmark.csv"
    )

    summarize_results(results)
    viz.plot_success_vs_density(results)
    viz.plot_success_by_dynamic(results)
    viz.plot_plan_time_vs_static(results)
    viz.plot_plan_time_vs_dynamic(results)
    viz.plot_teb_time_vs_static(results)