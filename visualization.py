import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np

def plot_success_vs_density(results, save_path="success_vs_density.png"):
    density_stats = defaultdict(lambda: {"count": 0, "success": 0, "teb_success": 0})
    for r in results:
        density = r["n_static"] + r["n_dynamic"]
        d = density_stats[density]
        d["count"] += 1
        d["success"] += r["success"]
        d["teb_success"] += r["teb_success"]

    densities = sorted(density_stats.keys())
    success_rates = [density_stats[d]["success"] / density_stats[d]["count"] for d in densities]
    teb_rates = [density_stats[d]["teb_success"] / density_stats[d]["count"] for d in densities]

    plt.figure()
    plt.plot(densities, success_rates, marker='o', label="Planner Success")
    plt.plot(densities, teb_rates, marker='s', linestyle='--', label="TEB Success")
    plt.xlabel("Obstacle Density (n_static + n_dynamic)")
    plt.ylabel("Success Rate")
    plt.title("Success Rate vs Obstacle Density")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path, dpi=150)
    plt.show()

def plot_success_by_dynamic(results, save_path="success_by_dynamic.png"):
    grouped = defaultdict(list)
    for r in results:
        grouped[r["n_dynamic"]].append(r)

    plt.figure()
    for nd, group in sorted(grouped.items()):
        stats = defaultdict(lambda: {"count":0, "success":0})
        for r in group:
            ns = r["n_static"]
            stats[ns]["count"] += 1
            stats[ns]["success"] += r["success"]
        xs = sorted(stats.keys())
        ys = [stats[x]["success"]/stats[x]["count"] for x in xs]
        plt.plot(xs, ys, marker='o', label=f"dyn={nd}")

    plt.xlabel("Number of Static Obstacles")
    plt.ylabel("Planner Success Rate")
    plt.title("Success vs Static Obstacles (Grouped by Dynamic)")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path, dpi=150)
    plt.show()

def plot_plan_time_vs_static(results, save_path="plan_time_vs_static.png"):
    grouped = defaultdict(list)
    for r in results:
        grouped[r["n_dynamic"]].append(r)
    plt.figure()
    for nd, group in sorted(grouped.items()):
        stats = defaultdict(list)
        for r in group:
            if r["success"]:
                stats[r["n_static"]].append(r["plan_time"])
        xs = sorted(stats.keys())
        ys = [np.mean(stats[x]) for x in xs]
        plt.plot(xs, ys, marker='o', label=f"dyn={nd}")
    plt.xlabel("Number of Static Obstacles")
    plt.ylabel("Planning Time (s)")
    plt.title("Planning Time vs Static Obstacles")
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path, dpi=150)
    plt.show()

def plot_plan_time_vs_dynamic(results, save_path="plan_time_vs_dynamic.png"):
    grouped = defaultdict(list)
    for r in results:
        grouped[r["n_static"]].append(r)
    plt.figure()
    for ns, group in sorted(grouped.items()):
        stats = defaultdict(list)
        for r in group:
            if r["success"]:
                stats[r["n_dynamic"]].append(r["plan_time"])
        xs = sorted(stats.keys())
        ys = [np.mean(stats[x]) for x in xs]
        plt.plot(xs, ys, marker='o', label=f"static={ns}")
    plt.xlabel("Number of Dynamic Obstacles")
    plt.ylabel("Planning Time (s)")
    plt.title("Planning Time vs Dynamic Obstacles")
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path, dpi=150)
    plt.show()

def plot_teb_time_vs_static(results, save_path="teb_time_vs_static.png"):
    grouped = defaultdict(list)
    for r in results:
        grouped[r["n_dynamic"]].append(r)
    plt.figure()
    for nd, group in sorted(grouped.items()):
        stats = defaultdict(list)
        for r in group:
            if r["teb_success"]:
                stats[r["n_static"]].append(r["teb_time"])
        xs = sorted(stats.keys())
        ys = [np.mean(stats[x]) for x in xs]
        plt.plot(xs, ys, marker='o', label=f"dyn={nd}")
    plt.xlabel("Number of Static Obstacles")
    plt.ylabel("TEB Time (s)")
    plt.title("TEB Time vs Static Obstacles")
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path, dpi=150)
    plt.show()