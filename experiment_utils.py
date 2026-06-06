import numpy as np
import time
import os
from environment import Env, MovingObstacle
from planner import TimeHybridAStar
from optimizer import TEB

def sample_free_state(env, xlim, ylim, max_tries=1000):
    """Sample a collision-free (x, y, theta)."""
    for _ in range(max_tries):
        x = np.random.uniform(*xlim)
        y = np.random.uniform(*ylim)
        th = np.random.uniform(-np.pi, np.pi)

        if not env.collision(x, y, t=0.0):
            return (x, y, th)

    raise RuntimeError("Failed to sample collision-free state")

def generate_random_obstacles(n_static, n_dynamic, xlim, ylim,
                              r_range=(0.5, 2.0),
                              v_range=(-0.3, 0.3)):
    """Generate random static and dynamic obstacles."""
    static = []
    for _ in range(n_static):
        x = np.random.uniform(*xlim)
        y = np.random.uniform(*ylim)
        r = np.random.uniform(*r_range)
        static.append((x, y, r))

    dynamic = []
    for _ in range(n_dynamic):
        x = np.random.uniform(*xlim)
        y = np.random.uniform(*ylim)
        r = np.random.uniform(*r_range)
        vx = np.random.uniform(*v_range)
        vy = np.random.uniform(*v_range)
        dynamic.append(MovingObstacle(x, y, r, vx, vy))

    return static, dynamic

def path_length(path):
    if path is None or len(path) < 2:
        return 0.0
    return np.sum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))

def path_smoothness(path):
    """Second-difference smoothness metric (lower = smoother)."""
    if path is None or len(path) < 3:
        return 0.0
    pts = path[:, :2]
    acc = pts[2:] - 2 * pts[1:-1] + pts[:-2]
    return np.sum(np.linalg.norm(acc, axis=1))

def run_trial(args):
    (trial_id, n_static, n_dynamic, xlim, ylim, inflation, run_teb) = args
    worker_id = os.getpid()

    static, dynamic = generate_random_obstacles(n_static, n_dynamic, xlim, ylim)
    env = Env(static, dynamic, inflation=inflation)

    try:
        start = sample_free_state(env, xlim, ylim)
        goal = sample_free_state(env, xlim, ylim)
    except RuntimeError:
        return None

    planner = TimeHybridAStar(env)

    t0 = time.time()
    path = planner.plan(start, goal)
    t1 = time.time()

    success = path is not None
    plan_time = t1 - t0
    length = 0.0
    smooth = 0.0
    teb_time = 0.0
    teb_success = 0

    if success:
        length = path_length(path)
        smooth = path_smoothness(path)
        if run_teb:
            try:
                teb = TEB(env)
                t2 = time.time()
                path2 = teb.optimize(path)
                t3 = time.time()
                teb_time = t3 - t2
                teb_success = int(path2 is not None and len(path2) > 0)
            except:
                pass

    return {
        "trial": trial_id, "worker": worker_id, "n_static": n_static, "n_dynamic": n_dynamic,
        "success": int(success), "teb_success": teb_success, "plan_time": plan_time,
        "teb_time": teb_time, "path_length": length, "smoothness": smooth
    }