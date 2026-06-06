import numpy as np
import math
from scipy.optimize import minimize
from utils import wrap

class TEB:
    def __init__(self, env, dt=0.8):
        self.env = env
        self.dt = dt

    def optimize(self, path):
        path = np.array(path)
        n = len(path)
        z0 = path[:, :3].flatten()
        t_steps = np.arange(n) * self.dt

        def energy(z):
            pts = z.reshape(n, 3)
            E = 0.0

            # Vectorized Smoothness (acceleration-like penalty)
            accel = pts[2:, :2] - 2*pts[1:-1, :2] + pts[:-2, :2]
            E += np.sum(np.square(accel)) * 10.0

            # Vectorized Velocity + Heading
            diffs = pts[1:, :2] - pts[:-1, :2]
            speeds = np.linalg.norm(diffs, axis=1) / (self.dt + 1e-6)
            E += np.sum((speeds - 1.0)**2)

            expected_theta = np.arctan2(diffs[:, 1], diffs[:, 0])
            # Using vectorized wrap via numpy operations
            angle_diffs = (expected_theta - pts[:-1, 2] + np.pi) % (2 * np.pi) - np.pi
            E += np.sum(np.square(angle_diffs))

            # Vectorized Collision Penalty (Soft Hinge Loss)
            # Instead of if/else, we use a quadratic penalty for penetrations
            dist = self.env.sdf_vec(pts[:, 0], pts[:, 1], t_steps)
            collision_penalty = np.where(dist < 0.1, (0.1 - dist)**2 * 1000, 0)
            E += np.sum(collision_penalty)

            return E

        res = minimize(energy, z0, method="L-BFGS-B", options={"maxiter":200})

        pts = res.x[:3*n].reshape(n, 3)

        traj = []
        t = 0.0
        for i in range(n):
            traj.append((pts[i,0], pts[i,1], pts[i,2], t))
            t += self.dt

        return np.array(traj)