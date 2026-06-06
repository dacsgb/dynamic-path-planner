import numpy as np

class MovingObstacle:
    def __init__(self, x, y, r, vx, vy):
        self.x = x
        self.y = y
        self.r = r
        self.vx = vx
        self.vy = vy

    def pos(self, t):
        return self.x + self.vx * t, self.y + self.vy * t

class Env:
    def __init__(self, static_obs, dyn_obs, inflation=1):
        self.static = static_obs
        self.dyn = dyn_obs
        self.inflation = inflation
        self.static_arr = np.array(static_obs) if static_obs else np.empty((0, 3))

    def sdf_static(self, x, y):
        d = 1e9
        for ox, oy, r in self.static:
            d = min(d, np.hypot(x-ox, y-oy) - (r + self.inflation))
        return d

    def sdf_dyn(self, x, y, t):
        d = 1e9
        for o in self.dyn:
            ox, oy = o.pos(t)
            d = min(d, np.hypot(x-ox, y-oy) - (o.r + self.inflation))
        return d

    def sdf(self, x, y, t):
        return min(self.sdf_static(x, y), self.sdf_dyn(x, y, t))
    
    def sdf_vec(self, x, y, t):
        """Vectorized SDF calculation for arrays of x, y, and t."""
        # Static obstacles
        if self.static_arr.size > 0:
            dx = x[:, np.newaxis] - self.static_arr[:, 0]
            dy = y[:, np.newaxis] - self.static_arr[:, 1]
            dist_static = np.sqrt(dx**2 + dy**2) - (self.static_arr[:, 2] + self.inflation)
            min_static = np.min(dist_static, axis=1)
        else:
            min_static = np.full_like(x, 1e9)

        # Dynamic obstacles
        min_dyn = np.full_like(x, 1e9)
        for o in self.dyn:
            ox, oy = o.x + o.vx * t, o.y + o.vy * t
            d = np.sqrt((x - ox)**2 + (y - oy)**2) - (o.r + self.inflation)
            min_dyn = np.minimum(min_dyn, d)

        return np.minimum(min_static, min_dyn)

    def collision(self, x, y, t, margin=0):
        return self.sdf(x, y, t) <= margin