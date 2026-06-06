import numpy as np
import heapq
from utils import wrap

class TimeHybridAStar:
    def __init__(self, env):
        self.env = env
        self.dt = 0.8
        self.vs = [0.8, 1.2]
        self.ws = [-0.6, 0, 0.6]

    def heuristic(self, x, y, gx, gy, t):
        return np.hypot(gx-x, gy-y)

    def disc(self, x, y, th, t):
        return (round(x/0.5), round(y/0.5), int(th*10), round(t/self.dt))

    def plan(self, start, goal):
        sx, sy, sth = start
        gx, gy, _ = goal

        pq = []
        heapq.heappush(pq, (0, 0, sx, sy, sth, 0.0))

        came = {}
        cost = {}

        start_d = self.disc(sx, sy, sth, 0.0)
        cost[start_d] = 0

        while pq:
            f, g, x, y, th, t = heapq.heappop(pq)

            if np.hypot(x-gx, y-gy) < 1.0:
                return self.reconstruct(came, (x, y, th, t))

            for v in self.vs:
                for w in self.ws:
                    nx = x + v*np.cos(th)*self.dt
                    ny = y + v*np.sin(th)*self.dt
                    nth = wrap(th + w*self.dt)
                    nt = t + self.dt

                    if self.env.collision(nx, ny, nt):
                        continue

                    d = self.disc(nx, ny, nth, nt)
                    ng = g + self.dt

                    if d not in cost or ng < cost[d]:
                        cost[d] = ng
                        came[d] = (x, y, th, t)

                        h = self.heuristic(nx, ny, gx, gy, nt)
                        heapq.heappush(pq, (ng + h, ng, nx, ny, nth, nt))

        print("\nFAILED")
        return None

    def reconstruct(self, came, node):
        path = [node]
        x, y, th, t = node
        d = self.disc(x, y, th, t)

        while d in came:
            x, y, th, t = came[d]
            path.append((x, y, th, t))
            d = self.disc(x, y, th, t)

        return np.array(path[::-1])