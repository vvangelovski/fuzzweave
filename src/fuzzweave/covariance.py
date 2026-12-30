"""Optional active update for full covariance CMA-ES on the unit box."""

from math import sqrt
from random import Random

import numpy as np

from .search import Vector


class CMA:
    def __init__(self, n: int, size: int) -> None:
        self.n = n
        self.size = size
        self.mu = size // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        m = self.m = float(1 / (self.w @ self.w))
        self.cc = (4 + m / n) / (n + 4 + 2 * m / n)
        self.cs = (m + 2) / (n + m + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + m)
        self.cm = min(1 - self.c1, 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.damp = 1 + 2 * max(0.0, sqrt(max(0.0, (m - 1) / (n + 1))) - 1) + self.cs
        self.chi = sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean = np.full(n, 0.5)
        self.sigma = 0.25
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self.c = np.eye(n)
        self.t = 0

    def ask(self, rng: Random, *, reflect: bool = False) -> list[Vector]:
        d, b = np.linalg.eigh(self.c)
        s = np.sqrt(np.maximum(d, 1e-20))
        self.inv = (b / s) @ b.T
        z = np.asarray(
            [[rng.gauss(0, 1) for _ in range(self.n)] for _ in range(self.size)]
        )
        xs = self.mean + self.sigma * (z * s) @ b.T
        if reflect:
            xs = 1.0 - np.abs(np.mod(xs, 2.0) - 1.0)
        return [tuple(map(float, row)) for row in np.clip(xs, 0.0, 1.0)]

    def tell(
        self, xs: list[Vector], losses: list[float], *, negative: bool = False
    ) -> None:
        self.t += 1
        chosen = np.asarray(xs)[np.argsort(losses, kind="stable")[: self.mu]]
        y = (chosen - self.mean) / self.sigma
        move = self.w @ y
        self.mean = self.w @ chosen
        cs, cc = self.cs, self.cc
        self.ps = (1 - cs) * self.ps + sqrt(cs * (2 - cs) * self.m) * (self.inv @ move)
        length = float(np.linalg.norm(self.ps))
        active = (
            length / sqrt(1 - (1 - cs) ** (2 * self.t))
            < (1.4 + 2 / (self.n + 1)) * self.chi
        )
        self.pc = (1 - cc) * self.pc + active * sqrt(cc * (2 - cc) * self.m) * move
        self.c = (
            (1 - self.c1 - self.cm + self.c1 * (not active) * cc * (2 - cc)) * self.c
            + self.c1 * np.outer(self.pc, self.pc)
            + self.cm * ((y.T * self.w) @ y)
        )
        if negative:
            worst = np.asarray(xs)[np.argsort(losses, kind="stable")[-self.mu :][::-1]]
            bad = (worst - (self.mean - self.sigma * move)) / self.sigma
            norm = np.sum((bad @ self.inv.T) ** 2, axis=1)
            weights = self.w * self.n / np.maximum(norm, 1e-20)
            rate = min(self.cm, 0.4 * (1 - self.cm - self.c1) / self.n)
            self.c -= rate * ((bad.T * weights) @ bad)
            eig, q = np.linalg.eigh((self.c + self.c.T) / 2)
            self.c = (q * np.maximum(eig, 1e-18)) @ q.T
        self.c = (self.c + self.c.T) / 2
        self.sigma = float(
            np.clip(
                self.sigma * np.exp(min(1.0, cs / self.damp * (length / self.chi - 1))),
                1e-12,
                1.0,
            )
        )
