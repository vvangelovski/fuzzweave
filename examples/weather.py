"""Synthetic closed-loop irrigation experiment."""

import math
import random


def clamp(x):
    return min(1.0, max(0.0, x))


def scenarios(seed, n, shift=False, days=60):
    rng = random.Random(seed)
    cases = []
    for _ in range(n):
        scale = rng.uniform(0.8, 1.2) * (1.35 if shift else 1)
        efficiency = rng.uniform(0.75, 1)
        bias = rng.uniform(-0.06, 0.06) if shift else 0
        start = rng.uniform(0.32, 0.72)
        series = []
        for day in range(days):
            p = rng.betavariate(1, 3)
            rain = rng.uniform(0.03, 0.45) if rng.random() < p else 0
            forecast = clamp(
                0.65 * rain / 0.45 + 0.35 * p + rng.gauss(0, 0.22 if shift else 0.09)
            )
            loss = scale * (
                0.085 + 0.025 * math.sin(day * 0.21) + rng.uniform(-0.02, 0.02)
            )
            series.append((forecast, bias + rng.gauss(0, 0.02), rain - loss))
        cases.append((start, efficiency, series))
    return cases


def score(policy, cases):
    water = dry = wet = 0.0
    for m, eff, series in cases:
        for forecast, noise, net in series:
            amount = 0.28 * policy(clamp(m + noise), forecast)
            m = clamp(m + amount * eff + net)
            water += amount
            dry += max(0, 0.42 - m) ** 2
            wet += max(0, m - 0.77) ** 2
    n = sum(len(s) for _, _, s in cases)
    return ((water + 24 * dry + 8 * wet) / n, water / n, dry / n, wet / n)
