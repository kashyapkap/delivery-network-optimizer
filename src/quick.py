"""Cost of a given set of warehouses without a solver, fast enough to try thousands of sets.

With the sites fixed, each area simply takes its cheapest service, and each site its best van option.
"""
import copy
import itertools

import numpy as np

from network import extra_stock, fixed_cost, unit_costs


def shifted(d, mult):
    """The same year of data with demand in each area multiplied, for example to move orders between regions."""
    s = copy.copy(d)
    m = np.asarray(mult, float)
    s.flow, s.parcel = d.flow * m[:, None], d.parcel * m[:, None]
    s.count, s.direct, s.goods = d.count * m, d.direct * m, d.goods * m
    s.value = float(d.value * s.goods.sum() / d.goods.sum())
    return s


class Quick:
    def __init__(self, d, c, vans=(), u=None):
        u = u or unit_costs(d, c)
        self.d, self.c, self.direct, self.fixed = d, c, u["direct"], fixed_cost(d, c)
        self.base = u["inbound"] + u["handling"]
        self.full = self.base + u["parcel"]
        self.vans = {}
        for w in {o["w"] for o in vans}:
            mine = [o for o in vans if o["w"] == w]
            mask = np.zeros((len(mine), len(self.direct)))
            for row, o in zip(mask, mine):
                row[o["zones"]] = 1
            self.vans[w] = mask, mask @ self.base[:, w] + [o["cost"] for o in mine]

    def cost(self, sites, allow_direct=True, detail=False):
        sites, n = list(sites), len(self.direct)
        if not sites:
            return float(self.direct.sum())
        pick = np.c_[self.full[:, sites], self.direct if allow_direct else np.full(n, np.inf)]
        at = pick.argmin(1)
        cost, to = pick[np.arange(n), at], np.array([*sites, len(self.fixed)])[at]
        total, taken = cost.sum() + self.fixed[sites].sum(), np.zeros(n)
        for w in sites:
            if w not in self.vans:
                continue
            mask, price = self.vans[w]
            gain = mask @ cost - price
            gain[mask @ taken > 0] = 0  # another site's vans already go there
            i = gain.argmax()
            if gain[i] > 0:
                total -= gain[i]
                taken += mask[i]
                to = np.where(mask[i] > 0, w, to)
        total = float(total + extra_stock(self.d, self.c, to, sites))
        return (total, to, taken > 0) if detail else total


def subsets(cities, most):
    return [s for k in range(most + 1) for s in itertools.combinations(cities, k)]


def greedy(q, cities, start=(), **k):
    """Keep adding the city that cuts cost most, until none does."""
    now, low = list(start), q.cost(start, **k) if start or k.get("allow_direct", True) else np.inf
    while True:
        cost, w = min((q.cost([*now, w], **k), w) for w in cities if w not in now)
        if cost >= low:
            return low, now
        now, low = [*now, w], cost


def swap_search(q, cities, start, resize=True, **k):
    """Improve a plan by swapping one city at a time, and by adding or dropping one unless resize is off."""
    now, low = sorted(start), q.cost(start, **k)
    while True:
        moves = [[*(x for x in now if x != o), w] for o in now for w in cities if w not in now]
        if resize:
            moves += [[*now, w] for w in cities if w not in now] + [[x for x in now if x != o] for o in now]
        moves = [m for m in moves if m or k.get("allow_direct", True)]
        if not moves:
            return low, now
        cost, best = min((q.cost(m, **k), sorted(m)) for m in moves)
        if cost >= low - 1e-6:
            return low, now
        now, low = best, cost
