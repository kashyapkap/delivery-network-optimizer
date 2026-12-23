"""What does faster delivery cost? Find the best network as slow deliveries matter more and more."""
import json
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import vans as V
from costs import Costs
from network import ROOT, best, unit_costs
from prepare import REGION, haversine
from study import load

DAYS, SLOW, VAN_SHARE = 7, 21, 0.95  # the van share is an assumption: one order in twenty misses its first visit
KNOTS = (0, 30, 100, 300, 600, 1000, 1500)
REGIONS = ("São Paulo", "Rio de Janeiro", "Minas Gerais", "South", "Northeast", "Other")
VOLUMES, PRICES = (1, 5, 10), (0, 2, 4, 6, 8, 10, 15, 20, 30, 50)


def inputs(km, region):
    km = np.minimum(np.asarray(km, float), 3000)
    pieces = [np.clip(km - a, 0, b - a) / 100 for a, b in zip(KNOTS, (*KNOTS[1:], np.inf))]
    return np.stack([*pieces, *[(np.asarray(region) == r).astype(float) for r in REGIONS]], -1)


def fit(X, y, ridge=1.0):
    """Logistic regression by Newton steps."""
    b = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(b)), X.T @ (y - p) - ridge * b)
    return b


def chance(b, km, region):
    return 1 / (1 + np.exp(-inputs(km, region) @ b))


def parcels(d):
    s = d.ship[d.ship.transit_days.between(0, 60)]
    return s.km_line.to_numpy(), s.to_state.map(REGION).fillna("Other").to_numpy(), s.transit_days.to_numpy(), s.ordered.to_numpy()


def check(d):
    """Hide a random third of real parcels, predict them, and compare by distance and region."""
    km, region, days, when = parcels(d)
    hide, out = np.random.default_rng(5).random(len(km)) < 1 / 3, {}
    for name, y in (("fast", days <= DAYS), ("slow", days > SLOW)):
        p = chance(fit(inputs(km[~hide], region[~hide]), y[~hide].astype(float)), km[hide], region[hide])
        t = pd.DataFrame({"band": pd.cut(km[hide], [-1, 30, 100, 300, 600, 1000, 1500, 9999]).astype(str), "region": region[hide], "real": y[hide].astype(float), "guess": p})
        g = t.groupby(["band", "region"]).agg(real=("real", "mean"), guess=("guess", "mean"), n=("real", "size"))
        g = g[g.n >= 200]
        out[name] = {"parcels": int(hide.sum()), "real": float(y[hide].mean()), "guess": float(p.mean()), "average gap in points": float(100 * np.average(abs(g.real - g.guess), weights=g.n)), "groups": len(g)}
    out["fast by quarter"] = {str(k): float(v) for k, v in pd.Series(days <= DAYS).groupby(pd.Series(when).dt.to_period("Q")).mean().items()}
    return out


def shares(d, longer):
    """Chance of a fast (or slow) parcel for every area from every city, and from today's sellers in the last column."""
    km, region, days, _ = parcels(d)
    b = fit(inputs(km, region), (days > SLOW if longer else days <= DAYS).astype(float))
    to = d.zone.state.map(REGION).fillna("Other").to_numpy()
    line = haversine(d.zone.lat.to_numpy()[:, None], d.zone.lng.to_numpy()[:, None], d.cand.lat.to_numpy(), d.cand.lng.to_numpy())
    own = np.stack([chance(b, line[:, w], to) for w in range(len(d.cand))], 1)
    s = d.ship
    now = chance(b, s.km_line, s.to_state.map(REGION).fillna("Other").to_numpy())
    n = np.bincount(s.to_zone, minlength=len(d.zone))
    direct = np.bincount(s.to_zone, now, len(d.zone)) / np.maximum(n, 1)
    return np.c_[own, direct]


def reached(d, r, share, by_van):
    p = share[np.arange(len(d.zone)), r["to"]].copy()
    for o in r["vans"]:
        p[o["zones"]] = by_van
    return float((p * d.count).sum() / d.count.sum())


def with_penalty(d, c, u, vans, fast, price):
    """Add a price for every order that takes longer than a week, so the solver weighs speed against money."""
    n = d.count * c.volume * price
    late = n[:, None] * (1 - fast)
    priced = {**u, "parcel": u["parcel"] + late[:, :-1], "direct": u["direct"] + late[:, -1]}
    return priced, [{**o, "cost": o["cost"] + float(n[o["zones"]].sum() * (1 - VAN_SHARE))} for o in vans]


def cheapest(v, price):
    """Best network when each slow order is worth `price` reais, reported with its real cost only."""
    d, c = V._d, replace(Costs(), volume=v)
    fast, slow, u, vans = shares(d, False), shares(d, True), unit_costs(d, c), load(v, c)
    pu, pv = with_penalty(d, c, u, vans, fast, price)
    r = best(d, c, pv, u=pu, gap=2e-3)[0]
    quick, share = d.count.sum() * v, reached(d, r, fast, VAN_SHARE)
    return {"volume": v, "price": price, "cities": [d.names[w] for w in r["sites"]], "total": r["total"] - (1 - share) * quick * price, "fast": share, "slow": reached(d, r, slow, 0.0),
            "van_share": r["van_share"], "direct_share": r["direct_share"], "orders": float(quick)}


def main():
    V.start()
    d, t = V._d, time.time()
    fast, slow = shares(d, False)[:, -1], shares(d, True)[:, -1]
    with Pool(12, V.start) as pool:
        plans = pool.starmap(cheapest, [(v, float(p)) for v in VOLUMES for p in PRICES], 1)
    for p in plans:
        base = next(f for f in plans if f["volume"] == p["volume"] and f["price"] == 0)
        p["extra"], gained = p["total"] - base["total"], (p["fast"] - base["fast"]) * p["orders"]
        p["per extra fast order"] = p["extra"] / gained if gained > 1 else 0.0
        print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in p.items()})
    mean = lambda x: float((x * d.count).sum() / d.count.sum())
    out = {"days": DAYS, "slow": SLOW, "van share": VAN_SHARE, "direct fast": mean(fast), "direct slow": mean(slow), "check": check(d), "plans": plans}
    json.dump(out, open(ROOT / "outputs/service.json", "w"), indent=1)
    print(out["direct fast"], out["direct slow"], json.dumps(out["check"], indent=1), f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
