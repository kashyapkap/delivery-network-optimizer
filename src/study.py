"""Run the full study: settle routes and sites together, compare plans, and stress-test the costs."""
import json
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import vans as V
from costs import Costs
from network import ROOT, Data, best, solve, unit_costs
from prepare import haversine
from routes import Roads, dispatch_day, nearest_first, plan

VOLUMES = (1, 2, 3, 4, 5, 7, 10)
RANGES = {"van_day": (300, 550), "van_km": (0.7, 1.5), "site_team": (90_000, 360_000), "handling": (1.5, 5.0), "collect_kg": (0.2, 0.9),
          "truck_fill": (0.25, 0.7), "holding": (0.10, 0.30), "stock_days": (15, 45), "inflation": (1.533 * 0.8, 1.533 * 1.15)}


def path(v):
    return ROOT / f"data/van_options_{v:g}.json"


def load(v, c):
    """Van options for a volume, re-costed for the given van prices (routes stay the same)."""
    out = json.load(open(path(v)))
    for o in out:
        o["cost"] = o["orders"] * c.volume * (c.van_day / o["stops_per_van"] + c.van_km * o["km_per_order"])
    return out


def small(d, r):
    """A plan without the bulky parts, ready to save."""
    name = lambda w: d.names[w]
    return {"cities": [name(w) for w in r["sites"]], "sites": r["sites"], "total": r["total"], "cost": r["cost"], "van_share": r["van_share"], "direct_share": r["direct_share"],
            "vans": [{"city": name(o["w"]), "w": o["w"], "per_week": o["per_week"], "reach_km": float(d.km[o["w"]][o["zones"]].max()), "per_order": o["cost"] / o["orders"] / o["volume"], "stops_per_van": o["stops_per_van"], "vans_per_day": o["vans_per_day"], "km_per_order": o["km_per_order"]} for o in r["vans"]]}


def settle(pool, d, again=False):
    """Price options fast, solve, then plan the leading cities' routes harder and solve again until nothing new leads.

    Leading means in the best plan for any number of sites, so close rivals get the same care as the winner.
    again: start from the saved options instead of pricing them all from scratch.
    """
    log = {}
    for v in VOLUMES:
        c, t = replace(Costs(), volume=v), time.time()
        opts = load(v, c) if again else V.options(c, pool, d)
        for o in opts:
            o["orders"], o["volume"], o["refined"] = int(d.count[o["zones"]].sum()), v, again and o["refined"]
        steps, done, seconds = [], {o["w"] for o in opts if o["refined"] and o["per_week"] == 2}, 2.0 if v < 4 else 3.0
        for turn in range(6):
            plans, leaders = zip(*pool.starmap(best_worker, [(c, opts, True), (c, opts, False)]))
            sites = set().union(*leaders)
            steps.append({"direct allowed": [d.names[w] for w in plans[0]["sites"]], "own warehouses only": [d.names[w] for w in plans[1]["sites"]], "totals": [plans[0]["total"], plans[1]["total"]]})
            redo = [o for o in opts if o["w"] in sites - done and o["per_week"] == 2] + [o for p in plans for o in p["vans"] if o["per_week"] == 5 and o["w"] in sites - done]
            if not redo:
                break
            done |= sites
            better = pool.map(V.price, [(o["w"], np.array(o["zones"]), o["per_week"], c, 6, seconds) for o in redo], chunksize=1)
            for o, b in zip(redo, better):
                if b:
                    o.update(b, refined=True)
        json.dump(opts, open(path(v), "w"))
        log[v] = steps
        print(f"x{v}: {len(opts)} options, {len(steps)} rounds, {time.time() - t:.0f}s", steps[-1], flush=True)
    json.dump(log, open(ROOT / "outputs/settling.json", "w"), indent=1)


def best_worker(c, opts, direct):
    plan, runs = best(V._d, c, opts, allow_direct=direct)
    return plan, {w for r in runs.values() for w in r["sites"]}


def compare_worker(v, direct):
    """Our plan against simpler ways of choosing, all charged the same costs."""
    d, c = V._d, replace(Costs(), volume=v)
    opts, u = load(v, c), unit_costs(V._d, c)
    ours, runs = best(d, c, opts, allow_direct=direct)
    flat, _ = best(d, c, allow_direct=direct)
    big = int(np.argmax(d.cand.orders))
    lat, lng = np.average(d.orders.lat), np.average(d.orders.lng)
    centre = int(np.argmin(haversine(lat, lng, d.cand.lat, d.cand.lng)))
    out = {"volume": v, "direct allowed": direct, "all sellers direct": float(u["direct"].sum()), "ours": small(d, ours), "by number of sites": {n: small(d, r) for n, r in runs.items()}, "parcel carrier only": small(d, flat)}
    out["one warehouse in the biggest city, carrier only"] = small(d, solve(d, c, only=[big], u=u, allow_direct=direct))
    out["one warehouse at the centre of demand, carrier only"] = small(d, solve(d, c, only=[centre], u=u, allow_direct=direct))
    n = len(ours["sites"])
    if n:
        out["biggest cities, same number, with vans"] = small(d, solve(d, c, only=list(range(n)), vans=opts, u=u, allow_direct=direct))
    if flat["sites"]:
        out["sites chosen on carrier prices, vans added later"] = small(d, solve(d, c, only=flat["sites"], vans=opts, u=u, allow_direct=direct))
    # how fast: median real days in transit by distance, or the wait for the next van
    s = d.ship[d.ship.transit_days.between(0, 60)]
    band = [0, 30, 100, 300, 600, 1000, 1500, 2000, 5000]
    med = s.groupby(pd.cut(s.km_line, band), observed=True).agg(km=("km_line", "median"), days=("transit_days", "median"))
    days = lambda km: np.interp(km, med.km, med.days)
    z, W = d.orders.zone.to_numpy(), len(d.cand)
    first = d.ship.groupby("order").km_line.first().to_numpy()
    to = ours["to"][z]
    own = haversine(d.cand.lat.to_numpy()[np.minimum(to, W - 1)], d.cand.lng.to_numpy()[np.minimum(to, W - 1)], d.orders.lat, d.orders.lng)
    t = np.where(to == W, days(first), days(own))
    for o in ours["vans"]:
        m = np.isin(z, o["zones"])
        t[m] = ((dispatch_day(d.orders.ordered, o["per_week"]) - d.orders.ordered).dt.days.to_numpy() + 0.5)[m]
    out["average days: sellers direct"], out["average days: ours"] = float(days(first).mean()), float(t.mean())
    return out


def stress_worker(v, change, direct=True):
    d, c = V._d, replace(Costs(), volume=v, **change)
    r = best(d, c, load(v, c), allow_direct=direct, gap=2e-3)[0]
    base = unit_costs(d, c)["direct"].sum()
    return {"volume": v, "change": change, "cities": [d.names[w] for w in r["sites"]], "total": r["total"], "saving_pct": float(100 * (1 - r["total"] / base)), "van_share": r["van_share"]}


def stress(pool):
    jobs = [(v, {k: x}) for v in (5, 10) for k, r in RANGES.items() for x in r]
    rng = np.random.default_rng(11)
    mixed = [(10, {k: float(rng.uniform(*r)) for k, r in RANGES.items()}) for _ in range(60)]
    single, many = pool.starmap_async(stress_worker, jobs, 1), pool.starmap_async(stress_worker, mixed, 1)
    json.dump({"single": single.get(), "mixed": many.get(), "ranges": RANGES}, open(ROOT / "outputs/stress.json", "w"), indent=1)


def day_worker(v, option, group, seconds):
    d, c = V._d, replace(Costs(), volume=v)
    o = d.orders[d.orders.zone.isin(option["zones"])]
    day = o[dispatch_day(o.ordered, option["per_week"]).isin(group)]
    here = d.cand.loc[option["w"]]
    k, h = V._r.matrix(np.r_[here.lat, day.lat], np.r_[here.lng, day.lng], option["w"])
    a = (k, h, day.kg.to_numpy(), day.litres.to_numpy(), c)
    good, simple = plan(*a, seconds), nearest_first(*a)
    pts = np.c_[np.r_[here.lat, day.lat], np.r_[here.lng, day.lng]]
    return {"city": d.names[option["w"]], "w": option["w"], "stops": len(day), "day": str(pd.Timestamp(group[0]).date()), "cost": good[0], "km": good[1], "vans": len(good[2]), "simple_cost": simple[0], "simple_km": simple[1], "simple_vans": len(simple[2]), "routes": [[pts[i].round(5).tolist() for i in r] for r in good[2]]}


def day_plans(pool, d, v=5):
    """Compare planned routes with a simple rule on fresh days, and keep one day to draw."""
    c = replace(Costs(), volume=v)
    r = solve(d, c, 2, load(v, c))  # the best two cities, close to break-even at this volume
    jobs = []
    for o in r["vans"]:
        days = np.array(sorted(dispatch_day(d.orders.ordered, o["per_week"]).unique()))
        for i in np.linspace(3, len(days) - v - 2, 8).astype(int):
            jobs.append((v, o, days[i:i + v], 8.0))
    json.dump(pool.starmap(day_worker, jobs, 1), open(ROOT / "outputs/day_routes.json", "w"))


if __name__ == "__main__":
    parts, d = sys.argv[1:] or ["settle", "compare", "stress", "days"], Data()
    with Pool(12, V.start) as pool:
        for p in parts:
            t = time.time()
            if p in ("settle", "refine"):
                settle(pool, d, again=p == "refine")
            elif p == "compare":
                r = pool.starmap(compare_worker, [(v, x) for v in reversed(VOLUMES) for x in (True, False)], 1)
                json.dump(sorted(r, key=lambda x: x["volume"]), open(ROOT / "outputs/plans.json", "w"), indent=1)
            elif p == "stress":
                stress(pool)
            else:
                day_plans(pool, d)
            print(p, f"done in {time.time() - t:.0f}s", flush=True)
    json.dump(asdict(Costs()), open(ROOT / "outputs/assumptions.json", "w"), indent=1)
