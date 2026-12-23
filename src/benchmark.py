"""How good are the solvers, and how long do they take? Simple methods get the same costs and the same limits."""
import json
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

import vans as V
from costs import Costs
from network import ROOT, Data, best, solve
from quick import Quick, greedy, swap_search
from routes import dispatch_day, nearest_first, plan
from study import load


def sites(d, v):
    c = replace(Costs(), volume=v)
    vans, every = load(v, c), range(len(d.cand))
    clock = lambda f: (lambda t: (f(), time.perf_counter() - t))(time.perf_counter())
    (r, runs), whole = clock(lambda: best(d, c, vans))
    _, one = clock(lambda: solve(d, c, max(len(r["sites"]), 1), vans))
    size = d.solver
    q = Quick(d, c, vans)
    (add, added), t_add = clock(lambda: greedy(q, every))
    rng, trips = np.random.default_rng(3), []
    for _ in range(3):  # start swapping from random cities, so a good start cannot hide a weak method
        trips.append(clock(lambda: swap_search(q, every, rng.choice(len(d.cand), 3, replace=False).tolist())))
    (swap, swapped), t_swap = min(trips, key=lambda x: x[0][0])
    row = lambda total, at, s: {"total": total, "above best": total / min(r["total"], add, swap) - 1, "cities": [d.names[w] for w in sorted(at)], "seconds": s}
    return {"volume": v, "size": size, "one solve seconds": one, "exact": row(r["total"], r["sites"], whole), "add one city at a time": row(add, added, t_add), "swap cities": {**row(swap, swapped, t_swap), "worst start above best": max(x[0][0] for x in trips) / min(r["total"], add, swap) - 1}}


def routes_day(job, longer=30.0):
    """The same delivery day with four methods, from the simplest rule to a long search."""
    w, stops, v = job
    d, c, lat, lng = V._d, replace(Costs(), volume=v), np.array(stops["lat"]), np.array(stops["lng"])
    km, hours = V._r.matrix(lat, lng, w)
    a = (km, hours, np.array(stops["kg"]), np.array(stops["litres"]), c)
    out = {}
    for name, f in (("nearest stop", lambda: nearest_first(*a)), ("savings method", lambda: plan(*a)), ("savings, then 8 s of search", lambda: plan(*a, 8.0)), ("savings, then 30 s of search", lambda: plan(*a, longer))):
        t = time.perf_counter()
        r = f()
        out[name] = {"cost": r[0], "km": r[1], "vans": len(r[2]), "seconds": time.perf_counter() - t}
    return {"city": d.names[w], "stops": len(lat) - 1, "methods": out}


def day_jobs(d, v=5, each=6):
    """Fresh days for the cities that get vans, chosen at random rather than the ones shown elsewhere."""
    c, rng, jobs = replace(Costs(), volume=v), np.random.default_rng(29), []
    for o in solve(d, c, 2, load(v, c))["vans"]:
        z = d.orders[d.orders.zone.isin(o["zones"])]
        leaves = dispatch_day(z.ordered, o["per_week"])
        days, here = np.array(sorted(leaves.unique())), d.cand.loc[o["w"]]
        for i in rng.choice(len(days) - v, each, replace=False):
            day = z[leaves.isin(days[i:i + v])]
            jobs.append((o["w"], {"lat": [here.lat, *day.lat], "lng": [here.lng, *day.lng], "kg": day.kg.tolist(), "litres": day.litres.tolist()}, v))
    return jobs


def main():
    d = Data()
    out = {"sites": [sites(d, v) for v in (5, 7, 10)]}  # one at a time, so the clock is fair
    for x in out["sites"]:
        print(json.dumps(x, ensure_ascii=False))
    with Pool(8, V.start) as pool:
        days = pool.map(routes_day, day_jobs(d), 1)
    names = list(days[0]["methods"])
    total = {n: {k: sum(x["methods"][n][k] for x in days) for k in ("cost", "km", "vans", "seconds")} for n in names}
    out["routes"] = {"days": len(days), "stops": [x["stops"] for x in days], "methods": {n: {**t, "above best": t["cost"] / total[names[-1]]["cost"] - 1, "seconds": t["seconds"] / len(days)} for n, t in total.items()}}
    json.dump(out, open(ROOT / "outputs/benchmark.json", "w"), indent=1)
    print(json.dumps(out["routes"], indent=1))


if __name__ == "__main__":
    main()
