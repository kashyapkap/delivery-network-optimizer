"""Which warehouses hold up best when demand and costs turn out differently from the plan?

Warehouses are chosen once, before the future is known. Areas and vans are re-planned in each future.
"""
import json
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import vans as V
from costs import Costs
from network import ROOT, best
from prepare import REGION
from quick import Quick, shifted, subsets, swap_search
from study import RANGES, load

VOLUMES, DESIGN, FRESH = (5, 7, 10), 300, 300


def seen_changes(d):
    """What really moved during the year: where orders come from, and how busy each month was."""
    region = d.orders.state.map(REGION).fillna("Other")
    late = region[d.orders.ordered >= "2018-06-01"].value_counts(normalize=True) / region.value_counts(normalize=True)
    month = d.orders.groupby(d.orders.ordered.dt.to_period("M")).size()
    share = pd.crosstab(d.orders.ordered.dt.to_period("M"), region, normalize="index")
    return {"drift": late.to_dict(), "quietest": float(month.min() / month.mean()), "busiest": float(month.max() / month.mean()),
            "first month share": share.iloc[0].to_dict(), "last month share": share.iloc[-1].to_dict()}


def multipliers(d, seen, drift):
    """drift 0: the year's average pattern. 1: June to August 2018. 3: the same shift, three times as far."""
    m = 1 + drift * (d.zone.state.map(REGION).fillna("Other").map(seen["drift"]).to_numpy() - 1)
    m = np.maximum(m, 0.1)
    return m * d.count.sum() / (m * d.count).sum()


def density(volumes=(5, 7, 10)):
    """How stops per van and km per order change as orders get denser, from the routes already planned."""
    rows = []
    for v in volumes:
        rows += [{"key": (o["w"], o["per_week"], len(o["zones"]), o["refined"]), "x": np.log(v), "n": o["orders"], "stops": np.log(o["stops_per_van"]), "km": np.log(o["km_per_order"])} for o in load(v, Costs()) if o["vans_per_day"] >= 2]
    t = pd.DataFrame(rows)
    t = t[t.groupby("key").x.transform("size") > 1]
    t[["x", "stops", "km"]] -= t.groupby("key")[["x", "stops", "km"]].transform("mean")
    t["w"] = [k[0] for k in t.key]
    slope = lambda g: {k: float((g.n * g.x * g[k]).sum() / (g.n * g.x ** 2).sum()) for k in ("stops", "km")}  # busy options count more
    return {"all": slope(t), **{str(w): slope(g) for w, g in t.groupby("w") if len(g) >= 6}}


def reprice(vans, d0, d, c, planned, power):
    """Van options for a different demand: denser orders mean fuller vans and shorter hops."""
    out = []
    for o in vans:
        orders = d.count[o["zones"]].sum() * c.volume
        r = orders / (d0.count[o["zones"]].sum() * planned)
        p = power.get(str(o["w"]), power["all"])
        per = c.van_day / (o["stops_per_van"] * r ** p["stops"]) + c.van_km * o["km_per_order"] * r ** p["km"]
        out.append({**o, "cost": float(orders * per)})
    return out


def density_check(power, near=5, far=10):
    """Guess van cost at one volume from routes planned at another, and compare with routes really planned there."""
    key, c = (lambda o: (o["w"], o["per_week"], len(o["zones"]))), Costs()
    a, b, off, size = {key(o): o for o in load(near, c)}, load(far, c), [], []
    per = lambda o, f, p: c.van_day / (o["stops_per_van"] * f ** p["stops"]) + c.van_km * o["km_per_order"] * f ** p["km"]
    for o in b:
        t = a.get(key(o))
        if t and t["refined"] and o["refined"]:
            p = power.get(str(o["w"]), power["all"])
            off.append(per(o, near / far, p) / per(t, 1, p) - 1); size.append(o["orders"])
    return {"options": len(off), "average miss": float(np.average(np.abs(off), weights=size)), "bias": float(np.average(off, weights=size))}


def draw(rng, seen):
    """One possible future: nine costs, total demand and the regional pattern all differ from the plan."""
    return {"costs": {k: float(rng.uniform(*r)) for k, r in RANGES.items()}, "demand": float(rng.uniform(seen["quietest"], seen["busiest"])), "drift": float(rng.uniform(0, 3))}


def setting(f, planned, seen, power):
    d0 = V._d
    c = replace(Costs(), volume=planned * f["demand"], **f["costs"])
    d = shifted(d0, multipliers(d0, seen, f["drift"]))
    return d, c, reprice(load(planned, c), d0, d, c, planned, power)


def exact(f, planned, seen, power):
    """The solver's best plan for one future, and the quick method's cost for the same sites."""
    d, c, vans = setting(f, planned, seen, power)
    r = best(d, c, vans, gap=2e-3)[0]
    return r["sites"], r["total"], Quick(d, c, vans).cost(r["sites"])


def price_sets(f, planned, seen, power, sets):
    q = Quick(*setting(f, planned, seen, power))
    return [q.cost(s) for s in sets]


def closures(planned, sites):
    """Extra cost while one warehouse is shut for a month and its rent is still paid."""
    d, c = V._d, replace(Costs(), volume=planned)
    q, out = Quick(d, c, load(planned, c)), []
    q.c = replace(c, holding=0.0)  # stock is already bought, so leave it out of a one-month comparison
    normal = q.cost(sites)
    for w in sites:
        rest = q.cost([s for s in sites if s != w]) + q.fixed[w]
        out.append({"city": d.names[w], "extra": (rest - normal) / 12, "month": normal / 12})
    return out


def judge(cost, low, sets, names, sites):
    """How a set of warehouses does over all futures. cost: futures x sets. low: best possible in each."""
    i = sets.index(tuple(sorted(sites)))
    none, regret = cost[:, sets.index(())], 100 * (cost[:, i] / low - 1)
    return {"cities": [names[w] for w in sorted(sites)], "average_cost": float(cost[:, i].mean()), "average_regret": float(regret.mean()), "bad_regret": float(np.percentile(regret, 95)), "worst_regret": float(regret.max()),
            "loses_to_none": float((cost[:, i] > none).mean()), "average_saving": float(100 * (1 - cost[:, i].sum() / none.sum()))}


def main():
    V.start()
    d, t0 = V._d, time.time()
    seen, power, rng = seen_changes(d), density(), np.random.default_rng(21)
    design, fresh = ([draw(rng, seen) for _ in range(n)] for n in (DESIGN, FRESH))
    planned_sites = {p["volume"]: p["ours"]["sites"] for p in json.load(open(ROOT / "outputs/plans.json")) if p["direct allowed"]}
    out = {"seen": seen, "power": power["all"], "density check": density_check(power), "design": DESIGN, "fresh": FRESH, "volumes": {}}
    with Pool(12, V.start) as pool:
        for v in VOLUMES:
            solved = pool.starmap(exact, [(f, v, seen, power) for f in design[:40]], 1)
            gap = max(abs(b / a - 1) for _, a, b in solved)
            # cities that are best in some future, then every combination of up to five of them
            cities = sorted({w for s, _, _ in solved for w in s} | set(planned_sites[v]) | {0, 1, 2, 7})
            sets = subsets(cities, 5)
            run = lambda futures, s: np.array(pool.starmap(price_sets, [(f, v, seen, power, s) for f in futures], 2))
            a = run(design, sets)
            low = a.min(1)
            cheapest, safest = int(a.mean(0).argmin()), int((a / low[:, None]).max(0).argmin())
            # does any of the other 52 cities improve the winner, by joining it or replacing a member?
            win = sets[cheapest]
            more = [tuple(sorted({*win, w})) for w in range(len(d.cand)) if w not in cities] + [tuple(sorted({*(x for x in win if x != o), w})) for o in win for w in range(len(d.cand)) if w not in cities]
            extra = run(design, more).mean(0)
            b = run(fresh, sets)
            low = b.min(1)
            pair = b[:, sets.index(tuple(sorted(planned_sites[v])))] - b[:, cheapest]
            show = {"planned for one future": planned_sites[v], "best on average": sets[cheapest], "smallest worst case": sets[safest], "open nothing": []}
            size = {k: min((s for s in sets if len(s) == k), key=lambda s: a[:, sets.index(s)].mean()) for k in range(1, 5)}
            out["volumes"][v] = {"cities compared": [d.names[w] for w in cities], "sets compared": len(sets), "robust plan is cheaper by": float(pair.mean()), "give or take": float(1.96 * pair.std() / len(pair) ** 0.5), "quick against solver": gap,
                                 "outside city would help": bool(extra.min() < a.mean(0).min()), "plans": {k: judge(b, low, sets, d.names, s) for k, s in show.items()},
                                 "by size": {k: judge(b, low, sets, d.names, s) for k, s in size.items()}, "nothing is cheapest": float((b.argmin(1) == sets.index(())).mean()),
                                 "chosen": {d.names[w]: float(np.mean([w in sets[i] for i in b.argmin(1)])) for w in cities}}
            print(f"x{v}: {len(cities)} cities, {len(sets)} sets, quick vs solver {gap:.2%}, {time.time() - t0:.0f}s", json.dumps(out["volumes"][v]["plans"], ensure_ascii=False, indent=1), out["volumes"][v]["by size"], out["volumes"][v]["chosen"], out["volumes"][v]["outside city would help"], sep="\n", flush=True)
    out["closures"] = closures(10, planned_sites[10])
    json.dump(out, open(ROOT / "outputs/robust.json", "w"), indent=1)
    print(seen, power, out["density check"], out["closures"], sep="\n")


if __name__ == "__main__":
    main()
