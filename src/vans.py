"""Price own-van delivery around every candidate city by planning real days of orders."""
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from costs import Costs
from network import ROOT, Data, unit_costs
from routes import Roads, dispatch_day, plan

RADII, PER_WEEK = (25, 50, 80, 120, 170), (5, 2)
_d = _r = None


def start():
    global _d, _r
    _d, _r = Data(), Roads()


def sample_days(days, volume, count):
    """Evenly spread dispatch days. For higher volume, each one pools that many real days."""
    k = max(1, int(round(volume)))
    at = np.linspace(0, len(days) - k, count).round().astype(int)
    return [days[i:i + k] for i in at]


def price(job):
    """Yearly cost of one option: average routed cost per order, times orders per year."""
    w, zones, per_week, c, count, seconds = job
    o = _d.orders[_d.orders.zone.isin(zones)]
    leaves = dispatch_day(o.ordered, per_week)
    days = np.array(sorted(dispatch_day(_d.orders.ordered, per_week).unique()))
    here = _d.cand.loc[w]
    cost = km = stops = vans = 0
    for group in sample_days(days, c.volume, count):
        day = o[leaves.isin(group)]
        if day.empty:
            continue
        k, h = _r.matrix(np.r_[here.lat, day.lat], np.r_[here.lng, day.lng], w)
        r = plan(k, h, day.kg.to_numpy(), day.litres.to_numpy(), c, seconds)
        if r is None:
            return None
        cost += r[0]; km += r[1]; stops += len(day); vans += len(r[2])
    if not stops:
        return None
    per = cost / stops
    return {"w": int(w), "zones": np.asarray(zones).tolist(), "per_week": per_week, "cost": float(per * len(o) * c.volume), "per_order": per,
            "km_per_order": km / stops, "stops_per_van": stops / vans, "vans_per_day": vans / count}


def too_far(d, roads, c, w):
    """Areas with a customer no van could reach and return from in one shift. They stay with the parcel carrier."""
    here, o = d.cand.loc[w], d.orders
    hours = roads.one_way(here.lat, here.lng, o.lat, o.lng, w)
    return np.unique(o.zone[2 * hours * c.traffic + c.stop_minutes / 60 > c.shift_hours])


def jobs(d, c, count, seconds=0):
    """Options worth pricing: skip those that lose to the parcel carrier even with full vans."""
    u, out, roads = unit_costs(d, c), [], Roads()
    for w in range(len(d.cand)):
        seen, skip = set(), too_far(d, roads, c, w)
        for radius in RADII:
            zones = np.setdiff1d(np.flatnonzero((d.km[w] <= radius) & (d.count > 0)), skip)
            if len(zones) == 0 or len(zones) in seen:
                continue
            seen.add(len(zones))
            carrier = u["parcel"][zones, w].sum()
            orders = d.count[zones].sum() * c.volume
            for per_week in PER_WEEK:
                trips = max(orders / (c.shift_hours * 60 / c.stop_minutes), 52 * per_week * (1 - np.exp(-orders / 52 / per_week)))
                if trips * c.van_day < carrier:
                    out.append((w, zones, per_week, c, count, seconds))
    return out


def options(c, pool, d, count=None):
    todo = jobs(d, c, count or max(4, int(round(8 / np.sqrt(c.volume)))))
    todo.sort(key=lambda j: -d.count[j[1]].sum())
    out = [o for o in pool.imap_unordered(price, todo) if o]
    if len(out) < len(todo):
        print(f"warning: {len(todo) - len(out)} van options could not be planned", flush=True)
    return out


if __name__ == "__main__":
    d = Data()
    with Pool(10, start) as pool:
        for v in map(float, sys.argv[1:] or ("1", "2", "3", "5", "10")):
            t = time.time(); o = options(replace(Costs(), volume=v), pool, d)
            json.dump(o, open(ROOT / f"data/van_options_{v:g}.json", "w"))
            print(f"volume x{v:g}: {len(o)} options priced in {time.time() - t:.0f}s", flush=True)
