"""Plan van routes: which van visits which stops, and in what order."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2 as E

from prepare import haversine

ROOT = Path(__file__).resolve().parents[1]


MIN_KM, MIN_HOURS = 0.4, 0.02  # two customers in one postcode share a map point but not a doorstep


def hops(ship, cand, rng, cities=8, runs=2, size=90):
    """Real road length of short hops: chain nearby customers together and ask for the driven route."""
    from distances import ask
    legs = []
    for _, c in cand.head(cities).iterrows():
        near = ship[haversine(c.lat, c.lng, ship.to_lat, ship.to_lng) < 35].drop_duplicates("to_zip")
        for _ in range(runs):
            p = near.iloc[rng.choice(len(near), min(size, len(near)), replace=False)]
            pts, left = p[["to_lat", "to_lng"]].to_numpy(), list(range(1, len(p)))
            chain = [0]
            while left:
                j = left[int(np.argmin(haversine(*pts[chain[-1]], pts[left, 0], pts[left, 1])))]
                chain.append(j); left.remove(j)
            pts = pts[chain]
            r = ask("/route/v1/driving/" + ";".join(f"{b:.5f},{a:.5f}" for a, b in pts) + "?overview=false&continue_straight=false")
            line = haversine(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1])
            legs.append(np.c_[line, [[x["distance"] / 1000, x["duration"] / 3600] for x in r["routes"][0]["legs"]]])
    return np.vstack(legs)


def calibrate(ship, cand, per_area=90, cities=8):
    """Learn how much longer real roads are than straight lines, and how fast they are, near big cities."""
    from distances import table
    rng, pairs = np.random.default_rng(7), []
    for _, c in cand.head(cities).iterrows():
        near = ship[haversine(c.lat, c.lng, ship.to_lat, ship.to_lng) < 110]
        p = near.iloc[rng.choice(len(near), min(per_area, len(near)), replace=False)]
        pts = list(zip(p.to_lat, p.to_lng)); half = len(pts) // 2
        km, hours = table(pts[:half], pts[half:])
        line = haversine(p.to_lat.to_numpy()[:half, None], p.to_lng.to_numpy()[:half, None], p.to_lat.to_numpy()[half:], p.to_lng.to_numpy()[half:])
        pairs.append(np.c_[line.ravel(), km.ravel(), hours.ravel()])
    far, short = np.vstack(pairs), hops(ship, cand, rng)
    d = pd.DataFrame(np.vstack([far[far[:, 0] >= 8], short[short[:, 0] < 8]]), columns=["line", "km", "hours"]).dropna()
    d["band"] = pd.cut(d.line, [0, 0.5, 1, 2, 4, 8, 15, 30, 60, 100, 250])
    m = d.groupby("band", observed=True).agg(line=("line", "mean"), km=("km", "mean"), hours=("hours", "mean"), pairs=("km", "size"))
    out = {"line": [0, *m.line], "km": [MIN_KM, *m.km], "hours": [MIN_HOURS, *m.hours], "pairs": int(len(d))}
    json.dump(out, open(ROOT / "data/local_roads.json", "w"), indent=1)
    return m


def city_factors(ship, cand, reach_km=50, size=130, tries=2, fewest=250):
    """Some cities have harder roads than the average curve says: Rio has a bay and mountains.

    Plan vans for random customers around each city, drive those routes on the real map, and keep the ratio.
    """
    from costs import Costs
    from distances import ask
    rng, roads, out = np.random.default_rng(17), Roads(cities=False), {}
    for w, c in cand.iterrows():
        near = ship[haversine(c.lat, c.lng, ship.to_lat, ship.to_lng) < reach_km]
        if len(near) < fewest:  # too few orders for own vans
            continue
        est, real = np.zeros(2), np.zeros(2)
        for _ in range(tries if len(near) >= 2000 else 1):
            p = near.iloc[rng.choice(len(near), min(size, len(near)), replace=False)]
            lat, lng = np.r_[c.lat, p.to_lat], np.r_[c.lng, p.to_lng]
            km, hours = roads.matrix(lat, lng)
            for r in plan(km, hours, p.kg.to_numpy(), p.litres.to_numpy(), Costs(), 2)[2]:
                loop = np.array([*r, 0])
                leg = ask("/route/v1/driving/" + ";".join(f"{lng[i]:.5f},{lat[i]:.5f}" for i in loop) + "?overview=false&continue_straight=false")["routes"][0]
                est += km[loop[:-1], loop[1:]].sum(), hours[loop[:-1], loop[1:]].sum()
                real += leg["distance"] / 1000, leg["duration"] / 3600
        out[str(w)] = {"city": c.to_city, "km": real[0] / est[0], "hours": real[1] / est[1], "sample_km": real[0]}
        print(c.to_city, len(near), {k: round(v, 3) for k, v in out[str(w)].items() if k != "city"}, flush=True)
    return out


class Roads:
    def __init__(self, path=ROOT / "data/local_roads.json", cities=True):
        self.t = json.loads(Path(path).read_text(encoding="utf-8"))
        self.city = self.t.get("cities", {}) if cities else {}

    def matrix(self, lat, lng, w=None):
        """Estimated road km and free-flow hours between all points. w: the candidate city, for its own correction."""
        lat, lng = np.asarray(lat, float), np.asarray(lng, float)
        line = haversine(lat[:, None], lng[:, None], lat, lng)
        x, last = self.t["line"], self.t["line"][-1]
        scale = np.maximum(line / last, 1)
        own = self.city.get(str(w), {})
        out = [np.interp(line, x, self.t[k]) * scale * own.get(k, 1) for k in ("km", "hours")]
        for m in out:
            np.fill_diagonal(m, 0)
        return tuple(out)

    def one_way(self, lat, lng, to_lat, to_lng, w=None):
        """Estimated free-flow hours from one place to many."""
        line, x = haversine(lat, lng, to_lat, to_lng), self.t["line"]
        return np.interp(line, x, self.t["hours"]) * np.maximum(line / x[-1], 1) * self.city.get(str(w), {}).get("hours", 1)


def travel_times(hours, c):
    """Shift time used by each leg: driving in traffic plus the stop at its end."""
    t = hours * c.traffic + c.stop_minutes / 60
    t[:, 0] = hours[:, 0] * c.traffic
    return t


def plan(km, hours, kg, litres, c, seconds=0, spare=1):
    """Cheapest set of vans and routes found. Point 0 is the warehouse. Returns cost, km, routes."""
    n = len(km)
    if n < 2:
        return 0.0, 0.0, []
    t = travel_times(hours, c)
    cost = np.rint(km * c.van_km * 100).astype(int)
    mins = np.ceil(t * 600).astype(int)
    vans = int(max(np.sum(kg) / c.van_kg, np.sum(litres) / c.van_litres, (t[1:, 0].mean() + np.partition(t[:, 1:] + np.eye(n)[:, 1:] * 99, 1, axis=0)[0].sum()) / c.shift_hours) * 2.0) + 4
    vans = min(vans * spare, n - 1)
    mgr = pywrapcp.RoutingIndexManager(n, vans, 0)
    m = pywrapcp.RoutingModel(mgr)
    m.SetArcCostEvaluatorOfAllVehicles(m.RegisterTransitMatrix(cost.tolist()))
    m.SetFixedCostOfAllVehicles(int(c.van_day * 100))
    m.AddDimension(m.RegisterTransitMatrix(mins.tolist()), 0, int(c.shift_hours * 600), True, "time")
    for name, need, cap in (("kg", kg, c.van_kg), ("litres", litres, c.van_litres)):
        load = [0, *np.ceil(np.minimum(need, cap) * 10).astype(int).tolist()]
        m.AddDimension(m.RegisterUnaryTransitVector(load), 0, int(cap * 10), True, name)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = E.FirstSolutionStrategy.SAVINGS if n > 2 else E.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    if seconds:
        p.local_search_metaheuristic = E.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        p.time_limit.FromMilliseconds(int(seconds * 1000))
    else:
        p.time_limit.FromMilliseconds(4000 * spare)
    s = m.SolveWithParameters(p)
    if s is None:  # spread-out days can need more vans, and busy ones more time
        return plan(km, hours, kg, litres, c, seconds, spare * 3) if spare < 27 else None
    routes = []
    for v in range(vans):
        i, r = m.Start(v), []
        while not m.IsEnd(i):
            r.append(mgr.IndexToNode(i)); i = s.Value(m.NextVar(i))
        if len(r) > 1:
            routes.append(r)
    length = sum(km[a, b] for r in routes for a, b in zip(r, [*r[1:], 0]))
    return len(routes) * c.van_day + length * c.van_km, float(length), routes


def nearest_first(km, hours, kg, litres, c):
    """The simple rule: always drive to the closest remaining stop, go home when the van or shift is full."""
    t, left, length, routes = travel_times(hours, c), set(range(1, len(km))), 0.0, []
    while left:
        at, used, w, l, r = 0, 0.0, 0.0, 0.0, [0]
        while True:
            fits = [j for j in left if used + t[at, j] + t[j, 0] <= c.shift_hours and w + kg[j - 1] <= c.van_kg and l + litres[j - 1] <= c.van_litres]
            if not fits:
                break
            j = min(fits, key=lambda x: km[at, x])
            used, w, l, length = used + t[at, j], w + kg[j - 1], l + litres[j - 1], length + km[at, j]
            left.remove(j); r.append(j); at = j
        if len(r) == 1:
            return None
        length += km[at, 0]; routes.append(r)
    return len(routes) * c.van_day + length * c.van_km, length, routes


def dispatch_day(ordered, per_week):
    """The day each order leaves: weekdays, or twice a week (Tuesday and Friday)."""
    d = ordered.dt.dayofweek
    wait = d.map({5: 2, 6: 1}).fillna(0) if per_week == 5 else d.map({0: 1, 1: 0, 2: 2, 3: 1, 4: 0, 5: 3, 6: 2})
    return ordered + pd.to_timedelta(wait, unit="D")


if __name__ == "__main__":
    ship, cand, path = pd.read_parquet(ROOT / "data/shipments.parquet"), pd.read_csv(ROOT / "data/candidates.csv"), ROOT / "data/local_roads.json"
    if "cities" not in sys.argv:
        m = calibrate(ship, cand); m["detour"], m["kmh"] = m.km / m.line, m.km / m.hours
        print(m.round(2).to_string())
    curve = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**curve, "cities": city_factors(ship, cand)}, indent=1), encoding="utf-8")
