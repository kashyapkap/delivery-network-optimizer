"""Checks on the maths, the routes and the saved results. Run: python -m unittest discover tests"""
import itertools
import json
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import network as N
import robust as B
import routes as R
import service as S
import vans as V
from costs import Costs, fit_freight, freight, rent
from prepare import haversine, locate
from quick import Quick, greedy, shifted, subsets, swap_search

C = Costs()


def toy(seed=1, zones=7, sites=4):
    """A tiny made-up network, small enough to check by trying everything."""
    g = np.random.default_rng(seed)
    count = g.integers(500, 9000, zones)
    return SimpleNamespace(zone=pd.DataFrame({"zone": range(zones)}), cand=pd.DataFrame({"to_state": ["SP", "RJ", "PB", "CE"][:sites]}), km=g.uniform(20, 2500, (sites, zones)),
                           flow=g.uniform(0, 3000, (zones, zones)), count=count, parcel=count[:, None] * g.uniform(8, 30, (zones, sites)), direct=count * g.uniform(12, 40, zones), goods=count * 130.0, value=float(count.sum() * 130))


def near(a, b, rel=1e-6, abs=1e-9):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ship = pd.read_parquet(ROOT / "data/shipments.parquet")

    def test_distance_is_right(self):
        assert near(haversine(-23.5505, -46.6333, -22.9068, -43.1729), 361, abs=3)  # Sao Paulo to Rio

    def test_postcode_uses_median_and_falls_back(self):
        geo = pd.DataFrame({"zip": ["01001", "01001", "01001", "01002"], "lat": [-23.5, -23.5, 40.0, -23.6], "lng": [-46.6, -46.6, -46.6, -46.7]})
        p = locate(geo, pd.Index(["01001", "01009"]))
        assert p.lat["01001"] == -23.5 and -23.6 <= p.lat["01009"] <= -23.5

    def test_freight_never_falls_with_distance_or_weight(self):
        k = fit_freight(self.ship.sample(20000, random_state=1))
        assert (np.diff(freight(k, np.arange(0, 3000, 25), 2.0, False)) >= -1e-9).all()
        assert (np.diff(freight(k, 500.0, np.arange(0.1, 60, 0.5), False)) >= -1e-9).all()

    def test_inbound_cost_by_hand(self):
        d = toy(); d.flow[:] = 0; d.flow[0, 1] = 1000.0; d.km[2, 1] = 100.0
        # (5.2177 x 100 km + 541.86) / (12,000 kg x 40%) + 0.40 = 0.62159 per kg
        assert abs(N.unit_costs(d, C)["inbound"][0, 2] - 621.59) < 0.01

    def test_site_cost_and_rent(self):
        assert rent("SP") == 33.7 and rent("RJ") == 29.8
        assert near(N.fixed_cost(toy(), C)[0], 33.7 * 12 * 500 + 180_000)

    def test_square_root_stock_rule(self):
        d = toy(zones=2, sites=2); d.goods[:] = 100.0; d.value = 200.0
        one, two = N.extra_stock(d, C, np.array([0, 0]), [0]), N.extra_stock(d, C, np.array([0, 1]), [0, 1])
        base = C.holding * 200 * C.inflation * C.stock_days / 365
        assert near(one, 0) and near(two, base * (2 ** 0.5 - 1))

    def test_optimizer_matches_trying_everything(self):
        for seed, direct in itertools.product(range(6), (True, False)):
            with self.subTest(seed=seed, direct=direct):
                self.check_against_everything(seed, direct)

    def check_against_everything(self, seed, direct):
        d = toy(seed); u, fixed = N.unit_costs(d, C), N.fixed_cost(d, C) / 6
        N_fixed, N.fixed_cost = N.fixed_cost, lambda *_: fixed
        try:
            serve = u["inbound"] + u["handling"] + u["parcel"]
            vans = [{"w": w, "zones": z, "cost": float(u["parcel"][z, w].sum() * f)} for w, z, f in ((0, [0, 1], .5), (0, [0, 1, 2], .6), (1, [2, 3], .4), (3, [1, 4, 5], .5))]
            low = np.inf
            for sites in itertools.chain.from_iterable(itertools.combinations(range(4), k) for k in range(0 if direct else 1, 5)):
                for pick in itertools.product([None, *vans], repeat=2):
                    pick = [p for p in {id(p): p for p in pick if p}.values()]
                    w = [p["w"] for p in pick]; z = [a for p in pick for a in p["zones"]]
                    if len(set(w)) < len(w) or len(set(z)) < len(z) or not set(w) <= set(sites):
                        continue
                    total = fixed[list(sites)].sum()
                    for p in pick:
                        total += p["cost"] + (u["inbound"] + u["handling"])[p["zones"], p["w"]].sum()
                    for a in set(range(7)) - set(z):
                        total += min([serve[a, s] for s in sites] + ([u["direct"][a]] if direct else []))
                    low = min(low, total)
            r = N.solve(d, C, vans=vans, allow_direct=direct, gap=0)
            assert near(r["total"] - r["cost"]["extra stock"], low)
        finally:
            N.fixed_cost = N_fixed

    def test_quick_method_matches_solver(self):
        for seed, direct in itertools.product(range(6), (True, False)):
            with self.subTest(seed=seed, direct=direct):
                d = toy(seed, zones=9); u = N.unit_costs(d, C)
                vans = [{"w": w, "zones": z, "cost": float(u["parcel"][z, w].sum() * f)} for w, z, f in ((0, [0, 1], .5), (0, [0, 1, 2], .6), (1, [3, 4], .4), (3, [5, 6], .5))]
                q = Quick(d, C, vans)
                for s in subsets(range(4), 4):
                    if s or direct:
                        assert near(q.cost(s, allow_direct=direct), N.solve(d, C, only=list(s), vans=vans, allow_direct=direct, gap=0)["total"], rel=1e-6)

    def test_searches_never_beat_trying_everything(self):
        for seed in range(6):
            q = Quick(toy(seed), replace(C, space_m2=20, site_team=20_000))
            low = min(q.cost(s) for s in subsets(range(4), 4))
            assert greedy(q, range(4))[0] >= low - 1e-6 and low - 1e-6 <= swap_search(q, range(4), [0])[0] <= q.cost([0])

    def test_no_van_option_is_lost(self):
        d, c = N.Data(), replace(C, volume=10)
        saved = {(o["w"], o["per_week"], len(o["zones"])) for o in json.loads((ROOT / "data/van_options_10.json").read_text())}
        assert {(w, per_week, len(zones)) for w, zones, per_week, *_ in V.jobs(d, c, 4)} == saved

    def test_moving_demand_keeps_the_total(self):
        d = N.Data(); seen = B.seen_changes(d)
        m = B.multipliers(d, seen, 1)
        assert near((m * d.count).sum(), d.count.sum()) and near(B.multipliers(d, seen, 0).max(), 1)
        sp = (d.zone.state == "SP").to_numpy(); late = d.orders[d.orders.ordered >= "2018-06-01"]
        assert near((m * d.count)[sp].sum() / d.count.sum(), (late.state == "SP").mean(), rel=.01)  # drift 1 is the real June to August share
        s = shifted(d, np.full(len(d.count), 2.0))
        assert near(s.value, 2 * d.value) and near(N.unit_costs(s, C)["direct"].sum(), 2 * N.unit_costs(d, C)["direct"].sum())

    def test_speed_model_and_penalty(self):
        g = np.random.default_rng(2); km = g.uniform(0, 2500, 40000); region = g.choice(S.REGIONS, 40000)
        y = g.random(40000) < 1 / (1 + np.exp((km - 600) / 300))
        b = S.fit(S.inputs(km, region), y.astype(float))
        assert abs(S.chance(b, [50.0], ["South"])[0] - .86) < .04 and S.chance(b, [2000.0], ["South"])[0] < .05
        d = toy(); u = N.unit_costs(d, C); share = np.full((7, 5), .5)
        priced, _ = S.with_penalty(d, C, u, [], share, 10.0)
        assert np.allclose(priced["direct"] - u["direct"], d.count * 5.0) and np.allclose(priced["inbound"], u["inbound"])

    def test_routes_visit_everyone_within_limits(self):
        g = np.random.default_rng(3); n = 60
        km, hours = R.Roads().matrix(-23.55 + g.normal(0, .15, n), -46.63 + g.normal(0, .15, n))
        kg, litres = g.uniform(.2, 80, n - 1), g.uniform(1, 300, n - 1)
        simple = R.nearest_first(km, hours, kg, litres, C)
        cost, length, routes = R.plan(km, hours, kg, litres, C, 2)
        t = R.travel_times(hours, C)
        for plan in (routes, simple[2]):
            assert sorted(i for r in plan for i in r[1:]) == list(range(1, n))
            for r in plan:
                stops = np.array(r[1:]) - 1
                assert kg[stops].sum() <= C.van_kg + 1 and litres[stops].sum() <= C.van_litres + 5
                assert sum(t[a, b] for a, b in zip(r, [*r[1:], 0])) <= C.shift_hours + .02
        assert near(cost, len(routes) * C.van_day + length * C.van_km) and cost <= simple[0]

    def test_dispatch_days(self):
        d = pd.Series(pd.date_range("2018-01-01", periods=28))
        daily, twice = R.dispatch_day(d, 5), R.dispatch_day(d, 2)
        assert set(daily.dt.dayofweek) == set(range(5)) and set(twice.dt.dayofweek) == {1, 4}
        assert ((twice - d).dt.days.between(0, 3)).all() and ((daily - d).dt.days.between(0, 2)).all()

    def test_cleaned_data_adds_up(self):
        q, ship = json.loads((ROOT / "outputs/data_quality.json").read_text()), self.ship
        assert near(ship.freight.sum(), q["freight_charged"]) and ship.order.nunique() == q["orders"]
        assert ship.to_lat.between(-34, 5.5).all() and ship.to_lng.between(-74, -34).all() and ship.notna().drop(columns="transit_days").all().all()

    def test_saved_plans_are_consistent(self):
        for p in json.loads((ROOT / "outputs/plans.json").read_text()):
            ours = p["ours"]
            assert near(sum(ours["cost"].values()), ours["total"])
            rivals = [v["total"] for k, v in p.items() if isinstance(v, dict) and "total" in v and k != "ours"]
            if p["direct allowed"]:
                rivals.append(p["all sellers direct"])
            assert ours["total"] <= min(rivals) * 1.004  # solver tolerance plus the stock rule


    def test_new_results_are_consistent(self):
        read = lambda f: json.loads((ROOT / f"outputs/{f}.json").read_text())
        for v in read("robust")["volumes"].values():
            assert v["quick against solver"] < .005 and not v["outside city would help"]
            assert all(0 <= p["average_regret"] <= p["bad_regret"] <= p["worst_regret"] for p in v["plans"].values())
        plans, service = read("plans"), read("service")
        for v in {p["volume"] for p in service["plans"]}:
            mine = sorted((p for p in service["plans"] if p["volume"] == v), key=lambda p: p["price"])
            full = next(p for p in plans if p["volume"] == v and p["direct allowed"])["ours"]
            assert near(mine[0]["total"], full["total"], rel=.003)  # no price on speed gives the main plan
            assert all(b["fast"] >= a["fast"] - .003 and b["total"] >= a["total"] * .997 for a, b in zip(mine, mine[1:]))
        days, check = read("day_routes"), read("route_check")
        assert [(x["city"], x["day"], x["stops"]) for x in days] == [(x["city"], x["day"], x["stops"]) for x in check]
        assert all(near(x["km"], sum(r["km"] for r in x["routes"]), rel=.002) for x in check)  # the check used these exact routes


if __name__ == "__main__":
    unittest.main()
