"""Choose warehouses, the areas they serve and where own vans beat a parcel carrier."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from costs import Costs, fit_freight, freight, rent
from prepare import haversine

ROOT = Path(__file__).resolve().parents[1]


ACCENTS = {"sao paulo": "São Paulo", "brasilia": "Brasília", "goiania": "Goiânia", "sao jose dos campos": "São José dos Campos", "florianopolis": "Florianópolis", "ribeirao preto": "Ribeirão Preto", "belem": "Belém", "vitoria": "Vitória",
           "uberlandia": "Uberlândia", "sao luis": "São Luís", "sao jose do rio preto": "São José do Rio Preto", "cuiaba": "Cuiabá", "joao pessoa": "João Pessoa", "macae": "Macaé", "maceio": "Maceió", "maringa": "Maringá", "sao carlos": "São Carlos", "marilia": "Marília", "macapa": "Macapá"}


def city_name(raw):
    """Proper spelling for tables and maps."""
    return ACCENTS.get(raw) or " ".join(w if w in ("de", "do", "dos", "da", "das") else w.capitalize() for w in raw.split())


class Data:
    def __init__(self, root=ROOT):
        self.ship = pd.read_parquet(root / "data/shipments.parquet")
        self.zone = pd.read_csv(root / "data/zones.csv", dtype={"zone": str})
        self.cand = pd.read_csv(root / "data/candidates.csv")
        self.names = [city_name(c) for c in self.cand.to_city]
        roads = np.load(root / "data/roads.npz")
        self.km, self.hours = roads["km"].astype(float), roads["hours"].astype(float)  # candidate x zone
        s = self.ship
        self.freight_coef = fit_freight(s[s.ordered >= "2018-03-01"])
        code = pd.Series(range(len(self.zone)), self.zone.zone)
        s["to_zone"], s["from_zone"] = code[s.to_zip.str[:3]].to_numpy(), code[s.from_zip.str[:3]].to_numpy()
        self.orders = s.groupby("order").agg(zone=("to_zone", "first"), lat=("to_lat", "first"), lng=("to_lng", "first"), state=("to_state", "first"), kg=("kg", "sum"), litres=("litres", "sum"), billable_kg=("billable_kg", "sum"), ordered=("ordered", "first")).reset_index(drop=True)
        self.value = s.value.sum()
        o = self.orders
        # parcel charge for every order from every candidate, added up by area, in 2018 reais
        out = []
        for _, c in self.cand.iterrows():
            f = freight(self.freight_coef, haversine(c.lat, c.lng, o.lat, o.lng), o.billable_kg, (o.state == c.to_state).to_numpy())
            out.append(np.bincount(o.zone, f, len(self.zone)))
        self.parcel = np.array(out).T  # zone x candidate
        self.flow = np.zeros((len(self.zone),) * 2)
        np.add.at(self.flow, (s.to_zone, s.from_zone), s.billable_kg)
        self.count = np.bincount(o.zone, minlength=len(self.zone))
        # today's way: every seller ships straight to the customer
        self.direct = np.bincount(s.to_zone, freight(self.freight_coef, s.km_line, s.billable_kg, s.same_state), len(self.zone))
        self.goods = np.bincount(s.to_zone, s.value, len(self.zone))


def unit_costs(d, c):
    """Yearly cost of serving each area from each candidate: goods in, handling, parcel out."""
    per_kg = (c.truck_km * d.km + c.truck_load) / (c.truck_kg * c.truck_fill) + c.collect_kg
    return {"inbound": d.flow @ per_kg.T * c.volume,
            "handling": np.repeat(d.count[:, None], len(d.cand), 1) * c.handling * c.volume,
            "parcel": d.parcel * c.inflation * c.volume,
            "direct": d.direct * c.inflation * c.volume}


def fixed_cost(d, c):
    return np.array([rent(s) * 12 * c.space_m2 + c.site_team for s in d.cand.to_state])


def extra_stock(d, c, to, sites):
    """Splitting stock between places needs more of it: the square-root rule, by share of goods."""
    share = np.array([d.goods[to == w].sum() for w in [*sites, len(d.cand)]]) / d.goods.sum()
    return c.holding * d.value * c.inflation * c.volume * c.stock_days / 365 * (np.sqrt(share).sum() - 1)


def solve(d, c, n=None, vans=(), only=None, allow_direct=True, u=None, gap=1e-3):
    """Exact choice of sites, areas and van options, given yearly costs.

    n: exact number of sites. only: sites that must be used. vans: routed options from vans.py.
    The last column of the assignment stands for sellers shipping direct.
    """
    u = u or unit_costs(d, c)
    serve = np.c_[u["inbound"] + u["handling"] + u["parcel"], u["direct"]]
    Z, W = len(d.zone), len(d.cand)
    C, V = W + 1, len(vans)
    N = W + Z * C + V
    col = W + np.arange(Z * C).reshape(Z, C)  # position of each area-site choice
    # a van option swaps the parcel cost of its areas for the cost of its planned routes
    obj = np.r_[fixed_cost(d, c), serve.ravel(), [o["cost"] - u["parcel"][o["zones"], o["w"]].sum() for o in vans]]
    rows = lambda v, r, k, m: sparse.csr_matrix((v, (r, k)), (m, N))
    ones, zw = np.ones(Z * W), np.arange(Z * W)
    cons = [LinearConstraint(rows(np.ones(Z * C), np.repeat(np.arange(Z), C), col.ravel(), Z), 1, 1),
            LinearConstraint(rows(np.r_[ones, -ones], np.r_[zw, zw], np.r_[col[:, :W].ravel(), np.tile(np.arange(W), Z)], Z * W), -np.inf, 0)]
    if n is not None:
        cons.append(LinearConstraint(rows(np.ones(W), np.zeros(W, int), np.arange(W), 1), n, n))
    if V:
        opt = W + Z * C + np.arange(V)
        size = [len(o["zones"]) for o in vans]
        m, site = sum(size), np.array([o["w"] for o in vans])
        need = np.concatenate([col[o["zones"], o["w"]] for o in vans])
        # vans must serve every area they were planned for, and each site picks at most one option
        cons.append(LinearConstraint(rows(np.r_[np.ones(m), -np.ones(m)], np.r_[np.arange(m), np.arange(m)], np.r_[np.repeat(opt, size), need], m), -np.inf, 0))
        cons.append(LinearConstraint(rows(np.r_[np.ones(V), -np.ones(W)], np.r_[site, np.arange(W)], np.r_[opt, np.arange(W)], W), -np.inf, 0))
    lo, hi, whole = np.zeros(N), np.ones(N), np.zeros(N)
    if only is not None:
        lo[:W] = hi[:W] = np.isin(np.arange(W), only)
    if not allow_direct:
        hi[col[:, W]] = 0
    whole[:W] = 1; whole[W + Z * C:] = 1
    r = milp(obj, constraints=cons, bounds=Bounds(lo, hi), integrality=whole, options={"mip_rel_gap": gap, "time_limit": 120})
    if r.x is None:
        raise RuntimeError(r.message)
    sites = np.flatnonzero(r.x[:W] > 0.5)
    return breakdown(d, c, u, sites, r.x[col].argmax(1), [vans[i] for i in np.flatnonzero(r.x[W + Z * C:] > 0.5)])


def breakdown(d, c, u, sites, to, vans):
    """Add up every cost of a finished plan."""
    W, by_van = len(d.cand), np.zeros(len(to), bool)
    for o in vans:
        by_van[o["zones"]] = True
    z = np.flatnonzero(to < W); parcel = z[~by_van[z]]
    cost = {"sites": fixed_cost(d, c)[sites].sum(), "goods in": u["inbound"][z, to[z]].sum(), "handling": u["handling"][z, to[z]].sum(),
            "extra stock": extra_stock(d, c, to, sites), "own vans": sum(o["cost"] for o in vans),
            "parcel from warehouse": u["parcel"][parcel, to[parcel]].sum(), "direct from sellers": u["direct"][to == W].sum()}
    share = lambda m: float(d.count[m].sum() / d.count.sum())
    return {"sites": [int(i) for i in sites], "to": to, "vans": list(vans), "cost": {k: float(v) for k, v in cost.items()}, "total": float(sum(cost.values())),
            "van_share": share(by_van), "direct_share": share(to == W)}


def best(d, c, vans=(), most=10, **k):
    """Solve for each number of sites, add the extra stock, keep the cheapest."""
    u, runs = unit_costs(d, c), {}
    for n in range(0 if k.get("allow_direct", True) else 1, most + 1):
        runs[n] = solve(d, c, n, vans, u=u, **k)
        if n > 2 and runs[n]["total"] > runs[n - 1]["total"] > runs[n - 2]["total"]:
            break
    n = min(runs, key=lambda i: runs[i]["total"])
    runs[n] = try_nearby(d, c, runs[n], vans, u, **k)
    return runs[n], runs


def try_nearby(d, c, plan, vans, u, reach_km=300, **k):
    """Swap each site for cities close to it. This catches near-ties decided by the stock rule."""
    for w in plan["sites"]:
        for other in np.flatnonzero(haversine(d.cand.lat[w], d.cand.lng[w], d.cand.lat, d.cand.lng) < reach_km):
            if other not in plan["sites"] and w in plan["sites"]:
                r = solve(d, c, only=[*(s for s in plan["sites"] if s != w), other], vans=vans, u=u, **k)
                if r["total"] < plan["total"]:
                    plan = r
    return plan
