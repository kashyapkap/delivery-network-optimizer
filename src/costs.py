"""Cost assumptions and a freight formula learned from the real charges."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
# Monthly asking rent for logistics space, R$ per square metre, 2026. Other states use the national figure.
RENT = {"SP": 33.7, "CE": 34.6, "DF": 35.0, "ES": 25.1, "PB": 22.4, "SC": 29.8, "MG": 30.7}
RENT_OTHER = 29.8


@dataclass(frozen=True)
class Costs:
    """All money in 2026 reais."""
    inflation: float = 1.533          # official consumer prices, June 2018 to November 2026
    volume: float = 1.0               # 1 = the real number of orders in the data
    space_m2: float = 500.0           # smallest practical warehouse
    site_team: float = 180_000.0      # yearly supervisor, security and systems per warehouse
    handling: float = 3.0             # extra handling per order when goods pass through a warehouse
    truck_km: float = 5.2177          # three-axle truck, regulator's minimum rate per km
    truck_load: float = 541.86        # and per trip for loading and unloading
    truck_kg: float = 12_000.0
    truck_fill: float = 0.40          # share of the truck that is used
    collect_kg: float = 0.40          # collecting goods from sellers, per kg
    van_day: float = 400.0            # driver and van per day
    van_km: float = 1.0               # fuel and wear per km
    van_kg: float = 600.0
    van_litres: float = 3_000.0
    shift_hours: float = 9.0
    stop_minutes: float = 6.0
    traffic: float = 1.3              # real driving time against free-flowing roads
    stock_days: float = 30.0
    holding: float = 0.20             # yearly cost of holding stock, share of its value


KM_KNOTS, KG_KNOTS = (0, 60, 300, 900, 1800), (0, 1, 5, 10, 20)


def freight_inputs(km, kg, same_state):
    """Straight-line pieces in distance and weight, their product, and a local discount."""
    km, kg = np.minimum(np.asarray(km, float), 3000), np.minimum(np.asarray(kg, float), 60)
    ones = np.ones(np.broadcast(km, kg).shape)
    pieces = lambda x, knots: [np.clip(x - a, 0, b - a) for a, b in zip(knots, (*knots[1:], np.inf))]
    d, w = pieces(km, KM_KNOTS), pieces(kg, KG_KNOTS)
    cols = [ones, *d, *w, km * kg / 1000, np.where(same_state, 0.0, 1.0)]
    return np.stack([np.broadcast_to(c, ones.shape) for c in cols], -1)


def fit_freight(ship):
    """Least squares with no negative rates, so cost never falls with distance or weight."""
    s = ship[ship.freight > 0]
    X = freight_inputs(s.km_line, s.billable_kg, s.same_state)
    weight = 1 / np.sqrt(X @ np.linalg.lstsq(X, s.freight, rcond=None)[0].clip(0) + 5)
    coef = nnls(X * weight[:, None], s.freight * weight)[0]
    return coef * s.freight.sum() / (X @ coef).sum()  # match the real total


def freight(coef, km, kg, same_state):
    return freight_inputs(km, kg, same_state) @ coef


def rent(state):
    return RENT.get(state, RENT_OTHER)


def main():
    ship = pd.read_parquet(ROOT / "data/shipments.parquet")
    ship = ship[ship.ordered >= "2018-03-01"]  # after the March 2018 price change
    late = ship.ordered >= "2018-07-01"
    test, coef = ship[late & (ship.freight > 0)], fit_freight(ship[~late])
    guess = freight(coef, test.km_line, test.billable_kg, test.same_state)
    flat = np.full(len(test), ship[~late].freight.mean())
    r = {"train": int((~late).sum()), "test": len(test)}
    for name, p in (("formula", guess), ("same price for all", flat)):
        r[name] = {"average_error": float(np.abs(p - test.freight).mean()), "median_error": float(np.median(np.abs(p - test.freight))), "total_bias_pct": float(100 * (p.sum() / test.freight.sum() - 1)), "r2": float(1 - ((p - test.freight) ** 2).sum() / ((test.freight - test.freight.mean()) ** 2).sum())}
    band = pd.cut(test.km_line, [-1, 60, 300, 900, 1800, 5000]).astype(str)
    r["by_distance"] = pd.DataFrame({"band": band, "real": test.freight, "formula": guess}).groupby("band").mean().round(2).to_dict("index")
    final = fit_freight(ship)
    r["coefficients"] = final.tolist()
    json.dump(r, open(ROOT / "outputs/freight_model.json", "w"), indent=1)
    return r


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
