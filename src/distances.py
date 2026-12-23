"""Pick candidate cities and look up real road distances once, then keep them on disk."""
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import haversine

ROOT = Path(__file__).resolve().parents[1]
OSRM = "https://router.project-osrm.org"
CAPITALS = {"AC": "rio branco", "AL": "maceio", "AM": "manaus", "AP": "macapa", "BA": "salvador", "CE": "fortaleza", "DF": "brasilia", "ES": "vitoria", "GO": "goiania", "MA": "sao luis", "MG": "belo horizonte", "MS": "campo grande", "MT": "cuiaba", "PA": "belem", "PB": "joao pessoa", "PE": "recife", "PI": "teresina", "PR": "curitiba", "RJ": "rio de janeiro", "RN": "natal", "RO": "porto velho", "RR": "boa vista", "RS": "porto alegre", "SC": "florianopolis", "SE": "aracaju", "SP": "sao paulo", "TO": "palmas"}


def ask(path):
    """One polite request to the free road service, with a pause and two retries."""
    for attempt in range(3):
        try:
            time.sleep(1.1)
            req = urllib.request.Request(OSRM + path, headers={"User-Agent": "student-project"})
            return json.load(urllib.request.urlopen(req, timeout=40))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(4)


def table(sources, targets):
    """Road km and free-flow hours from every source to every target."""
    pts = [*sources, *targets]
    coords = ";".join(f"{lng:.4f},{lat:.4f}" for lat, lng in pts)
    n = len(sources)
    r = ask(f"/table/v1/driving/{coords}?annotations=distance,duration&sources={';'.join(map(str, range(n)))}&destinations={';'.join(map(str, range(n, len(pts))))}")
    return np.array(r["distances"], float) / 1000, np.array(r["durations"], float) / 3600


def zones(ship):
    """Three-digit postcode areas, placed at the order-weighted middle."""
    a = ship[["to_zip", "to_lat", "to_lng", "to_state"]].set_axis(["zip", "lat", "lng", "state"], axis=1)
    b = ship[["from_zip", "from_lat", "from_lng", "from_state"]].set_axis(["zip", "lat", "lng", "state"], axis=1)
    both = pd.concat([a, b])
    return both.groupby(both.zip.str[:3]).agg(lat=("lat", "median"), lng=("lng", "median"), state=("state", lambda s: s.mode()[0])).rename_axis("zone")


def candidates(ship, gap_km=70, min_orders=120):
    """Every state capital, plus busy cities at least `gap_km` from one already listed."""
    city = ship.groupby(["to_state", "to_city"]).agg(orders=("order", "nunique"), lat=("to_lat", "median"), lng=("to_lng", "median")).reset_index()
    chosen = city[[CAPITALS[s] == c for s, c in zip(city.to_state, city.to_city)]]
    for _, row in city[city.orders >= min_orders].sort_values("orders", ascending=False).iterrows():
        if haversine(row.lat, row.lng, chosen.lat, chosen.lng).min() >= gap_km:
            chosen = pd.concat([chosen, row.to_frame().T])
    return chosen.astype({"lat": float, "lng": float, "orders": int}).sort_values("orders", ascending=False).reset_index(drop=True)


def main():
    ship = pd.read_parquet(ROOT / "data/shipments.parquet")
    zone, cand = zones(ship), candidates(ship)
    print(len(zone), "zones,", len(cand), "candidate cities")
    src = list(zip(cand.lat, cand.lng)); step = 100 - len(src); km, hours = [], []
    for i in range(0, len(zone), step):
        k, h = table(src, list(zip(zone.lat[i:i + step], zone.lng[i:i + step]))); km.append(k); hours.append(h)
    km, hours = np.hstack(km), np.hstack(hours)
    line = haversine(cand.lat.to_numpy()[:, None], cand.lng.to_numpy()[:, None], zone.lat.to_numpy(), zone.lng.to_numpy())
    detour = np.nanmedian((km / line)[line > 50])
    missing = np.isnan(km)
    km, hours = np.where(missing, line * detour, km), np.where(missing, line * detour / 60, hours)
    print("no road route:", missing.sum(), "typical detour", round(detour, 3))
    zone.to_csv(ROOT / "data/zones.csv"); cand.to_csv(ROOT / "data/candidates.csv", index=False)
    np.savez_compressed(ROOT / "data/roads.npz", km=km.astype("float32"), hours=hours.astype("float32"), line=line.astype("float32"))
    return cand


if __name__ == "__main__":
    print(main().drop(columns=["lat", "lng"]).to_string())
