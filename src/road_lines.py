"""Drive every planned route on the real road network: check the estimates, and draw one day per city."""
import json

import numpy as np

from costs import Costs
from distances import ask
from network import ROOT
from routes import Roads


def main():
    days, c, roads = json.load(open(ROOT / "outputs/day_routes.json")), Costs(), Roads()
    busiest = {x["city"]: x for x in sorted(days, key=lambda x: x["stops"])}
    drawn, checked = [], []
    for x in days:
        rows, routes = [], []
        for r in x["routes"]:
            loop = np.array([*r, r[0]])
            km, hours = roads.matrix(loop[:, 0], loop[:, 1], x["w"])
            pts, step, stops = ";".join(f"{lng:.5f},{lat:.5f}" for lat, lng in loop), np.arange(len(r)), len(r) - 1
            leg = ask(f"/route/v1/driving/{pts}?overview=simplified&geometries=geojson&continue_straight=false")["routes"][0]
            shift = lambda h: h * c.traffic + stops * c.stop_minutes / 60
            rows.append({"stops": stops, "km": float(km[step, step + 1].sum()), "real_km": leg["distance"] / 1000,
                         "shift": float(shift(hours[step, step + 1].sum())), "real_shift": shift(leg["duration"] / 3600)})
            routes.append({"stops": [[round(a, 3), round(b, 3)] for a, b in r], "line": [[round(b, 4), round(a, 4)] for a, b in leg["geometry"]["coordinates"]]})
        head = {k: x[k] for k in ("city", "day", "stops", "vans", "km")} | {"real_km": sum(r["real_km"] for r in rows)}
        checked.append({**head, "routes": rows})
        if busiest[x["city"]] is x:
            drawn.append({**head, "routes": routes})
        print(x["city"], x["day"], f"{x['vans']} vans, estimated {x['km']:,.0f} km, real roads {head['real_km']:,.0f} km, longest real shift {max(r['real_shift'] for r in rows):.1f} h", flush=True)
    json.dump(checked, open(ROOT / "outputs/route_check.json", "w"), indent=1)
    json.dump(drawn, open(ROOT / "outputs/drawn_routes.json", "w"))


if __name__ == "__main__":
    main()
