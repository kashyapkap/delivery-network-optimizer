"""Look up the real road path of each planned route, to draw it and to check the estimated distance."""
import json

from distances import ask
from network import ROOT


def main():
    days = json.load(open(ROOT / "outputs/day_routes.json"))
    first = {}
    for x in days:
        if x["city"] not in first or abs(x["stops"] - 1) > first[x["city"]]["stops"]:
            first[x["city"]] = x  # draw the busiest sampled day in each city
    out = []
    for x in first.values():
        real, routes = 0.0, []
        for r in x["routes"]:
            pts = ";".join(f"{lng:.5f},{lat:.5f}" for lat, lng in [*r, r[0]])
            leg = ask(f"/route/v1/driving/{pts}?overview=simplified&geometries=geojson&continue_straight=false")["routes"][0]
            real += leg["distance"] / 1000
            line = [[round(b, 4), round(a, 4)] for a, b in leg["geometry"]["coordinates"]]
            routes.append({"stops": [[round(a, 3), round(b, 3)] for a, b in r], "line": line})
        out.append({**{k: x[k] for k in ("city", "day", "stops", "vans", "km")}, "real_km": real, "routes": routes})
        print(x["city"], x["day"], x["stops"], "stops, estimated", round(x["km"]), "km, real roads", round(real), "km")
    json.dump(out, open(ROOT / "outputs/drawn_routes.json", "w"))


if __name__ == "__main__":
    main()
