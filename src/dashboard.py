"""Build one self-contained HTML dashboard. Its sliders redo the warehouse plan in the browser."""
import json

import numpy as np

from costs import Costs, rent
from network import ROOT, Data

COLOUR = {"São Paulo": 1, "Rio de Janeiro": 2, "Salvador": 3, "Feira de Santana": 3, "Belo Horizonte": 4, "Porto Alegre": 5, "Curitiba": 6}
LABEL = {"van_day": "Van and driver per day", "van_km": "Van fuel and wear per km", "site_team": "Yearly team per warehouse", "handling": "Extra handling per order", "collect_kg": "Collecting goods from sellers, per kg",
         "truck_fill": "How full trucks run", "holding": "Yearly cost of holding stock", "stock_days": "Days of stock", "inflation": "Parcel carrier prices"}
SHOW = {"van_day": "R${:.0f}", "van_km": "R${:.2f}", "site_team": "R${:,.0f}", "handling": "R${:.2f}", "collect_kg": "R${:.2f}", "truck_fill": "{:.0%}", "holding": "{:.0%}", "stock_days": "{:.0f}", "inflation": "{:.0%} of today"}


def show(key, x):
    return SHOW[key].format(x / 1.533 if key == "inflation" else x)


def names(cities):
    return ", ".join(cities) if cities else "None"


def main():
    d, c, out = Data(), Costs(), ROOT / "outputs"
    read = lambda f: json.load(open(out / f, encoding="utf-8"))
    plans, stress, drawn, fresh, q = read("plans.json"), read("stress.json"), read("drawn_routes.json"), read("day_routes.json"), read("data_quality.json")
    pick = lambda v, direct: next(p for p in plans if p["volume"] == v and p["direct allowed"] == direct)
    volumes = sorted({p["volume"] for p in plans})

    seen = {w for p in plans for r in p["by number of sites"].values() for w in r["sites"]}
    seen |= {d.names.index(n) for r in stress["single"] + stress["mixed"] for n in r["cities"]}
    sites = sorted(seen, key=lambda w: -d.cand.orders[w])
    spot = {w: i for i, w in enumerate(sites)}
    kg = d.flow.sum(1)
    r2 = lambda a, k=0: np.round(np.asarray(a, float), k).tolist()
    data = {"volumes": volumes, "start": 10, "orders": len(d.orders), "perDay": len(d.orders) / 365, "value": float(d.value),
            "zones": [{"zone": z.zone, "state": z.state, "lat": round(z.lat, 3), "lng": round(z.lng, 3), "n": int(n), "direct": round(a, 1), "goods": round(b), "kg": round(k, 2)} for z, n, a, b, k in zip(d.zone.itertuples(), d.count, d.direct, d.goods, kg)],
            "sites": [{"name": d.names[w], "lat": round(d.cand.lat[w], 3), "lng": round(d.cand.lng[w], 3), "rent": rent(d.cand.to_state[w]), "colour": COLOUR.get(d.names[w], 5 + i % 2), "parcel": r2(d.parcel[:, w], 1), "inKm": r2(d.flow @ d.km[w])} for i, w in enumerate(sites)],
            "vans": {}, "base": {"truck_km": c.truck_km, "truck_load": c.truck_load, "truck_kg": c.truck_kg, "fill": c.truck_fill, "collect": c.collect_kg, "handling": c.handling, "freight": c.inflation, "van_day": c.van_day, "van_km": c.van_km, "space": c.space_m2, "team": c.site_team, "holding": c.holding, "stock_days": c.stock_days}}
    for v in volumes:
        opts = [o for o in json.load(open(ROOT / f"data/van_options_{v:g}.json")) if o["w"] in spot]
        data["vans"][v] = [{"w": spot[o["w"]], "z": o["zones"], "week": o["per_week"], "reach": round(float(d.km[o["w"]][o["zones"]].max())), "orders": o["orders"], "stops": o["stops_per_van"], "km": o["km_per_order"], "vans": round(o["vans_per_day"], 1)} for o in opts]

    top, five, today = pick(10, True), pick(5, True), pick(1, True)
    save = lambda p: 100 * (1 - p["ours"]["total"] / p["all sellers direct"])
    mil = lambda x: f"R${x / 1e6:.2f}M"
    data["road"] = [[f"{round(data['perDay'] * v):,}", names(pick(v, True)["ours"]["cities"]), f"{save(pick(v, True)):.1f}%" if pick(v, True)["ours"]["cities"] else "–", names(pick(v, False)["ours"]["cities"]), f"{pick(v, True)['ours']['van_share']:.0%}"] for v in volumes]

    data["days"] = []
    for x in drawn:
        s = [f for f in fresh if f["city"] == x["city"]]
        t = lambda k: sum(f[k] for f in s)
        row = lambda name, a, b, f="{:,.0f}": [name, f.format(t(a) / len(s)), f.format(t(b) / len(s))]
        rule = [row("Vans a day", "vans", "simple_vans", "{:.1f}"), row("Km a day", "km", "simple_km"), row("Cost a day (R$)", "cost", "simple_cost"), ["Cost per order (R$)", f"{t('cost') / t('stops'):.2f}", f"{t('simple_cost') / t('stops'):.2f}"]]
        data["days"].append({**x, "rule": rule})
    route_save = 100 * (1 - sum(f["cost"] for f in fresh) / sum(f["simple_cost"] for f in fresh))
    km_gap = 100 * (sum(x["km"] for x in drawn) / sum(x["real_km"] for x in drawn) - 1)

    ten = [r for r in stress["single"] if r["volume"] == 10]
    keys = sorted(LABEL, key=lambda k: -abs(np.diff([r["saving_pct"] for r in ten if k in r["change"]])[0]))
    data["swing"] = []
    for k in keys:
        low, high = (r for r in ten if k in r["change"])
        data["swing"].append([LABEL[k], show(k, low["change"][k]), f"{low['saving_pct']:.1f}%", show(k, high["change"][k]), f"{high['saving_pct']:.1f}%"])
    always = [n for n in top["ours"]["cities"] if all(n in r["cities"] for r in ten)]
    mixed = stress["mixed"]
    count = {}
    for r in mixed:
        for n in r["cities"]:
            count[n] = count.get(n, 0) + 1
    data["often"] = [[n, round(100 * k / len(mixed))] for n, k in sorted(count.items(), key=lambda x: -x[1])[:8]]
    s = np.array([r["saving_pct"] for r in mixed])
    flat = top["parcel carrier only"]
    data["text"] = {
        "intro": f"Built from {q['orders']:,} real orders placed in Brazil between September 2017 and August 2018. It chooses warehouses, the areas each one serves, and where own vans beat a parcel carrier. It opens at ten times today's volume, where warehouses clearly pay; pick another volume to compare.",
        "roadHead": ["Orders a day", "Open, if sellers can ship direct", "Saving", "Open, if all goods use own warehouses", "By own vans"],
        "roadNote": f"The same buying pattern at higher volumes. At today's {round(data['perDay'])} orders a day, no warehouse covers its cost. Around {round(data['perDay'] * 5, -1):,.0f} a day, {' and '.join(five['ours']['cities'])} roughly break even ({save(five):.1f}% cheaper). Own-van share is for the first case.",
        "dayNote": f"Real orders, with five delivery days pooled to show {round(data['perDay'] * 5, -1):,.0f} orders a day. On {len(fresh)} sampled city days, planned routes cost {route_save:.0f}% less than the simple rule. The planner's distance estimates were within {max(abs(100 * (x['km'] / x['real_km'] - 1)) for x in drawn):.0f}% of the real roads on the days drawn.",
        "stressNote": f"All of this is for {round(data['perDay'] * 10, -1):,.0f} orders a day, with sellers able to ship direct. With nine costs varied together in {len(mixed)} random combinations, the plan saved {np.percentile(s, 5):.0f}% to {np.percentile(s, 95):.0f}% in nine out of ten, and typically {np.median(s):.0f}%. In {np.mean([not r['cities'] for r in mixed]):.0%} of them, opening nothing was still cheapest.",
        "swingNote": f"Starting point: {save(top):.1f}% saved with {names(top['ours']['cities'])}. Biggest effects first. {names(always)} stayed in the plan every time.", "swingHead": ["Assumption", "Low", "Saving", "High", "Saving"],
        "oftenNote": f"Share of the {len(mixed)} random cost combinations.",
        "limits": ["The orders, weights, locations and parcel charges are real. Warehouse, van, handling and stock costs are assumptions based on published 2026 figures where possible.",
                   "Parcel charges are what customers paid in 2018, raised by official inflation. A large shipper could negotiate lower rates, which would favour the parcel carrier.",
                   "Higher volumes assume the same mix of products and places. Real growth would shift.",
                   "Customer positions are the middle of their postcode area, not exact addresses. Failed deliveries, tolls and tax differences between states are not included.",
                   "Van costs come from planning sampled days, not every day of the year.",
                   "Salvador and Feira de Santana are about 100 km apart and cost almost the same, so treat them as one choice: a site in Bahia.",
                   "The page searches up to five warehouses among the strongest cities. The full study searched all 52."]}
    page = (ROOT / "src/dashboard_template.html").read_text(encoding="utf-8")
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (ROOT / "dashboard.html").write_text(page.replace("__DATA__", body), encoding="utf-8")
    print(f"dashboard {len(page) + len(body):,} characters, {len(sites)} sites:", names([d.names[w] for w in sites]))
    print(json.dumps({k: data["text"][k] for k in ("roadNote", "dayNote", "stressNote", "swingNote")}, ensure_ascii=False, indent=1)); print(*data["road"], sep="\n"); print(*data["swing"], sep="\n"); print(data["often"]); print([x["rule"] for x in data["days"]])


if __name__ == "__main__":
    main()
