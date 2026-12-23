"""Build one self-contained HTML dashboard. Its sliders redo the warehouse plan in the browser."""
import json

import numpy as np

from costs import Costs, rent
from network import ROOT, Data

COLOUR = {"São Paulo": 1, "Rio de Janeiro": 2, "Salvador": 3, "Feira de Santana": 3, "Belo Horizonte": 4, "Porto Alegre": 5, "Curitiba": 6}  # every other city shares a seventh, neutral tone
LABEL = {"van_day": "Van and driver per day", "van_km": "Van fuel and wear per km", "site_team": "Yearly team per warehouse", "handling": "Extra handling per order", "collect_kg": "Collecting goods from sellers, per kg",
         "truck_fill": "How full trucks run", "holding": "Yearly cost of holding stock", "stock_days": "Days of stock", "inflation": "Parcel carrier prices"}
SHOW = {"van_day": "R${:.0f}", "van_km": "R${:.2f}", "site_team": "R${:,.0f}", "handling": "R${:.2f}", "collect_kg": "R${:.2f}", "truck_fill": "{:.0%}", "holding": "{:.0%}", "stock_days": "{:.0f}", "inflation": "{:.0%} of today"}

# towns to label on the van maps, with their proper spelling
PLACES = {"guarulhos": "Guarulhos", "osasco": "Osasco", "santo andre": "Santo André", "mogi das cruzes": "Mogi das Cruzes", "jundiai": "Jundiaí", "cotia": "Cotia", "santos": "Santos",
          "niteroi": "Niterói", "nova iguacu": "Nova Iguaçu", "duque de caxias": "Duque de Caxias", "petropolis": "Petrópolis", "marica": "Maricá", "itaborai": "Itaboraí", "itaguai": "Itaguaí"}


def backdrop(ship, routes):
    """Every customer postcode around the drawn routes, to show the shape of the city, and a few town names."""
    pts = np.array([p for r in routes for p in r["line"]])
    (a, g), (b, h) = pts.min(0), pts.max(0)
    s = ship[ship.to_lat.between(a, b) & ship.to_lng.between(g, h)]
    streets = s.drop_duplicates("to_zip")[["to_lat", "to_lng"]].round(3).drop_duplicates().to_numpy().tolist()
    towns = s[s.to_city.isin(PLACES)].groupby("to_city")[["to_lat", "to_lng"]].median()
    return streets, [[PLACES[n], round(t.to_lat, 3), round(t.to_lng, 3)] for n, t in towns.iterrows()]


def show(key, x):
    return SHOW[key].format(x / 1.533 if key == "inflation" else x)


def names(cities):
    return ", ".join(cities) if cities else "None"


def said(cities):
    """The same list as part of a sentence."""
    return " and ".join([", ".join(cities[:-1]), cities[-1]] if len(cities) > 1 else cities)


def main():
    d, c, out = Data(), Costs(), ROOT / "outputs"
    read = lambda f: json.load(open(out / f, encoding="utf-8"))
    plans, stress, drawn, fresh, q = read("plans.json"), read("stress.json"), read("drawn_routes.json"), read("day_routes.json"), read("data_quality.json")
    robust, service, checked, late = read("robust.json"), read("service.json"), read("route_check.json"), read("lateness.json")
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
            "sites": [{"name": d.names[w], "lat": round(d.cand.lat[w], 3), "lng": round(d.cand.lng[w], 3), "rent": rent(d.cand.to_state[w]), "colour": COLOUR.get(d.names[w], 7), "parcel": r2(d.parcel[:, w], 1), "inKm": r2(d.flow @ d.km[w])} for i, w in enumerate(sites)],
            "vans": {}, "base": {"truck_km": c.truck_km, "truck_load": c.truck_load, "truck_kg": c.truck_kg, "fill": c.truck_fill, "collect": c.collect_kg, "handling": c.handling, "freight": c.inflation, "van_day": c.van_day, "van_km": c.van_km, "space": c.space_m2, "team": c.site_team, "holding": c.holding, "stock_days": c.stock_days}}
    for v in volumes:
        opts = [o for o in json.load(open(ROOT / f"data/van_options_{v:g}.json")) if o["w"] in spot]
        data["vans"][v] = [{"w": spot[o["w"]], "z": o["zones"], "week": o["per_week"], "reach": round(float(d.km[o["w"]][o["zones"]].max())), "orders": o["orders"], "stops": o["stops_per_van"], "km": o["km_per_order"], "vans": round(o["vans_per_day"], 1)} for o in opts]

    top, five, today = pick(10, True), pick(5, True), pick(1, True)
    save = lambda p: 100 * (1 - p["ours"]["total"] / p["all sellers direct"])
    pair = five["by number of sites"]["2"]
    pair_gap = 100 * (pair["total"] / five["all sellers direct"] - 1)
    first = min(v for v in volumes if pick(v, True)["ours"]["cities"])
    data["road"] = [[f"{round(data['perDay'] * v):,}", names(pick(v, True)["ours"]["cities"]), f"{save(pick(v, True)):.1f}%" if pick(v, True)["ours"]["cities"] else "–", names(pick(v, False)["ours"]["cities"]), f"{pick(v, True)['ours']['van_share']:.0%}"] for v in volumes]

    data["days"] = []
    for x in drawn:
        s = [f for f in fresh if f["city"] == x["city"]]
        t = lambda k: sum(f[k] for f in s)
        row = lambda name, a, b, f="{:,.0f}": [name, f.format(t(a) / len(s)), f.format(t(b) / len(s))]
        rule = [row("Vans a day", "vans", "simple_vans", "{:.1f}"), row("Km a day", "km", "simple_km"), row("Cost a day (R$)", "cost", "simple_cost"), ["Cost per order (R$)", f"{t('cost') / t('stops'):.2f}", f"{t('simple_cost') / t('stops'):.2f}"]]
        real = next(k["routes"] for k in checked if (k["city"], k["day"]) == (x["city"], x["day"]))
        streets, places = backdrop(d.ship, x["routes"])
        data["days"].append({**x, "rule": rule, "vansInfo": [[r["stops"], round(r["real_km"], 1), round(r["real_shift"], 2)] for r in real], "streets": streets, "places": places})
    data["shape"] = json.loads((ROOT / "data/shapes.json").read_text())
    data["shape"]["names"] = [[n, a, g, round(size * 2.56 / 100, 1)] for n, a, g, size in data["shape"]["names"]]  # area on the page
    data["baseSaving"] = save(top)
    route_save = 100 * (1 - sum(f["cost"] for f in fresh) / sum(f["simple_cost"] for f in fresh))

    # how each number of warehouses does over futures that differ from the plan
    ahead = robust["volumes"]["10"]
    options = {0: ahead["plans"]["open nothing"], **{int(k): p for k, p in ahead["by size"].items()}}
    data["safe"] = [[names(p["cities"]), f"{p['average_saving']:.1f}%" if k else "–", f"{p['loses_to_none']:.0%}" if k else "–", f"{p['bad_regret']:.1f}%"] for k, p in options.items()]
    data["safePick"] = next((i for i, p in enumerate(options.values()) if p["cities"] == ahead["plans"]["best on average"]["cities"]), None)
    steady = {v: robust["volumes"][str(v)]["plans"]["best on average"]["cities"] for v in (5, 7, 10)}
    near = lambda v: f"{round(data['perDay'] * v, -1):,.0f}"

    # the best network for each step up in speed, one point per set of cities
    speed = []
    for p in service["plans"]:
        if p["volume"] == 10 and p["cities"] not in [x["cities"] for x in speed]:
            speed.append(p)
    data["speed"] = [{"n": len(p["cities"]), "fast": round(100 * p["fast"], 1), "extra": round(p["extra"]), "cities": names(p["cities"]), "slow": round(100 * p["slow"], 1), "per": round(p["per extra fast order"], 2)} for p in speed]
    start, more = speed[0], speed[1]
    early = next(p for p in service["plans"] if p["volume"] == 5 and p["cities"])
    added = [n for n in more["cities"] if n not in start["cities"]]
    legs = sum(len(x["routes"]) for x in checked)
    day_gap = max(abs(100 * (x["km"] / x["real_km"] - 1)) for x in checked)
    total_gap = 100 * (sum(x["real_km"] for x in checked) / sum(x["km"] for x in checked) - 1)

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
        "roadNote": f"The same buying pattern at higher volumes. At today's {round(data['perDay'])} orders a day, no warehouse covers its cost. Around {round(data['perDay'] * 5, -1):,.0f} a day, {' and '.join(pair['cities'])} would cost {abs(pair_gap):.1f}% {'more' if pair_gap > 0 else 'less'} than none, which is close to break-even. Warehouses first pay at about {round(data['perDay'] * first, -1):,.0f} a day. Own-van share is for the first case.",
        "dayNote": f"Real orders, with five delivery days pooled to show {round(data['perDay'] * 5, -1):,.0f} orders a day. On {len(fresh)} sampled city days, planned routes cost {route_save:.0f}% less than the simple rule. On real roads, those {legs} van routes were {abs(total_gap):.1f}% {'longer' if total_gap > 0 else 'shorter'} than planned in total, and every day was within {np.ceil(day_gap):.0f}%.",
        "safeNote": f"Warehouses are chosen before the future is known. This tests {robust['fresh']} possible futures around {near(10)} orders a day. Total demand moves between the quietest and busiest real month, orders keep shifting towards São Paulo as they did in 2018, and nine costs vary. Areas and vans are planned again each time.",
        "safeHead": ["Warehouses opened", "Average saving", "Chance of costing more than none", "Bad case: extra over the best plan"],
        "safeTail": "The shaded row has the lowest average cost. In a bad case, only one future in twenty is worse. Average savings are lower than in the main plan because most futures have less demand than planned. Lowest average cost at each volume: " + "; ".join(f"{near(v)} orders a day, {said(steady[v]) if steady[v] else 'open nothing'}" for v in steady) + ".",
        "speedNote": f"In the real data, {late['late']:.1%} of orders arrived late, and customers scored them {late['score late']:.1f} stars instead of {late['score on time']:.1f}. From real delivery times by distance and region, {service['direct fast']:.0%} of parcels arrive within {service['days']} days when sellers ship direct. At {near(10)} orders a day, the cheapest network raises that to {start['fast']:.0%}. Adding {said(added)} gives {more['fast']:.0%} for R${more['extra'] / 1e3:,.0f}K more a year, about R${more['per extra fast order']:.0f} for each extra fast order. At {near(5)} orders a day, {said(early['cities'])} would cost R${early['extra'] / 1e3:,.0f}K more than opening nothing, and lift that share from {service['direct fast']:.0%} to {early['fast']:.0%}.",
        "speedHead": ["Within a week", "Extra cost", "Warehouses"],
        "stressNote": f"All of this is for {round(data['perDay'] * 10, -1):,.0f} orders a day, with sellers able to ship direct. With nine costs varied together in {len(mixed)} random combinations, the plan saved {np.percentile(s, 5):.0f}% to {np.percentile(s, 95):.0f}% in nine out of ten, and typically {np.median(s):.0f}%. In {np.mean([not r['cities'] for r in mixed]):.0%} of them, opening nothing was still cheapest.",
        "swingNote": f"Starting point: {save(top):.1f}% saved with {said(top['ours']['cities'])}. Biggest effects first. {said(always) + ' stayed in the plan every time.' if always else 'No city stayed in the plan every time.'}", "swingHead": ["Assumption", "Low", "Saving", "High", "Saving"],
        "oftenNote": f"Share of the {len(mixed)} random cost combinations.",
        "limits": ["The orders, weights, locations and parcel charges are real. Warehouse, van, handling and stock costs are assumptions based on published 2026 figures where possible.",
                   "Parcel charges are what customers paid in 2018, raised by official inflation. A large shipper could negotiate lower rates, which would favour the parcel carrier.",
                   "Higher volumes assume the same mix of products and places. Real growth would shift.",
                   "Customer positions are the middle of their postcode area, not exact addresses. Failed deliveries, tolls and tax differences between states are not included.",
                   "Van costs come from planning sampled days, not every day of the year.",
                   f"Delivery speed is time in transit, not packing time. It assumes {service['van share']:.0%} of own-van deliveries succeed on schedule.",
                   "Salvador and Feira de Santana are about 100 km apart and cost almost the same, so treat them as one choice: a site in Bahia.",
                   "The page searches up to five warehouses among the strongest cities. The full study searched all 52."]}
    page = (ROOT / "src/dashboard_template.html").read_text(encoding="utf-8")
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (ROOT / "dashboard.html").write_text(page.replace("__DATA__", body), encoding="utf-8")
    print(f"dashboard {len(page) + len(body):,} characters, {len(sites)} sites:", names([d.names[w] for w in sites]))
    print(json.dumps({k: data["text"][k] for k in ("roadNote", "safeNote", "safeTail", "speedNote", "dayNote", "stressNote", "swingNote")}, ensure_ascii=False, indent=1)); print(*data["road"], *data["safe"], *data["speed"], sep="\n"); print(*data["swing"], sep="\n"); print(data["often"]); print([x["rule"] for x in data["days"]])


if __name__ == "__main__":
    main()
