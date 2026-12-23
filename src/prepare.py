"""Clean the Olist files into one table of shipments with locations, weight and freight."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START, END = "2017-09-01", "2018-09-01"  # the last twelve complete months


REGION = {s: r for r, states in {"São Paulo": "SP", "Rio de Janeiro": "RJ", "Minas Gerais": "MG", "South": "PR SC RS", "Northeast": "BA PE CE MA PB RN AL SE PI"}.items() for s in states.split()}


def haversine(lat1, lon1, lat2, lon2):
    """Straight-line distance in km."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def locate(geo, zips):
    """One point per postcode prefix: the median, which ignores stray coordinates."""
    geo = geo[geo.lat.between(-34, 5.5) & geo.lng.between(-74, -34)]
    five = geo.groupby("zip")[["lat", "lng"]].median()
    out = five.reindex(zips)
    missing = out.lat.isna()
    for digits in (4, 3, 2):  # fall back to the wider postcode area
        area = five.groupby(five.index.str[:digits])[["lat", "lng"]].median()
        fill = area.reindex([z[:digits] for z in out.index[missing]])
        out.loc[missing] = fill.to_numpy()
        missing = out.lat.isna()
    return out


def lateness(orders, customers, reviews):
    """Real late deliveries: how many, where, and what customers scored them."""
    o = orders[orders.order_status == "delivered"].dropna(subset=["order_delivered_carrier_date", "order_delivered_customer_date"]).merge(customers[["customer_id", "customer_state"]], on="customer_id")
    o["late"] = o.order_delivered_customer_date.dt.normalize() > o.order_estimated_delivery_date
    o["score"] = o.order_id.map(reviews.groupby("order_id").review_score.mean())
    o["region"] = o.customer_state.map(REGION).fillna("Other")
    o["days"] = pd.cut((o.order_delivered_customer_date - o.order_delivered_carrier_date).dt.total_seconds() / 86400, [-1, 7, 14, 21, 999], labels=["7 or less", "8 to 14", "15 to 21", "over 21"]).astype(str)
    return {"delivered": len(o), "late": float(o.late.mean()), "score on time": float(o.score[~o.late].mean()), "score late": float(o.score[o.late].mean()), "late by region": o.groupby("region").late.mean().to_dict(),
            "by days in transit": {k: {"orders": len(g), "late": float(g.late.mean()), "score": float(g.score.mean())} for k, g in o.groupby("days")}}


def main(raw=ROOT / "raw"):
    read = lambda name, **k: pd.read_csv(Path(raw) / f"olist_{name}_dataset.csv", **k)
    orders = read("orders", parse_dates=["order_purchase_timestamp", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"])
    items = read("order_items")
    products = read("products")
    customers = read("customers", dtype={"customer_zip_code_prefix": str})
    sellers = read("sellers", dtype={"seller_zip_code_prefix": str})
    geo = read("geolocation", dtype={"geolocation_zip_code_prefix": str})
    geo.columns = ["zip", "lat", "lng", "city", "state"]
    quality = {"orders_raw": len(orders), "items_raw": len(items), "map_points_outside_brazil": int((~(geo.lat.between(-34, 5.5) & geo.lng.between(-74, -34))).sum())}

    keep = orders.order_status.isin(["delivered", "shipped"]) & orders.order_purchase_timestamp.between(START, END, inclusive="left")
    quality["orders_not_shipped_or_outside_year"] = int((~keep).sum())
    orders = orders[keep]
    late = lateness(orders, customers, read("order_reviews", usecols=["order_id", "review_score"]))
    json.dump(late, open(ROOT / "outputs/lateness.json", "w"), indent=1)
    # billable weight: the larger of real weight and size weight, as parcel carriers charge
    products["kg"] = products.product_weight_g / 1000
    products["litres"] = products.product_length_cm * products.product_height_cm * products.product_width_cm / 1000
    products[["kg", "litres"]] = products[["kg", "litres"]].where(lambda x: x > 0)
    quality["products_without_size"] = int(products.kg.isna().sum())
    products[["kg", "litres"]] = products[["kg", "litres"]].fillna(products[["kg", "litres"]].median())
    items = items.merge(products[["product_id", "kg", "litres"]], on="product_id")
    ship = items.groupby(["order_id", "seller_id"], as_index=False).agg(items=("order_item_id", "size"), value=("price", "sum"), freight=("freight_value", "sum"), kg=("kg", "sum"), litres=("litres", "sum"))
    ship = ship.merge(orders[["order_id", "customer_id", "order_purchase_timestamp", "order_delivered_carrier_date", "order_delivered_customer_date"]], on="order_id")
    ship = ship.merge(customers[["customer_id", "customer_zip_code_prefix", "customer_city", "customer_state"]], on="customer_id")
    ship = ship.merge(sellers, on="seller_id")
    ship = ship.rename(columns={"customer_zip_code_prefix": "to_zip", "customer_city": "to_city", "customer_state": "to_state", "seller_zip_code_prefix": "from_zip", "seller_city": "from_city", "seller_state": "from_state"})
    zips = pd.Index(sorted(set(ship.to_zip) | set(ship.from_zip)))
    quality["postcodes_placed_by_wider_area"] = int((~zips.isin(geo.zip)).sum())
    pts = locate(geo, zips)
    for side in ("from", "to"):
        ship[f"{side}_lat"], ship[f"{side}_lng"] = (pts.loc[ship[f"{side}_zip"], c].to_numpy() for c in ("lat", "lng"))
    ship["km_line"] = haversine(ship.from_lat, ship.from_lng, ship.to_lat, ship.to_lng)
    ship["billable_kg"] = np.maximum(ship.kg, ship.litres / 6)
    ship["same_state"] = ship.from_state == ship.to_state
    ship["ordered"] = ship.order_purchase_timestamp.dt.normalize()
    ship["transit_days"] = (ship.order_delivered_customer_date - ship.order_delivered_carrier_date).dt.total_seconds() / 86400
    ship.to_zip, ship.from_zip = ship.to_zip.astype(str), ship.from_zip.astype(str)
    ship = ship.drop(columns=["order_purchase_timestamp", "order_delivered_carrier_date", "order_delivered_customer_date", "customer_id", "seller_id"])
    ship["order"] = pd.factorize(ship.order_id)[0]
    ship = ship.drop(columns="order_id")
    quality |= {"shipments": len(ship), "orders": int(ship.order.nunique()), "sellers_postcodes": int(ship.from_zip.nunique()), "freight_charged": float(ship.freight.sum()), "goods_value": float(ship.value.sum()), "tonnes": float(ship.kg.sum() / 1000), "billable_tonnes": float(ship.billable_kg.sum() / 1000), "same_state_share": float(ship.same_state.mean()), "median_km": float(ship.km_line.median())}
    ship.to_parquet(ROOT / "data/shipments.parquet", index=False)
    json.dump(quality, open(ROOT / "outputs/data_quality.json", "w"), indent=1)
    return ship, quality


if __name__ == "__main__":
    ship, quality = main(*sys.argv[1:])
    print(json.dumps(quality, indent=1))
