# Delivery Network Optimizer

**Where should warehouses be located, and how should deliveries be routed to minimize total distribution costs?**

This project answers that with 74,980 real orders from Brazil. It chooses warehouses, the areas they serve, and whether each area gets own vans, a parcel carrier or direct shipping from sellers.

## The answer

| Orders a day | Open, if sellers can ship direct | Saving | Open, if all goods use own warehouses |
|---|---|---|---|
| 205 (today) | None | – | São Paulo |
| 1,027 | São Paulo, Rio de Janeiro | 0.3% (break-even) | São Paulo, Rio, Belo Horizonte |
| 1,438 | São Paulo, Rio, Salvador | 2.7% | São Paulo, Rio, Belo Horizonte, Feira de Santana |
| 2,054 | São Paulo, Rio, Salvador | 5.3% | São Paulo, Rio, Belo Horizonte, Salvador |

- **Routes change the answer.** At 2,054 orders a day, choosing sites on parcel prices alone gives one warehouse, in Feira de Santana. Adding planned van routes gives São Paulo, Rio and Salvador, and cuts yearly cost from R$28.57M to R$27.16M.
- **Routing:** vans run twice a week within about 25 to 77 km. On 16 sampled city days at 1,027 orders a day, planned routes cost 4% less than always driving to the nearest stop.
- **Confidence:** with nine costs varied together in 60 random combinations, the saving was 0% to 10% in nine out of ten. Opening nothing was still cheapest in 22% of them.

Savings are modelled. Orders, locations, weights and freight charges are real. Warehouse, van, handling and stock costs are assumptions, and higher volumes assume the same buying pattern.

Open `dashboard.html` in a browser to change the assumptions and see the plan update.

## How it works

1. **Clean** (`src/prepare.py`): one year of shipped orders, each placed at the middle of its postcode area.
2. **Price** (`src/costs.py`): a freight formula learned from real charges. On later shipments its average error was R$6.43, against R$12.31 for one flat price. It ran 8% low there because charges rose.
3. **Measure** (`src/distances.py`): real road distances from 52 candidate cities to 850 postcode areas.
4. **Route** (`src/routes.py`, `src/vans.py`): vehicle routing with weight, volume and shift limits, on sampled real days.
5. **Locate** (`src/network.py`): exact mixed-integer optimization of sites, areas and van options.
6. **Repeat** (`src/study.py`): route costs feed back until the sites stop changing, then the plan is compared and stress-tested.

## Checks

- 11 automated tests. One compares the optimizer with trying every combination on 12 small networks.
- Separate code recalculated the main result from the raw files, within 0.5%, with the same 5.3% saving.
- Estimated route distances were within 6% of real roads on the two days checked. An earlier version was 9% short, so it was recalibrated and everything was rerun.

## Limits

- Parcel charges are what customers paid in 2018, raised to 2026 prices with official inflation. A large shipper could negotiate less, which would favour the carrier.
- Tolls, state tax differences and failed deliveries are not included.
- Salvador and Feira de Santana cost almost the same. Treat them as one choice.

## Run it

Download the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `raw/`, then:

```
pip install -r requirements.txt
python src/prepare.py
python src/costs.py
python src/distances.py
python src/routes.py
python src/study.py
python src/road_lines.py
python src/dashboard.py
python -m unittest discover tests
```

The study takes about 10 minutes on a 16-thread computer. Exact figures can shift slightly between runs, because route searches stop on a time limit.

## Sources and licence

- **Data:** Brazilian E-Commerce Public Dataset by Olist, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The files in `data/`, `outputs/` and `dashboard.html` are derived from it and keep the same licence: non-commercial use, with credit.
- **Roads:** [OSRM](https://project-osrm.org), © OpenStreetMap contributors.
- **Truck rates:** Brazil's 2026 minimum freight rates, as reported by [CIOT Online](https://www.ciotonline.com.br/blog/piso-minimo-frete-antt-2026-tabela).
- **Inflation:** Central Bank of Brazil, series 433 (IPCA).
- **Rents:** 2026 averages by state, as reported in the Brazilian press from property consultancies. Other states use a national figure.

Built with AI help.
