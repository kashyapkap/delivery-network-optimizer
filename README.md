# Delivery Network Optimizer

**Where should warehouses be located, and how should deliveries be routed to minimize total distribution costs?**

This project answers that with 74,980 real orders from Brazil. It chooses warehouses, the areas they serve, and whether each area gets own vans, a parcel carrier or direct shipping from sellers.

![Dashboard with a map of Brazil showing which warehouse serves each area](images/dashboard.png)

## The answer

| Orders a day | Open, if sellers can ship direct | Saving | Open, if all goods use own warehouses |
|---|---|---|---|
| 205 (today) | None | – | São Paulo |
| 1,027 | None (São Paulo and Rio cost 0.1% more) | – | São Paulo, Rio, Belo Horizonte |
| 1,438 | São Paulo, Rio, Feira de Santana | 2.4% | São Paulo, Rio, Belo Horizonte, Feira de Santana |
| 2,054 | São Paulo, Rio, Salvador | 4.9% | São Paulo, Rio, Belo Horizonte, Salvador |

- **Routes change the answer.** At 2,054 orders a day, choosing sites on parcel prices alone gives one warehouse, in Feira de Santana. Adding planned van routes gives São Paulo, Rio and Salvador, and cuts yearly cost from R$28.57M to R$27.26M.
- **The safer start is two warehouses.** Over 300 possible futures, São Paulo and Rio save as much on average as all three (2.2%). In a bad case they cost 5.6% more than the best plan, against 8.1% for all three.
- **Faster delivery has a price.** The cheapest network at 2,054 orders a day delivers 63% of orders within a week, against 49% shipped direct. Adding Belo Horizonte gives 66% for R$129K a year, about R$5 for each extra fast order.
- **Routing:** on 16 sampled city days at 1,027 orders a day, planned routes cost 6% less than always driving to the nearest stop.

Savings are modelled. Orders, locations, weights and freight charges are real. Warehouse, van, handling and stock costs are assumptions, and higher volumes assume the same buying pattern. With nine costs varied together in 60 random combinations, the saving was 0% to 10% in nine out of ten, and opening nothing was still cheapest in 25%.

The dashboard opens at ten times today's volume. Download `dashboard.html` and open it in a browser to explore the maps, change the assumptions and follow each van.

## How it works

1. **Clean** (`src/prepare.py`): one year of shipped orders, each placed at the middle of its postcode area.
2. **Price** (`src/costs.py`): a freight formula learned from real charges. On later shipments its average error was R$6.43, against R$12.31 for one flat price. It ran 8% low there because charges rose.
3. **Measure** (`src/distances.py`): real road distances from 52 candidate cities to 850 postcode areas.
4. **Route** (`src/routes.py`, `src/vans.py`): vehicle routing with weight, volume and shift limits, on sampled real days.
5. **Locate** (`src/network.py`): mixed-integer optimization of sites, areas and van options, then city swaps with stock cost included.
6. **Repeat** (`src/study.py`): route costs feed back until the sites stop changing, then the plan is compared and stress-tested.
7. **Test the future** (`src/robust.py`): sites are fixed first, then areas and vans are planned again for each possible demand and cost.
8. **Price speed** (`src/service.py`): delivery times learned from real parcels, and the cheapest network at each level of speed.

## Checks

- 17 automated tests. One compares the optimizer with trying every combination on 12 small networks.
- Separate code recalculated the main result from the raw files, within 0.6%, with the same 4.9% saving.
- All 225 van routes from the 16 sampled days were driven on the real road map. In total they were 2.8% shorter than planned, and every day was within 8%. About 20% of vans would run past their 9-hour shift, 4% by more than half an hour.
- The full site search takes about 2 seconds, and two simple methods found the same sites (`src/benchmark.py`). This problem does not need anything more complex.
- On 12 other days, the routing used here came within 0.4% of a search four times as long. Driving to the nearest stop was 6.1% above it.

## Limits

- Parcel charges are what customers paid in 2018, raised to 2026 prices with official inflation. A large shipper could negotiate less, which would favour the carrier.
- Future demand is drawn from one year of history: its quietest and busiest months, and its drift towards São Paulo.
- Delivery speed is time in transit. It assumes 95% of own-van deliveries succeed on schedule.
- The map outline and state lines are approximate, drawn from postcode locations.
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
python src/shapes.py
python src/study.py
python src/robust.py
python src/service.py
python src/benchmark.py
python src/road_lines.py
python src/dashboard.py
python -m unittest discover tests
```

The study takes about 10 minutes on a 16-thread computer, and the later steps about 10 more. The road steps send approximate positions to the public OSRM server. Exact figures can shift slightly between runs, because route searches stop on a time limit.

## Sources and licence

- **Data:** Brazilian E-Commerce Public Dataset by Olist, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The files in `data/`, `outputs/` and `dashboard.html` are derived from it and keep the same licence: non-commercial use, with credit.
- **Roads:** [OSRM](https://project-osrm.org), © OpenStreetMap contributors.
- **Truck rates:** Brazil's 2026 minimum freight rates, as reported by [CIOT Online](https://www.ciotonline.com.br/blog/piso-minimo-frete-antt-2026-tabela).
- **Inflation:** Central Bank of Brazil, series 433 (IPCA).
- **Rents:** 2026 averages by state, as reported in the Brazilian press from property consultancies. Other states use a national figure.

Built with AI help.
