import json
import sqlite3
from contextlib import closing
from pathlib import Path


def validate_solution(result, data_dir=Path("data")):
    data_dir = Path(data_dir)
    db = data_dir / "durations.sqlite"
    with (data_dir / "ml_ozon_logistic_dataSetCouriers.json").open(encoding="utf-8") as file:
        data = json.load(file)
    with (data_dir / "ml_ozon_logistic_dataSetOrders.json").open(encoding="utf-8") as file:
        zones = {o["ID"]: o["MpId"] for o in json.load(file)["Orders"] if o["ID"] != 0}
    depot = data["Warehouse"]["ID"]
    shift = data["CourierTimeWork"]
    bound = min(43200, shift["TSEnd"] - shift["TSStart"])
    skills = {
        c["ID"]: {s["MpID"]: s["ServiceTime"] for s in c["ServiceTimeInMps"]}
        for c in data["Couriers"]
    }

    drivers, seen, served_zones = set(), set(), set()
    durations = []
    travel = service = 0
    if Path(str(db) + "-wal").exists():
        raise RuntimeError("SQLite должна быть закрыта для записи")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?immutable=1", uri=True)) as conn:
        for row in result["Routes"]:
            c, r = row["CourierID"], row["Route"]
            if c in drivers or len(r) < 3 or r[0] != depot or r[-1] != depot:
                raise ValueError("Повтор курьера или неверные границы маршрута")
            drivers.add(c)
            stops = set(r[1:-1])
            if len(stops) != len(r) - 2 or stops & seen:
                raise ValueError("Повтор заказа")
            route_zones = {zones[x] for x in stops}
            if route_zones & served_zones:
                raise ValueError("Разделённый микрополигон")
            seen.update(stops)
            served_zones.update(route_zones)

            route_service = sum(skills[c][zones[x]] for x in r[1:-1])
            path = [0, *r[1:-1], 0]
            route_travel = 0
            for a, b in zip(path, path[1:]):
                dist = conn.execute(
                    "SELECT dist FROM durations WHERE from_id=? AND to_id=?", (a, b)
                ).fetchone()
                if dist is None or dist[0] < 0:
                    raise ValueError(f"Нет корректного времени {a} -> {b}")
                route_travel += dist[0]

            duration = route_travel + route_service
            if duration > bound:
                raise ValueError(f"Превышение смены у курьера {c}")
            durations.append(duration)
            travel += route_travel
            service += route_service

    missing = zones.keys() - seen
    declared = result["UnassignedOrders"]
    if len(declared) != len(set(declared)) or set(declared) != missing:
        raise ValueError("Неверный список необслуженных заказов")
    if any(zones[x] in served_zones for x in missing):
        raise ValueError("Частично обслуженный микрополигон")

    penalty = len(missing) * 3000
    return dict(
        objective=travel + service + penalty,
        travel=travel,
        service=service,
        active=len(durations),
        assigned=len(seen),
        unassigned=len(missing),
        penalty=penalty,
        violations=0,
        maximum=max(durations, default=0),
        balance=max(durations) / min(durations) if durations and min(durations) > 0 else None,
        durations=sorted(durations),
    )
