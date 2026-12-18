import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np


def build_matrix(data, target):
    with (data / "ml_ozon_logistic_dataSetOrders.json").open(encoding="utf-8") as file:
        ids = sorted(row["ID"] for row in json.load(file)["Orders"])
    n = len(ids)
    if not ids or ids[0] != 0 or len(set(ids)) != n:
        raise ValueError("Ожидались уникальные ID с точкой склада 0")
    if target.exists():
        matrix = np.load(target, mmap_mode="r")
        if (
            matrix.shape != (n, n)
            or matrix.dtype != np.uint16
            or matrix.diagonal().any()
            or matrix.max() == 65535
        ):
            raise ValueError("Проверьте размер, тип и полноту существующей матрицы")
        print(f"Используется готовая матрица {target}")
        return
    index = np.full(ids[-1] + 1, -1, dtype=np.int32)
    index[ids] = np.arange(n)
    missing = np.iinfo(np.uint16).max
    matrix = np.full((n, n), missing, dtype=np.uint16)
    np.fill_diagonal(matrix, 0)
    db = data / "durations.sqlite"
    if Path(str(db) + "-wal").exists():
        raise RuntimeError("Закройте соединения записи и проверьте состояние WAL")
    total = 0
    with closing(sqlite3.connect(db.resolve().as_uri() + "?immutable=1", uri=True)) as conn:
        rows = conn.execute("SELECT from_id, to_id, dist FROM durations NOT INDEXED")
        while batch := rows.fetchmany(200_000):
            block = np.asarray(batch)
            if block.dtype.kind not in "iu" or block.min() < 0:
                raise ValueError("Ожидались целые неотрицательные значения")
            a, b, seconds = block.T
            if max(a.max(), b.max()) >= len(index) or seconds.max() >= missing:
                raise ValueError("ID или время вне диапазона")
            i, j = index[a], index[b]
            if min(i.min(), j.min()) < 0 or np.any(i == j):
                raise ValueError("Неизвестный ID или неожиданная диагональная пара")
            matrix[i, j] = seconds
            total += len(batch)
            if total % 50_000_000 == 0:
                print(f"{total:,} пар", flush=True)

    if total != n * (n - 1) or matrix.max() == missing:
        raise ValueError("Пропуски или дубликаты направленных пар")
    with target.open("xb") as file:
        np.save(file, matrix)
    print(f"{total:,} пар, максимум {matrix.max()} с, {target.stat().st_size:,} байт")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    start = perf_counter()
    build_matrix(args.data, args.data / "durations_uint16.npy")
    print(f"Подготовка за {perf_counter() - start:.2f} с")
