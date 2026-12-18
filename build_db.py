import argparse
import os
import sqlite3
import time
from contextlib import closing

import ijson


def build_sqlite(durations_path: str, db_path: str, chunk_size: int = 500_000):
    if os.path.exists(db_path):
        print(f"База уже существует: {db_path}")
        return

    start = last_log = time.perf_counter()
    total = 0
    batch = []
    with closing(sqlite3.connect(db_path)) as conn:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=OFF")
        cur.execute("PRAGMA synchronous=OFF")
        cur.execute("PRAGMA cache_size=200000")
        cur.execute("PRAGMA temp_store=MEMORY")
        cur.execute("PRAGMA locking_mode=EXCLUSIVE")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS durations (
                from_id INTEGER NOT NULL,
                to_id   INTEGER NOT NULL,
                dist    INTEGER NOT NULL
            )
        """)
        conn.commit()

        with open(durations_path, "rb") as file:
            for record in ijson.items(file, "item"):
                batch.append((record["from"], record["to"], record["dist"]))
                if len(batch) >= chunk_size:
                    cur.executemany("INSERT INTO durations VALUES (?,?,?)", batch)
                    conn.commit()
                    total += len(batch)
                    batch.clear()
                    now = time.perf_counter()
                    if now - last_log >= 30:
                        print(f"Загружено записей: {total:,}", flush=True)
                        last_log = now
        if batch:
            cur.executemany("INSERT INTO durations VALUES (?,?,?)", batch)
            conn.commit()
            total += len(batch)

        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_from_to ON durations (from_id, to_id)")
        conn.commit()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("ANALYZE")

    print(f"Записей: {total:,}. Время: {time.perf_counter() - start:.1f} с")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--db", default="data/durations.sqlite")
    parser.add_argument("--chunk-size", type=int, default=500_000)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.db) or ".", exist_ok=True)
    build_sqlite(args.input, args.db, args.chunk_size)
