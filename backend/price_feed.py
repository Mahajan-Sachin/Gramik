import random
from datetime import datetime, timezone
from typing import Any, Optional
from psycopg2.extras import execute_values
from backend.db import get_conn


def ingest_price_batch(
    rows: list[dict[str, Any]],
    source: str = "simulator",
    run_key: Optional[str] = None,
    recorded_at: Optional[datetime] = None,
) -> dict[str, Any]:
    """
    Ingest a batch of (sku_id, location_id, price) rows idempotently.
    Prevents duplicate runs when run_key matches an existing price_run.
    """
    ts = recorded_at or datetime.now(timezone.utc)
    with get_conn() as conn:
        with conn.cursor() as cur:
            if run_key:
                cur.execute("SELECT id FROM price_run WHERE run_key = %s", (run_key,))
                existing = cur.fetchone()
                if existing:
                    return {
                        "run_id": existing["id"],
                        "skipped": True,
                        "rows_in": 0,
                        "rows_changed": 0,
                    }

            cur.execute(
                """
                INSERT INTO price_run (run_key, source, started_at, rows_in, rows_changed)
                VALUES (%s, %s, %s, %s, 0)
                RETURNING id
                """,
                (run_key, source, ts, len(rows)),
            )
            run_id = cur.fetchone()["id"]

            cur.execute("SELECT sku_id, location_id, price FROM price_current")
            prev_map = {(r["sku_id"], r["location_id"]): float(r["price"]) for r in cur.fetchall()}

            rows_changed = 0
            current_vals = []
            history_vals = []
            for row in rows:
                sku_id = int(row["sku_id"])
                loc_id = int(row["location_id"])
                new_price = round(float(row["price"]), 2)
                old_price = prev_map.get((sku_id, loc_id))

                if old_price is None or abs(new_price - old_price) >= 0.01:
                    rows_changed += 1

                current_vals.append((sku_id, loc_id, new_price, ts))
                history_vals.append((sku_id, loc_id, new_price, run_id, ts))

            execute_values(
                cur,
                """
                INSERT INTO price_current (sku_id, location_id, price, updated_at)
                VALUES %s
                ON CONFLICT (sku_id, location_id)
                DO UPDATE SET price = EXCLUDED.price, updated_at = EXCLUDED.updated_at
                """,
                current_vals,
            )
            execute_values(
                cur,
                """
                INSERT INTO price_history (sku_id, location_id, price, run_id, recorded_at)
                VALUES %s
                ON CONFLICT (sku_id, location_id, run_id) DO NOTHING
                """,
                history_vals,
            )

            cur.execute(
                "UPDATE price_run SET finished_at = %s, rows_changed = %s WHERE id = %s",
                (datetime.now(timezone.utc), rows_changed, run_id),
            )
            return {
                "run_id": run_id,
                "skipped": False,
                "rows_in": len(rows),
                "rows_changed": rows_changed,
            }


def simulate_hourly_prices(
    run_key: Optional[str] = None,
    volatility: float = 0.025,
    shock_category: Optional[str] = None,
    shock_pct: float = -0.06,
    recorded_at: Optional[datetime] = None,
    rng: Optional[random.Random] = None,
) -> dict[str, Any]:
    """
    Generate realistic hourly district-level prices for all SKUs and UP districts.
    Optionally applies a noticeable price shock to a category (e.g. 'Fertilisers')
    so demo runs visibly trigger cluster updates and WhatsApp price alerts.
    """
    rgen = rng or random.Random()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, category, base_price FROM product ORDER BY id")
            products = cur.fetchall()
            cur.execute("SELECT id, district FROM location ORDER BY id")
            locations = cur.fetchall()
            cur.execute("SELECT sku_id, location_id, price FROM price_current")
            current_map = {(r["sku_id"], r["location_id"]): float(r["price"]) for r in cur.fetchall()}

    # Correlated district factors so neighboring districts (Barabanki/Lucknow) often move together
    district_macro = {}
    base_macro = rgen.uniform(-volatility * 0.5, volatility * 0.5)
    for loc in locations:
        if loc["district"] in ("Barabanki", "Lucknow"):
            district_macro[loc["id"]] = base_macro + rgen.uniform(-0.008, 0.008)
        else:
            district_macro[loc["id"]] = -base_macro * 0.5 + rgen.uniform(-0.012, 0.012)

    rows = []
    for prod in products:
        sku_id = prod["id"]
        base_price = float(prod["base_price"])
        cat_shock = shock_pct if (shock_category and prod["category"] == shock_category) else 0.0
        for loc in locations:
            loc_id = loc["id"]
            prev = current_map.get((sku_id, loc_id), base_price)
            noise = rgen.uniform(-volatility, volatility)
            factor = 1.0 + district_macro[loc_id] + noise + cat_shock
            # Keep prices bounded within +/-25% of base_price for realism
            new_price = max(base_price * 0.75, min(base_price * 1.25, prev * factor))
            rows.append({
                "sku_id": sku_id,
                "location_id": loc_id,
                "price": round(new_price, 0),
            })

    return ingest_price_batch(rows, source="simulator", run_key=run_key, recorded_at=recorded_at)
