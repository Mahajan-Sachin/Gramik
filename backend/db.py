from contextlib import contextmanager
from typing import Iterator
import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import SimpleConnectionPool
from backend.config import get_settings

_POOL: SimpleConnectionPool | None = None


def _get_pool() -> SimpleConnectionPool:
    global _POOL
    if _POOL is None:
        settings = get_settings()
        if not settings.database_url:
            raise RuntimeError("DATABASE_URL is not configured")
        _POOL = SimpleConnectionPool(
            1,
            5,
            settings.database_url,
            cursor_factory=RealDictCursor,
            keepalives=1,
            keepalives_idle=20,
            keepalives_interval=5,
            keepalives_count=3,
        )
    return _POOL


@contextmanager
def get_conn() -> Iterator[psycopg2.extensions.connection]:
    pool = _get_pool()
    conn = pool.getconn()
    if conn.closed:
        pool.putconn(conn, close=True)
        conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        if not conn.closed:
            conn.rollback()
        raise
    finally:
        pool.putconn(conn, close=bool(conn.closed))


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS location (
    id SERIAL PRIMARY KEY,
    district TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL DEFAULT 'Uttar Pradesh',
    pin_prefixes TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS product (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    aliases TEXT NOT NULL,
    category TEXT NOT NULL,
    brand TEXT NOT NULL,
    pack_size DOUBLE PRECISION NOT NULL,
    unit TEXT NOT NULL,
    stock_available BOOLEAN NOT NULL DEFAULT TRUE,
    base_price DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS price_run (
    id SERIAL PRIMARY KEY,
    run_key TEXT UNIQUE,
    source TEXT NOT NULL DEFAULT 'simulator',
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    rows_in INTEGER NOT NULL DEFAULT 0,
    rows_changed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS price_current (
    sku_id INTEGER NOT NULL REFERENCES product(id) ON DELETE CASCADE,
    location_id INTEGER NOT NULL REFERENCES location(id) ON DELETE CASCADE,
    price DOUBLE PRECISION NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (sku_id, location_id)
);

CREATE TABLE IF NOT EXISTS price_history (
    id SERIAL PRIMARY KEY,
    sku_id INTEGER NOT NULL REFERENCES product(id) ON DELETE CASCADE,
    location_id INTEGER NOT NULL REFERENCES location(id) ON DELETE CASCADE,
    price DOUBLE PRECISION NOT NULL,
    run_id INTEGER NOT NULL REFERENCES price_run(id) ON DELETE CASCADE,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (sku_id, location_id, run_id)
);

CREATE TABLE IF NOT EXISTS agent (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    phone TEXT NOT NULL UNIQUE,
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS cluster (
    id SERIAL PRIMARY KEY,
    cluster_key TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL,
    method TEXT NOT NULL,
    min_price DOUBLE PRECISION NOT NULL,
    max_price DOUBLE PRECISION NOT NULL,
    avg_price DOUBLE PRECISION NOT NULL,
    agent_id INTEGER REFERENCES agent(id),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS cluster_member (
    cluster_id INTEGER NOT NULL REFERENCES cluster(id) ON DELETE CASCADE,
    sku_id INTEGER NOT NULL REFERENCES product(id) ON DELETE CASCADE,
    location_id INTEGER NOT NULL REFERENCES location(id) ON DELETE CASCADE,
    since_run_id INTEGER NOT NULL REFERENCES price_run(id),
    PRIMARY KEY (sku_id, location_id)
);

CREATE TABLE IF NOT EXISTS cluster_change_log (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES price_run(id) ON DELETE CASCADE,
    cluster_id INTEGER REFERENCES cluster(id) ON DELETE SET NULL,
    cluster_label TEXT NOT NULL,
    change_type TEXT NOT NULL CHECK (change_type IN ('created', 'removed', 'range_changed', 'member_moved')),
    details TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS retailer (
    id SERIAL PRIMARY KEY,
    phone TEXT NOT NULL UNIQUE,
    shop_name TEXT,
    owner_name TEXT,
    pin_code TEXT,
    district TEXT,
    language TEXT NOT NULL DEFAULT 'hi',
    state TEXT NOT NULL DEFAULT 'ONBOARD_LANG',
    context_json TEXT NOT NULL DEFAULT '{}',
    assigned_agent_id INTEGER REFERENCES agent(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS retailer_cluster (
    retailer_id INTEGER NOT NULL REFERENCES retailer(id) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL REFERENCES cluster(id) ON DELETE CASCADE,
    PRIMARY KEY (retailer_id, cluster_id)
);

CREATE TABLE IF NOT EXISTS message (
    id SERIAL PRIMARY KEY,
    retailer_id INTEGER NOT NULL REFERENCES retailer(id) ON DELETE CASCADE,
    agent_id INTEGER REFERENCES agent(id),
    state TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('inbound', 'outbound')),
    body TEXT NOT NULL,
    wa_message_id TEXT UNIQUE,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS orders (
    id SERIAL PRIMARY KEY,
    order_id TEXT NOT NULL UNIQUE,
    retailer_id INTEGER NOT NULL REFERENCES retailer(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'confirmed',
    total DOUBLE PRECISION NOT NULL,
    price_locked_until TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS order_item (
    id SERIAL PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    sku_id INTEGER NOT NULL REFERENCES product(id),
    qty INTEGER NOT NULL,
    unit_price DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS price_alert_log (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES price_run(id) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL REFERENCES cluster(id) ON DELETE CASCADE,
    retailer_id INTEGER NOT NULL REFERENCES retailer(id) ON DELETE CASCADE,
    old_avg DOUBLE PRECISION NOT NULL,
    new_avg DOUBLE PRECISION NOT NULL,
    pct_change DOUBLE PRECISION NOT NULL,
    body TEXT NOT NULL,
    delivery_status TEXT NOT NULL DEFAULT 'logged',
    sent_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, cluster_id, retailer_id)
);

CREATE INDEX IF NOT EXISTS idx_price_history_sku_loc ON price_history(sku_id, location_id, recorded_at DESC);
CREATE INDEX IF NOT EXISTS idx_message_retailer_ts ON message(retailer_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_cluster_change_run ON cluster_change_log(run_id DESC);
"""


def init_schema() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
