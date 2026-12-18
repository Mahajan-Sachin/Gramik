import json
import random
from datetime import datetime, timedelta, timezone
from backend.db import get_conn, init_schema
from backend.price_feed import simulate_hourly_prices
from backend.clustering import recompute_clusters

LOCATIONS = [
    ("Barabanki", "Uttar Pradesh", "225"),
    ("Lucknow", "Uttar Pradesh", "226"),
    ("Sitapur", "Uttar Pradesh", "261"),
    ("Hardoi", "Uttar Pradesh", "241"),
]

# 28 realistic UP agri-input SKUs across 4 categories with Hindi/Hinglish aliases
PRODUCTS = [
    # Fertilisers (7)
    ("DAP 50kg", "dap,di ammonium phosphate,khad,bori,iffco dap", "Fertilisers", "IFFCO", 50.0, "kg", 1350.0),
    ("Urea 45kg", "urea,neem coated urea,yuriya,safed khad", "Fertilisers", "IFFCO", 45.0, "kg", 266.0),
    ("NPK 12-32-16 50kg", "npk,12 32 16,mix khad", "Fertilisers", "IFFCO", 50.0, "kg", 1470.0),
    ("MOP Potash 50kg", "mop,potash,lal khad", "Fertilisers", "IPL", 50.0, "kg", 1650.0),
    ("SSP 50kg", "ssp,single super phosphate,super khad", "Fertilisers", "Coromandel", 50.0, "kg", 480.0),
    ("NPK 19-19-19 1kg", "water soluble npk,19 19 19,foliar khad", "Fertilisers", "Yara", 1.0, "kg", 165.0),
    ("Nano Urea 500ml", "nano urea,liquid urea,bottle urea", "Fertilisers", "IFFCO", 0.5, "L", 225.0),
    # Seeds (7)
    ("Wheat Seed HD-2967 40kg", "gehun,wheat,gehu beej,hd 2967,hd2967", "Seeds", "Mahyco", 40.0, "kg", 1680.0),
    ("Wheat Seed DBW-187 20kg", "gehun 20kg,dbw 187,wheat small bag", "Seeds", "Nuziveedu", 20.0, "kg", 920.0),
    ("Paddy Seed Hybrid 3kg", "dhaan,paddy,chawal beej,hybrid dhaan", "Seeds", "Bayer Arize", 3.0, "kg", 980.0),
    ("Mustard Seed 1kg", "sarson,mustard,sarson beej,pioneer 45s46", "Seeds", "Pioneer", 1.0, "kg", 790.0),
    ("Maize Seed 5kg", "makka,maize,bhutta beej", "Seeds", "Syngenta", 5.0, "kg", 1450.0),
    ("Potato Seed Kufri 50kg", "aloo,potato,aloo beej,kufri", "Seeds", "CPRI", 50.0, "kg", 1850.0),
    ("Moong Seed 4kg", "moong,mung,dal beej", "Seeds", "Kaveri", 4.0, "kg", 640.0),
    # Crop Protection (7)
    ("Imidacloprid 17.8% 250ml", "imida,imidacloprid,chepa dawai,mahoo spray", "Crop Protection", "Bayer", 0.25, "L", 340.0),
    ("Chlorpyrifos 20% 1L", "chloro,chlorpyrifos,deemak dawai,keeda mar", "Crop Protection", "UPL", 1.0, "L", 460.0),
    ("Glyphosate 41% 1L", "glyphosate,roundup,ghas mar,kharpatwar", "Crop Protection", "Bayer", 1.0, "L", 490.0),
    ("Mancozeb 75% WP 1kg", "mancozeb,m45,fufund dawai,fungicide", "Crop Protection", "UPL", 1.0, "kg", 410.0),
    ("Coragen 150ml", "coragen,sundi dawai,illi spray", "Crop Protection", "FMC", 0.15, "L", 1620.0),
    ("2,4-D Amine 500ml", "2 4 d,24d,chaudi patti ghas", "Crop Protection", "Dhanuka", 0.5, "L", 230.0),
    ("Neem Oil 1500ppm 1L", "neem oil,neem tel,organic spray", "Crop Protection", "Parry", 1.0, "L", 390.0),
    # Nutrition (7)
    ("Zinc Sulphate 33% 5kg", "zinc,jasta,zinc sulphate", "Nutrition", "Aries", 5.0, "kg", 540.0),
    ("Sulphur 90% WDG 3kg", "sulphur,gandhak,cosavet", "Nutrition", "Sulphur Mills", 3.0, "kg", 360.0),
    ("Sagarika Granules 10kg", "sagarika,seaweed,jad vikas", "Nutrition", "IFFCO", 10.0, "kg", 430.0),
    ("Humic Acid 98% 1kg", "humic,humic acid,kala sona", "Nutrition", "Katyayani", 1.0, "kg", 320.0),
    ("Boron 20% 500g", "boron,phool jhadna,suhaga", "Nutrition", "Aries", 0.5, "kg", 260.0),
    ("Vermicompost Manure 25kg", "vermicompost,kenchua khad,jaivik khad,manure", "Nutrition", "Gramik Organic", 25.0, "kg", 290.0),
    ("Calcium Nitrate 25kg", "calcium nitrate,calcium khad", "Nutrition", "Yara", 25.0, "kg", 1580.0),
]

AGENTS = [
    ("Rahul Verma", "+919839001101"),
    ("Priya Tiwari", "+919839001102"),
    ("Amit Yadav", "+919839001103"),
]

SHOP_PREFIXES = [
    "Sharma", "Verma", "Gupta", "Tiwari", "Yadav", "Maurya", "Patel", "Singh",
    "Mishra", "Chaudhary", "Pandey", "Kushwaha", "Awasthi", "Shukla", "Dubey",
    "Tripathi", "Rastogi", "Srivastava", "Bajpai", "Dwivedi",
]
SHOP_SUFFIXES = [
    "Khad Bhandar", "Krishi Kendra", "Beej Bhandar", "Agri Store", "Kisan Seva Kendra",
]
CAT_SETS = [
    ["Fertilisers", "Seeds"],
    ["Crop Protection", "Nutrition"],
    ["Fertilisers", "Seeds", "Crop Protection", "Nutrition"],
    ["Seeds", "Nutrition"],
    ["Fertilisers", "Crop Protection"],
]


def seed_database(force: bool = False) -> dict:
    init_schema()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM product")
            prod_count = cur.fetchone()["c"]
            cur.execute("SELECT COUNT(*) AS c FROM price_run")
            run_count = cur.fetchone()["c"]
            if not force and prod_count >= 25 and run_count >= 24:
                return {"status": "already_seeded", "products": prod_count, "runs": run_count}

            for district, state, pin_prefix in LOCATIONS:
                cur.execute(
                    """
                    INSERT INTO location (district, state, pin_prefixes)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (district) DO UPDATE SET pin_prefixes = EXCLUDED.pin_prefixes
                    """,
                    (district, state, pin_prefix),
                )

            for name, aliases, cat, brand, pack_size, unit, base_price in PRODUCTS:
                cur.execute(
                    """
                    INSERT INTO product (name, aliases, category, brand, pack_size, unit, stock_available, base_price)
                    VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s)
                    ON CONFLICT (name) DO UPDATE SET aliases = EXCLUDED.aliases, base_price = EXCLUDED.base_price
                    """,
                    (name, aliases, cat, brand, pack_size, unit, base_price),
                )

            for name, phone in AGENTS:
                cur.execute(
                    """
                    INSERT INTO agent (name, phone, active)
                    VALUES (%s, %s, TRUE)
                    ON CONFLICT (phone) DO UPDATE SET name = EXCLUDED.name
                    """,
                    (name, phone),
                )

            # Seed 100 retailers across the 4 UP districts
            rng = random.Random(42)
            for i in range(1, 101):
                dist, _, pin_pfx = LOCATIONS[(i - 1) % len(LOCATIONS)]
                phone = f"+9199000{i:05d}"
                prefix = SHOP_PREFIXES[(i - 1) % len(SHOP_PREFIXES)]
                suffix = SHOP_SUFFIXES[((i - 1) // len(SHOP_PREFIXES)) % len(SHOP_SUFFIXES)]
                shop_name = f"{prefix} {suffix} #{i}"
                owner_name = f"{prefix} ji"
                pin_code = f"{pin_pfx}{rng.randint(101, 499)}"
                cats = CAT_SETS[(i - 1) % len(CAT_SETS)]
                ctx = json.dumps({"categories": cats})
                cur.execute(
                    """
                    INSERT INTO retailer (phone, shop_name, owner_name, pin_code, district, language, state, context_json)
                    VALUES (%s, %s, %s, %s, %s, 'hi', 'IDLE', %s)
                    ON CONFLICT (phone) DO NOTHING
                    """,
                    (phone, shop_name, owner_name, pin_code, dist, ctx),
                )

    # Simulate 24 hourly price runs
    now = datetime.now(timezone.utc)
    rng = random.Random(2026)
    last_run_id = None
    for h in range(24, 0, -1):
        ts = now - timedelta(hours=h)
        run_key = f"seed_hour_{25 - h:02d}"
        shock_cat = "Fertilisers" if h in (12, 1) else None
        res = simulate_hourly_prices(
            run_key=run_key,
            volatility=0.02,
            shock_category=shock_cat,
            shock_pct=-0.04 if shock_cat else 0.0,
            recorded_at=ts,
            rng=rng,
        )
        last_run_id = res["run_id"]
        # Recompute clusters on initial run and last 3 runs to populate realistic cluster_change_log
        if not res["skipped"] and h in (24, 3, 2, 1):
            recompute_clusters(last_run_id)

    return {"status": "seeded", "products": len(PRODUCTS), "retailers": 100, "runs": 24}


if __name__ == "__main__":
    print(seed_database())
