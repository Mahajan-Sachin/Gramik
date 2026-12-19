import uuid
from fastapi.testclient import TestClient
from backend.app import app
from backend.clustering import recompute_clusters
from backend.db import get_conn
from backend.nlu import _fallback_parse
from backend.price_feed import ingest_price_batch

client = TestClient(app)


def test_health_and_seeded_counts():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["products"] >= 25
    assert data["retailers"] >= 100
    assert data["price_runs"] >= 24
    assert data["clusters"] > 0


def test_price_feed_no_duplicate_on_rerun():
    run_key = f"pytest_dedup_{uuid.uuid4().hex[:8]}"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT sku_id, location_id, price FROM price_current LIMIT 3")
            rows = [dict(r) for r in cur.fetchall()]

    first = ingest_price_batch(rows, source="pytest", run_key=run_key)
    second = ingest_price_batch(rows, source="pytest", run_key=run_key)
    assert first["skipped"] is False
    assert second["skipped"] is True
    assert second["run_id"] == first["run_id"]


def test_every_sku_location_has_cluster():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM price_current")
            total_prices = cur.fetchone()["c"]
            cur.execute("SELECT COUNT(*) AS c FROM cluster_member")
            total_members = cur.fetchone()["c"]
    assert total_prices > 0
    assert total_members == total_prices


def test_nlu_fallback_pack_and_agent_intents():
    r1 = _fallback_parse("DAP 50 kg bhej do")
    assert r1.intent == "order"
    assert r1.qty == 50.0
    assert r1.unit == "kg"

    r2 = _fallback_parse("agent se baat karni hai")
    assert r2.intent == "agent_handover"


def test_whatsapp_onboarding_order_and_handover_flow():
    test_phone = f"+919899{uuid.uuid4().int % 1000000:06d}"

    # 1. Greeting -> language prompt (Annexure A1)
    r1 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "Namaste"})
    assert "1. Hindi" in r1.json()["reply"]

    # 2. Language -> Shop name (natural LLM reply in Hindi)
    r2 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "1"})
    r2_rep = r2.json()["reply"]
    assert "नाम" in r2_rep or "naam" in r2_rep.lower() or "name" in r2_rep.lower()

    # 3. Shop name -> Pin code
    r3 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "Pytest Khad Bhandar"})
    r3_rep = r3.json()["reply"]
    assert "पिन" in r3_rep or "जिला" in r3_rep or "pin" in r3_rep.lower() or "district" in r3_rep.lower()

    # 4. Pin code (225001 = Barabanki) -> Category selection
    r4 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "225001"})
    r4_rep = r4.json()["reply"]
    r4_low = r4_rep.lower()
    assert any(k in r4_low for k in ("barabanki", "seeds", "categor")) or any(k in r4_rep for k in ("बाराबंकी", "बीज", "श्रेण"))

    # 5. Category 5 (All) -> Registration complete
    r5 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "5"})
    r5_rep = r5.json()["reply"]
    assert "barabanki" in r5_rep.lower() or "complete" in r5_rep.lower() or any(k in r5_rep for k in ("बाराबंकी", "पंजीकरण", "रजिस्ट्रेशन", "पूरा"))

    # 6. Rate query -> Annexure A1 rate + numbered options
    r6 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "DAP ka rate"})
    assert "DAP 50kg" in r6.json()["reply"] or "DAP 50" in r6.json()["reply"]
    assert "1. Order karein" in r6.json()["reply"] or "Rs." in r6.json()["reply"] or "₹" in r6.json()["reply"]

    # 7. Order -> qty -> confirm -> #GRM- order ID
    r7 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "1"})
    r7_rep = r7.json()["reply"]
    assert "kitne" in r7_rep.lower() or "कितने" in r7_rep or "मात्रा" in r7_rep
    r8 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "10"})
    assert "1. Confirm" in r8.json()["reply"] or "1. पुष्टि" in r8.json()["reply"]
    r9 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "1"})
    assert "#GRM-" in r9.json()["reply"]

    # 8. Agent handover -> routed to cluster agent
    r10 = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "agent se baat karni hai"})
    assert r10.json()["state"] == "AGENT_HANDOVER"
    assert "jod rahe hain" in r10.json()["reply"] or "जोड़" in r10.json()["reply"] or "संपर्क" in r10.json()["reply"]


def test_multilingual_punjabi_and_memory():
    test_phone = f"+919898{uuid.uuid4().int % 1000000:06d}"
    client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "hello"})
    client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "hinglish chalegi?"})
    client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "ਮੇਰਾ ਨਾਮ ਸਚਿਨ ਹੈ।"})
    r = client.post("/api/webhook/whatsapp", json={"from": test_phone, "body": "what name i told you?"})
    assert "sachin" in r.json()["reply"].lower() or "ਸਚਿਨ" in r.json()["reply"] or "सचिन" in r.json()["reply"]
