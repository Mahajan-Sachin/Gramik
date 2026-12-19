from collections import defaultdict
from typing import Optional
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from xml.sax.saxutils import escape
from backend.clustering import recompute_clusters
from backend.db import get_conn, init_schema
from backend.nlu import transcribe_audio_bytes
from backend.price_feed import simulate_hourly_prices
from backend.whatsapp import dispatch_cluster_alerts, handle_inbound_whatsapp, send_twilio_whatsapp

app = FastAPI(title="Gramik WhatsApp Price Clusters API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TriggerRunRequest(BaseModel):
    shock_category: Optional[str] = "Fertilisers"
    shock_pct: float = -0.05
    volatility: float = 0.025


class AgentReplyRequest(BaseModel):
    retailer_id: int
    agent_id: int
    body: str


class ResolveChatRequest(BaseModel):
    retailer_id: int


class ResetChatRequest(BaseModel):
    phone: str


@app.get("/api/health")
def health():
    init_schema()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM product")
            products = cur.fetchone()["c"]
            cur.execute("SELECT COUNT(*) AS c FROM cluster")
            clusters = cur.fetchone()["c"]
            cur.execute("SELECT COUNT(*) AS c FROM retailer")
            retailers = cur.fetchone()["c"]
            cur.execute("SELECT COUNT(*) AS c FROM price_run")
            runs = cur.fetchone()["c"]
    return {
        "status": "ok",
        "products": products,
        "clusters": clusters,
        "retailers": retailers,
        "price_runs": runs,
    }


@app.post("/api/webhook/whatsapp")
async def whatsapp_webhook(
    request: Request,
    From: Optional[str] = Form(default=None),
    Body: Optional[str] = Form(default=None),
    MessageSid: Optional[str] = Form(default=None),
    MediaUrl0: Optional[str] = Form(default=None),
):
    """
    Unified WhatsApp Webhook:
    - Handles Twilio Sandbox form-urlencoded requests and returns TwiML XML.
    - Also accepts JSON payloads {"from": "...", "body": "...", "wa_message_id": "..."} for API/testing.
    """
    ctype = request.headers.get("content-type", "")
    if "application/json" in ctype:
        payload = await request.json()
        res = handle_inbound_whatsapp(
            from_phone=payload["from"],
            body=payload.get("body", ""),
            wa_message_id=payload.get("wa_message_id"),
            media_url=payload.get("media_url"),
        )
        return res

    if not From:
        raise HTTPException(status_code=400, detail="Missing 'From' field")

    res = handle_inbound_whatsapp(
        from_phone=From,
        body=Body or "",
        wa_message_id=MessageSid,
        media_url=MediaUrl0,
    )
    reply_text = escape(res.get("reply") or "")
    twiml = f'<?xml version="1.0" encoding="UTF-8"?><Response><Message>{reply_text}</Message></Response>'
    return Response(content=twiml, media_type="text/xml")


@app.post("/api/webhook/whatsapp-voice")
async def whatsapp_voice_webhook(
    from_phone: str = Form(..., alias="from"),
    audio: UploadFile = File(...),
):
    """Browser voice-note endpoint: transcribes audio via Groq Whisper and runs the WhatsApp agent."""
    audio_bytes = await audio.read()
    stt_lang = "hi"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT language FROM retailer WHERE phone = %s", (from_phone,))
            r = cur.fetchone()
            if r and (r["language"] or "").lower().startswith("en"):
                stt_lang = "en"
    transcript = transcribe_audio_bytes(audio_bytes, audio.filename or "voice.webm", language=stt_lang)
    if not transcript:
        return {
            "transcript": "",
            "reply": "Awaaz saaf nahi aayi. Dobara bolein ya text bhejein.",
            "state": "IDLE",
        }
    res = handle_inbound_whatsapp(from_phone=from_phone, body=transcript)
    return {**res, "transcript": transcript}


@app.post("/api/price-runs/trigger")
def trigger_price_run(req: TriggerRunRequest | None = None):
    body = req or TriggerRunRequest()
    run_res = simulate_hourly_prices(
        volatility=body.volatility,
        shock_category=body.shock_category,
        shock_pct=body.shock_pct,
    )
    cluster_res = recompute_clusters(run_res["run_id"])
    alert_res = dispatch_cluster_alerts(run_res["run_id"], cluster_res.get("alert_candidates", []))
    return {
        "price_run": run_res,
        "clustering": {
            "clusters": cluster_res["clusters"],
            "changes": cluster_res["changes"],
        },
        "alerts": alert_res,
    }


@app.get("/api/clusters")
def list_clusters():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT sku_id, location_id, price
                FROM (
                    SELECT sku_id, location_id, price,
                           ROW_NUMBER() OVER (PARTITION BY sku_id, location_id ORDER BY recorded_at DESC, id DESC) AS rn
                    FROM price_history
                ) t
                WHERE rn <= 5
                ORDER BY sku_id, location_id, rn ASC
                """
            )
            hist_map: dict[tuple[int, int], list[float]] = defaultdict(list)
            for r in cur.fetchall():
                hist_map[(r["sku_id"], r["location_id"])].append(float(r["price"]))

            cur.execute(
                """
                SELECT c.id, c.cluster_key, c.label, c.method, c.min_price, c.max_price, c.avg_price,
                       c.agent_id, a.name AS agent_name, c.updated_at,
                       COUNT(DISTINCT cm.sku_id || '-' || cm.location_id) AS member_count,
                       COUNT(DISTINCT rc.retailer_id) AS retailer_count
                FROM cluster c
                LEFT JOIN agent a ON a.id = c.agent_id
                LEFT JOIN cluster_member cm ON cm.cluster_id = c.id
                LEFT JOIN retailer_cluster rc ON rc.cluster_id = c.id
                GROUP BY c.id, a.name
                ORDER BY c.id
                """
            )
            clusters = [dict(r) for r in cur.fetchall()]
            for c in clusters:
                cur.execute(
                    """
                    SELECT p.id AS sku_id, p.name AS sku_name, p.category, p.pack_size, p.unit,
                           l.id AS location_id, l.district, pc.price
                    FROM cluster_member cm
                    JOIN product p ON p.id = cm.sku_id
                    JOIN location l ON l.id = cm.location_id
                    JOIN price_current pc ON pc.sku_id = cm.sku_id AND pc.location_id = cm.location_id
                    WHERE cm.cluster_id = %s
                    ORDER BY pc.price DESC
                    """,
                    (c["id"],),
                )
                members = [dict(m) for m in cur.fetchall()]
                p1_list, p4_list, vol_list = [], [], []
                for m in members:
                    h = hist_map.get((m["sku_id"], m["location_id"]), [float(m["price"])])
                    curr_p = float(m["price"])
                    p1 = h[1] if len(h) > 1 else curr_p
                    p4 = h[-1] if len(h) > 1 else curr_p
                    pct_1h = round(((curr_p - p1) / max(p1, 1.0)) * 100.0, 2)
                    pct_4h = round(((curr_p - p4) / max(p4, 1.0)) * 100.0, 2)
                    vol_4h = round((float(np.std(h)) / max(float(np.mean(h)), 1.0)) * 100.0, 2) if len(h) > 1 else 0.0
                    m["pct_1h"] = pct_1h
                    m["pct_4h"] = pct_4h
                    m["vol_4h"] = vol_4h
                    p1_list.append(pct_1h)
                    p4_list.append(pct_4h)
                    vol_list.append(vol_4h)
                c["members"] = members
                c["pct_1h"] = round(sum(p1_list) / len(p1_list), 2) if p1_list else 0.0
                c["pct_4h"] = round(sum(p4_list) / len(p4_list), 2) if p4_list else 0.0
                c["vol_4h"] = round(sum(vol_list) / len(vol_list), 2) if vol_list else 0.0
    return {"clusters": clusters}


@app.get("/api/clusters/{cluster_id}/trend")
def cluster_trend(cluster_id: int):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pr.id AS run_id,
                       TO_CHAR(pr.started_at AT TIME ZONE 'Asia/Kolkata', 'HH24:MI') AS time_label,
                       ROUND(AVG(ph.price)::numeric, 2) AS avg_price,
                       ROUND(MIN(ph.price)::numeric, 2) AS min_price,
                       ROUND(MAX(ph.price)::numeric, 2) AS max_price
                FROM cluster_member cm
                JOIN price_history ph ON ph.sku_id = cm.sku_id AND ph.location_id = cm.location_id
                JOIN price_run pr ON pr.id = ph.run_id
                WHERE cm.cluster_id = %s
                GROUP BY pr.id, pr.started_at
                ORDER BY pr.id DESC
                LIMIT 24
                """,
                (cluster_id,),
            )
            pts = list(reversed([dict(r) for r in cur.fetchall()]))
    return {"cluster_id": cluster_id, "trend": pts}


@app.get("/api/cluster-changes")
def cluster_changes(limit: int = 40):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, run_id, cluster_id, cluster_label, change_type, details, created_at
                FROM cluster_change_log
                ORDER BY id DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = [dict(r) for r in cur.fetchall()]
    return {"changes": rows}


@app.get("/api/price-runs")
def list_price_runs(limit: int = 25):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, run_key, source, started_at, finished_at, rows_in, rows_changed FROM price_run ORDER BY id DESC LIMIT %s",
                (limit,),
            )
            rows = [dict(r) for r in cur.fetchall()]
    return {"runs": rows}


@app.get("/api/agent/inbox")
def agent_inbox(agent_id: Optional[int] = None):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, name, phone, active FROM agent ORDER BY id")
            agents = [dict(r) for r in cur.fetchall()]

            where = "WHERE r.state = 'AGENT_HANDOVER' OR EXISTS (SELECT 1 FROM message m WHERE m.retailer_id = r.id)"
            params: list = []
            if agent_id:
                where += " AND r.assigned_agent_id = %s"
                params.append(agent_id)

            cur.execute(
                f"""
                SELECT r.id, r.phone, r.shop_name, r.owner_name, r.district, r.pin_code,
                       r.state, r.language, r.assigned_agent_id, a.name AS agent_name, r.updated_at
                FROM retailer r
                LEFT JOIN agent a ON a.id = r.assigned_agent_id
                {where}
                ORDER BY CASE WHEN r.state = 'AGENT_HANDOVER' THEN 0 ELSE 1 END, r.updated_at DESC
                LIMIT 30
                """,
                params,
            )
            chats = [dict(r) for r in cur.fetchall()]

            for ch in chats:
                cur.execute(
                    """
                    SELECT id, direction, body, state, timestamp
                    FROM message
                    WHERE retailer_id = %s
                    ORDER BY timestamp ASC, id ASC
                    LIMIT 40
                    """,
                    (ch["id"],),
                )
                ch["messages"] = [dict(m) for m in cur.fetchall()]

                cur.execute(
                    """
                    SELECT c.id, c.label, c.min_price, c.max_price, c.avg_price
                    FROM retailer_cluster rc
                    JOIN cluster c ON c.id = rc.cluster_id
                    WHERE rc.retailer_id = %s
                    ORDER BY c.id
                    LIMIT 5
                    """,
                    (ch["id"],),
                )
                ch["clusters"] = [dict(cl) for cl in cur.fetchall()]

    return {"agents": agents, "chats": chats}


@app.post("/api/agent/reply")
def agent_reply(req: AgentReplyRequest):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, phone, shop_name FROM retailer WHERE id = %s", (req.retailer_id,))
            ret = cur.fetchone()
            if not ret:
                raise HTTPException(status_code=404, detail="Retailer not found")
            cur.execute("SELECT id, name FROM agent WHERE id = %s", (req.agent_id,))
            ag = cur.fetchone()
            agent_name = ag["name"] if ag else "Agent"

            formatted = f"Agent ({agent_name}): {req.body.strip()}"
            delivery_status, sid = send_twilio_whatsapp(ret["phone"], formatted)

            cur.execute(
                """
                INSERT INTO message (retailer_id, agent_id, state, direction, body, wa_message_id)
                VALUES (%s, %s, 'AGENT_HANDOVER', 'outbound', %s, %s)
                RETURNING id, timestamp
                """,
                (req.retailer_id, req.agent_id, formatted, sid),
            )
            msg = cur.fetchone()
            cur.execute("UPDATE retailer SET updated_at = NOW(), assigned_agent_id = %s WHERE id = %s", (req.agent_id, req.retailer_id))
    return {"status": "sent", "delivery_status": delivery_status, "message_id": msg["id"]}


@app.post("/api/agent/resolve")
def resolve_chat(req: ResolveChatRequest):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE retailer SET state = 'IDLE', updated_at = NOW() WHERE id = %s", (req.retailer_id,))
    return {"status": "resolved"}


@app.post("/api/retailers/reset")
def reset_retailer_chat(req: ResetChatRequest):
    p = req.phone.replace("whatsapp:", "").strip()
    if not p.startswith("+") and p.isdigit():
        p = "+" + p
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM retailer WHERE phone = %s", (p,))
    return {"status": "reset", "phone": p}


@app.get("/api/orders")
def list_orders(limit: int = 30):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT o.order_id, o.status, o.total, o.price_locked_until, o.created_at,
                       r.shop_name, r.phone, r.district,
                       STRING_AGG(p.name || ' x ' || oi.qty, ', ') AS items
                FROM orders o
                JOIN retailer r ON r.id = o.retailer_id
                LEFT JOIN order_item oi ON oi.order_id = o.order_id
                LEFT JOIN product p ON p.id = oi.sku_id
                GROUP BY o.id, r.shop_name, r.phone, r.district
                ORDER BY o.created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = [dict(r) for r in cur.fetchall()]
    return {"orders": rows}


@app.get("/api/alerts")
def list_alerts(limit: int = 30):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pal.id, pal.run_id, pal.cluster_id, c.label AS cluster_label,
                       r.shop_name, r.phone, pal.old_avg, pal.new_avg, pal.pct_change,
                       pal.delivery_status, pal.sent_at
                FROM price_alert_log pal
                JOIN cluster c ON c.id = pal.cluster_id
                JOIN retailer r ON r.id = pal.retailer_id
                ORDER BY pal.sent_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = [dict(r) for r in cur.fetchall()]
    return {"alerts": rows}
