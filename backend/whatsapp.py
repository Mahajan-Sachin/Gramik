import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
import httpx
from backend.agent_graph import run_langgraph_agent
from backend.config import get_settings
from backend.db import get_conn
from backend.nlu import parse_retailer_message, transcribe_voice_note

PIN_TO_DISTRICT = {
    "225": "Barabanki",
    "226": "Lucknow",
    "261": "Sitapur",
    "241": "Hardoi",
}

CATEGORIES = ["Seeds", "Fertilisers", "Crop Protection", "Nutrition"]


def normalize_phone(raw: str) -> str:
    p = raw.replace("whatsapp:", "").strip()
    if not p.startswith("+") and p.isdigit():
        p = "+" + p
    return p


def send_twilio_whatsapp(to_phone: str, body: str) -> tuple[str, Optional[str]]:
    """
    Send an outbound WhatsApp message via Twilio REST API.
    Returns (delivery_status, message_sid_or_error).
    Skips seeded dummy numbers (+9199000...) gracefully so bulk runs never fail.
    """
    settings = get_settings()
    clean_phone = normalize_phone(to_phone)
    if clean_phone.startswith("+9199000"):
        return ("logged_simulated", None)
    if not settings.twilio_account_sid or not settings.twilio_auth_token:
        return ("logged_no_credentials", None)

    try:
        resp = httpx.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{settings.twilio_account_sid}/Messages.json",
            auth=(settings.twilio_account_sid, settings.twilio_auth_token),
            data={
                "From": settings.twilio_whatsapp_from,
                "To": f"whatsapp:{clean_phone}",
                "Body": body,
            },
            timeout=15,
        )
        if resp.status_code in (200, 201):
            data = resp.json()
            return ("sent_twilio", data.get("sid"))
        return (f"twilio_err_{resp.status_code}", resp.text[:200])
    except Exception as exc:
        return ("twilio_exception", str(exc)[:200])


def _district_from_pin(pin: str) -> Optional[str]:
    digits = re.sub(r"\D", "", pin)
    if len(digits) == 6 and digits[:3] in PIN_TO_DISTRICT:
        return PIN_TO_DISTRICT[digits[:3]]
    return None


def _link_retailer_clusters(cur, retailer_id: int, district: str, categories: list[str] | None) -> None:
    cur.execute("DELETE FROM retailer_cluster WHERE retailer_id = %s", (retailer_id,))
    if categories:
        cur.execute(
            """
            SELECT DISTINCT cm.cluster_id
            FROM cluster_member cm
            JOIN location l ON l.id = cm.location_id
            JOIN product p ON p.id = cm.sku_id
            WHERE l.district = %s AND p.category = ANY(%s)
            """,
            (district, categories),
        )
    else:
        cur.execute(
            """
            SELECT DISTINCT cm.cluster_id
            FROM cluster_member cm
            JOIN location l ON l.id = cm.location_id
            WHERE l.district = %s
            """,
            (district,),
        )
    for row in cur.fetchall():
        cur.execute(
            "INSERT INTO retailer_cluster (retailer_id, cluster_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            (retailer_id, row["cluster_id"]),
        )


def _search_products(cur, query: str, district: str) -> list[dict[str, Any]]:
    q = query.strip().lower()
    cur.execute(
        """
        SELECT p.id, p.name, p.aliases, p.category, p.brand, p.pack_size, p.unit, p.stock_available,
               pc.price, pc.updated_at, l.district
        FROM product p
        JOIN price_current pc ON pc.sku_id = p.id
        JOIN location l ON l.id = pc.location_id
        WHERE l.district = %s
          AND (LOWER(p.name) LIKE %s OR LOWER(p.aliases) LIKE %s OR LOWER(p.category) LIKE %s)
        ORDER BY CASE WHEN LOWER(p.name) LIKE %s THEN 0 ELSE 1 END, p.id
        LIMIT 5
        """,
        (district, f"%{q}%", f"%{q}%", f"%{q}%", f"{q}%"),
    )
    return [dict(r) for r in cur.fetchall()]


def _format_rate_reply(prod: dict[str, Any], lang: str = "hi") -> str:
    stock = "Available" if prod.get("stock_available", True) else "Out of Stock"
    upd = prod["updated_at"].strftime("%I:%M %p") if prod.get("updated_at") else "Now"
    unit_lbl = "bag" if prod["pack_size"] >= 10 and prod["unit"] == "kg" else ("bottle" if prod["unit"] == "L" else "pack")
    if lang == "en":
        return (
            f"{prod['name']} - Rs. {prod['price']:,.0f}/{unit_lbl} - Stock: {stock}\n"
            f"1 {unit_lbl} = {prod['pack_size']:g}{prod['unit']} | {prod['district']}\n"
            f"Rate updated: {upd}\n"
            f"1. Order now  2. More products  3. Talk to agent"
        )
    return (
        f"{prod['name']} - Rs. {prod['price']:,.0f}/{unit_lbl} - Stock: {stock}\n"
        f"1 {unit_lbl} = {prod['pack_size']:g}{prod['unit']} | {prod['district']}\n"
        f"Rate updated: {upd}\n"
        f"1. Order karein  2. Aur products  3. Agent se baat karein"
    )


def _route_to_agent(cur, retailer_id: int, district: str, sku_id: Optional[int] = None) -> dict[str, Any]:
    agent = None
    if sku_id:
        cur.execute(
            """
            SELECT a.id, a.name, a.phone
            FROM cluster_member cm
            JOIN cluster c ON c.id = cm.cluster_id
            JOIN location l ON l.id = cm.location_id
            JOIN agent a ON a.id = c.agent_id
            WHERE cm.sku_id = %s AND l.district = %s AND a.active = TRUE
            LIMIT 1
            """,
            (sku_id, district),
        )
        agent = cur.fetchone()
    if not agent:
        cur.execute(
            """
            SELECT a.id, a.name, a.phone
            FROM retailer_cluster rc
            JOIN cluster c ON c.id = rc.cluster_id
            JOIN agent a ON a.id = c.agent_id
            WHERE rc.retailer_id = %s AND a.active = TRUE
            LIMIT 1
            """,
            (retailer_id,),
        )
        agent = cur.fetchone()
    if not agent:
        cur.execute(
            """
            SELECT a.id, a.name, a.phone, COUNT(r.id) AS load
            FROM agent a
            LEFT JOIN retailer r ON r.assigned_agent_id = a.id AND r.state = 'AGENT_HANDOVER'
            WHERE a.active = TRUE
            GROUP BY a.id, a.name, a.phone
            ORDER BY load ASC, a.id ASC
            LIMIT 1
            """
        )
        agent = cur.fetchone()
    return dict(agent)


def handle_inbound_whatsapp(
    from_phone: str,
    body: str,
    wa_message_id: Optional[str] = None,
    media_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Process an incoming WhatsApp message (text or voice note) through the
    Annexure A state machine + LangChain-Groq NLU + Human Agent Handover.
    """
    phone = normalize_phone(from_phone)
    text = (body or "").strip()

    # Bonus: Voice-note Speech-to-Text via Groq Whisper
    if not text and media_url:
        transcript = transcribe_voice_note(media_url)
        text = transcript or "voice note"

    with get_conn() as conn:
        with conn.cursor() as cur:
            if wa_message_id:
                cur.execute("SELECT id FROM message WHERE wa_message_id = %s", (wa_message_id,))
                if cur.fetchone():
                    return {"duplicate": True, "reply": ""}

            cur.execute("SELECT * FROM retailer WHERE phone = %s", (phone,))
            ret = cur.fetchone()
            if not ret:
                cur.execute(
                    """
                    INSERT INTO retailer (phone, language, state, context_json)
                    VALUES (%s, 'hi', 'ONBOARD_LANG', '{}')
                    RETURNING *
                    """,
                    (phone,),
                )
                ret = cur.fetchone()
                is_brand_new = True
            else:
                is_brand_new = False

            ret_id = ret["id"]
            state = ret["state"]
            lang = ret["language"] or "hi"
            district = ret["district"] or "Barabanki"
            ctx = json.loads(ret["context_json"] or "{}")

            # Log inbound message
            cur.execute(
                """
                INSERT INTO message (retailer_id, agent_id, state, direction, body, wa_message_id)
                VALUES (%s, %s, %s, 'inbound', %s, %s)
                """,
                (ret_id, ret["assigned_agent_id"], state, text, wa_message_id),
            )

            reply = ""
            new_state = state

            # 1. Onboarding state machine (Annexure A1)
            if is_brand_new or state == "ONBOARD_LANG":
                if is_brand_new:
                    reply = "Gramik mein swagat hai! Language chunein:\n1. Hindi\n2. English"
                    new_state = "ONBOARD_LANG"
                elif text in ("1", "2") or any(w in text.lower() for w in ("hindi", "english", "hinglish")):
                    lang = "en" if (text == "2" or "english" in text.lower()) else "hi"
                    cur.execute("UPDATE retailer SET language = %s WHERE id = %s", (lang, ret_id))
                    prefix = "Bilkul, Hinglish chalegi! " if "hinglish" in text.lower() else ""
                    reply = (
                        "Please send your shop name (or your own name if you are a farmer)."
                        if lang == "en"
                        else f"{prefix}Apni dukaan ka naam bhejein (ya kisan hain toh apna naam likhein)."
                    )
                    new_state = "ONBOARD_SHOP"
                else:
                    reply = "Gramik mein swagat hai! Language chunein:\n1. Hindi\n2. English"
                    new_state = "ONBOARD_LANG"

            elif state == "ONBOARD_SHOP":
                shop_name = text[:80]
                cur.execute("UPDATE retailer SET shop_name = %s, owner_name = %s WHERE id = %s", (shop_name, shop_name, ret_id))
                reply = (
                    "Please send your 6-digit UP Pin code (e.g. 225001 Barabanki, 226001 Lucknow, 261001 Sitapur, 241001 Hardoi)."
                    if lang == "en"
                    else "Apna 6-digit UP Pin code bhejein (jaise 225001 Barabanki, 226001 Lucknow, 261001 Sitapur, 241001 Hardoi)."
                )
                new_state = "ONBOARD_PIN"

            elif state == "ONBOARD_PIN":
                dist_choices = {"1": "Barabanki", "2": "Lucknow", "3": "Sitapur", "4": "Hardoi"}
                district = dist_choices.get(text.strip()) or _district_from_pin(text)
                if not district:
                    reply = (
                        "Yeh pin code hamare UP service districts mein nahi mila. Sahi 6-digit pin bhejein ya district chunein:\n"
                        "1. Barabanki  2. Lucknow  3. Sitapur  4. Hardoi"
                    )
                    new_state = "ONBOARD_PIN"
                else:
                    pin = re.sub(r"\D", "", text)[:6] or "000000"
                    cur.execute("UPDATE retailer SET pin_code = %s, district = %s WHERE id = %s", (pin, district, ret_id))
                    reply = (
                        f"Location set: {district}.\nAap kis tarah ke products kharidna chahte hain? (rate & alert ke liye)\n"
                        "1. Seeds (Beej)\n2. Fertilisers (Khad)\n3. Crop Protection (Dawai)\n4. Nutrition & Manure\n5. Sabhi products"
                    )
                    new_state = "ONBOARD_CATS"

            elif state == "ONBOARD_CATS":
                t_low = text.strip().lower()
                if t_low == "1" or "seed" in t_low or "beej" in t_low:
                    chosen = ["Seeds"]
                elif t_low == "2" or "fert" in t_low or "khad" in t_low or "dap" in t_low or "urea" in t_low:
                    chosen = ["Fertilisers"]
                elif t_low == "3" or "crop" in t_low or "prot" in t_low or "dawai" in t_low or "pest" in t_low or "spray" in t_low:
                    chosen = ["Crop Protection"]
                elif t_low == "4" or "nutr" in t_low or "manure" in t_low or "zinc" in t_low:
                    chosen = ["Nutrition"]
                elif t_low == "5" or "sab" in t_low or "all" in t_low:
                    chosen = CATEGORIES
                else:
                    chosen = None

                if not chosen:
                    reply = (
                        "Kripya 1 se 5 me se chunein:\n"
                        "1. Seeds (Beej)\n2. Fertilisers (Khad)\n3. Crop Protection (Dawai)\n4. Nutrition & Manure\n5. Sabhi products"
                    )
                    new_state = "ONBOARD_CATS"
                else:
                    ctx["categories"] = chosen
                    _link_retailer_clusters(cur, ret_id, district, chosen)
                    reply = (
                        f"Registration complete ({district} | {', '.join(chosen)})!\n"
                        "Ab aap product ka naam likhein (jaise 'DAP ka rate') ya 'menu' bhejein:\n"
                        "1. Seeds  2. Fertilisers  3. Crop Protection  4. Nutrition"
                    )
                    new_state = "IDLE"

            # 2. Human Agent Handover (M6)
            elif state == "AGENT_HANDOVER":
                if text.lower() in ("bot", "menu", "exit", "cancel"):
                    new_state = "SELECT_CATEGORY"
                    reply = (
                        "Bot mode wapas chalu hai. Category chunein ya product ka naam likhein:\n"
                        "1. Seeds (Beej)\n2. Fertilisers (Khad)\n3. Crop Protection (Dawai)\n4. Nutrition & Manure"
                    )
                else:
                    # Keep in AGENT_HANDOVER queue; agent sees message in Web Console
                    reply = "Aapka message agent ko bhej diya gaya hai. Wo jaldi reply karenge. (Bot par wapas aane ke liye 'menu' likhein)"

            # 3. Price Alert Quick Reply (M5 -> M4/M6)
            elif state == "ALERT_SENT":
                if text.strip() == "1" and ctx.get("last_sku_id"):
                    cur.execute(
                        "SELECT p.*, pc.price FROM product p JOIN price_current pc ON pc.sku_id = p.id JOIN location l ON l.id = pc.location_id WHERE p.id = %s AND l.district = %s",
                        (ctx["last_sku_id"], district),
                    )
                    prod = cur.fetchone()
                    if prod:
                        ctx["order_sku_id"] = prod["id"]
                        ctx["order_sku_name"] = prod["name"]
                        ctx["order_pack_size"] = float(prod["pack_size"])
                        ctx["order_unit"] = prod["unit"]
                        ctx["order_unit_price"] = float(prod["price"])
                        new_state = "ORDER_QTY"
                        reply = f"Kitne pack/bag chahiye? (1 unit = {prod['pack_size']:g}{prod['unit']} @ Rs. {prod['price']:,.0f})"
                else:
                    agent = _route_to_agent(cur, ret_id, district, ctx.get("last_sku_id"))
                    cur.execute("UPDATE retailer SET assigned_agent_id = %s WHERE id = %s", (agent["id"], ret_id))
                    new_state = "AGENT_HANDOVER"
                    reply = f"Aapko {agent['name']} se jod rahe hain. Wo jaldi reply karenge."

            # 4. Selecting from Category / Multi-pack Menu
            elif state == "SELECT_PRODUCT":
                prods = ctx.get("candidate_products", [])
                if text.isdigit() and 1 <= int(text) <= len(prods):
                    chosen_id = prods[int(text) - 1]
                    cur.execute(
                        """
                        SELECT p.*, pc.price, pc.updated_at, l.district
                        FROM product p JOIN price_current pc ON pc.sku_id = p.id JOIN location l ON l.id = pc.location_id
                        WHERE p.id = %s AND l.district = %s
                        """,
                        (chosen_id, district),
                    )
                    prod = dict(cur.fetchone())
                    ctx["last_sku_id"] = prod["id"]
                    new_state = "RATE_SHOWN"
                    reply = _format_rate_reply(prod, lang)
                else:
                    new_state = "IDLE"
                    # Fall through to NLU below by leaving reply empty

            # 5. Rate Shown -> 1. Order / 2. More products / 3. Agent
            elif state == "RATE_SHOWN":
                if text.strip() == "1" and ctx.get("last_sku_id"):
                    cur.execute(
                        "SELECT p.*, pc.price FROM product p JOIN price_current pc ON pc.sku_id = p.id JOIN location l ON l.id = pc.location_id WHERE p.id = %s AND l.district = %s",
                        (ctx["last_sku_id"], district),
                    )
                    prod = cur.fetchone()
                    ctx["order_sku_id"] = prod["id"]
                    ctx["order_sku_name"] = prod["name"]
                    ctx["order_pack_size"] = float(prod["pack_size"])
                    ctx["order_unit"] = prod["unit"]
                    ctx["order_unit_price"] = float(prod["price"])
                    new_state = "ORDER_QTY"
                    reply = f"Kitne bag/pack chahiye? (1 unit = {prod['pack_size']:g}{prod['unit']} @ Rs. {prod['price']:,.0f})"
                elif text.strip() == "2":
                    new_state = "SELECT_CATEGORY"
                    reply = "Category chunein:\n1. Seeds (Beej)\n2. Fertilisers (Khad)\n3. Crop Protection (Dawai)\n4. Nutrition & Manure"
                elif text.strip() == "3":
                    agent = _route_to_agent(cur, ret_id, district, ctx.get("last_sku_id"))
                    cur.execute("UPDATE retailer SET assigned_agent_id = %s WHERE id = %s", (agent["id"], ret_id))
                    new_state = "AGENT_HANDOVER"
                    reply = f"Aapko {agent['name']} se jod rahe hain. Wo jaldi reply karenge."
                else:
                    new_state = "IDLE"

            elif state == "SELECT_CATEGORY":
                if text.strip() in ("1", "2", "3", "4"):
                    cat = CATEGORIES[int(text.strip()) - 1]
                    cur.execute(
                        """
                        SELECT p.id, p.name, p.pack_size, p.unit, pc.price
                        FROM product p JOIN price_current pc ON pc.sku_id = p.id JOIN location l ON l.id = pc.location_id
                        WHERE l.district = %s AND p.category = %s
                        ORDER BY p.id
                        """,
                        (district, cat),
                    )
                    rows = cur.fetchall()
                    ctx["candidate_products"] = [r["id"] for r in rows]
                    lines = [f"{cat} ({district}):"]
                    for idx, r in enumerate(rows, 1):
                        lines.append(f"{idx}. {r['name']} - Rs. {r['price']:,.0f}")
                    lines.append("Number bhejein rate/order ke liye.")
                    reply = "\n".join(lines)
                    new_state = "SELECT_PRODUCT"
                else:
                    new_state = "IDLE"

            # 6. Order Quantity & Confirmation (with Pack-Size Conversion)
            elif state == "ORDER_QTY":
                m = re.search(r"(\d+(?:\.\d+)?)\s*(kg|kilo|l|litre|liter)?", text.lower())
                if not m:
                    reply = "Kripya sahi number bhejein (jaise 20 ya 50 kg)."
                else:
                    raw_qty = float(m.group(1))
                    raw_unit = m.group(2)
                    pack_sz = float(ctx.get("order_pack_size", 1.0))
                    if raw_unit in ("kg", "kilo", "l", "litre", "liter"):
                        packs = max(1, round(raw_qty / pack_sz))
                    else:
                        packs = max(1, int(round(raw_qty)))
                    unit_price = float(ctx["order_unit_price"])
                    total = packs * unit_price
                    total_wt = packs * pack_sz
                    ctx["order_qty"] = packs
                    ctx["order_total"] = total
                    new_state = "ORDER_CONFIRM"
                    reply = (
                        f"Cart: {ctx['order_sku_name']} x {packs} = Rs. {total:,.0f} "
                        f"(Total: {total_wt:g}{ctx['order_unit']}).\n"
                        f"Rate 15 min ke liye locked hai.\n"
                        f"1. Confirm  2. Edit  3. Cancel"
                    )

            elif state == "ORDER_CONFIRM":
                if text.strip() == "1":
                    cur.execute("SELECT COALESCE(MAX(id), 1000) + 1001 AS next_num FROM orders")
                    num = cur.fetchone()["next_num"]
                    oid = f"GRM-{num}"
                    lock_until = datetime.now(timezone.utc) + timedelta(minutes=15)
                    cur.execute(
                        "INSERT INTO orders (order_id, retailer_id, status, total, price_locked_until) VALUES (%s, %s, 'confirmed', %s, %s)",
                        (oid, ret_id, ctx["order_total"], lock_until),
                    )
                    cur.execute(
                        "INSERT INTO order_item (order_id, sku_id, qty, unit_price) VALUES (%s, %s, %s, %s)",
                        (oid, ctx["order_sku_id"], ctx["order_qty"], ctx["order_unit_price"]),
                    )
                    new_state = "IDLE"
                    reply = f"Order #{oid} place ho gaya. Status ke liye 'status' likhein."
                elif text.strip() == "2":
                    new_state = "ORDER_QTY"
                    reply = f"Nayi quantity bhejein (1 unit = {ctx['order_pack_size']:g}{ctx['order_unit']}):"
                else:
                    new_state = "IDLE"
                    reply = "Order cancel kar diya gaya. Naye rate ke liye product ka naam likhein."

            # 7. IDLE / Natural Language LangGraph Agent (with deterministic fallback)
            if not reply and new_state == "IDLE":
                cur.execute(
                    "SELECT direction, body FROM message WHERE retailer_id = %s ORDER BY timestamp DESC LIMIT 10",
                    (ret_id,),
                )
                hist = list(reversed([dict(r) for r in cur.fetchall()]))

                # First try full LangGraph Tool-Calling Agent with Postgres memory
                lg_reply, lg_handover = run_langgraph_agent(
                    retailer_id=ret_id,
                    district=district,
                    language=lang,
                    shop_name=ret["shop_name"] or "Retailer",
                    history=hist[:-1],  # exclude current inbound message (passed as user_text)
                    user_text=text,
                    ctx=ctx,
                )
                if lg_reply:
                    reply = lg_reply
                    if lg_handover:
                        new_state = "AGENT_HANDOVER"
                else:
                    parsed = parse_retailer_message(text, hist)

                    if parsed.intent == "agent_handover":
                        agent = _route_to_agent(cur, ret_id, district, ctx.get("last_sku_id"))
                        cur.execute("UPDATE retailer SET assigned_agent_id = %s WHERE id = %s", (agent["id"], ret_id))
                        new_state = "AGENT_HANDOVER"
                        reply = f"Aapko {agent['name']} se jod rahe hain. Wo jaldi reply karenge."

                    elif parsed.intent == "order_status":
                        cur.execute(
                            "SELECT order_id, status, total, created_at FROM orders WHERE retailer_id = %s ORDER BY created_at DESC LIMIT 3",
                            (ret_id,),
                        )
                        ords = cur.fetchall()
                        if not ords:
                            reply = "Abhi koi order nahi hai. Product ka naam likh kar order karein."
                        else:
                            lines = ["Aapke recent orders:"]
                            for o in ords:
                                lines.append(f"#{o['order_id']} - Rs. {o['total']:,.0f} ({o['status']})")
                            reply = "\n".join(lines)

                    elif parsed.intent == "browse_catalog" or (parsed.category and not parsed.product_query):
                        if parsed.category:
                            cur.execute(
                                """
                                SELECT p.id, p.name, pc.price FROM product p
                                JOIN price_current pc ON pc.sku_id = p.id JOIN location l ON l.id = pc.location_id
                                WHERE l.district = %s AND p.category = %s ORDER BY p.id
                                """,
                                (district, parsed.category),
                            )
                            rows = cur.fetchall()
                            ctx["candidate_products"] = [r["id"] for r in rows]
                            lines = [f"{parsed.category} ({district}):"]
                            for idx, r in enumerate(rows, 1):
                                lines.append(f"{idx}. {r['name']} - Rs. {r['price']:,.0f}")
                            lines.append("Number bhejein rate/order ke liye.")
                            reply = "\n".join(lines)
                            new_state = "SELECT_PRODUCT"
                        else:
                            new_state = "SELECT_CATEGORY"
                            reply = "Gramik Categories:\n1. Seeds (Beej)\n2. Fertilisers (Khad)\n3. Crop Protection (Dawai)\n4. Nutrition & Manure\nNumber bhejein ya product ka naam likhein."

                    elif parsed.intent in ("rate_query", "order") and parsed.product_query:
                        matches = _search_products(cur, parsed.product_query, district)
                        if not matches:
                            reply = (
                                f"'{parsed.product_query}' nahi mila. Kya aap categories dekhna chahte hain?\n"
                                "1. Seeds  2. Fertilisers  3. Crop Protection  4. Nutrition"
                            )
                            new_state = "SELECT_CATEGORY"
                        elif len(matches) > 1 and parsed.intent == "rate_query" and parsed.product_query.lower() not in matches[0]["name"].lower():
                            ctx["candidate_products"] = [m["id"] for m in matches]
                            lines = ["Kaunsa pack chahiye?"]
                            for idx, m in enumerate(matches, 1):
                                lines.append(f"{idx}. {m['name']} - Rs. {m['price']:,.0f}")
                            reply = "\n".join(lines)
                            new_state = "SELECT_PRODUCT"
                        else:
                            prod = matches[0]
                            ctx["last_sku_id"] = prod["id"]
                            if parsed.intent == "order" and parsed.qty:
                                pack_sz = float(prod["pack_size"])
                                if parsed.unit in ("kg", "L"):
                                    packs = max(1, round(float(parsed.qty) / pack_sz))
                                else:
                                    packs = max(1, int(round(float(parsed.qty))))
                                total = packs * float(prod["price"])
                                ctx["order_sku_id"] = prod["id"]
                                ctx["order_sku_name"] = prod["name"]
                                ctx["order_pack_size"] = pack_sz
                                ctx["order_unit"] = prod["unit"]
                                ctx["order_unit_price"] = float(prod["price"])
                                ctx["order_qty"] = packs
                                ctx["order_total"] = total
                                new_state = "ORDER_CONFIRM"
                                reply = (
                                    f"Cart: {prod['name']} x {packs} = Rs. {total:,.0f} "
                                    f"(Total: {packs * pack_sz:g}{prod['unit']}).\n"
                                    f"Rate 15 min ke liye locked hai.\n1. Confirm  2. Edit  3. Cancel"
                                )
                            else:
                                new_state = "RATE_SHOWN"
                                reply = _format_rate_reply(prod, lang)

                    elif parsed.intent == "greeting":
                        ctx["unknown_streak"] = 0
                        reply = (
                            f"Namaste {ret['shop_name'] or 'ji'}! ({district})\n"
                            "Product ka naam likhein (jaise 'DAP ka rate', 'gehun 40 kg chahiye') ya 'menu' bhejein."
                        )
                    else:
                        streak = int(ctx.get("unknown_streak", 0)) + 1
                        ctx["unknown_streak"] = streak
                        if streak >= 2:
                            ctx["unknown_streak"] = 0
                            agent = _route_to_agent(cur, ret_id, district, ctx.get("last_sku_id"))
                            cur.execute("UPDATE retailer SET assigned_agent_id = %s WHERE id = %s", (agent["id"], ret_id))
                            new_state = "AGENT_HANDOVER"
                            reply = f"Aapko {agent['name']} se jod rahe hain. Wo jaldi reply karenge."
                        else:
                            new_state = "SELECT_CATEGORY"
                            reply = (
                                "Samajh nahi aaya. Aap product ka naam likhein (e.g. 'DAP ka rate'), ya category chunein:\n"
                                "1. Seeds (Beej)\n2. Fertilisers (Khad)\n3. Crop Protection (Dawai)\n4. Nutrition & Manure"
                            )

            # Persist updated state & log outbound reply
            cur.execute(
                "UPDATE retailer SET state = %s, context_json = %s, updated_at = NOW() WHERE id = %s",
                (new_state, json.dumps(ctx), ret_id),
            )
            cur.execute(
                """
                INSERT INTO message (retailer_id, agent_id, state, direction, body)
                VALUES (%s, %s, %s, 'outbound', %s)
                """,
                (ret_id, ret["assigned_agent_id"], new_state, reply),
            )

            return {
                "duplicate": False,
                "retailer_id": ret_id,
                "state": new_state,
                "reply": reply,
            }


def dispatch_cluster_alerts(run_id: int, alert_candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """
    M5: Send price alerts only to retailers in affected clusters when |pct_change| >= threshold.
    One message per cluster per run per retailer (anti-spam UNIQUE constraint in price_alert_log).
    """
    settings = get_settings()
    threshold = settings.price_alert_threshold_pct
    sent_count = 0
    twilio_sent = 0
    now_str = datetime.now(timezone.utc).strftime("%I:%M %p UTC")

    with get_conn() as conn:
        with conn.cursor() as cur:
            for cand in alert_candidates:
                if abs(cand["pct_change"]) < threshold:
                    continue
                cid = cand["cluster_id"]
                members = cand["members"]
                top = members[0]
                diff = cand["new_avg"] - cand["old_avg"]
                body = (
                    f"Rate update - {cand['label']}\n"
                    f"{top['sku_name']}: Rs. {cand['old_avg']:,.0f} -> Rs. {cand['new_avg']:,.0f} ({diff:+,.0f})\n"
                    f"Updated: {now_str}\n"
                    f"1. Order karein  2. Agent se baat karein"
                )

                cur.execute(
                    """
                    SELECT r.id, r.phone, r.context_json
                    FROM retailer_cluster rc
                    JOIN retailer r ON r.id = rc.retailer_id
                    WHERE rc.cluster_id = %s
                    """,
                    (cid,),
                )
                retailers = cur.fetchall()
                for ret in retailers:
                    cur.execute(
                        "SELECT 1 FROM price_alert_log WHERE run_id = %s AND cluster_id = %s AND retailer_id = %s",
                        (run_id, cid, ret["id"]),
                    )
                    if cur.fetchone():
                        continue

                    status, _ = send_twilio_whatsapp(ret["phone"], body)
                    if status == "sent_twilio":
                        twilio_sent += 1

                    cur.execute(
                        """
                        INSERT INTO price_alert_log
                        (run_id, cluster_id, retailer_id, old_avg, new_avg, pct_change, body, delivery_status)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (run_id, cluster_id, retailer_id) DO NOTHING
                        """,
                        (run_id, cid, ret["id"], cand["old_avg"], cand["new_avg"], cand["pct_change"], body, status),
                    )
                    cur.execute(
                        "INSERT INTO message (retailer_id, state, direction, body) VALUES (%s, 'ALERT_SENT', 'outbound', %s)",
                        (ret["id"], body),
                    )
                    # Update retailer context so replying '1' orders the alerted SKU
                    try:
                        rctx = json.loads(ret["context_json"] or "{}")
                    except Exception:
                        rctx = {}
                    rctx["last_sku_id"] = top["sku_id"]
                    cur.execute(
                        "UPDATE retailer SET state = 'ALERT_SENT', context_json = %s WHERE id = %s AND state = 'IDLE'",
                        (json.dumps(rctx), ret["id"]),
                    )
                    sent_count += 1

    return {"alerts_logged": sent_count, "twilio_sent": twilio_sent}
