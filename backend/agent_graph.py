import json
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, Optional, TypedDict
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from backend.config import get_settings
from backend.db import get_conn


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    retailer_id: int
    district: str
    language: str
    shop_name: str
    handover_triggered: bool


PIN_TO_DISTRICT = {"225": "Barabanki", "226": "Lucknow", "261": "Sitapur", "241": "Hardoi"}
ALL_CATS = ["Seeds", "Fertilisers", "Crop Protection", "Nutrition"]


def _build_tools(retailer_id: int, district: str, ctx: dict[str, Any], include_onboarding: bool = True):
    @tool
    def save_retailer_profile(
        language: str = "",
        shop_name: str = "",
        pin_code: str = "",
        district_name: str = "",
        categories_csv: str = "",
    ) -> str:
        """
        Save or update the user's onboarding profile in PostgreSQL whenever they share their language,
        name/shop name, pin code, UP district (Barabanki, Lucknow, Sitapur, Hardoi), or interested categories.
        For categories_csv, pass comma-separated names from: Seeds, Fertilisers, Crop Protection, Nutrition (e.g. 'Seeds,Fertilisers' or 'Seeds,Fertilisers,Crop Protection,Nutrition' for all).
        """
        resolved_dist = None
        if district_name:
            for d in ("Barabanki", "Lucknow", "Sitapur", "Hardoi"):
                if d.lower() in district_name.lower():
                    resolved_dist = d
                    break
        if not resolved_dist and pin_code:
            digits = "".join(ch for ch in pin_code if ch.isdigit())
            if len(digits) == 6 and digits[:3] in PIN_TO_DISTRICT:
                resolved_dist = PIN_TO_DISTRICT[digits[:3]]
            elif digits:
                return (
                    f"Pin code '{pin_code}' is not in our 4 UP service districts. "
                    "Ask user for a valid 6-digit pin (225xxx Barabanki, 226xxx Lucknow, 261xxx Sitapur, 241xxx Hardoi) or to pick one of the 4 districts."
                )

        parsed_cats = None
        if categories_csv and categories_csv.strip():
            low = categories_csv.lower()
            if "all" in low or "sab" in low:
                parsed_cats = list(ALL_CATS)
            else:
                parsed_cats = [c for c in ALL_CATS if c.lower() in low] or list(ALL_CATS)

        with get_conn() as conn:
            with conn.cursor() as cur:
                if language:
                    l_low = language.strip().lower()
                    norm_lang = (
                        "en" if l_low.startswith("en")
                        else "hi-dev" if l_low in ("hi-dev", "hindi", "हिंदी")
                        else language.strip()[:16]
                    )
                    cur.execute("UPDATE retailer SET language = %s WHERE id = %s", (norm_lang, retailer_id))
                if shop_name:
                    cur.execute("UPDATE retailer SET shop_name = %s, owner_name = %s WHERE id = %s", (shop_name[:80], shop_name[:80], retailer_id))
                if resolved_dist:
                    clean_pin = "".join(ch for ch in (pin_code or "") if ch.isdigit())[:6] or None
                    cur.execute("UPDATE retailer SET district = %s, pin_code = COALESCE(%s, pin_code) WHERE id = %s", (resolved_dist, clean_pin, retailer_id))
                if parsed_cats is not None:
                    ctx["categories"] = parsed_cats

                cur.execute("SELECT shop_name, district, language FROM retailer WHERE id = %s", (retailer_id,))
                r = cur.fetchone()
                cur_dist = r["district"]
                if cur_dist:
                    cats = ctx.get("categories") or ALL_CATS
                    cur.execute("DELETE FROM retailer_cluster WHERE retailer_id = %s", (retailer_id,))
                    cur.execute(
                        """
                        SELECT DISTINCT cm.cluster_id FROM cluster_member cm
                        JOIN location l ON l.id = cm.location_id
                        JOIN product p ON p.id = cm.sku_id
                        WHERE l.district = %s AND p.category = ANY(%s)
                        """,
                        (cur_dist, cats),
                    )
                    for row in cur.fetchall():
                        cur.execute(
                            "INSERT INTO retailer_cluster (retailer_id, cluster_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                            (retailer_id, row["cluster_id"]),
                        )
                if r["shop_name"] and r["district"] and (ctx.get("categories") is not None or parsed_cats is not None):
                    cur.execute("UPDATE retailer SET state = 'IDLE' WHERE id = %s", (retailer_id,))
                    return f"Onboarding complete! Profile: {r['shop_name']} | {r['district']} | Categories: {', '.join(ctx.get('categories', ALL_CATS))}."
                missing = []
                if not r["shop_name"]:
                    missing.append("shop_name or farmer name")
                if not r["district"]:
                    missing.append("6-digit UP pin code or district (Barabanki, Lucknow, Sitapur, Hardoi)")
                if ctx.get("categories") is None and parsed_cats is None:
                    missing.append("interested categories (1. Seeds, 2. Fertilisers, 3. Crop Protection, 4. Nutrition, 5. All)")
                dist_msg = f"District resolved to {cur_dist}. " if cur_dist else ""
                return f"{dist_msg}Saved partial profile. Still need: {', '.join(missing)}."

    @tool
    def lookup_products_and_prices(query: str = "", category: str = "") -> str:
        """
        Search live agri-input products and current prices in the retailer's district from PostgreSQL.
        Pass query (e.g. 'dap', 'gehun', 'potash', 'imida', 'zinc') or category ('Seeds', 'Fertilisers', 'Crop Protection', 'Nutrition').
        Leave both empty to list the 4 main categories.
        """
        q = (query or "").strip().lower()
        cat = (category or "").strip()
        with get_conn() as conn:
            with conn.cursor() as cur:
                if not q and not cat:
                    return (
                        f"Categories available in {district}: "
                        "1. Seeds (Beej), 2. Fertilisers (Khad), 3. Crop Protection (Dawai/Spray), 4. Nutrition & Manure. "
                        "Ask for a category or specific product name."
                    )
                sql = """
                    SELECT p.id, p.name, p.category, p.brand, p.pack_size, p.unit, p.stock_available,
                           pc.price, pc.updated_at
                    FROM product p
                    JOIN price_current pc ON pc.sku_id = p.id
                    JOIN location l ON l.id = pc.location_id
                    WHERE l.district = %s
                """
                params: list[Any] = [district]
                if cat:
                    sql += " AND LOWER(p.category) LIKE %s"
                    params.append(f"%{cat.lower()}%")
                if q:
                    sql += " AND (LOWER(p.name) LIKE %s OR LOWER(p.aliases) LIKE %s OR LOWER(p.category) LIKE %s)"
                    params.extend([f"%{q}%", f"%{q}%", f"%{q}%"])
                sql += " ORDER BY p.id LIMIT 10"
                cur.execute(sql, params)
                rows = cur.fetchall()
                if not rows and q and " " in q:
                    # Fallback: match any meaningful keyword token (e.g. "moong dal" -> "moong")
                    for tok in q.split():
                        if len(tok) >= 3:
                            cur.execute(
                                """
                                SELECT p.id, p.name, p.category, p.pack_size, p.unit, pc.price, pc.stock_available, pc.updated_at
                                FROM product p
                                JOIN price_current pc ON pc.sku_id = p.id
                                JOIN location l ON l.id = pc.location_id
                                WHERE l.district = %s AND (LOWER(p.name) LIKE %s OR LOWER(p.aliases) LIKE %s)
                                ORDER BY p.id LIMIT 10
                                """,
                                (district, f"%{tok}%", f"%{tok}%"),
                            )
                            rows = cur.fetchall()
                            if rows:
                                break
                if not rows:
                    return f"No products matched '{query or category}' in {district}."
                out = []
                for r in rows:
                    stock = "Available" if r["stock_available"] else "Out of Stock"
                    upd = r["updated_at"].strftime("%I:%M %p") if r["updated_at"] else "Now"
                    out.append(
                        f"ID:{r['id']} | {r['name']} ({r['category']}) | Rs.{r['price']:,.0f} per {r['pack_size']:g}{r['unit']} pack | Stock:{stock} | Updated:{upd}"
                    )
                return "\n".join(out)

    @tool
    def manage_cart_and_order(
        action: Literal["add", "view", "clear", "confirm"],
        product_query: str = "",
        qty: float = 0,
        unit: Literal["pack", "kg", "L"] = "pack",
    ) -> str:
        """
        Manage the retailer's multi-item shopping cart and confirm orders with exact DB pricing and 15-min price lock.
        - action='add': add a product (by product_query, qty, unit) to cart. Converts kg/L to exact pack count.
        - action='view': show current cart items and total.
        - action='clear': empty the cart.
        - action='confirm': place the order for all items currently in cart and generate #GRM- order ID.
        """
        cart: list[dict[str, Any]] = ctx.setdefault("cart", [])

        if action == "clear":
            ctx["cart"] = []
            return "Cart cleared."

        if action == "view":
            if not cart:
                return "Cart is empty."
            lines = [
                f"- {it['name']} x {it['packs']} ({it['packs'] * it['pack_size']:g}{it['unit']}) = Rs.{it['subtotal']:,.0f}"
                for it in cart
            ]
            total = sum(it["subtotal"] for it in cart)
            return "Current Cart:\n" + "\n".join(lines) + f"\nTotal: Rs.{total:,.0f}"

        if action == "add":
            q = (product_query or "").strip().lower()
            if not q or qty <= 0:
                return "Need valid product_query and positive qty to add to cart."
            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT p.id, p.name, p.pack_size, p.unit, pc.price
                        FROM product p
                        JOIN price_current pc ON pc.sku_id = p.id
                        JOIN location l ON l.id = pc.location_id
                        WHERE l.district = %s AND (LOWER(p.name) LIKE %s OR LOWER(p.aliases) LIKE %s)
                        ORDER BY CASE WHEN LOWER(p.name) LIKE %s THEN 0 ELSE 1 END, p.id
                        LIMIT 1
                        """,
                        (district, f"%{q}%", f"%{q}%", f"{q}%"),
                    )
                    prod = cur.fetchone()
            if not prod:
                return f"Product '{product_query}' not found in {district}."
            pack_sz = float(prod["pack_size"])
            if unit in ("kg", "L"):
                packs = max(1, round(float(qty) / pack_sz))
            else:
                packs = max(1, int(round(float(qty))))
            unit_price = float(prod["price"])
            subtotal = packs * unit_price
            # Merge if already in cart
            existing = next((c for c in cart if c["sku_id"] == prod["id"]), None)
            if existing:
                existing["packs"] += packs
                existing["subtotal"] = existing["packs"] * unit_price
            else:
                cart.append({
                    "sku_id": prod["id"],
                    "name": prod["name"],
                    "pack_size": pack_sz,
                    "unit": prod["unit"],
                    "packs": packs,
                    "unit_price": unit_price,
                    "subtotal": subtotal,
                })
            ctx["last_sku_id"] = prod["id"]
            total = sum(it["subtotal"] for it in cart)
            lines = [f"- {it['name']} x {it['packs']} = Rs.{it['subtotal']:,.0f}" for it in cart]
            return "Updated Cart (15-min price lock):\n" + "\n".join(lines) + f"\nTotal: Rs.{total:,.0f}"

        if action == "confirm":
            if not cart:
                return "Cart is empty. Add at least one product before confirming."
            total = sum(it["subtotal"] for it in cart)
            lock_until = datetime.now(timezone.utc) + timedelta(minutes=15)
            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COALESCE(MAX(id), 1000) + 1001 AS next_num FROM orders")
                    num = cur.fetchone()["next_num"]
                    oid = f"GRM-{num}"
                    cur.execute(
                        "INSERT INTO orders (order_id, retailer_id, status, total, price_locked_until) VALUES (%s, %s, 'confirmed', %s, %s)",
                        (oid, retailer_id, total, lock_until),
                    )
                    for it in cart:
                        cur.execute(
                            "INSERT INTO order_item (order_id, sku_id, qty, unit_price) VALUES (%s, %s, %s, %s)",
                            (oid, it["sku_id"], it["packs"], it["unit_price"]),
                        )
            ctx["cart"] = []
            return f"Order #{oid} confirmed! Total: Rs.{total:,.0f}. Price locked for 15 mins."

        return "Invalid action."

    @tool
    def get_my_orders_and_agents() -> str:
        """Fetch the retailer's recent orders and the list of active Gramik human sales agents."""
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT order_id, status, total FROM orders WHERE retailer_id = %s ORDER BY created_at DESC LIMIT 3",
                    (retailer_id,),
                )
                ords = cur.fetchall()
                cur.execute("SELECT name FROM agent WHERE active = TRUE ORDER BY id")
                ags = [a["name"] for a in cur.fetchall()]
                cur.execute(
                    """
                    SELECT a.name FROM retailer r
                    LEFT JOIN agent a ON a.id = r.assigned_agent_id
                    WHERE r.id = %s
                    """,
                    (retailer_id,),
                )
                cur_ag = cur.fetchone()
        ord_str = ", ".join([f"#{o['order_id']} (Rs.{o['total']:,.0f}, {o['status']})" for o in ords]) or "None"
        assigned = cur_ag["name"] if cur_ag and cur_ag["name"] else "Auto-assigned on handover"
        return f"Recent orders: {ord_str} | Your assigned agent: {assigned} | All active agents: {', '.join(ags)}"

    @tool
    def handover_to_human_agent(reason: str = "retailer requested") -> str:
        """
        Hand over the conversation to the human sales agent assigned to the retailer's cluster.
        Use when the retailer asks to speak to an agent/person or wants custom bulk negotiation.
        """
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.id, a.name
                    FROM retailer_cluster rc
                    JOIN cluster c ON c.id = rc.cluster_id
                    JOIN agent a ON a.id = c.agent_id
                    WHERE rc.retailer_id = %s AND a.active = TRUE
                    LIMIT 1
                    """,
                    (retailer_id,),
                )
                ag = cur.fetchone()
                if not ag:
                    cur.execute(
                        """
                        SELECT a.id, a.name, COUNT(r.id) AS load
                        FROM agent a
                        LEFT JOIN retailer r ON r.assigned_agent_id = a.id AND r.state = 'AGENT_HANDOVER'
                        WHERE a.active = TRUE
                        GROUP BY a.id, a.name
                        ORDER BY load ASC, a.id ASC
                        LIMIT 1
                        """
                    )
                    ag = cur.fetchone()
                cur.execute(
                    "UPDATE retailer SET assigned_agent_id = %s, state = 'AGENT_HANDOVER' WHERE id = %s",
                    (ag["id"], retailer_id),
                )
        ctx["handover_triggered"] = True
        return f"Handed over to human agent {ag['name']} (reason: {reason})."

    tools = [lookup_products_and_prices, manage_cart_and_order, get_my_orders_and_agents, handover_to_human_agent]
    if include_onboarding:
        tools.insert(0, save_retailer_profile)
    return tools


_COOLDOWN_UNTIL: dict[tuple[str, str], float] = {}


def run_langgraph_agent(
    retailer_id: int,
    district: str,
    language: str,
    shop_name: str,
    history: list[dict[str, Any]],
    user_text: str,
    ctx: dict[str, Any],
    onboarding_pending: bool = False,
) -> tuple[str, bool]:
    """
    Run a LangGraph Tool-Calling ReAct agent with PostgreSQL conversation memory.
    Returns (reply_text, handover_triggered).
    """
    settings = get_settings()
    if not settings.groq_api_keys:
        return ("", False)

    tools = _build_tools(retailer_id, district, ctx, include_onboarding=onboarding_pending)
    tool_node = ToolNode(tools)

    is_en = (language or "").strip().lower().startswith("en")
    is_hi = (language or "").strip().lower() == "hi-dev"
    onboard_note = ""
    if onboarding_pending:
        all_cat = "5. All products" if is_en else ("5. सभी उत्पाद" if is_hi else "5. Sabhi products")
        onboard_note = f"""
ONBOARDING MODE (profile incomplete):
- Saved so far: language={language or 'hinglish'}, shop_name={shop_name or 'MISSING'}, district={district or 'MISSING'}. NEVER re-ask for anything already saved (especially NEVER re-ask for language!), and NEVER show the main product menu until onboarding is complete.
- Answer any user question naturally using conversation memory (e.g. if they ask "what name did I tell you?"), AND immediately ask for the next MISSING detail via `save_retailer_profile`:
  1. Shop name (or personal name if they are a farmer)
  2. 6-digit UP Pin code (or district: Barabanki, Lucknow, Sitapur, Hardoi). IMPORTANT: When user sends a 6-digit pin code (e.g. '225001'), ALWAYS call `save_retailer_profile(pin_code='225001')` immediately — it resolves the district automatically! Never ask for district again if pin_code resolved it.
  3. Categories: ALWAYS show all 5 options (`1. Seeds  2. Fertilisers  3. Crop Protection  4. Nutrition  {all_cat}`). If user picks `5`, pass `categories_csv='Seeds,Fertilisers,Crop Protection,Nutrition'` to `save_retailer_profile`.
- Once all are saved and `save_retailer_profile` returns "Onboarding complete!", confirm registration is complete in {district or 'their district'} and invite them to check rates or browse categories.
"""

    lang_hint = (
        "STRICTLY PURE ENGLISH ONLY! Ignore Hinglish in earlier history. Never use Hindi/Hinglish words like 'apna', 'batayein', 'karein', 'batao', 'bhejein', 'ke liye', 'hai'"
        if is_en
        else (
            "STRICTLY HINDI IN DEVANAGARI SCRIPT (हिंदी देवनागरी लिपि में लिखें, Roman Hinglish नहीं — जैसे 'अपनी दुकान का नाम बताएं', 'कितने बैग या किलो चाहिए?'). Only switch script if user writes in Punjabi/English/other script."
            if is_hi
            else "the user's own language (use clean Roman Hinglish by default if user wrote in Hinglish/numbers, or match Punjabi/Haryanvi/Bhojpuri/Devanagari if user wrote in that script)"
        )
    )
    lock_tpl = (
        "Rate locked for 15 min.\n1. Confirm  2. Edit  3. Cancel"
        if is_en
        else ("दर 15 मिनट के लिए लॉक है।\n1. Confirm  2. Edit  3. Cancel" if is_hi else "Rate 15 min ke liye locked hai.\n1. Confirm  2. Edit  3. Cancel")
    )
    order_tpl = (
        "Order #GRM-xxxx placed. Reply 'status' to track."
        if is_en
        else ("ऑर्डर #GRM-xxxx हो गया। स्थिति के लिए 'status' लिखें।" if is_hi else "Order #GRM-xxxx place ho gaya. Status ke liye 'status' likhein.")
    )
    rate_opts = (
        "1. Place order  2. More products  3. Talk to agent"
        if is_en
        else ("1. ऑर्डर करें  2. और उत्पाद  3. एजेंट से बात करें" if is_hi else "1. Order karein  2. Aur products  3. Agent se baat karein")
    )
    handover_tpl = (
        "Connecting you to <agent_name>. They will reply shortly."
        if is_en
        else ("आपको <agent_name> से जोड़ रहे हैं। वे जल्दी उत्तर देंगे।" if is_hi else "Aapko <agent_name> se jod rahe hain. Wo jaldi reply karenge.")
    )
    qty_ask = (
        "How many bags or kg would you like?"
        if is_en
        else ("कितने बैग या किलो चाहिए?" if is_hi else "Kitne bag ya kg chahiye?")
    )

    sys_prompt = f"""Gramik B2B Agri-Input WhatsApp bot for {shop_name or 'customer'} in {district or 'UP'}. Reply in {lang_hint}. Use message history for memory (name, categories, cart).
{onboard_note}
Rules:
- Keep replies short (plain WhatsApp text: NEVER use markdown **bold**, ## headings, or tables).
- ONLY answer Gramik B2B agri-input topics (products, prices, orders, delivery, alerts, human agents). Politely decline off-topic requests (coding, DFS, math, essays, general chat) and redirect to agri-inputs.
- ALWAYS call lookup_products_and_prices before quoting any price/stock.
- Treat "bag", "bori", "packet", "pack", "bottle" interchangeably as packs; never nitpick unit wording (e.g. "10 bags" of a 4kg seed pack = 10 packs).
- Use manage_cart_and_order for single/multi-item cart. NEVER assume qty=1 or auto-confirm in same turn as add; ask qty first, then show cart + `{lock_tpl}`. On confirm, include `{order_tpl}`.
- On single product rate, end with: `{rate_opts}`.
- If user replies `1` right after you showed a single product rate, do NOT repeat the rate: ask for quantity (`{qty_ask}`). If user replies `1` right after you showed the cart (`1. Confirm` / `1. पुष्टि`), ALWAYS call `manage_cart_and_order(action='confirm')` immediately.
- On agent/order questions (e.g. "which agent?", "my orders"), call get_my_orders_and_agents. If user asks for agent help/talk/call (e.g. "agent help chahiye"), call handover_to_human_agent IMMEDIATELY without asking them to pick an agent, then say `{handover_tpl}`."""

    lc_messages: list[BaseMessage] = [SystemMessage(content=sys_prompt)]
    for h in history[-6:]:
        if h.get("direction") == "inbound":
            lc_messages.append(HumanMessage(content=h["body"]))
        elif h.get("direction") == "outbound":
            lc_messages.append(AIMessage(content=h["body"]))
    lc_messages.append(HumanMessage(content=user_text))

    now = time.monotonic()
    for api_key in settings.groq_api_keys:
        for model_name in (settings.nlu_model, settings.nlu_fast_model, "openai/gpt-oss-120b"):
            if _COOLDOWN_UNTIL.get((api_key[-6:], model_name), 0) > now:
                continue
            try:
                base_llm = ChatGroq(
                    api_key=api_key,
                    model=model_name,
                    temperature=0.2,
                    max_tokens=512,
                    timeout=15,
                    max_retries=0,
                )
                llm = base_llm.bind_tools(tools)

                def call_model(state: AgentState):
                    resp = llm.invoke(state["messages"])
                    return {"messages": [resp]}

                def should_continue(state: AgentState):
                    last = state["messages"][-1]
                    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
                        return "tools"
                    return END

                graph = StateGraph(AgentState)
                graph.add_node("agent", call_model)
                graph.add_node("tools", tool_node)
                graph.add_edge(START, "agent")
                graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
                graph.add_edge("tools", "agent")
                app_graph = graph.compile()

                result = app_graph.invoke(
                    {
                        "messages": lc_messages,
                        "retailer_id": retailer_id,
                        "district": district,
                        "language": language,
                        "shop_name": shop_name,
                        "handover_triggered": False,
                    },
                    config={"recursion_limit": 16},
                )
                final_msg = result["messages"][-1]
                reply = (final_msg.content or "").strip()
                reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
                reply = reply.replace("**", "").replace("\u202f", "").replace("\u2003", "  ").replace("\u00a0", " ")
                if reply:
                    if is_en and any(
                        w in re.findall(r"[a-z]+", reply.lower())
                        for w in ("apna", "apni", "batayein", "bataiye", "bhejein", "karein", "chunein", "aapko", "aapka", "hai", "hain", "kya")
                    ):
                        # Strip Hinglish leak in strict English mode by asking the same model to translate cleanly
                        tr = base_llm.invoke([
                            SystemMessage(content="Translate this WhatsApp message into crisp, natural English ONLY. Keep all numbers/prices/options exact."),
                            HumanMessage(content=reply),
                        ])
                        tr_text = re.sub(r"<think>.*?</think>", "", (tr.content or ""), flags=re.DOTALL).strip()
                        if tr_text:
                            reply = tr_text
                    if is_hi and not re.search(r"[\u0900-\u097F]", reply):
                        tr = base_llm.invoke([
                            SystemMessage(content="Translate this WhatsApp message into simple, natural Hindi in Devanagari script ONLY. Keep numbers, prices, product names, and #GRM- IDs exact."),
                            HumanMessage(content=reply),
                        ])
                        tr_text = re.sub(r"<think>.*?</think>", "", (tr.content or ""), flags=re.DOTALL).strip().replace("**", "")
                        if tr_text:
                            reply = tr_text
                    return (reply, bool(ctx.pop("handover_triggered", False)))
            except Exception as exc:
                msg = str(exc)
                if "rate_limit_exceeded" in msg or "429" in msg:
                    _COOLDOWN_UNTIL[(api_key[-6:], model_name)] = time.monotonic() + 120
                print(f"[LG_ERR] {model_name}: {type(exc).__name__}: {exc}")
                continue

    return ("", False)
