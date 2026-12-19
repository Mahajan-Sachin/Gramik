import json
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


def _build_tools(retailer_id: int, district: str, ctx: dict[str, Any]):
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

    return [lookup_products_and_prices, manage_cart_and_order, get_my_orders_and_agents, handover_to_human_agent]


def run_langgraph_agent(
    retailer_id: int,
    district: str,
    language: str,
    shop_name: str,
    history: list[dict[str, Any]],
    user_text: str,
    ctx: dict[str, Any],
) -> tuple[str, bool]:
    """
    Run a LangGraph Tool-Calling ReAct agent with PostgreSQL conversation memory.
    Returns (reply_text, handover_triggered).
    """
    settings = get_settings()
    if not settings.groq_api_keys:
        return ("", False)

    tools = _build_tools(retailer_id, district, ctx)
    tool_node = ToolNode(tools)

    lang_hint = "English" if language == "en" else "Hindi/Hinglish (simple Roman Hindi)"
    sys_prompt = f"""You are Gramik's WhatsApp B2B Agri-Input Assistant for {shop_name} in {district}, Uttar Pradesh.
Reply in {lang_hint}.

STRICT WHATSAPP STYLE (Annexure A):
- Keep replies SHORT, crisp, and WhatsApp-friendly (no long essays, no markdown tables).
- ALWAYS call `lookup_products_and_prices` before quoting ANY price or stock. NEVER invent prices.
- Use `manage_cart_and_order` to add single OR multiple products to the cart, view cart, or confirm order.
- NEVER assume qty=1 or place an order without an explicit quantity! If the user replies "1" to "1. Order karein" (or asks to order without giving a quantity), ALWAYS ask "Kitne bag/pack chahiye?" first.
- NEVER call `manage_cart_and_order(action='confirm')` in the same turn as `action='add'`. First add to cart, show the cart + total + `Rate 15 min ke liye locked hai.\n1. Confirm  2. Edit  3. Cancel`, and ONLY confirm when the user replies "1" or "confirm" AFTER seeing the cart.
- After showing a single product's rate, end with: `1. Order karein  2. Aur products  3. Agent se baat karein` (or English equivalents if language is English).
- After `manage_cart_and_order(action='confirm')` succeeds, always include the exact order ID like `Order #GRM-xxxx place ho gaya. Status ke liye 'status' likhein.`
- When the user asks about agents ("koi aur agent hai kya?", "agent ka naam"), call `get_my_orders_and_agents` and answer naturally!
- Only call `handover_to_human_agent` when the user explicitly wants to talk to a human sales agent or negotiate custom bulk pricing. When you call it, reply with: `Aapko <agent_name> se jod rahe hain. Wo jaldi reply karenge.`
- If the user has general farming/product doubts (e.g. DAP vs Urea, dosage, mixing seeds + fertilisers in one cart), answer briefly and helpfully in 1-2 lines, then show clear next options.
"""

    lc_messages: list[BaseMessage] = [SystemMessage(content=sys_prompt)]
    for h in history[-10:]:
        if h.get("direction") == "inbound":
            lc_messages.append(HumanMessage(content=h["body"]))
        elif h.get("direction") == "outbound":
            lc_messages.append(AIMessage(content=h["body"]))
    lc_messages.append(HumanMessage(content=user_text))

    for api_key in settings.groq_api_keys:
        for model_name in (settings.nlu_model, settings.nlu_fast_model):
            try:
                llm = ChatGroq(api_key=api_key, model=model_name, temperature=0.2).bind_tools(tools)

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
                    config={"recursion_limit": 8},
                )
                final_msg = result["messages"][-1]
                reply = (final_msg.content or "").strip()
                reply = reply.replace("\u202f", "").replace("\u2003", "  ").replace("\u00a0", " ")
                if reply:
                    return (reply, bool(ctx.pop("handover_triggered", False)))
            except Exception:
                continue

    return ("", False)
