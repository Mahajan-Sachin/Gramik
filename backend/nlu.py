import re
from typing import Literal, Optional
import httpx
from groq import Groq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from backend.config import get_settings


class RetailerNLU(BaseModel):
    intent: Literal[
        "rate_query",
        "order",
        "browse_catalog",
        "agent_handover",
        "order_status",
        "greeting",
        "unknown",
    ] = Field(description="Primary intent of the retailer's Hindi/Hinglish/English WhatsApp message")
    product_query: Optional[str] = Field(
        default=None,
        description="Product name or local Hindi term mentioned (e.g. 'DAP', 'gehun', 'urea', 'imida', 'zinc')",
    )
    category: Optional[Literal["Fertilisers", "Seeds", "Crop Protection", "Nutrition"]] = Field(
        default=None,
        description="Agri-input category if user asks about a category rather than a specific product",
    )
    qty: Optional[float] = Field(
        default=None,
        description="Numeric quantity requested if any (e.g. 20 or 50)",
    )
    unit: Optional[Literal["kg", "L", "pack"]] = Field(
        default=None,
        description="Unit of quantity: 'kg', 'L' (litres), or 'pack' (bags/bottles/packets)",
    )


SYSTEM_PROMPT = """You are an NLU parser for Gramik, a B2B agri-input trading WhatsApp bot in Uttar Pradesh.
Retailers write in Hindi, Hinglish, or English (e.g. "DAP ka rate", "gehun beej 50 kg bhej do", "agent se baat karni hai", "order status kya hai", "kya kya bechte ho").
Extract the structured intent, product_query, category, qty, and unit.
Rules:
- Map Hindi/desi terms cleanly in product_query (keep e.g. "dap", "gehun", "dhaan", "sarson", "urea", "zinc", "imida", "chloro", "vermicompost", "neem oil", etc.).
- If user says "bag", "bori", "bottle", "packet", "pack", set unit="pack". If "kg"/"kilo", set unit="kg". If "litre"/"liter"/"L", set unit="L".
- If user asks to talk to a human/salesperson ("agent", "insaan", "baat karni", "discount", "rate kam karo"), set intent="agent_handover".
- If user asks what products/services Gramik sells ("menu", "aur products", "kya kya hai", "catalogue", "products"), set intent="browse_catalog".
- If user says "namaste", "hi", "hlo", "hello", "namaskar", set intent="greeting".
- Classify ONLY the final user message; use prior messages only for product context. Never classify a simple greeting as unknown or agent_handover.
"""


def _fallback_parse(text: str) -> RetailerNLU:
    t = text.lower().strip()
    if any(w in t for w in ("agent", "insaan", "person", "baat kar", "sales", "discount", "call")):
        return RetailerNLU(intent="agent_handover")
    if any(w in t for w in ("status", "mera order", "order track")):
        return RetailerNLU(intent="order_status")
    if any(w in t for w in ("menu", "catalog", "aur product", "kya kya", "list", "categories")):
        return RetailerNLU(intent="browse_catalog")
    if t in ("hi", "hlo", "hello", "namaste", "namaskar", "start"):
        return RetailerNLU(intent="greeting")

    qty_match = re.search(r"(\d+(?:\.\d+)?)\s*(kg|kilo|l|litre|liter|bag|bori|bottle|packet|pack)?", t)
    qty = float(qty_match.group(1)) if qty_match else None
    raw_unit = qty_match.group(2) if qty_match else None
    unit = None
    if raw_unit in ("kg", "kilo"):
        unit = "kg"
    elif raw_unit in ("l", "litre", "liter"):
        unit = "L"
    elif raw_unit:
        unit = "pack"

    intent = "order" if any(w in t for w in ("order", "chahiye", "bhej", "mangwa", "kharid", "lena")) else "rate_query"
    cleaned = re.sub(r"\b(ka|ki|ke|rate|bhav|price|kitne|hai|chahiye|bhej|do|order|karna|kg|kilo|bag|bori)\b", " ", t)
    cleaned = re.sub(r"\d+", " ", cleaned).strip()
    product_query = cleaned if len(cleaned) >= 2 else None
    if not product_query and intent == "rate_query":
        return RetailerNLU(intent="unknown")
    return RetailerNLU(intent=intent, product_query=product_query, qty=qty, unit=unit)


def parse_retailer_message(text: str, history: list[dict] | None = None) -> RetailerNLU:
    settings = get_settings()
    if not settings.groq_api_keys:
        return _fallback_parse(text)

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    if history:
        for h in history[-4:]:
            if h.get("direction") == "inbound":
                messages.append(HumanMessage(content=h["body"]))
            elif h.get("direction") == "outbound":
                messages.append(AIMessage(content=h["body"]))
    messages.append(HumanMessage(content=text))

    for api_key in settings.groq_api_keys:
        for model_name in (settings.nlu_model, settings.nlu_fast_model):
            try:
                llm = ChatGroq(api_key=api_key, model=model_name, temperature=0, timeout=10, max_retries=0)
                structured = llm.with_structured_output(RetailerNLU)
                result = structured.invoke(messages)
                if isinstance(result, RetailerNLU):
                    return result
            except Exception:
                continue

    return _fallback_parse(text)


def transcribe_audio_bytes(audio_bytes: bytes, filename: str = "voice.ogg", language: str = "hi") -> str:
    """Transcribe raw voice-note bytes via Groq whisper-large-v3 across configured keys."""
    settings = get_settings()
    if not settings.groq_api_keys or not audio_bytes:
        return ""
    stt_lang = "en" if (language or "").lower().startswith("en") else "hi"
    for api_key in settings.groq_api_keys:
        try:
            client = Groq(api_key=api_key)
            tx = client.audio.transcriptions.create(
                file=(filename, audio_bytes),
                model=settings.stt_model,
                language=stt_lang,
                prompt=(
                    "Namaste, Gramik, DAP, Urea, Gehun, Dhaan, Moong, Zinc, Imidacloprid, "
                    "Barabanki, Lucknow, Sitapur, Hardoi, Seeds, Fertilisers. "
                    "नमस्ते, मेरी दुकान का नाम करण है, बाराबंकी, लखनऊ, सीतापुर, हरदोई, डीएपी, यूरिया।"
                ),
            )
            return (tx.text or "").strip()
        except Exception:
            continue
    return ""


def transcribe_voice_note(media_url: str) -> str:
    """Download Twilio voice note (.ogg) and transcribe via Groq whisper-large-v3-turbo."""
    settings = get_settings()
    if not settings.groq_api_keys:
        return ""
    auth = (settings.twilio_account_sid, settings.twilio_auth_token) if settings.twilio_account_sid else None
    resp = httpx.get(media_url, auth=auth, follow_redirects=True, timeout=20)
    resp.raise_for_status()
    return transcribe_audio_bytes(resp.content, "voice.ogg")
