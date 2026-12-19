# Gramik: WhatsApp Price Clusters for B2B Agri-Input Trading

A live price clustering, automated WhatsApp alerting, and human sales agent handover system for B2B agri-input trading across Uttar Pradesh.

## 1. What Was Built & Why
Agri-input prices (seeds, fertilisers, crop protection, nutrition) fluctuate hourly across UP districts. Manually messaging retailers on WhatsApp leads to stale quotes and ungrouped sales routing.

This system automates the full loop:
- **Hourly Price Feed (`M1`):** Ingests district-level SKU prices idempotently (`run_key` deduplication), updating `price_current` and appending to `price_history`.
- **Unsupervised ML Clustering (`M2`, `M3`):** Uses **per-category DBSCAN** (`numpy`) on `[price, 1h % change, 4h % change, 4h volatility]` to group SKU-locations into readable price bands, detect cluster drift (`created`, `removed`, `range_changed`, `member_moved`), and log every change.
- **WhatsApp Retailer Bot (`M4`):** Unified `/api/webhook/whatsapp` (Twilio Sandbox + built-in Retailer WhatsApp tab) following **Annexure A** (short lines, numbered options, Hindi/Hinglish/multilingual support, prices in Rs.). Powered by a **LangGraph ToolNode ReAct Agent** (`backend/agent_graph.py` with `ChatGroq` `openai/gpt-oss-20b`/`120b` + PostgreSQL conversation memory) and **Groq Whisper** (`whisper-large-v3-turbo`) for voice-note orders, supporting multi-item carts, pack-size conversion, and deterministic fallback.
- **Anti-Spam Cluster Price Alerts (`M5`):** Alerts only retailers linked to clusters whose average price shifts by `>= 2%`, logged in `price_alert_log` with a `(run_id, cluster_id, retailer_id)` unique constraint.
- **Human Agent Handover & Console (`M6`):** Next.js Web Console showing waiting retailer queues, live cluster prices, 24h price trend sparklines, cluster change logs, and direct WhatsApp reply.

## 2. Architecture Diagram

```mermaid
flowchart LR
    Feed["Hourly Price Feed / Simulator"] --> DB[("Prisma PostgreSQL")]
    DB --> DBSCAN["DBSCAN Clustering & Change Detector"]
    DBSCAN --> DB
    DBSCAN -->|"Price Change >= 2%"| Alerts["Anti-Spam Alert Dispatcher"]
    Alerts -->|"Twilio REST API"| WA["Retailer WhatsApp"]
    WA -->|"Webhook POST"| FastAPI["FastAPI /api/webhook/whatsapp"]
    FastAPI -->|"Voice Note"| Whisper["Groq Whisper STT"]
    FastAPI -->|"Text / Hinglish"| NLU["LangChain-Groq Structured NLU"]
    NLU --> DB
    FastAPI -->|"Handover / Alert Reply"| Console["Next.js Agent Web Console"]
    Console -->|"/api/agent/reply"| WA
```

## 3. Database Tables (Annexure B)
All tables live in PostgreSQL (`backend/db.py`):
- `location` (4 UP districts: Barabanki, Lucknow, Sitapur, Hardoi)
- `product` (28 SKUs across Seeds, Fertilisers, Crop Protection, Nutrition, with Hindi/Hinglish `aliases`, `pack_size`, `unit`)
- `price_run` (`run_key` unique, `rows_in`, `rows_changed`)
- `price_current` (`sku_id`, `location_id`, `price`, `updated_at`)
- `price_history` (`sku_id`, `location_id`, `price`, `run_id`, `recorded_at`)
- `cluster` (`id`, `label`, `method='dbscan'`, `min_price`, `max_price`, `avg_price`, `agent_id`)
- `cluster_member` (`cluster_id`, `sku_id`, `location_id`, `since_run_id`)
- `cluster_change_log` (`run_id`, `cluster_id`, `change_type`, `details`)
- `agent` (3 active sales agents)
- `retailer` & `retailer_cluster` (100 seeded retailers + onboarded WhatsApp users)
- `message` (`retailer_id`, `agent_id`, `state`, `direction`, `body`, `wa_message_id` unique)
- `orders` & `order_item` (with 15-minute `price_locked_until`)
- `price_alert_log` (`run_id`, `cluster_id`, `retailer_id`, `delivery_status`)

## 4. How Clustering Works & Update Frequency
- **Method:** Per-category `StandardScaler` + `DBSCAN(eps=0.75, min_samples=2)` over 4 features: current price, 1h % change, 4h % change, and 4h rolling volatility. Running per category prevents unrelated products (e.g., pesticides vs. fertiliser bags) from merging solely on rupee value. DBSCAN noise points (`-1`) are assigned singleton outlier clusters so every SKU-location always has a valid `cluster_id`.
- **Change Detection:** New clusters are matched against previous clusters via Jaccard overlap (`>= 0.4`) to preserve IDs and agent ownership, while emitting `created`, `removed`, `range_changed`, and `member_moved` events into `cluster_change_log`.
- **Frequency:** Runs automatically on every hourly price feed (`/api/price-runs/trigger`) and on-demand from the Agent Console for live demos.

## 5. WhatsApp Chat Format (Annexure A)
- **Onboarding:** Language (`1. Hindi / 2. English`) -> Shop Name -> Pin Code (auto-maps UP district) -> Product Categories.
- **Rate Query & Order:** Short Hindi lines, `1. Order karein  2. Aur products  3. Agent se baat karein`, pack-size aware quantity conversion (e.g., `"50 kg"` -> exact bags/packs), 15-minute price lock, `#GRM-xxxx` order IDs.
- **Price Alerts & Handover:** Automatic rate-change alert with `1. Order karein  2. Agent se baat karein`. Replying `2`, replying to an alert, or unrecognized queries route to the cluster's assigned human agent.

## 6. How to Run Locally

```bash
# 1. Configure environment
cp .env.example .env   # Fill DATABASE_URL, GROQ_API_KEY, TWILIO_*

# 2. Install Python deps & seed database (28 SKUs, 4 districts, 100 retailers, 24 hourly runs)
pip install -r requirements.txt
python -m backend.seed

# 3. Run backend tests
pytest -v tests/test_core.py

# 4. Start FastAPI backend & Next.js Agent Console
uvicorn backend.app:app --reload --port 8000
npm install && npm run dev
```

Open [http://localhost:3000](http://localhost:3000) for the Agent Console & Live Cluster Dashboard.

## 7. What Is Done, What Is Not Done & Known Issues
- **Done:** All 6 core modules (`M1`–`M6`), 24h cluster trend sparklines (bonus), Groq Hinglish structured NLU + Whisper voice-note STT (bonus), load-balanced agent assignment (bonus), 15-min price lock (bonus), pytest suite, and Vercel-ready config.
- **Known Issues / Limitations:**
  - Twilio Sandbox trial accounts expire sessions every 72 hours (re-send `join <code-word>` to reactivate) and restrict outbound free-form `Body` pushes without a pre-approved `ContentSid` (`21654`); TwiML webhook replies support full free-form Hindi/English text, and all alerts are logged in `price_alert_log`.
  - Real payments, WhatsApp Business verification, and delivery routing are out of scope.

## 8. Where AI Was Used
- **Runtime AI in the Product:** `langchain-groq` (`openai/gpt-oss-120b` / `20b` with Pydantic structured output) for Hinglish/Hindi intent & entity extraction, plus Groq `whisper-large-v3-turbo` for voice-note transcription.
- **Development Assistance:** AI coding assistance was used to scaffold FastAPI routes, SQL schema, Next.js UI components, and pytest cases, with all clustering math, state transitions, and DB queries verified via `pytest`.
