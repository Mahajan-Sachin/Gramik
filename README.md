# Gramik: WhatsApp Price Clusters for B2B Agri-Input Trading

Live price clustering, automated WhatsApp alerting, voice-note ordering, and human sales-agent handover for B2B agri-input trading across Uttar Pradesh.

- **Live Deployment:** [https://gramik-sable.vercel.app](https://gramik-sable.vercel.app)
- **Repository:** [https://github.com/Mahajan-Sachin/Gramik](https://github.com/Mahajan-Sachin/Gramik)

---

## 1. Problem & System Overview

Agri-input prices (seeds, fertilisers, crop protection, nutrition) shift hourly by district, brand, and pack size. Manual WhatsApp quoting creates stale prices and ungrouped sales routing.

This system automates the full loop:
1. **Idempotent Price Ingestion (`M1`):** `backend/price_feed.py` ingests hourly district-level SKU prices (`run_key` deduplication), updates `price_current`, and appends immutable rows to `price_history`.
2. **Per-Category DBSCAN Clustering & Drift Detection (`M2`, `M3`):** `backend/clustering.py` groups SKU-location pairs using `numpy` DBSCAN over 4 standardized features, matches clusters across runs via Jaccard overlap (`>= 0.4`), and writes `created`, `removed`, `range_changed`, and `member_moved` events to `cluster_change_log`.
3. **Multilingual LangGraph WhatsApp Agent (`M4`):** `backend/whatsapp.py` + `backend/agent_graph.py` expose `/api/webhook/whatsapp` (Twilio Sandbox + Web Console simulator) and `/api/webhook/whatsapp-voice` (browser `MediaRecorder` + Groq `whisper-large-v3` STT). Supports strict Devanagari Hindi (`1`), strict English (`2`), and adaptive Hinglish/Punjabi/regional chat with PostgreSQL-backed conversation memory, multi-item cart management, 15-minute price locks, and deterministic NLU fallback (`backend/nlu.py`).
4. **Anti-Spam Cluster Alerts (`M5`):** `dispatch_cluster_alerts` notifies only retailers subscribed to clusters whose average price moves by `>= 2%`, deduplicated via `(run_id, cluster_id, retailer_id)` in `price_alert_log`.
5. **Human Agent Handover & Web Console (`M6`):** `app/page.tsx` provides an Agent Inbox (waiting queues, linked cluster prices, 24h sparklines, direct reply back to WhatsApp), Live Clusters & Change Log, Orders & Alert Log, and an interactive Retailer WhatsApp tab with Mic voice recording and 1-click Reset.

---

## 2. Architecture

```mermaid
flowchart LR
    Feed["Price Feed Simulator (/api/price-runs/trigger)"] --> DB[("Neon PostgreSQL")]
    DB --> DBSCAN["Per-Category DBSCAN + Change Detector"]
    DBSCAN --> DB
    DBSCAN -->|"Avg shift >= 2%"| Alerts["Anti-Spam Alert Dispatcher"]
    Alerts -->|"Twilio REST + Log"| WA["Retailer WhatsApp"]
    WA -->|"Text / Twilio Webhook"| API["FastAPI /api/webhook/whatsapp"]
    WA -->|"Browser Mic Audio"| VoiceAPI["FastAPI /api/webhook/whatsapp-voice"]
    VoiceAPI -->|"Groq whisper-large-v3"| API
    API -->|"LangGraph ToolNode + Fallback"| DB
    API -->|"Handover / Load-Balanced Agent"| Console["Next.js Agent Console"]
    Console -->|"/api/agent/reply"| WA
```

### Key Design Decisions
- **Per-category clustering:** Clustering is scoped within each category (`Seeds`, `Fertilisers`, `Crop Protection`, `Nutrition`) so high-value pesticide packs do not merge with 50kg fertiliser bags solely on raw rupee value.
- **No row-lock deadlocks:** `handle_inbound_whatsapp` commits state updates before invoking `run_langgraph_agent`, ensuring LangGraph tool calls opening pooled Neon connections never block on uncommitted row locks.
- **Multi-account LLM failover with RPD cooldown:** `run_langgraph_agent` rotates across `GROQ_API_KEY`, `GROQ_API_KEY2`, `GROQ_API_KEY3` and models (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`) with `max_tokens=512`, `max_retries=0`, and a 120s cooldown cache on `429` rate limits, falling back to `parse_retailer_message` + rule-based NLU if all keys are exhausted.

---

## 3. Database Schema (Neon PostgreSQL)

Schema and connection pooling (`SimpleConnectionPool` with TCP keepalives) live in [`backend/db.py`](backend/db.py):

| Table | Purpose & Key Columns |
| :--- | :--- |
| `location` | 4 UP districts: Barabanki, Lucknow, Sitapur, Hardoi |
| `product` | 28 SKUs with `aliases`, `category`, `brand`, `pack_size`, `unit`, `stock_available` |
| `price_run` | Run metadata with unique `run_key`, `started_at`, `finished_at`, `rows_in`, `rows_changed` |
| `price_current` | Latest price per `(sku_id, location_id)` |
| `price_history` | Append-only historical prices linked to `run_id` |
| `cluster` | Cluster metadata (`label`, `method='dbscan'`, `min_price`, `max_price`, `avg_price`, `agent_id`) |
| `cluster_member` | Current `(cluster_id, sku_id, location_id, since_run_id)` assignments |
| `cluster_change_log` | `created`, `removed`, `range_changed`, `member_moved` audit log |
| `agent` | 3 active sales agents (`Rahul Verma`, `Priya Tiwari`, `Amit Yadav`) |
| `retailer` & `retailer_cluster` | 100+ seeded retailers + onboarded users mapped to district & category clusters |
| `message` | Full inbound/outbound chat log with unique `wa_message_id` and state tracking |
| `orders` & `order_item` | `#GRM-xxxx` orders with 15-minute `price_locked_until` |
| `price_alert_log` | Deduplicated cluster alert sends `(run_id, cluster_id, retailer_id)` |

---

## 4. Clustering Method & Update Cadence

- **Features:** `[current_price, 1h_pct_change, 4h_pct_change, 4h_rolling_volatility]`, standardized per category (`StandardScaler`).
- **Algorithm:** Pure NumPy `DBSCAN(eps=0.75, min_samples=2)`. Noise points (`-1`) are placed into singleton outlier clusters so every SKU-location always holds a valid `cluster_id`.
- **Stability & Ownership:** Jaccard similarity (`>= 0.4`) against the previous run preserves cluster IDs and assigned agents across minor price shifts; new clusters are assigned to the least-loaded active agent.
- **Cadence:** Executes automatically at the end of every price run via `POST /api/price-runs/trigger` (or the **Run Hourly Price Feed** button in the console).

---

## 5. WhatsApp Chat Flow (Annexure A)

- **Onboarding:** Greeting prompts `1. Hindi  2. English` (plus free-form Hinglish/regional languages). Option `1` switches to strict Devanagari Hindi; option `2` switches to strict English. Collects shop/farmer name, 6-digit UP pin code (or district), and interested categories.
- **Rate Query & Multi-Item Ordering:** Recognizes Hindi/Hinglish/voice queries (e.g., `"DAP ka rate"`, `"Moong dal 4kg wala ka 10 bags pack kardo"`), maps units (`bag`, `bori`, `pack`) to pack counts, locks rates for 15 minutes, and generates `#GRM-xxxx` order IDs.
- **Domain Guardrail & Handover:** Off-topic queries (e.g., general coding questions) are declined and redirected to agri-inputs. Requests for human assistance or unrecognized intents route directly to the cluster's assigned sales agent in `Agent Inbox`.

---

## 6. Local Setup & Run Commands

```bash
# 1. Environment variables
cp .env.example .env
# Populate DATABASE_URL, GROQ_API_KEY (and optional GROQ_API_KEY2/3), TWILIO_*

# 2. Install Python dependencies & seed Neon Postgres
pip install -r requirements.txt
python -m backend.seed

# 3. Run automated test suite
pytest -v tests/test_core.py

# 4. Run backend API and Next.js frontend
uvicorn backend.app:app --reload --port 8000
npm install && npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

---

## 7. Verification & Test Results

All checks below were executed against the Neon PostgreSQL database after final code cleanup (`ae8fc08`):

| Check | Command | Result |
| :--- | :--- | :--- |
| Backend integration & agent suite | `pytest -v tests/test_core.py` | **6/6 passed** (`health`, `price_feed`, `clusters`, `nlu_fallback`, `whatsapp_onboarding_order_and_handover`, `multilingual_punjabi_and_memory`) |
| TypeScript type check | `npx tsc --noEmit` | **0 errors** |
| Production frontend build | `npm run build` | **0 errors** (static routes compiled) |
| Voice webhook smoke test | `POST /api/webhook/whatsapp-voice` | **200 OK** (Groq `whisper-large-v3` with `hi`/`en` hint) |
| Live E2E browser QA (Playwright) | [gramik-sable.vercel.app](https://gramik-sable.vercel.app) | Verified `Reset` -> `hello` -> `1` (Devanagari Hindi) -> `Karan Agro` -> `225001` -> `5` -> `DAP ka rate` and English (`2`) onboarding |

---

## 8. Scope, Known Limitations & AI Usage

- **Completed:** Core modules `M1`-`M6`, plus all 5 bonus items (24h price trend sparklines, Hinglish/multilingual NLU with fallback, agent load balancing, 15-min price lock, and browser + Twilio Whisper voice-note ordering).
- **Known Limitations:**
  - Price runs are triggered via API/console button (`POST /api/price-runs/trigger`) rather than an always-on cron daemon on Vercel Hobby tier.
  - Twilio Sandbox trial sessions expire every 72 hours (`join <code-word>`) and require pre-approved `ContentSid` templates for unsolicited outbound pushes (`21654`); TwiML replies and the built-in Web Console work without template restrictions.
  - Real payments, WhatsApp Business verification, and delivery routing are out of scope per the brief.
- **Where AI Was Used:**
  - **Runtime:** LangGraph ReAct agent (`langchain-groq`: `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`) for conversational tool-calling, plus Groq `whisper-large-v3` for Hindi/English speech-to-text.
  - **Engineering:** AI coding assistance was used for FastAPI/Next.js scaffolding, SQL/test authoring, and debugging; all DBSCAN clustering logic, DB migrations, and end-to-end flows were verified directly via `pytest`, `tsc`, and live browser testing.
