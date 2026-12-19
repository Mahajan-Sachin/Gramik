import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str
    groq_api_keys: tuple[str, ...]
    twilio_account_sid: str
    twilio_auth_token: str
    twilio_whatsapp_from: str
    test_whatsapp_to: str
    price_alert_threshold_pct: float
    cron_secret: str
    nlu_model: str = "qwen/qwen3.8-27b"
    nlu_fast_model: str = "openai/gpt-oss-20b"
    nlu_backup_model: str = "openai/gpt-oss-safeguard-20b"
    stt_model: str = "whisper-large-v3-turbo"


def get_settings() -> Settings:
    keys = tuple(
        k.strip()
        for k in (
            os.getenv("GROQ_API_KEY", ""),
            os.getenv("GROQ_API_KEY2", ""),
            os.getenv("GROQ_API_KEY3", ""),
        )
        if k and k.strip()
    )
    db_url = os.getenv("DATABASE_URL_POOLED") or os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL", "")
    return Settings(
        database_url=db_url,
        groq_api_keys=keys,
        twilio_account_sid=os.getenv("TWILIO_ACCOUNT_SID", ""),
        twilio_auth_token=os.getenv("TWILIO_AUTH_TOKEN", ""),
        twilio_whatsapp_from=os.getenv("TWILIO_WHATSAPP_FROM", "whatsapp:+17372508034"),
        test_whatsapp_to=os.getenv("TEST_WHATSAPP_TO", ""),
        price_alert_threshold_pct=float(os.getenv("PRICE_ALERT_THRESHOLD_PCT", "2.0")),
        cron_secret=os.getenv("CRON_SECRET", "gramik_cron_2026"),
    )
