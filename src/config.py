"""Single place that reads environment settings.

Other modules import from here instead of calling os.getenv, so every
setting has one name, one default, and one validation point.
"""
import os

from dotenv import load_dotenv

load_dotenv()  # reads .env from the working directory, if present


def _int(name: str, default: int) -> int:
    """Read an int env var; fail loudly on junk like 'abc' instead of guessing."""
    raw = os.getenv(name, str(default))
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


APP_ENV = os.getenv("APP_ENV", "dev").strip().lower()
if APP_ENV not in {"dev", "deployed"}:
    raise ValueError(f"APP_ENV must be 'dev' or 'deployed', got {APP_ENV!r}")

# Cap on Adzuna API calls per run: 100 in dev, 200 when deployed.
MAX_API_CALLS = (
    _int("MAX_API_CALLS_DEPLOYED", 200)
    if APP_ENV == "deployed"
    else _int("MAX_API_CALLS_DEV", 100)
)

TARGET_POSTINGS = _int("TARGET_POSTINGS", 250)
REQUEST_TIMEOUT_S = _int("REQUEST_TIMEOUT_S", 15)
BATCH_SIZE = _int("BATCH_SIZE", 25)
MAX_EXTRACT_BATCHES = _int("MAX_EXTRACT_BATCHES", 0)   # 0 = no limit

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY", "")
NEBIUS_BASE_URL = os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
# Ordered fallback chain; defaults to the single Groq model.
LLM_CHAIN = [e.strip() for e in os.getenv("LLM_CHAIN", f"groq:{LLM_MODEL}").split(",")
             if e.strip()]


def _unset(v) -> bool:
    return not v or v.startswith("your_")


def missing_keys() -> list[str]:
    """Adzuna keys always; LLM keys only for providers used in LLM_CHAIN."""
    missing = [k for k, v in {"ADZUNA_APP_ID": ADZUNA_APP_ID,
                              "ADZUNA_APP_KEY": ADZUNA_APP_KEY}.items() if _unset(v)]
    providers = {e.partition(":")[0] for e in LLM_CHAIN}
    if "groq" in providers and _unset(GROQ_API_KEY):
        missing.append("GROQ_API_KEY")
    if "nebius" in providers and _unset(NEBIUS_API_KEY):
        missing.append("NEBIUS_API_KEY")
    return missing


if __name__ == "__main__":
    # Sanity check. Prints whether keys are set, never their values.
    print(f"APP_ENV={APP_ENV}  MAX_API_CALLS={MAX_API_CALLS}  "
          f"TARGET_POSTINGS={TARGET_POSTINGS}  TIMEOUT={REQUEST_TIMEOUT_S}s  "
          f"MODEL={LLM_MODEL}")
    print("LLM_CHAIN:", LLM_CHAIN)
    missing = missing_keys()
    print("Missing keys:", missing if missing else "none")