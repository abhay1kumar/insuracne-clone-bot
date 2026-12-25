"""Central configuration.

Fixed demo values (brands, phone lines, transfer queues) live in this file.
Only the settings you are likely to change are read from the environment / .env.
All phone numbers are fictional (555-01xx range).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def _load_dotenv() -> None:
    """Tiny .env loader (no extra dependency). Existing env vars win."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


@dataclass(frozen=True)
class LineOfBusiness:
    code: str              # internal code
    name: str              # brand name, also how TTS says it
    company_code: str      # filters member records during authentication
    website_spoken: str    # how TTS says the website
    dids: tuple[str, ...]  # phone number(s) callers dial for this brand
    service_queue: str     # customer-service transfer number

    @property
    def spoken(self) -> str:
        return self.name


# --- Demo brands and transfer queues (fictional) ----------------------------
NORTHWIND = LineOfBusiness("nwl", "Northwind Life", "01", "northwind life dot example",
                           dids=("+12025550101",), service_queue="+12025550151")
BLUEPEAK = LineOfBusiness("bpi", "Bluepeak Insurance", "20", "bluepeak insurance dot example",
                          dids=("+12025550111",), service_queue="+12025550152")
QUEUE_PROVIDER = "+12025550150"         # healthcare providers
QUEUE_CONSERVATION = "+12025550153"     # cancellation / retention team
QUEUE_UNAUTHENTICATED = "+12025550154"  # callers who could not be verified


@dataclass(frozen=True)
class Settings:
    llm_mode: str
    claude_model: str
    office_hours_mode: str
    backend_mode: str
    claude_effort: str = "low"
    claude_timeout: float = 20.0
    lob_a: LineOfBusiness = NORTHWIND
    lob_b: LineOfBusiness = BLUEPEAK
    dev_default_lob: str = NORTHWIND.code
    queue_provider: str = QUEUE_PROVIDER
    queue_conservation: str = QUEUE_CONSERVATION
    queue_unauthenticated: str = QUEUE_UNAUTHENTICATED
    business_timezone: str = "America/Chicago"
    backend_base_url: str = "http://127.0.0.1:8000/mock-api"
    mock_api_token: str = "dev-token-change-me"
    data_dir: Path = field(default=DATA_DIR)

    @property
    def lobs(self) -> tuple[LineOfBusiness, LineOfBusiness]:
        return (self.lob_a, self.lob_b)

    def lob(self, code: str | None) -> LineOfBusiness | None:
        return next((lob for lob in self.lobs if lob.code == code), None)

    def lob_for_number(self, dialed: str | None) -> str:
        """Pick the brand from the number the caller dialed ("na" if unknown)."""
        return next((lob.code for lob in self.lobs if dialed and dialed in lob.dids), "na")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        llm_mode=_env("LLM_MODE", "auto").lower(),
        claude_model=_env("LLM_MODEL", "claude-opus-5-6"),
        office_hours_mode=_env("OFFICE_HOURS_MODE", "open").lower(),
        backend_mode=_env("BACKEND_MODE", "local").lower(),
    )
