"""Adzuna job search, exposed as a LangChain tool.

Design: errors are returned as data (result["errors"]) instead of raised, so one
bad API call never crashes the graph; the calling node decides what to do.
Every HTTP attempt (including retries) is counted in result["api_calls"] so the
graph can enforce the per-run API-call cap.
"""
import html
import re
import time

import requests
from langchain_core.tools import tool

from src import config

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
# Countries Adzuna supports (ISO 3166-1 alpha-2, lowercase).
SUPPORTED_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}
RESULTS_PER_PAGE = 50     # Adzuna's maximum page size
MAX_PAGES_PER_CALL = 5    # hard ceiling per tool call, whatever the model asks
MAX_ATTEMPTS = 3          # per page: 1 try + 2 retries
SNIPPET_CHARS = 500

_TAG_RE = re.compile(r"<[^>]+>")


class AdzunaError(Exception):
    """A request that failed for good. `attempts` = HTTP calls spent on it."""

    def __init__(self, message: str, attempts: int):
        super().__init__(message)
        self.attempts = attempts


def _clean(text) -> str:
    """Adzuna wraps matches in <strong> and escapes entities; strip both."""
    return html.unescape(_TAG_RE.sub("", text or "")).strip()


def _to_float(value):
    """Salary fields may be missing, empty, or strings. Never guess: None if unusable."""
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def normalize_posting(raw: dict) -> dict:
    """Map one raw Adzuna result to our fixed posting shape."""
    return {
        "id": str(raw.get("id", "")),
        "title": _clean(raw.get("title")),
        "company": _clean((raw.get("company") or {}).get("display_name")) or "Unknown",
        "location": _clean((raw.get("location") or {}).get("display_name")) or "Unknown",
        "salary_min": _to_float(raw.get("salary_min")),
        "salary_max": _to_float(raw.get("salary_max")),
        # "1" means Adzuna estimated the salary; it was NOT disclosed by the employer.
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time"),
        "created": raw.get("created"),
        "description": _clean(raw.get("description"))[:SNIPPET_CHARS],
        "url": raw.get("redirect_url", ""),
    }


def pay_status(p: dict) -> str:
    """'disclosed' = employer gave a number; 'predicted' = Adzuna estimate;
    'none' = no salary. Only 'disclosed' counts toward pay stats."""
    if p.get("salary_min") is None and p.get("salary_max") is None:
        return "none"
    return "predicted" if p.get("salary_is_predicted") else "disclosed"


def _get_with_retry(url: str, params: dict, sleep=time.sleep) -> tuple[dict, int]:
    """GET with timeout. Retries 429/5xx/network errors with backoff (1s, 2s).
    Other 4xx fail immediately (retrying a bad key won't help).
    Returns (json, attempts_used) or raises AdzunaError."""
    last_problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(url, params=params, timeout=config.REQUEST_TIMEOUT_S)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_problem = f"network error ({type(exc).__name__})"
        else:
            if resp.status_code == 200:
                try:
                    return resp.json(), attempt
                except ValueError:
                    raise AdzunaError("Adzuna returned a non-JSON response", attempt) from None
            if resp.status_code == 429 or resp.status_code >= 500:
                last_problem = f"HTTP {resp.status_code}"
            else:
                hints = {
                    401: "check ADZUNA_APP_ID / ADZUNA_APP_KEY in .env",
                    403: "check ADZUNA_APP_ID / ADZUNA_APP_KEY in .env",
                    400: "bad request parameters",
                    404: "unknown endpoint, probably an unsupported country",
                }
                hint = hints.get(resp.status_code, "client error")
                raise AdzunaError(f"HTTP {resp.status_code}: {hint}", attempt)
        if attempt < MAX_ATTEMPTS:
            sleep(2 ** (attempt - 1))  # exponential backoff: 1s, then 2s
    raise AdzunaError(f"gave up after {MAX_ATTEMPTS} attempts ({last_problem})", MAX_ATTEMPTS)


def search_jobs(what: str, where: str, country: str, max_days_old: int = 30,
                pages: int = 1, sleep=time.sleep) -> dict:
    """Plain function behind the tool (testable without an LLM)."""
    result = {"postings": [], "total_available": 0, "api_calls": 0, "errors": []}

    country = (country or "").strip().lower()
    if country not in SUPPORTED_COUNTRIES:
        result["errors"].append(
            f"country '{country}' not supported by Adzuna; use one of {sorted(SUPPORTED_COUNTRIES)}")
        return result
    if any(k.startswith("ADZUNA") for k in config.missing_keys()):
        result["errors"].append("ADZUNA_APP_ID / ADZUNA_APP_KEY missing in .env")
        return result

    pages = max(1, min(int(pages), MAX_PAGES_PER_CALL))  # clamp model input
    for page in range(1, pages + 1):
        params = {
            "app_id": config.ADZUNA_APP_ID,
            "app_key": config.ADZUNA_APP_KEY,
            "results_per_page": RESULTS_PER_PAGE,
            "what": what,
            "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        try:
            data, attempts = _get_with_retry(
                BASE_URL.format(country=country, page=page), params, sleep)
        except AdzunaError as exc:
            result["api_calls"] += exc.attempts
            result["errors"].append(f"page {page}: {exc}")
            break  # keep what earlier pages returned
        result["api_calls"] += attempts
        result["total_available"] = int(data.get("count", 0) or 0)
        batch = data.get("results") or []
        result["postings"].extend(normalize_posting(r) for r in batch)
        if len(batch) < RESULTS_PER_PAGE:
            break  # last page reached; don't waste calls
    return result


@tool
def adzuna_search(what: str, where: str, country: str,
                  max_days_old: int = 30, pages: int = 1) -> dict:
    """Search real job postings on Adzuna.

    Args:
        what: job title or keywords, e.g. "data analyst".
        where: city or region, e.g. "Bangalore" or "Texas". Empty string = whole country.
        country: two-letter lowercase country code, e.g. "in", "us", "gb".
        max_days_old: only postings from the last N days (e.g. 30).
        pages: pages of 50 results to fetch, 1 to 5.
    Returns postings, total_available, api_calls used, and any errors.
    """
    return search_jobs(what, where, country, max_days_old, pages)


if __name__ == "__main__":
    # Live smoke test: 1 page, Data Analyst in Bangalore.
    out = adzuna_search.invoke(
        {"what": "data analyst", "where": "Bangalore", "country": "in", "pages": 1})
    print(f"api_calls={out['api_calls']} total_available={out['total_available']} "
          f"fetched={len(out['postings'])} errors={out['errors']}")
    for p in out["postings"][:3]:
        tag = pay_status(p)
        print(f"- {p['title']} | {p['company']} | {p['location']} | "
              f"{p['salary_min']}-{p['salary_max']} ({tag})")