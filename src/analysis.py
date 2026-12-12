"""Pure-Python data helpers. No LLM here: every number in the brief comes from code."""
import statistics
from collections import Counter
from datetime import datetime, timezone

from src.tools import pay_status


def _norm(text) -> str:
    """Case- and whitespace-insensitive form, so 'Data  Analyst' == 'data analyst'."""
    return " ".join(str(text or "").casefold().split())


def posting_key(p: dict) -> tuple:
    """Dedupe key from the spec: (title, company, location)."""
    return (_norm(p.get("title")), _norm(p.get("company")), _norm(p.get("location")))


def dedupe_postings(existing: list[dict], new: list[dict]) -> tuple[list[dict], int]:
    """Append postings from `new` whose key is not already present (first one wins).
    Returns (merged_list, number_added)."""
    seen = {posting_key(p) for p in existing}
    merged, added = list(existing), 0
    for p in new:
        key = posting_key(p)
        if key not in seen:
            seen.add(key)
            merged.append(p)
            added += 1
    return merged, added


RELEVANT = {"exact", "adjacent"}

def relevant_count(postings: list[dict]) -> int:
    """Postings labelled exact or adjacent. An unlabelled posting counts as relevant
    (only happens in tests; in the graph extract_postings labels everything first)."""
    return sum(1 for p in postings if p.get("relevance", "exact") in RELEVANT)

# Spelling variants -> one canonical name. Keys are lowercase, single-spaced.
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel",
    "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "sql": "SQL", "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server",
    "sql server": "SQL Server",
    "python": "Python", "python3": "Python", "r": "R", "tableau": "Tableau",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript",
    "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "golang": "Go", "go": "Go", "c#": "C#", "c sharp": "C#", "c++": "C++",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI",
    "statistics": "Statistics", "statistical analysis": "Statistics",
    "autocad": "AutoCAD", "auto cad": "AutoCAD",
}

def _skill_key(s) -> str:
    return " ".join(str(s or "").casefold().split()).strip(" .,;:")

def canonical_skill(s) -> str:
    """Alias-mapped name, else the cleaned original. '' for blanks."""
    key = _skill_key(s)
    if not key:
        return ""
    return SKILL_ALIASES.get(key, " ".join(str(s).split()).strip(" .,;:"))

def canonical_skills(skills) -> list[str]:
    """Canonicalize and dedupe WITHIN one posting, so each skill counts once per posting."""
    seen, out = set(), []
    for s in skills or []:
        c = canonical_skill(s)
        if c and c.casefold() not in seen:
            seen.add(c.casefold())
            out.append(c)
    return out


MIN_EXACT_FOR_BASIS = 10   # enough exact matches -> analyse only those

COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "nz": "NZD",
    "sg": "SGD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "at": "EUR", "be": "EUR", "de": "EUR", "es": "EUR", "fr": "EUR", "it": "EUR",
    "nl": "EUR",
}
# Lowest plausible ANNUAL salary per currency. Used ONLY to infer an unstated pay
# period (hourly/monthly/annual) from magnitude; never reported as a number.
ANNUAL_FLOOR = {
    "INR": 100_000, "USD": 15_000, "GBP": 12_000, "EUR": 12_000, "CAD": 20_000,
    "AUD": 25_000, "NZD": 25_000, "SGD": 15_000, "ZAR": 50_000, "BRL": 15_000,
    "MXN": 60_000, "PLN": 30_000, "CHF": 30_000,
}
PERIOD_TO_ANNUAL = {"annual": 1, "monthly": 12, "daily": 260, "hourly": 2080}
# Units of each currency per 1 USD. Deliberately (almost) empty: add real rates
# with a source and date before using conversion; without a rate we keep local currency.
FX_PER_USD = {"USD": 1.0}
FX_AS_OF = ""   # e.g. "2026-12-12, ECB reference rates"


def select_basis(postings):
    """Analyse exact matches only if there are enough; else exact + adjacent."""
    exact = [p for p in postings if p.get("relevance", "exact") == "exact"]
    if len(exact) >= MIN_EXACT_FOR_BASIS:
        return exact, "exact"
    return [p for p in postings if p.get("relevance", "exact") in RELEVANT], "exact+adjacent"


def infer_period(value, currency, stated):
    """(period, how). Stated period wins; otherwise the smallest period whose
    annualised value clears the currency's floor. (None, 'implausible') if none does."""
    if stated in PERIOD_TO_ANNUAL:
        return stated, "stated"
    floor = ANNUAL_FLOOR.get(currency)
    if floor is None:
        return "annual", "assumed"
    for period in ("annual", "monthly", "hourly"):
        if value * PERIOD_TO_ANNUAL[period] >= floor:
            return period, "inferred"
    return None, "implausible"


def convert(amount, from_cur, to_cur):
    """Convert via USD using FX_PER_USD. None if a rate is missing (never guess)."""
    if from_cur == to_cur:
        return amount
    a, b = FX_PER_USD.get(from_cur), FX_PER_USD.get(to_cur)
    if not a or not b:
        return None
    return amount / a * b


def _quartiles(values):
    v = sorted(values)
    if not v:
        return None
    if len(v) == 1:
        q1 = med = q3 = v[0]
    else:
        q1, med, q3 = statistics.quantiles(v, n=4, method="inclusive")
    return {"p25": round(q1), "median": round(med), "p75": round(q3),
            "min": round(v[0]), "max": round(v[-1]), "n": len(v)}


def pay_summary(basis, country, want_currency=None):
    """Annual pay stats from DISCLOSED salaries only. Predicted / missing are counted,
    never used. Every figure here is computed, none comes from the LLM."""
    local = COUNTRY_CURRENCY.get(country, "")
    target = (want_currency or local or "").upper()
    notes = []
    if target != local and convert(1.0, local, target) is None:
        notes.append(f"No exchange rate for {local}->{target}; pay reported in {local}.")
        target = local
    status = Counter(pay_status(p) for p in basis)
    annual, periods, excluded = [], Counter(), 0
    for p in basis:
        if pay_status(p) != "disclosed":
            continue
        vals = [x for x in (p.get("salary_min"), p.get("salary_max")) if x and x > 0]
        if not vals:
            excluded += 1
            continue
        mid = sum(vals) / len(vals)          # one value per posting: midpoint of its range
        period, how = infer_period(mid, local, p.get("pay_period"))
        if period is None:
            excluded += 1
            continue
        periods[f"{period} ({how})"] += 1
        annual.append(convert(mid * PERIOD_TO_ANNUAL[period], local, target))
    if excluded:
        notes.append(f"{excluded} disclosed salary value(s) excluded as implausible.")
    if any("inferred" in k for k in periods):
        notes.append("Assumption: unstated pay periods inferred from magnitude "
                     f"(annual floor {ANNUAL_FLOOR.get(local)} {local}).")
    n = len(basis)
    return {"currency": target, "fx_as_of": FX_AS_OF if target != local else None,
            "basis_postings": n, "disclosed": status["disclosed"],
            "predicted": status["predicted"], "none": status["none"],
            "disclosed_share": round(status["disclosed"] / n, 3) if n else 0.0,
            "used_in_stats": len(annual), "periods": dict(periods),
            "annual": _quartiles(annual), "notes": notes}


def skills_summary(basis, top=15):
    """Share of LLM-labelled postings mentioning each skill, counted once per posting."""
    with_skills = [p for p in basis if p.get("labelled_by", "llm") == "llm"]
    c = Counter()
    for p in with_skills:
        c.update(set(canonical_skills(p.get("skills"))))
    n = len(with_skills)
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0].casefold()))[:top]
    return {"basis_postings": n,
            "top": [{"skill": s, "postings": k, "share": round(k / n, 3)} for s, k in ranked]}


def _age_days(created, now):
    try:
        dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400)


def demand_summary(basis, all_postings, search_log, primary, now):
    ages = [a for a in (_age_days(p.get("created"), now) for p in basis) if a is not None]
    companies = Counter(p.get("company") for p in basis
                        if p.get("company") not in (None, "", "Unknown"))
    top = sorted(companies.items(), key=lambda kv: (-kv[1], kv[0].casefold()))[:10]
    # Adzuna's own total for the primary title = market volume (we only sample it).
    volume = next(({"what": e.get("what"), "where": e.get("where"),
                    "days": e.get("max_days_old"), "total_available": e.get("total_available")}
                   for e in search_log
                   if str(e.get("what", "")).casefold() == primary.casefold()), None)
    n = len(basis)
    return {"relevance": dict(Counter(p.get("relevance") for p in all_postings)),
            "analysed": n,
            "recency": {"dated": len(ages),
                        "median_age_days": round(statistics.median(ages), 1) if ages else None,
                        "last_7_days": sum(a <= 7 for a in ages),
                        "last_30_days": sum(a <= 30 for a in ages)},
            "distinct_employers": len(companies),
            "top_employers": [{"company": c, "postings": k} for c, k in top],
            "top5_share": round(sum(k for _, k in top[:5]) / n, 3) if n else 0.0,
            "market_volume": volume}


def coverage(postings):
    by = Counter(p.get("labelled_by", "llm") for p in postings)
    unc = Counter(" ".join(str(p.get("title", "")).split()) for p in postings
                  if p.get("relevance") == "unclassified")
    return {"total": len(postings), "labelled_by_llm": by["llm"],
            "labelled_by_rule": by["rule"], "top_unclassified_titles": unc.most_common(5)}


def analyse_postings(postings, plan, search_log, request, now=None):
    """Single entry point used by the analyse node. Pure Python."""
    now = now or datetime.now(timezone.utc)
    basis, basis_name = select_basis(postings)
    return {"basis": basis_name, "coverage": coverage(postings),
            "demand": demand_summary(basis, postings, search_log, plan["titles"][0], now),
            "pay": pay_summary(basis, plan["country"], request.get("currency")),
            "skills": skills_summary(basis)}