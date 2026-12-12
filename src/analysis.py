"""Pure-Python data helpers. No LLM here: every number in the brief comes from code."""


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