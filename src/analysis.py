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


def relevant_count(postings: list[dict]) -> int:
    """Postings not marked irrelevant. Until the relevance filter runs (Step 7),
    a posting has no 'relevant' key and counts as relevant."""
    return sum(1 for p in postings if p.get("relevant", True))