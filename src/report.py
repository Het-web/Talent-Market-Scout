"""Brief helpers with no LLM: the number guard and Markdown rendering."""
import re

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _norm(s):
    try:
        return str(float(s.replace(",", "")))
    except ValueError:
        return s


def numbers_in(text) -> set:
    return {_norm(m.group().rstrip(",")) for m in _NUM.finditer(str(text))}


def allowed_numbers(texts) -> set:
    out = set()
    for t in texts:
        out |= numbers_in(t)
    return out


def unsupported_numbers(text, allowed) -> list:
    """Numbers in LLM text that do not appear in the computed facts."""
    return sorted(numbers_in(text) - allowed)


def _cell(s):
    return str(s).replace("|", "/").replace("\n", " ")


def render_markdown(b: dict) -> str:
    L = [f"# Talent market brief: {b['role']}, {b['location']}", "",
         f"_Generated {b['generated_at']}. Salary and vacancy data: {b['run_notes']['data_source']}._", ""]
    if b["caveats"]:
        L += ["> **Caveats:** " + " ".join(b["caveats"]), ""]
    L += ["## Summary", "", b["summary"], "", "## Insights", "",
          "| # | Insight | Confidence | Postings |", "|---|---|---|---|"]
    for i, it in enumerate(b["insights"], 1):
        L.append(f"| {i} | {_cell(it['text'])} | {it['confidence']} | {it['postings']} |")
    L += ["", "_Confidence: High = 30+ postings and consistent evidence; Medium = 10-29 "
              "postings or mixed evidence; Low = under 10 postings._", ""]
    r, sb = b["recommendations"], b["recommendations"]["salary_band"]
    L += ["## Recommendations", "", f"- **Job title:** {r['job_title']}"]
    if sb:
        L.append(f"- **Salary band:** {sb['currency']} {sb['p25']:,} to {sb['p75']:,} "
                 f"(median {sb['median']:,}; {sb['postings']} disclosed salaries). {r['salary_note']}")
    else:
        L.append(f"- **Salary band:** {r['salary_note']}")
    L.append("- **Lead the job description with:** "
             + (", ".join(r["top_skills"]) or "not enough skill data"))
    o, n = b["hiring_outlook"], b["run_notes"]
    L += ["", "## Hiring outlook", "", f"**{o['rating']}**: {o['reason']}", "",
          "## Run notes", "", f"- Data source: {n['data_source']}"]
    if n["questions_asked"]:
        L.append("- Questions asked: " + " / ".join(n["questions_asked"]))
        L.append("- Answers given: " + " / ".join(n["answers_given"]))
    else:
        L.append("- Questions asked: none (request was clear)")
    L += [f"- Postings fetched: {n['postings_fetched']}; analysed: {n['postings_analysed']} "
          f"(basis: {n['analysis_basis']})",
          f"- Retries used: {n['retries_used']} of 2; Adzuna API calls: {n['api_calls']}",
          f"- LLM calls by model: {n['llm_models_used']}"]
    if n["assumptions"]:
        L.append("- Assumptions:")
        L += [f"  - {x}" for x in n["assumptions"]]
    return "\n".join(L) + "\n"