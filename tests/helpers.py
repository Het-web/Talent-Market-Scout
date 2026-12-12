def make_fake_search(n, calls=None, cost_per_page=1):
    """Fake tools.search_jobs: n unique postings per query, no network."""
    def fake(what, where, country, max_days_old=30, pages=1, sleep=None):
        if calls is not None:
            calls.append({"what": what, "where": where, "country": country,
                          "max_days_old": max_days_old, "pages": pages})
        return {"postings": [{"title": what, "company": f"Co{i}", "location": where}
                             for i in range(n)],
                "total_available": n, "api_calls": pages * cost_per_page, "errors": []}
    return fake