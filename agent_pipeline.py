"""
IP Signals - weekly identify pipeline (Google ADK agent version)

This replaces the old pipeline.py's fixed step-by-step script with an actual
agent: one Gemini-backed google.adk Agent that decides, per company, what to
research and when it has enough evidence to save a result. It is given two
tools and chooses how to use them:

  - search_web      a plain Python function tool that calls SerpApi's Google
                    Search API - the agent decides what to search for, both
                    for trigger-signal research and for finding a named buyer
  - save_signal     writes the final company + signal rows to Supabase

Note on search_web vs. ADK's built-in google_search tool: this script used to
use ADK's built-in google_search (Gemini's own Search grounding). That was
dropped for two concrete reasons, not just preference:
  1. Grounding is billed/quota'd separately from plain Gemini text generation.
     Free (unbilled) Google Cloud projects get little to no grounding quota,
     so it hit a 429 RESOURCE_EXHAUSTED on the very first company researched.
  2. Gemini (pre-3.0 models, which is what "gemini-flash-latest" currently
     resolves to) does not support combining a built-in tool like google_search
     with a custom function-calling tool like save_signal in the same request -
     this is exactly what caused the "Tools at indices [1] are not compatible
     with automatic function calling (AFC)" warning seen in testing.
  Switching both tools to plain Python functions (search_web + save_signal)
  fixes both problems at once: SerpApi has its own separate free tier
  (unrelated to Gemini billing), and two custom function tools mix together
  without restriction.

Design choice worth calling out: tier scoring (assign_tier) is still a fixed
Python rule, computed inside save_signal, NOT left to the LLM to decide. That's
intentional - we want lead scoring to be consistent and auditable across runs,
even though the *research* step is agentic. Only the "does a real trigger
signal exist, and is there a named buyer" parts are left to the agent's
judgment; turning those two facts into a tier number is a fixed rule.

Note: an earlier version of this script also called People Data Labs (PDL) for
named-buyer lookup. That account is disabled, so it's been removed entirely -
buyer lookup now runs purely on the CSV's own contact columns (if present) or
the agent's own search_web calls, both free.

Requires these environment variables to already be set in your terminal:
  GOOGLE_API_KEY (or GEMINI_API_KEY - either name works, ADK wants GOOGLE_API_KEY)
  SERPAPI_API_KEY          from serpapi.com - free tier, no Gemini billing needed
  SUPABASE_URL             e.g. https://xxxxx.supabase.co
  SUPABASE_SERVICE_KEY     the "secret" key (server-side only)

Install dependencies first:
  pip install google-adk requests

Usage:
  python agent_pipeline.py path/to/apollo_export.csv --limit 3
"""

import os
import sys
import csv
import time
import asyncio
import argparse
import requests

from google.adk import Agent, Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# ADK's Gemini backend looks for GOOGLE_API_KEY specifically. Accept
# GEMINI_API_KEY too since that's the name used elsewhere in this project.
if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

SERPAPI_API_KEY = os.environ.get("SERPAPI_API_KEY")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")


def _require_env_vars():
    """Only called for actual pipeline runs - --show-columns doesn't need
    any of these since it's just a local CSV parsing check."""
    for name, val in [
        ("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY")),
        ("SERPAPI_API_KEY", SERPAPI_API_KEY),
        ("SUPABASE_URL", SUPABASE_URL),
        ("SUPABASE_SERVICE_KEY", SUPABASE_SERVICE_KEY),
    ]:
        if not val:
            sys.exit(f"Missing environment variable: {name}. Set it in this terminal before running.")


SUPABASE_HEADERS = {
    "apikey": SUPABASE_SERVICE_KEY or "",
    "Authorization": f"Bearer {SUPABASE_SERVICE_KEY or ''}",
    "Content-Type": "application/json",
    "Prefer": "resolution=merge-duplicates,return=representation",
}

# ---------------------------------------------------------------------------
# Step 1: Apollo CSV read - unchanged from pipeline.py, already verified
# against your three real exported files (Company Name, Website, Industry,
# # Employees, Company City/State/Country, Keywords all resolve correctly).
# ---------------------------------------------------------------------------
COLUMN_CANDIDATES = {
    "name": ["Company Name", "Company", "Account Name", "Organization Name"],
    "website": ["Website", "Company Website", "Company Website Url", "Website Url"],
    "industry": ["Industry", "Company Industry"],
    "employee_count": ["# Employees", "Employees", "Company Employee Count", "Employee Count"],
    "city": ["Company City", "City"],
    "state": ["Company State", "State"],
    "country": ["Company Country", "Country"],
    "keywords": ["Keywords", "Company Keywords"],
    # Only present if you exported a People list instead of an Accounts list -
    # if present, we hand these straight to the agent so it doesn't need to
    # search for a buyer at all.
    "buyer_name": ["First Name", "Full Name"],
    "buyer_last_name": ["Last Name"],
    "buyer_title": ["Title", "Job Title"],
    "buyer_linkedin_url": ["Person Linkedin Url", "Linkedin Url"],
}


def _resolve_columns(fieldnames):
    fieldnames_set = set(fieldnames)
    return {
        internal_name: next((c for c in candidates if c in fieldnames_set), None)
        for internal_name, candidates in COLUMN_CANDIDATES.items()
    }


def read_companies_from_csv(csv_path, employee_min=None, employee_max=None, limit=None):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = _resolve_columns(reader.fieldnames or [])

        if not columns["name"] or not columns["website"]:
            sys.exit(
                "Could not find company name / website columns in this CSV.\n"
                f"Headers found: {reader.fieldnames}"
            )

        companies = []
        for row in reader:
            name = (row.get(columns["name"]) or "").strip()
            website = (row.get(columns["website"]) or "").strip()
            if not name or not website:
                continue

            employee_count = None
            if columns["employee_count"]:
                raw = (row.get(columns["employee_count"]) or "").replace(",", "").strip()
                if raw.isdigit():
                    employee_count = int(raw)

            if employee_min is not None and employee_count is not None and employee_count < employee_min:
                continue
            if employee_max is not None and employee_count is not None and employee_count > employee_max:
                continue

            buyer_from_csv = None
            if columns["buyer_name"] and columns["buyer_title"]:
                first = (row.get(columns["buyer_name"]) or "").strip()
                last = (row.get(columns["buyer_last_name"]) or "").strip() if columns["buyer_last_name"] else ""
                title = (row.get(columns["buyer_title"]) or "").strip()
                full_name = (first + " " + last).strip() or first
                if full_name and title:
                    buyer_from_csv = {
                        "name": full_name,
                        "title": title,
                        "linkedin_url": (row.get(columns["buyer_linkedin_url"]) or "").strip() or None
                        if columns["buyer_linkedin_url"] else None,
                    }

            companies.append({
                "name": name,
                "website": website,
                "industry": (row.get(columns["industry"]) or "").strip() or None if columns["industry"] else None,
                "employee_count": employee_count,
                "city": (row.get(columns["city"]) or "").strip() or None if columns["city"] else None,
                "state": (row.get(columns["state"]) or "").strip() or None if columns["state"] else None,
                "country": (row.get(columns["country"]) or "").strip() or None if columns["country"] else None,
                "keywords": (row.get(columns["keywords"]) or "").strip() or None if columns["keywords"] else None,
                "buyer_from_csv": buyer_from_csv,
            })

            if limit is not None and len(companies) >= limit:
                break

        return companies


# ---------------------------------------------------------------------------
# Step 2: Tools available to the agent
# ---------------------------------------------------------------------------
def search_web(query: str) -> str:
    """Search the live web for a query and get back the top results. Use this
    to research a company's recent news, leadership, or public statements.

    This calls SerpApi's Google Search API, which returns titles, links, and
    short text snippets for the top results - it does NOT fetch full article
    pages. Only quote text that literally appears in a result's snippet below;
    do not invent or assume additional detail from a page you haven't seen.

    Args:
        query: the search query, e.g. "Acme Corp Chief IP Officer" or
            "Acme Corp AI licensing deal 2026"

    Returns:
        A text block listing the top results (title, link, snippet), or a
        short message if the search failed or found nothing.
    """
    if not SERPAPI_API_KEY:
        return "search_web is not configured (missing SERPAPI_API_KEY) - cannot search."

    try:
        resp = requests.get(
            "https://serpapi.com/search",
            params={"engine": "google", "q": query, "num": 5, "api_key": SERPAPI_API_KEY},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        return f"search_web failed: {e}"

    results = data.get("organic_results") or []
    if not results:
        return f"No search results found for: {query}"

    lines = [f"Search results for: {query}"]
    for r in results[:5]:
        title = r.get("title", "")
        link = r.get("link", "")
        snippet = r.get("snippet", "")
        lines.append(f"- {title}\n  {link}\n  \"{snippet}\"")
    return "\n".join(lines)


def assign_tier(signal_found: bool, buyer_found: bool):
    """Fixed business rule, not an LLM decision - kept deterministic on purpose."""
    if signal_found and buyer_found:
        return 1, "live trigger signal and a named buyer both present"
    if signal_found or buyer_found:
        return 2, "only one of trigger signal / named buyer present - nurture"
    return 3, "no trigger signal or named buyer yet - watch only"


def save_signal(
    domain: str,
    company_name: str,
    industry: str,
    employee_count: int,
    hq_country: str,
    signal_found: bool,
    signal_type: str,
    confidence: int,
    source_url: str,
    signal_date: str,
    quote: str,
    buyer_name: str,
    buyer_title: str,
    buyer_linkedin_url: str,
) -> dict:
    """Call this once you've finished researching a company, to save your
    findings. This is the only way results get written anywhere - if you
    don't call this, nothing is recorded for this company.

    The seven valid values for signal_type are exactly:
    ai_licensing_deal, litigation, new_hire, public_statement, funding_or_ma,
    industry_body, job_posting, or "none" if signal_found is false.

    Only set signal_found=true if you found a real, verifiable source with an
    actual quote - do not guess or invent a signal. Leave buyer_name/title/
    linkedin_url empty strings if no buyer was found or looked up.

    Args:
        domain: company website domain, e.g. "example.com"
        company_name: company name
        industry: company industry, or empty string if unknown
        employee_count: integer employee count, or 0 if unknown
        hq_country: company HQ country, or empty string if unknown
        signal_found: true if you found a real trigger signal
        signal_type: one of the seven valid types, or "none"
        confidence: your confidence 1-5 that this signal is real and relevant
        source_url: URL of the source you found, or empty string
        signal_date: ISO date string of the signal/news, or empty string
        quote: the exact verbatim supporting sentence you found, or empty string
        buyer_name: named buyer's full name, or empty string
        buyer_title: named buyer's job title, or empty string
        buyer_linkedin_url: named buyer's LinkedIn URL, or empty string

    Returns:
        dict confirming what was saved, including the assigned tier.
    """
    buyer_found = bool(buyer_name)
    tier, reason = assign_tier(signal_found, buyer_found)

    company_row = {
        "domain": domain,
        "name": company_name,
        "industry": industry or None,
        "employee_count": employee_count or None,
        "hq_country": hq_country or None,
        "tier": tier,
        "tier_reason": reason,
        "delivered": False,
        "buyer_name": buyer_name or None,
        "buyer_title": buyer_title or None,
        "buyer_linkedin_url": buyer_linkedin_url or None,
    }
    signal_row = {
        "company_domain": domain,
        "signal_found": signal_found,
        "type": signal_type,
        "confidence": confidence,
        "source_url": source_url or None,
        "date": signal_date or None,
        "quote": quote or None,
    }

    try:
        r1 = requests.post(f"{SUPABASE_URL}/rest/v1/companies", headers=SUPABASE_HEADERS, json=company_row, timeout=15)
        r1.raise_for_status()
        r2 = requests.post(f"{SUPABASE_URL}/rest/v1/signals", headers=SUPABASE_HEADERS, json=signal_row, timeout=15)
        r2.raise_for_status()
    except requests.RequestException as e:
        return {"saved": False, "error": str(e)}

    return {"saved": True, "tier": tier, "tier_reason": reason}


# ---------------------------------------------------------------------------
# Step 3: The agent itself
# ---------------------------------------------------------------------------
AGENT_INSTRUCTION = """You are the IP Signals research agent. For each company you're
given, your job is to decide - not follow a fixed script - whether it shows a
live trigger signal that IP Signals should act on, and whether a named buyer
exists there.

The seven valid trigger signal types are exactly these - do not invent others:
1. An AI licensing or content deal announced or rumoured.
2. IP or copyright litigation filed or joined.
3. A new Chief IP Officer, Head of Licensing, or brand-protection hire.
4. Public executive statements on AI and IP.
5. Funding rounds or M&A in IP-heavy or IP-tech businesses.
6. Industry body membership announcements related to AI/IP.
7. Job postings revealing IP or AI-governance build-out.

Use the search_web tool to research recent, real news about the company -
decide yourself what and how many times to search. search_web returns short
text snippets from real search results, not full articles - only report
signal_found=true if a result's snippet itself contains a real, verbatim quote
supporting a signal. If you find nothing, that's a valid outcome - do not guess
or invent a signal, and never quote text that isn't literally present in a
search_web result.

Named buyer lookup - try these in order, stop as soon as one works:
1. If the prompt already tells you a named contact is known from the CSV export,
   just use that - don't look any further.
2. Otherwise, use search_web yourself: search for the company's name combined
   with a likely title - for example, try the company name plus "VP Licensing",
   plus "Chief IP Officer", plus "General Counsel", and plus "Head of Licensing"
   as separate searches. Only use a name and title from this search if a result's
   snippet clearly and specifically names a real person currently in that role
   at this specific company - a title on a generic "leadership" or "about us"
   page counts, a vague mention or a person at a different company does not.
   If you're not confident, leave buyer fields empty rather than guessing - a
   wrong name is worse than no name.

Once you've done enough research to reach a conclusion, call save_signal exactly
once with your findings. That is the only way your work gets recorded."""


def build_agent():
    return Agent(
        name="ip_signals_agent",
        model="gemini-flash-latest",
        instruction=AGENT_INSTRUCTION,
        tools=[search_web, save_signal],
    )


async def run_agent_on_company(runner, session_service, app_name, company):
    session = await session_service.create_session(app_name=app_name, user_id="pipeline")
    domain = company["website"].replace("https://", "").replace("http://", "").strip("/").split("/")[0]
    location_bits = [b for b in [company.get("city"), company.get("state"), company.get("country")] if b]
    location = ", ".join(location_bits) if location_bits else "unknown"

    buyer_note = ""
    if company.get("buyer_from_csv"):
        b = company["buyer_from_csv"]
        buyer_note = (
            f"\nA named contact is already known from the export: {b['name']} - {b['title']}"
            f"{' (' + b['linkedin_url'] + ')' if b.get('linkedin_url') else ''}. "
            f"Pass this name/title/linkedin_url straight through to save_signal - "
            f"no need to search for a buyer for this one."
        )

    prompt = (
        f"Research this company:\n"
        f"Name: {company['name']}\n"
        f"Website/domain: {domain}\n"
        f"Industry: {company['industry'] or 'unknown'}\n"
        f"Employee count: {company['employee_count'] or 'unknown'}\n"
        f"HQ location: {location}\n"
        f"Apollo keywords on file: {company.get('keywords') or 'none'}\n"
        f"{buyer_note}\n\n"
        f"Research and then call save_signal with your findings for domain '{domain}'."
    )
    content = types.Content(role="user", parts=[types.Part(text=prompt)])

    final_text = None
    async for event in runner.run_async(user_id="pipeline", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = event.content.parts[0].text
    return final_text


async def run(csv_path, employee_min=None, employee_max=None, limit=None):
    companies = read_companies_from_csv(csv_path, employee_min=employee_min, employee_max=employee_max, limit=limit)
    print(f"Loaded {len(companies)} companies from {csv_path}\n")

    agent = build_agent()
    session_service = InMemorySessionService()
    app_name = "ip_signals"
    runner = Runner(agent=agent, app_name=app_name, session_service=session_service)

    for company in companies:
        print(f"--- {company['name']} ({company['website']}) ---")
        result_text = await run_agent_on_company(runner, session_service, app_name, company)
        print(f"  Agent's final response: {result_text}\n")
        time.sleep(1)  # be polite to the API between companies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IP Signals pipeline - Google ADK agent version")
    parser.add_argument("csv_path", help="Path to an Apollo-exported CSV (one buyer-world list)")
    parser.add_argument("--employee-min", type=int, default=None)
    parser.add_argument("--employee-max", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Cap number of companies processed (useful for a test run)")
    parser.add_argument("--show-columns", action="store_true", help="Print the CSV headers found and exit, for debugging column mapping")
    args = parser.parse_args()

    if args.show_columns:
        with open(args.csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            print("Headers found in CSV:")
            for h in reader.fieldnames or []:
                print(f"  - {h}")
            print("\nResolved mapping:")
            for internal, actual in _resolve_columns(reader.fieldnames or []).items():
                print(f"  {internal}: {actual!r}")
        sys.exit(0)

    _require_env_vars()
    asyncio.run(run(
        csv_path=args.csv_path,
        employee_min=args.employee_min,
        employee_max=args.employee_max,
        limit=args.limit,
    ))