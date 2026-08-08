"""
IP Signals - weekly identify pipeline (Google ADK agent version)

This replaces the old pipeline.py's fixed step-by-step script with an actual
agent: one Gemini-backed google.adk Agent that decides, per company, what to
research and when it has enough evidence to save a result. It is given three
tools and chooses how to use them:

  - search_web                  a plain Python function tool that calls
                                SerpApi's Google Search API - the agent
                                decides what to search for, for trigger-
                                signal research
  - find_buyer                  dedicated named-buyer discovery tool - runs a
                                fixed set of title-targeted, LinkedIn-biased,
                                and leadership-page searches in one call
                                (instead of the agent calling search_web
                                once per title), and flags names that
                                corroborate across more than one search
  - search_companies_database   discovery tool - queries a local offline
                                DuckDB database (companies.duckdb, ~17M
                                companies) by industry/employee size/country
                                to find NEW candidate companies, rather than
                                only researching companies from a manually
                                exported Apollo CSV
  - save_signal                 writes the final company + signal rows to
                                Supabase (the system of record), then also
                                best-effort upserts the company into HubSpot's
                                CRM if HUBSPOT_ACCESS_TOKEN is set - matched
                                by domain, using only standard Company
                                properties so no HubSpot setup is required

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
the dedicated find_buyer tool (title-targeted + LinkedIn-biased + leadership-
page search via SerpApi), both free.

Requires these environment variables to already be set in your terminal:
  GOOGLE_API_KEY (or GEMINI_API_KEY - either name works, ADK wants GOOGLE_API_KEY)
  SERPAPI_API_KEY          from serpapi.com - free tier, no Gemini billing needed
  SUPABASE_URL             e.g. https://xxxxx.supabase.co
  SUPABASE_SERVICE_KEY     the "secret" key (server-side only)

Optional (HubSpot sync - pipeline runs fine without this, just skips HubSpot):
  HUBSPOT_ACCESS_TOKEN     a HubSpot Private App token with
                           crm.objects.companies.write scope. Create one in
                           HubSpot under Settings -> Integrations -> Private Apps.

Optional (Apify fallback for find_buyer on small companies - pipeline runs
fine without this, just relies on SerpApi alone):
  APIFY_API_TOKEN          from apify.com, Settings -> Integrations -> API
                           tokens. Costs real Apify platform credits per
                           call, unlike SerpApi's free tier - only used for
                           companies under 200 employees, scraping their own
                           website and public Facebook page directly.

Optional (Groq fallback when Gemini's DAILY free-tier cap is hit - pipeline
runs fine without this, just raises once the daily cap is hit, same as
before):
  GROQ_API_KEY             free key from console.groq.com. Also needs
                           `pip install litellm` (not in the base install
                           line below, since most runs never touch this
                           path). Optional GROQ_FALLBACK_MODEL env var picks
                           the Groq model (defaults to
                           groq/llama-3.3-70b-versatile).

New CLI modes worth knowing about:
  python agent_pipeline.py --company "Acme Corp" --domain acme.com
      Research and save exactly one company, no CSV/discovery needed - the
      entry point for acting on a single lead you learned about some other
      way (e.g. alerts_poller.py uses this internally for each new alert).
  python agent_pipeline.py --rescan
      Re-check every company already saved in Supabase for new signals or
      buyer changes, instead of only ever researching each company once.
  See alerts_poller.py for the Google Alerts RSS polling companion script.

Install dependencies first:
  pip install google-adk requests duckdb

Usage:
  python agent_pipeline.py path/to/apollo_export.csv --limit 3

Lead delivery digest (task: close the loop on the "delivered" flag every
saved company row already carries but nothing previously read): pulls every
company with delivered=false, groups by tier with its signal evidence and
buyer contact, prints/optionally writes that digest, then marks those
companies delivered=true so re-runs only ever report genuinely new leads.
Pure Supabase read/write - no Gemini or SerpApi calls, so it's free to run
as often as you like and never touches the daily Gemini quota.
  python agent_pipeline.py --deliver
  python agent_pipeline.py --deliver --deliver-output digest.md
  python agent_pipeline.py --deliver --deliver-dry-run   # preview, don't mark delivered
"""

import os
import re
import sys
import csv
import time
import asyncio
import argparse
import datetime
import requests
import duckdb

from google.adk import Agent, Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


def _load_env_file(path):
    """Minimal, dependency-free .env loader. Deliberately not using the
    python-dotenv package here: PyPI has two different packages that both
    install a module literally named `dotenv` ("python-dotenv", which we
    want, and an older unrelated package just called "dotenv") - if the
    wrong one ends up installed it imports without error but silently does
    NOT set the environment variables, which is a confusing failure mode.
    This avoids that ambiguity entirely."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


# Load key=value pairs from a .env file sitting next to this script, so you
# don't have to manually set them in your terminal every time.
_load_env_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ADK's Gemini backend looks for GOOGLE_API_KEY specifically. Accept
# GEMINI_API_KEY too since that's the name used elsewhere in this project.
if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

SERPAPI_API_KEY = os.environ.get("SERPAPI_API_KEY")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")
# HubSpot sync is optional - if HUBSPOT_ACCESS_TOKEN isn't set, save_signal
# just skips it and still writes to Supabase as before. Needs a HubSpot
# Private App access token (Settings -> Integrations -> Private Apps in
# HubSpot) with the crm.objects.companies.write scope.
HUBSPOT_ACCESS_TOKEN = os.environ.get("HUBSPOT_ACCESS_TOKEN")
# Apify sync is also optional - if APIFY_API_TOKEN isn't set, find_buyer just
# skips the two Apify actors and relies on SerpApi results alone (unchanged
# behavior). Unlike SerpApi's free tier, Apify actor runs cost real platform
# credits per call, so this only ever runs for small companies (see
# SMALL_BUSINESS_EMPLOYEE_THRESHOLD) where SerpApi alone tends to come up
# empty - get a token from apify.com, Settings -> Integrations -> API tokens.
APIFY_API_TOKEN = os.environ.get("APIFY_API_TOKEN")
# Groq fallback is also optional - if GROQ_API_KEY isn't set, run_agent_on_company
# behaves exactly as before (retries Gemini, eventually raises if the daily
# cap is hit). If it IS set, hitting Gemini's DAILY free-tier cap (not the
# per-minute one - that's already handled by the existing retry-with-backoff)
# switches the rest of this run over to Groq instead of stalling until
# midnight Pacific. Groq's free tier is roughly 700x more generous (14,400
# requests/day on llama-3.1-8b-instant vs Gemini's 20/day) but is somewhat
# less reliable at multi-step tool-calling, which is why this is a fallback,
# not the default - get a free key from console.groq.com.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_FALLBACK_MODEL = os.environ.get("GROQ_FALLBACK_MODEL", "groq/llama-3.3-70b-versatile")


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

HUBSPOT_HEADERS = {
    "Authorization": f"Bearer {HUBSPOT_ACCESS_TOKEN or ''}",
    "Content-Type": "application/json",
}


def _push_to_hubspot(domain, company_name, industry, employee_count, hq_country, tier, tier_reason,
                      signal_found, signal_type, quote, source_url, buyer_name, buyer_title):
    """Upsert this company into HubSpot's CRM as a Company record, matched by
    domain. Deliberately uses only HubSpot's default/standard Company
    properties (domain, name, industry, numberofemployees, description) -
    NOT custom properties - so this works immediately without anyone having
    to pre-create custom fields in HubSpot first. The tier/signal details go
    into the standard "description" field so they're visible in the HubSpot
    UI with zero setup.

    Returns a dict describing what happened; never raises - a HubSpot failure
    should not take down the rest of save_signal (Supabase is still the
    system of record)."""
    if not HUBSPOT_ACCESS_TOKEN:
        return {"synced": False, "reason": "HUBSPOT_ACCESS_TOKEN not set - skipped"}
    if not domain:
        return {"synced": False, "reason": "no domain - skipped"}

    signal_summary = (
        f"[IP Signals] Tier {tier} - {tier_reason}. "
        f"Signal: {signal_type if signal_found else 'none found'}."
    )
    if quote:
        signal_summary += f' Quote: "{quote}"'
    if source_url:
        signal_summary += f" Source: {source_url}"
    if buyer_name:
        signal_summary += f" Buyer contact: {buyer_name}" + (f" ({buyer_title})" if buyer_title else "")

    properties = {
        "domain": domain,
        "name": company_name,
        "description": signal_summary,
    }
    if industry:
        properties["industry"] = industry
    if employee_count:
        properties["numberofemployees"] = str(employee_count)
    if hq_country:
        properties["country"] = hq_country

    try:
        search_resp = requests.post(
            "https://api.hubapi.com/crm/v3/objects/companies/search",
            headers=HUBSPOT_HEADERS,
            json={"filterGroups": [{"filters": [{"propertyName": "domain", "operator": "EQ", "value": domain}]}], "limit": 1},
            timeout=15,
        )
        search_resp.raise_for_status()
        existing = search_resp.json().get("results", [])

        if existing:
            hubspot_id = existing[0]["id"]
            resp = requests.patch(
                f"https://api.hubapi.com/crm/v3/objects/companies/{hubspot_id}",
                headers=HUBSPOT_HEADERS, json={"properties": properties}, timeout=15,
            )
        else:
            resp = requests.post(
                "https://api.hubapi.com/crm/v3/objects/companies",
                headers=HUBSPOT_HEADERS, json={"properties": properties}, timeout=15,
            )
        resp.raise_for_status()
        return {"synced": True, "hubspot_id": resp.json().get("id"), "updated": bool(existing)}
    except requests.RequestException as e:
        detail = e.response.text if getattr(e, "response", None) is not None else str(e)
        return {"synced": False, "error": detail}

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


# ---------------------------------------------------------------------------
# Named buyer discovery - a dedicated tool instead of the agent manually
# calling search_web once per job title. Two concrete wins from doing it
# this way:
#   1. Quota: each search_web call the agent makes costs a full extra LLM
#      turn (Gemini has to process the results and decide what's next). On
#      Gemini's free tier (20 requests/day), hunting one title at a time
#      across 6+ titles could burn most of a day's quota on ONE company's
#      buyer lookup alone. find_buyer runs all the searches directly via
#      requests, in one tool call - one LLM turn in, one summarized result
#      out, no matter how many titles get searched.
#   2. Corroboration: a name that turns up independently across more than
#      one search (different title query, or a LinkedIn-biased query) is a
#      much stronger signal than a single passing mention - this tool flags
#      those automatically so the agent doesn't have to hold that in its head.
# ---------------------------------------------------------------------------
BUYER_TITLES = [
    "Chief IP Officer",
    "VP Licensing",
    "General Counsel",
    "Head of AI Governance",
    "Head of Business Affairs",
    "Director of Brand Protection",
]

# Smaller/local businesses (trampoline parks, salons, apparel shops, etc.)
# essentially never have a "Chief IP Officer" or "VP Licensing" - those
# enterprise titles just return nothing for them. The real decision-maker at
# a small company is usually the owner or a generalist exec, so this is a
# separate, deliberately different title list - not a subset of BUYER_TITLES.
SMALL_BUSINESS_TITLES = [
    "Owner",
    "Founder",
    "Co-Founder",
    "President",
    "CEO",
    "General Manager",
]

SMALL_BUSINESS_EMPLOYEE_THRESHOLD = 200

# Two Apify actors used as a supplemental data source for small companies
# only, gated behind APIFY_API_TOKEN. Chosen deliberately over the LinkedIn/
# Instagram scrapers we looked at: these two scrape a company's own website
# and its own public Facebook page - not a platform that's actively suing
# scrapers over ToS violations the way LinkedIn currently is (LinkedIn v.
# Proxycurl, filed Jan 2025, is exactly this category of tool). Actor IDs are
# the numeric IDs from each actor's Apify Store page, not the owner/name
# slug, since that's what the run-sync API endpoint expects in the URL path.
APIFY_CONTACT_SCRAPER_ACTOR_ID = "2RxbxbuelHKumjdS6"  # dainty_screw/contact-info-scraper - scrapes a company's own website
APIFY_FACEBOOK_CONTACT_ACTOR_ID = "oJ48ceKNY7ueGPGL0"  # apify/facebook-page-contact-information - scrapes a public FB page


def _run_apify_actor(actor_id: str, run_input: dict, timeout: int = 90):
    """Runs an Apify Actor synchronously via run-sync-get-dataset-items and
    returns its output rows. Costs real Apify platform credits per call
    (unlike SerpApi's free tier) - only called where that's clearly worth
    it. Never raises - a scraper failure should not take down buyer lookup,
    which still has SerpApi results to fall back on either way."""
    if not APIFY_API_TOKEN:
        return []
    try:
        resp = requests.post(
            f"https://api.apify.com/v2/acts/{actor_id}/run-sync-get-dataset-items",
            params={"token": APIFY_API_TOKEN},
            json=run_input,
            timeout=timeout,
        )
        resp.raise_for_status()
        items = resp.json()
        return items if isinstance(items, list) else []
    except requests.RequestException as e:
        return [{"_apify_error": str(e)}]


def _summarize_apify_items(items, max_items=5):
    """Turns whatever an Apify actor's dataset rows contain into readable
    lines, without hardcoding exact field names - different actors (and
    different actor versions) name their output fields slightly differently,
    so this just surfaces whatever scalar fields came back rather than
    silently dropping real data because a guessed key name didn't match."""
    lines = []
    for item in items[:max_items]:
        if not isinstance(item, dict):
            continue
        if item.get("_apify_error"):
            lines.append(f"  [Apify actor call failed: {item['_apify_error']}]")
            continue
        parts = [
            f"{k}: {v}" for k, v in item.items()
            if v not in (None, "", [], {}) and not isinstance(v, (dict, list)) and not k.startswith("_")
        ]
        if parts:
            lines.append("  - " + ", ".join(parts))
    return lines


def find_buyer(company_name: str, domain: str, employee_count: int = 0) -> str:
    """Search for a named buyer contact at this company, across several
    likely job titles plus a LinkedIn-biased search and a company
    leadership-page search - all in one call. Use this INSTEAD of calling
    search_web repeatedly to hunt for a buyer; call it once per company.

    You still make the final judgment on the results: only accept a name if
    a result's snippet clearly and specifically names a real person
    currently in that role at THIS company - a title on a generic
    "leadership"/"about us" page counts, a vague mention or a person at a
    different company does not. Names flagged below as appearing in more
    than one independent search are stronger candidates, but still check the
    actual snippet context before trusting one - if you're not confident,
    leave buyer fields empty rather than guessing. A wrong name is worse
    than no name.

    Args:
        company_name: the company's name, e.g. "Acme Corp"
        domain: the company's website domain, e.g. "acme.com" - empty string
            if unknown. Used to bias the leadership-page/about-page search.
        employee_count: the company's employee count if you know it, else 0.
            Below 200 employees, this searches Owner/Founder/President/CEO/
            General Manager instead of enterprise titles like "Chief IP
            Officer" or "VP Licensing" - those titles essentially never exist
            at a small or local business, so searching for them just wastes
            the call. Pass whatever employee count you already have for this
            company; if you don't know it, leave it as 0 and this defaults to
            the enterprise title list.

    Returns:
        A text block with results grouped by search query, plus a summary of
        any names that appeared in more than one independent search.
    """
    if not SERPAPI_API_KEY:
        return "find_buyer is not configured (missing SERPAPI_API_KEY) - cannot search."

    is_small = 0 < employee_count < SMALL_BUSINESS_EMPLOYEE_THRESHOLD
    titles = SMALL_BUSINESS_TITLES if is_small else BUYER_TITLES

    queries = [f'"{company_name}" {title}' for title in titles]
    queries.append(f'site:linkedin.com/in "{company_name}"')
    if is_small:
        # Small/local businesses rarely have a dedicated "leadership" page,
        # but often name the owner on an About/Team page, or on their
        # Facebook/Instagram bio - neither of which enterprise companies
        # reliably use for this, so this branch is deliberately different
        # from the enterprise query below, not just a broader version of it.
        queries.append(
            f'"{company_name}" owner OR founder about OR team site:{domain}' if domain
            else f'"{company_name}" owner OR founder about OR team'
        )
        queries.append(f'"{company_name}" owner OR founder site:facebook.com OR site:instagram.com')
    else:
        queries.append(
            f'"{company_name}" leadership team OR executives site:{domain}' if domain
            else f'"{company_name}" leadership team OR executives'
        )

    all_lines = []
    name_mentions = {}  # candidate name -> set of queries it independently appeared in
    facebook_pages = []  # facebook.com page links spotted in results, for the Apify fallback below

    for query in queries:
        try:
            resp = requests.get(
                "https://serpapi.com/search",
                params={"engine": "google", "q": query, "num": 3, "api_key": SERPAPI_API_KEY},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            all_lines.append(f"[Search failed for: {query} - {e}]")
            continue

        results = data.get("organic_results") or []
        if not results:
            all_lines.append(f"No results for: {query}")
            continue

        all_lines.append(f"Results for: {query}")
        for r in results[:3]:
            title = r.get("title", "")
            link = r.get("link", "")
            snippet = r.get("snippet", "")
            all_lines.append(f"  - {title}\n    {link}\n    \"{snippet}\"")
            if "facebook.com/" in link and link not in facebook_pages:
                facebook_pages.append(link)
            # Crude corroboration heuristic: pull out capitalized two-word
            # sequences (rough proxy for "First Last" names) and track which
            # distinct queries each one showed up under. Not perfect - just a
            # hint for the agent, which still reads the actual snippets.
            for m in re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", f"{title} {snippet}"):
                name_mentions.setdefault(m, set()).add(query)

    corroborated = sorted({
        name for name, qs in name_mentions.items()
        if len(qs) >= 2 and name.lower() != company_name.lower()
    })
    if corroborated:
        all_lines.append(
            "\nNames appearing in more than one independent search (stronger candidates, "
            "but still verify context): " + ", ".join(corroborated)
        )

    # Small companies only, and only if APIFY_API_TOKEN is configured: SerpApi
    # only ever returns short indexed snippets, so if the company's own
    # website or Facebook page actually lists an owner's name/email/phone
    # further down the page than Google indexed, SerpApi alone would miss
    # it. These two Apify actors scrape those pages directly instead of
    # relying on what Google chose to index.
    if is_small and APIFY_API_TOKEN:
        if domain:
            contact_items = _run_apify_actor(
                APIFY_CONTACT_SCRAPER_ACTOR_ID,
                {"startUrls": [{"url": f"https://{domain}"}], "maxRequests": 8, "maxDepth": 1},
            )
            summary = _summarize_apify_items(contact_items)
            if summary:
                all_lines.append(f"\nApify Contact Info Scraper results for {domain} (direct site scrape):")
                all_lines.extend(summary)

        if facebook_pages:
            fb_items = _run_apify_actor(APIFY_FACEBOOK_CONTACT_ACTOR_ID, {"pages": facebook_pages[:2]})
            summary = _summarize_apify_items(fb_items)
            if summary:
                all_lines.append(f"\nApify Facebook Page Contact Info Scraper results for {', '.join(facebook_pages[:2])}:")
                all_lines.extend(summary)

    return "\n".join(all_lines)


# ---------------------------------------------------------------------------
# Company discovery tool (task #28) - queries a local offline DuckDB database
# of ~17M companies (BigPicture's LinkedIn-derived firmographic dataset,
# ingested by ingest_companies_duckdb.py) so the agent can find NEW candidate
# companies on its own, instead of being limited to whatever was manually
# exported into an Apollo CSV. Defaults to sitting next to this script, but
# it's a 1.47GB file with no reason to live inside a OneDrive-synced folder
# (it's not source code, and it's already backed up separately as a GitHub
# Release asset) - set COMPANIES_DB_PATH in .env to point somewhere else,
# e.g. a plain non-synced folder, if you'd rather keep it out of OneDrive.
# ---------------------------------------------------------------------------
COMPANIES_DB_PATH = os.environ.get("COMPANIES_DB_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "companies.duckdb"
)

_companies_db_con = None


def _get_companies_db():
    global _companies_db_con
    if _companies_db_con is None:
        if not os.path.exists(COMPANIES_DB_PATH):
            return None
        _companies_db_con = duckdb.connect(COMPANIES_DB_PATH, read_only=True)
    return _companies_db_con


def _query_companies_db(industry_keywords, employee_min, employee_max, country, limit=25, require_website=False):
    """Shared query logic behind search_companies_database (the agent-facing
    tool) and discover_candidates (the Python-controlled discovery->research
    loop below). Returns a list of dicts, or None if the DB isn't available.
    """
    con = _get_companies_db()
    if con is None:
        return None

    clauses = []
    params = []

    if industry_keywords:
        keywords = [k.strip().lower() for k in industry_keywords.split(",") if k.strip()]
        if keywords:
            or_clauses = []
            for kw in keywords:
                or_clauses.append("industry LIKE ?")
                params.append(f"%{kw}%")
            clauses.append("(" + " OR ".join(or_clauses) + ")")

    if employee_min:
        clauses.append("(employee_max >= ? OR employee_max IS NULL)")
        params.append(employee_min)
    if employee_max:
        clauses.append("employee_min <= ?")
        params.append(employee_max)
    if country:
        clauses.append("country_code = ?")
        params.append(country.strip().upper())
    if require_website:
        clauses.append("website IS NOT NULL AND website != ''")

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    query = f"""
        SELECT name, website, industry, employee_min, employee_max, country_code
        FROM companies
        {where_sql}
        LIMIT {int(limit)}
    """
    rows = con.execute(query, params).fetchall()
    return [
        {
            "name": name,
            "website": website,
            "industry": industry,
            "employee_min": emin,
            "employee_max": emax,
            "country_code": cc,
        }
        for name, website, industry, emin, emax, cc in rows
    ]


def search_companies_database(industry_keywords: str, employee_min: int, employee_max: int, country: str) -> str:
    """Search a local offline database of ~17M companies to DISCOVER new
    candidate companies to research - use this when you need to find companies
    matching certain firmographics, as opposed to search_web, which researches
    a company you already have in hand.

    This is a firmographic filter only (industry text, employee size range,
    country) - it tells you nothing about IP/AI trigger signals. After getting
    candidates back from this tool, still use search_web on each one to check
    for an actual signal before calling save_signal.

    Args:
        industry_keywords: free-text keywords to match against each company's
            industry field, e.g. "media" or "software". Case-insensitive
            substring match. Comma-separate multiple keywords to match ANY of
            them, e.g. "media,entertainment,broadcasting". Pass empty string
            for no industry filter.
        employee_min: minimum employee count to include, or 0 for no minimum.
        employee_max: maximum employee count to include, or 0 for no maximum.
        country: two-letter country code to filter to, e.g. "US". Pass empty
            string for no country filter.

    Returns:
        A text block listing up to 25 matching companies (name, website,
        industry, employee range, country), or a message if none matched or
        the database isn't available.
    """
    try:
        rows = _query_companies_db(industry_keywords, employee_min, employee_max, country, limit=25)
    except Exception as e:
        return f"search_companies_database query failed: {e}"

    if rows is None:
        return (
            "search_companies_database is not available - companies.duckdb "
            "was not found next to agent_pipeline.py."
        )
    if not rows:
        return "No companies matched those criteria."

    lines = [f"Found {len(rows)} matching companies (showing up to 25):"]
    for r in rows:
        size = f"{r['employee_min'] if r['employee_min'] is not None else '?'}-{r['employee_max'] if r['employee_max'] is not None else '?'}"
        lines.append(
            f"- {r['name']} | {r['website']} | {r['industry'] or 'unknown industry'} | "
            f"employees: {size} | {r['country_code'] or 'unknown country'}"
        )
    return "\n".join(lines)


def discover_candidates(industry_keywords, employee_min, employee_max, country, limit=5):
    """Python-side (non-agent) discovery query, used by the discover->research
    pipeline (run_discover_and_research) to get a deterministic candidate list
    before handing each one to the agent for research - same pattern as the
    CSV path, where Python controls the loop and the agent judges one company
    at a time. Only returns candidates that have a website, since save_signal
    needs a domain to write a row.

    Returns a list of company dicts shaped like read_companies_from_csv's
    output, so they can go straight into run_agent_on_company.
    """
    rows = _query_companies_db(industry_keywords, employee_min, employee_max, country, limit=limit, require_website=True)
    if not rows:
        return []

    companies = []
    for r in rows:
        emin, emax = r["employee_min"], r["employee_max"]
        employee_count = emin if emin is not None else emax
        companies.append({
            "name": r["name"],
            "website": r["website"],
            "industry": r["industry"],
            "employee_count": employee_count,
            "city": None,
            "state": None,
            "country": r["country_code"],
            "keywords": None,
            "buyer_from_csv": None,
        })
    return companies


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

    # Supabase is the system of record - it's already saved at this point.
    # HubSpot sync is best-effort on top of that: if it's not configured or
    # fails, we still report the Supabase save as successful.
    hubspot_result = _push_to_hubspot(
        domain=domain, company_name=company_name, industry=industry,
        employee_count=employee_count, hq_country=hq_country, tier=tier, tier_reason=reason,
        signal_found=signal_found, signal_type=signal_type, quote=quote, source_url=source_url,
        buyer_name=buyer_name, buyer_title=buyer_title,
    )

    return {"saved": True, "tier": tier, "tier_reason": reason, "hubspot": hubspot_result}


# ---------------------------------------------------------------------------
# Step 2.5: Lead delivery/digest - save_signal writes a "delivered": False
# flag on every company row, but nothing read or acted on it until now. This
# closes that loop: pull companies not yet delivered, group by tier, pull
# their matching signal rows, format a plain-text digest, print/optionally
# write it to a file, then mark those companies delivered=true so the next
# run only reports genuinely new leads. Pure Supabase read/write - no
# Gemini or SerpApi calls, so it doesn't touch the daily Gemini quota and can
# be run as often as you like.
# ---------------------------------------------------------------------------
TIER_LABELS = {
    1: "Tier 1 - signal + named buyer (act now)",
    2: "Tier 2 - signal or buyer, not both (nurture)",
    3: "Tier 3 - no signal or buyer yet (watch only)",
}


def _fetch_undelivered_companies():
    """All companies rows with delivered = false, tier 1 first."""
    resp = requests.get(
        f"{SUPABASE_URL}/rest/v1/companies",
        headers=SUPABASE_HEADERS,
        params={"delivered": "eq.false", "order": "tier.asc,name.asc"},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def _fetch_signals_for_domains(domains):
    """Signals don't come back embedded in the companies query above (that
    needs a configured PostgREST foreign-key embed we can't assume exists),
    so fetch them separately in one batched request and merge in Python."""
    if not domains:
        return {}
    resp = requests.get(
        f"{SUPABASE_URL}/rest/v1/signals",
        headers=SUPABASE_HEADERS,
        params={"company_domain": f"in.({','.join(domains)})"},
        timeout=15,
    )
    resp.raise_for_status()
    by_domain = {}
    for row in resp.json():
        by_domain.setdefault(row["company_domain"], []).append(row)
    return by_domain


def _mark_delivered(domains):
    """One batched PATCH covering every domain in this digest, not one
    request per company."""
    if not domains:
        return
    resp = requests.patch(
        f"{SUPABASE_URL}/rest/v1/companies",
        headers=SUPABASE_HEADERS,
        params={"domain": f"in.({','.join(domains)})"},
        json={"delivered": True},
        timeout=15,
    )
    resp.raise_for_status()


def build_digest(companies):
    """Turn a list of company rows (from _fetch_undelivered_companies) into a
    plain-text/Markdown digest, grouped by tier, with each company's signal
    evidence and buyer contact pulled in underneath it."""
    domains = [c["domain"] for c in companies if c.get("domain")]
    signals_by_domain = _fetch_signals_for_domains(domains)

    by_tier = {1: [], 2: [], 3: []}
    for c in companies:
        by_tier.setdefault(c.get("tier") or 3, []).append(c)

    today = datetime.date.today().isoformat()
    lines = [f"IP Signals Lead Digest - {today}", ""]
    total = len(companies)
    lines.append(f"{total} new lead(s) since the last digest." if total else "No new leads since the last digest.")
    lines.append("")

    for tier in (1, 2, 3):
        rows = by_tier.get(tier, [])
        if not rows:
            continue
        lines.append(f"== {TIER_LABELS[tier]} ({len(rows)}) ==")
        for c in rows:
            lines.append(f"- {c.get('name') or c['domain']} ({c['domain']}) - {c.get('industry') or 'industry unknown'}")
            if c.get("buyer_name"):
                title_bit = f", {c['buyer_title']}" if c.get("buyer_title") else ""
                lines.append(f"    buyer: {c['buyer_name']}{title_bit}")
            for s in signals_by_domain.get(c["domain"], []):
                if not s.get("signal_found"):
                    continue
                quote_bit = f' - "{s["quote"]}"' if s.get("quote") else ""
                source_bit = f" ({s['source_url']})" if s.get("source_url") else ""
                lines.append(f"    signal ({s.get('type')}){quote_bit}{source_bit}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_deliver(output_path=None, dry_run=False):
    """Entry point for --deliver. Fetches undelivered leads, prints (and
    optionally writes) the digest, then marks those companies delivered=true
    unless --deliver-dry-run was passed."""
    companies = _fetch_undelivered_companies()
    if not companies:
        print("No new leads to deliver.")
        return

    digest = build_digest(companies)
    print(digest)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(digest)
        print(f"Digest written to {output_path}")

    if dry_run:
        print("--deliver-dry-run set - companies NOT marked as delivered.")
        return

    domains = [c["domain"] for c in companies if c.get("domain")]
    _mark_delivered(domains)
    print(f"Marked {len(domains)} companies as delivered.")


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
2. Otherwise, call find_buyer(company_name, domain, employee_count) exactly
   once - always pass the employee_count you already have for this company
   (0 if genuinely unknown). Below 200 employees it automatically searches
   small-business-appropriate titles (Owner, Founder, Co-Founder, President,
   CEO, General Manager) plus About/Team pages and Facebook/Instagram bios,
   instead of enterprise titles like Chief IP Officer or VP Licensing that
   essentially never exist at a small or local business - so always pass the
   real employee_count rather than leaving it at 0, or you'll get enterprise-
   only results for a company that's actually small. At 200+ employees it
   searches the enterprise titles (Chief IP Officer, VP Licensing, General
   Counsel, Head of AI Governance, Head of Business Affairs, Director of
   Brand Protection) plus a LinkedIn-biased search and a leadership-page
   search - all in a single call either way. Do NOT call search_web
   repeatedly to hunt for a buyer yourself, that wastes requests find_buyer
   already covers. Only use a name and title from
   its results if a result's snippet clearly and specifically names a real
   person currently in that role at this specific company - a title on a
   generic "leadership" or "about us" page counts, a vague mention or a person
   at a different company does not. Names find_buyer flags as appearing in more
   than one independent search are stronger candidates, but still check the
   actual snippet context before trusting one. If you're not confident, leave
   buyer fields empty rather than guessing - a wrong name is worse than no name.

Once you've done enough research to reach a conclusion, call save_signal exactly
once with your findings. That is the only way your work gets recorded.

Discovering new companies (search_companies_database): normally you're handed one
company at a time from an Apollo export and go straight to researching it - in
that case you do NOT need search_companies_database at all. Only use
search_companies_database when you're explicitly asked to find NEW candidate
companies (e.g. "find media companies in the US with 200-1000 employees") rather
than being given a specific company to research. It searches a local offline
database of ~17M companies by industry keywords, employee size range, and
country, and returns firmographic matches only - it tells you nothing about IP/AI
trigger signals. After getting candidates back from it, still run search_web on
each candidate to check for an actual signal (and, if relevant, a named buyer)
before calling save_signal for it."""


def build_agent():
    return Agent(
        name="ip_signals_agent",
        model="gemini-flash-latest",
        instruction=AGENT_INSTRUCTION,
        tools=[search_web, find_buyer, search_companies_database, save_signal],
    )


def build_groq_agent():
    """Fallback agent used only when Gemini's DAILY free-tier cap is hit and
    GROQ_API_KEY is set - see the GROQ_API_KEY comment above for why this is
    a fallback and not the default. Needs `pip install litellm`, which isn't
    in this file's base requirements since most runs never touch this path."""
    try:
        from google.adk.models.lite_llm import LiteLlm
    except ImportError:
        raise RuntimeError(
            "GROQ_API_KEY is set but the litellm package (needed for ADK's "
            "LiteLlm model wrapper to talk to Groq) isn't installed. "
            "Run: pip install litellm"
        )
    return Agent(
        name="ip_signals_agent_groq_fallback",
        model=LiteLlm(model=GROQ_FALLBACK_MODEL),
        instruction=AGENT_INSTRUCTION,
        tools=[search_web, find_buyer, search_companies_database, save_signal],
    )


# Sticky within this process: once Gemini's DAILY cap is confirmed hit, every
# later call in this same run skips straight to Groq instead of wasting an
# attempt (and the wait for its retry delay) re-discovering the same daily
# cap on the next company. Deliberately a plain module-level flag, not
# per-company state - the daily cap is global to the API key, not per company.
_daily_quota_exhausted = False


def _extract_retry_delay_seconds(exc, default=30.0):
    """Gemini's 429 responses include a RetryInfo block telling you exactly
    how long to wait - use it when present instead of guessing."""
    try:
        details = getattr(exc, "details", None)
        error = details.get("error", details) if isinstance(details, dict) else {}
        for d in error.get("details", []) if isinstance(error, dict) else []:
            if str(d.get("@type", "")).endswith("RetryInfo"):
                delay = str(d.get("retryDelay", ""))
                if delay.endswith("s"):
                    return float(delay[:-1])
    except Exception:
        pass
    return default


def _is_daily_quota_error(exc):
    """Distinguishes Gemini's per-DAY free-tier cap (GenerateRequestsPerDay...,
    resets at midnight Pacific, NOT fixable by waiting a bit) from the
    per-MINUTE cap (fixable by a short wait - already handled by the retry
    loop below without needing this function). Checks Google's QuotaFailure
    detail for a per-day quota id first, since that's an exact answer; falls
    back to "the suggested retry delay is implausibly long for a per-minute
    cap" as a heuristic if that detail isn't present."""
    try:
        details = getattr(exc, "details", None)
        error = details.get("error", details) if isinstance(details, dict) else {}
        for d in error.get("details", []) if isinstance(error, dict) else []:
            if str(d.get("@type", "")).endswith("QuotaFailure"):
                for v in d.get("violations", []):
                    quota_id = str(v.get("quotaId", "")) + str(v.get("quotaMetric", ""))
                    if "PerDay" in quota_id:
                        return True
    except Exception:
        pass
    return _extract_retry_delay_seconds(exc, default=0) > 300


async def run_agent_on_company(runner, session_service, app_name, company, max_retries=5):
    global _daily_quota_exhausted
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

    active_runner = runner
    groq_runner = None  # built lazily, only if we actually need it

    def _get_groq_runner():
        nonlocal groq_runner
        if groq_runner is None:
            groq_runner = Runner(agent=build_groq_agent(), app_name=app_name, session_service=session_service)
        return groq_runner

    if _daily_quota_exhausted and GROQ_API_KEY:
        print("  Gemini's daily cap was already hit earlier this run - using Groq for this company")
        active_runner = _get_groq_runner()

    # Gemini's free tier is capped at 5 requests/minute, and a single company
    # can take several LLM round-trips (once per tool call), so 429
    # RESOURCE_EXHAUSTED is expected, not exceptional - retry with backoff
    # instead of crashing the whole pipeline over one company. Each retry
    # starts a fresh session rather than resuming the failed one, since a
    # partially-completed turn can't be safely resumed - the small risk is a
    # duplicate signals row for that one company if a tool call had already
    # landed before the quota error hit; save_signal's Supabase upsert
    # already de-duplicates the companies row via merge-duplicates.
    for attempt in range(max_retries + 1):
        session = await session_service.create_session(app_name=app_name, user_id="pipeline")
        try:
            final_text = None
            async for event in active_runner.run_async(user_id="pipeline", session_id=session.id, new_message=content):
                if event.is_final_response() and event.content and event.content.parts:
                    final_text = event.content.parts[0].text
            return final_text
        except Exception as e:
            is_quota_error = getattr(e, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e)
            if not is_quota_error:
                raise
            if _is_daily_quota_error(e) and GROQ_API_KEY:
                # Not a rate limit that fixes itself with a short wait - this
                # is the unfixable-by-waiting daily cap, so switch model
                # instead of sleeping. Marked sticky globally (see the
                # `global` declaration at the top of this function) so the
                # next company in this same run doesn't re-discover the cap.
                if not _daily_quota_exhausted:
                    print("  Gemini's daily free-tier cap hit - switching to Groq (GROQ_API_KEY is set) for the rest of this run...")
                    _daily_quota_exhausted = True
                active_runner = _get_groq_runner()
                continue  # retry right away on Groq - no wait needed, this isn't a rate limit
            if attempt == max_retries:
                raise
            delay = _extract_retry_delay_seconds(e) + 3  # small buffer on top of Google's suggested delay
            print(f"  Gemini free-tier rate limit hit (attempt {attempt + 1}/{max_retries}) - waiting {delay:.0f}s...")
            time.sleep(delay)


async def run_discover(industry, employee_min, employee_max, country):
    """Standalone test path for the search_companies_database tool (task #28).
    Unlike run_agent_on_company, this deliberately tells the agent to stop
    after listing candidates - it does NOT go on to search_web/save_signal
    for each one, so this is safe/cheap to run repeatedly just to confirm the
    discovery tool itself is wired up and being called correctly."""
    agent = build_agent()
    session_service = InMemorySessionService()
    app_name = "ip_signals"
    runner = Runner(agent=agent, app_name=app_name, session_service=session_service)
    session = await session_service.create_session(app_name=app_name, user_id="pipeline")

    prompt = (
        f"Use search_companies_database to find candidate companies matching:\n"
        f"Industry keywords: {industry or 'none'}\n"
        f"Employee count range: {employee_min or 'no min'} to {employee_max or 'no max'}\n"
        f"Country: {country or 'none'}\n\n"
        f"Call search_companies_database exactly once with these filters, then just "
        f"list the candidates it returns in your final response. Do NOT call search_web "
        f"or save_signal for any of them - this is only a discovery test, not full research."
    )
    content = types.Content(role="user", parts=[types.Part(text=prompt)])

    final_text = None
    async for event in runner.run_async(user_id="pipeline", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = event.content.parts[0].text
    return final_text


async def run_discover_and_research(industry, employee_min, employee_max, country, limit=5):
    """Full discovery -> research -> save pipeline (task #28's actual goal):
    query companies.duckdb directly in Python for candidates matching the
    given firmographics, then run the SAME per-company agent flow used for
    CSV rows (run_agent_on_company) on each one - so each candidate still
    gets a real search_web-backed judgment call and a save_signal write,
    identical in every way to a company that came from an Apollo export.
    """
    candidates = discover_candidates(industry, employee_min, employee_max, country, limit=limit)
    print(f"Discovered {len(candidates)} candidate companies matching the filters\n")
    if not candidates:
        return

    agent = build_agent()
    session_service = InMemorySessionService()
    app_name = "ip_signals"
    runner = Runner(agent=agent, app_name=app_name, session_service=session_service)

    for company in candidates:
        print(f"--- {company['name']} ({company['website']}) ---")
        result_text = await run_agent_on_company(runner, session_service, app_name, company)
        print(f"  Agent's final response: {result_text}\n")
        time.sleep(12)  # space out companies - Gemini free tier is 5 requests/minute


async def run_single_company(name, domain, industry="", employee_count=0, city="", state="", country="", keywords=""):
    """Research and save exactly ONE company, built straight from CLI args -
    not a CSV row, not a discovery/Supabase source. This is the entry point
    for acting on one specific lead right after you've learned about it some
    other way (e.g. you just saw a Google Alert mention this company) -
    bypasses the CSV/discover/rescan loops entirely so you're not paying for
    or waiting on a full pipeline run just to touch one company."""
    company = {
        "name": name,
        "website": f"https://{domain}",
        "industry": industry or None,
        "employee_count": employee_count or None,
        "city": city or None,
        "state": state or None,
        "country": country or None,
        "keywords": keywords or None,
    }
    agent = build_agent()
    session_service = InMemorySessionService()
    app_name = "ip_signals"
    runner = Runner(agent=agent, app_name=app_name, session_service=session_service)

    print(f"--- {company['name']} ({domain}) ---")
    result_text = await run_agent_on_company(runner, session_service, app_name, company)
    print(f"  Agent's final response: {result_text}\n")
    return result_text


def _fetch_all_companies(limit=None):
    """Every row currently in the companies table, oldest tier concerns
    first isn't applied here on purpose - --rescan re-checks everyone,
    including Tier 1s, since a signal can go stale or a named buyer can
    leave, not just the companies still missing something."""
    params = {"select": "*", "order": "name.asc"}
    if limit:
        params["limit"] = str(limit)
    resp = requests.get(f"{SUPABASE_URL}/rest/v1/companies", headers=SUPABASE_HEADERS, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def _company_row_to_dict(row):
    """Supabase's companies row shape (domain, name, industry,
    employee_count, hq_country, tier, buyer_*) isn't quite the same shape
    run_agent_on_company expects (website, city, state, country, keywords) -
    this bridges the two. Deliberately does NOT carry over the row's
    existing buyer_name/buyer_title as a shortcut (the way CSV rows'
    buyer_from_csv does) - --rescan's whole point is to let the agent
    re-check whether that buyer is still there, not skip the check."""
    return {
        "name": row.get("name") or row["domain"],
        "website": f"https://{row['domain']}",
        "industry": row.get("industry"),
        "employee_count": row.get("employee_count"),
        "city": None,
        "state": None,
        "country": row.get("hq_country"),
        "keywords": None,
    }


async def run_rescan(limit=None):
    """Re-check companies already saved in Supabase for new signals or buyer
    changes, instead of only ever researching each company once. Every
    company still goes through the exact same run_agent_on_company flow as a
    CSV/discover row, and save_signal's merge-duplicates upsert means a
    re-scan updates the existing row rather than creating a duplicate."""
    rows = _fetch_all_companies(limit=limit)
    print(f"Re-scanning {len(rows)} companies already in Supabase\n")
    if not rows:
        return

    agent = build_agent()
    session_service = InMemorySessionService()
    app_name = "ip_signals"
    runner = Runner(agent=agent, app_name=app_name, session_service=session_service)

    for row in rows:
        company = _company_row_to_dict(row)
        print(f"--- {company['name']} ({row['domain']}) - was Tier {row.get('tier')} ---")
        result_text = await run_agent_on_company(runner, session_service, app_name, company)
        print(f"  Agent's final response: {result_text}\n")
        time.sleep(12)  # space out companies - Gemini free tier is 5 requests/minute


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
        time.sleep(12)  # space out companies - Gemini free tier is 5 requests/minute


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IP Signals pipeline - Google ADK agent version")
    parser.add_argument("csv_path", nargs="?", default=None, help="Path to an Apollo-exported CSV (one buyer-world list). Not needed with --discover.")
    parser.add_argument("--employee-min", type=int, default=None)
    parser.add_argument("--employee-max", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Cap number of companies processed (useful for a test run)")
    parser.add_argument("--show-columns", action="store_true", help="Print the CSV headers found and exit, for debugging column mapping")
    parser.add_argument("--discover", action="store_true", help="Test search_companies_database directly instead of running the CSV pipeline - lists candidates only, does not research or save them")
    parser.add_argument("--discover-research", action="store_true", help="Full pipeline: discover candidates from companies.duckdb, then actually research (search_web) and save (save_signal) each one - the real end-to-end discovery flow")
    parser.add_argument("--discover-industry", default="", help="Industry keywords for --discover / --discover-research, e.g. 'media,entertainment'")
    parser.add_argument("--discover-employee-min", type=int, default=0)
    parser.add_argument("--discover-employee-max", type=int, default=0)
    parser.add_argument("--discover-country", default="", help="Two-letter country code for --discover / --discover-research, e.g. 'US'")
    parser.add_argument("--discover-limit", type=int, default=5, help="Max candidates to fully research with --discover-research (keeps API usage bounded)")
    parser.add_argument("--deliver", action="store_true", help="Lead delivery digest: report companies not yet delivered, grouped by tier with their signal/buyer evidence, then mark them delivered - no Gemini/SerpApi calls, only needs Supabase env vars")
    parser.add_argument("--deliver-output", default=None, help="[--deliver] Also write the digest text to this file path")
    parser.add_argument("--deliver-dry-run", action="store_true", help="[--deliver] Print the digest but don't mark companies as delivered - safe to re-run")
    parser.add_argument("--company", default=None, help="Research exactly ONE company by name - use with --domain. Bypasses CSV/discover/rescan entirely, e.g. right after seeing a Google Alert mention this company.")
    parser.add_argument("--domain", default=None, help="[--company] the company's website domain, e.g. 'acme.com'")
    parser.add_argument("--company-industry", default="", help="[--company] optional industry")
    parser.add_argument("--company-employee-count", type=int, default=0, help="[--company] optional employee count")
    parser.add_argument("--company-city", default="", help="[--company] optional HQ city")
    parser.add_argument("--company-state", default="", help="[--company] optional HQ state")
    parser.add_argument("--company-country", default="", help="[--company] optional HQ country")
    parser.add_argument("--company-keywords", default="", help="[--company] optional free-text keywords, same as Apollo's Keywords column")
    parser.add_argument("--rescan", action="store_true", help="Re-check every company already saved in Supabase for new signals or buyer changes - same per-company cost as CSV/discover, just a different source of companies")
    parser.add_argument("--rescan-limit", type=int, default=None, help="[--rescan] cap how many saved companies to re-check this run (keeps API usage bounded)")
    args = parser.parse_args()

    if args.company:
        # Needs the full env var set - this path calls search_web/find_buyer
        # and save_signal for real, same as any other research path.
        if not args.domain:
            sys.exit("--company requires --domain too, e.g. --company 'Acme Corp' --domain acme.com")
        _require_env_vars()
        asyncio.run(run_single_company(
            name=args.company,
            domain=args.domain,
            industry=args.company_industry,
            employee_count=args.company_employee_count,
            city=args.company_city,
            state=args.company_state,
            country=args.company_country,
            keywords=args.company_keywords,
        ))
        sys.exit(0)

    if args.rescan:
        _require_env_vars()
        asyncio.run(run_rescan(limit=args.rescan_limit))
        sys.exit(0)

    if args.deliver:
        # Only needs Supabase - no Gemini/SerpApi calls in this path.
        for name, val in [("SUPABASE_URL", SUPABASE_URL), ("SUPABASE_SERVICE_KEY", SUPABASE_SERVICE_KEY)]:
            if not val:
                sys.exit(f"Missing environment variable: {name}. Set it in this terminal before running.")
        run_deliver(output_path=args.deliver_output, dry_run=args.deliver_dry_run)
        sys.exit(0)

    if args.discover:
        # Only needs GOOGLE_API_KEY (for the agent's model) - not the full
        # Supabase/SerpApi env vars, since this path never calls save_signal
        # or search_web.
        if not os.environ.get("GOOGLE_API_KEY"):
            sys.exit("Missing environment variable: GOOGLE_API_KEY. Set it in this terminal before running.")
        result = asyncio.run(run_discover(
            industry=args.discover_industry,
            employee_min=args.discover_employee_min,
            employee_max=args.discover_employee_max,
            country=args.discover_country,
        ))
        print(result)
        sys.exit(0)

    if args.discover_research:
        # This path calls search_web and save_signal for real, so it needs
        # the full set of env vars, same as the normal CSV pipeline.
        _require_env_vars()
        asyncio.run(run_discover_and_research(
            industry=args.discover_industry,
            employee_min=args.discover_employee_min,
            employee_max=args.discover_employee_max,
            country=args.discover_country,
            limit=args.discover_limit,
        ))
        sys.exit(0)

    if not args.csv_path:
        sys.exit("csv_path is required unless you pass --discover or --discover-research.")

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