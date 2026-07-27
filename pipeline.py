"""
IP Signals - weekly identify pipeline (MVP, Apollo CSV version)

Flow: Apollo (company list exported to CSV, one file per buyer world)
      -> PDL (optional named-buyer lookup, only runs if PDL_API_KEY is set)
      -> Gemini (judge trigger signal, with Google Search grounding)
      -> Supabase (write company + signal rows)

Requires these environment variables to already be set in your terminal:
  GEMINI_API_KEY
  SUPABASE_URL             e.g. https://xxxxx.supabase.co
  SUPABASE_SERVICE_KEY     the "secret" key (server-side only)

Optional:
  PDL_API_KEY              if set, we'll try to find a named buyer (VP Licensing /
                           IP counsel / etc.) at each company via PDL person search.
                           If not set, buyer lookup is skipped and every row is
                           written with buyer_* = None (tier logic still works,
                           it just can never reach tier 1 without a buyer).

Install dependencies first:
  pip install requests

Usage:
  python pipeline.py path/to/apollo_export.csv

The CSV is expected to be an Apollo "Export to CSV" file for a company/account
list. Apollo's column names have varied by export type, so this script looks
for several common header variants per field (see COLUMN_CANDIDATES below)
and normalizes them. If your CSV uses different headers, either rename them
to match one of the candidates, or add your header string to the list -
run with --show-columns first to see exactly what the script found in your file.
"""

import os
import sys
import csv
import json
import time
import argparse
import requests

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")
PDL_API_KEY = os.environ.get("PDL_API_KEY")  # optional


def _require_env_vars():
    """Only called for actual pipeline runs - --show-columns doesn't need
    any of these since it's just a local CSV parsing check."""
    for name, val in [
        ("GEMINI_API_KEY", GEMINI_API_KEY),
        ("SUPABASE_URL", SUPABASE_URL),
        ("SUPABASE_SERVICE_KEY", SUPABASE_SERVICE_KEY),
    ]:
        if not val:
            sys.exit(f"Missing environment variable: {name}. Set it in this terminal before running.")
    if not PDL_API_KEY:
        print("[info] PDL_API_KEY not set - buyer lookup will be skipped for every row.\n")

PDL_HEADERS = {
    "Content-Type": "application/json",
    "X-Api-Key": PDL_API_KEY or "",
}

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

SUPABASE_HEADERS = {
    "apikey": SUPABASE_SERVICE_KEY,
    "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "resolution=merge-duplicates,return=representation",
}

# ---------------------------------------------------------------------------
# Step 1: Apollo CSV read - firmographic list for one buyer world
# ---------------------------------------------------------------------------
# Apollo's export headers differ slightly depending on whether you exported a
# People list or an Accounts/Company list, and have changed over time. We try
# each candidate, in order, and use the first one present in the file.
COLUMN_CANDIDATES = {
    "name": ["Company Name", "Company", "Account Name", "Organization Name"],
    "website": ["Website", "Company Website", "Company Website Url", "Website Url"],
    "industry": ["Industry", "Company Industry"],
    "employee_count": ["# Employees", "Employees", "Company Employee Count", "Employee Count"],
    "city": ["Company City", "City"],
    "state": ["Company State", "State"],
    "country": ["Company Country", "Country"],
    "keywords": ["Keywords", "Company Keywords"],
    # These are only present if you exported a People list instead of a
    # pure Accounts list - if present, we use them instead of calling PDL.
    "buyer_name": ["First Name", "Full Name"],
    "buyer_last_name": ["Last Name"],
    "buyer_title": ["Title", "Job Title"],
    "buyer_linkedin_url": ["Person Linkedin Url", "Linkedin Url"],
}


def _resolve_columns(fieldnames):
    """Map our internal field names to whichever header variant is actually
    present in this CSV. Returns a dict {internal_name: actual_header or None}."""
    fieldnames_set = set(fieldnames)
    resolved = {}
    for internal_name, candidates in COLUMN_CANDIDATES.items():
        resolved[internal_name] = next((c for c in candidates if c in fieldnames_set), None)
    return resolved


def read_companies_from_csv(csv_path, employee_min=None, employee_max=None, limit=None):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = _resolve_columns(reader.fieldnames or [])

        if not columns["name"] or not columns["website"]:
            sys.exit(
                "Could not find company name / website columns in this CSV.\n"
                f"Headers found: {reader.fieldnames}\n"
                "Add your header string to COLUMN_CANDIDATES in pipeline.py and re-run."
            )

        companies = []
        for row in reader:
            name = row.get(columns["name"], "").strip()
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
                "buyer_from_csv": buyer_from_csv,
            })

            if limit is not None and len(companies) >= limit:
                break

        return companies


# ---------------------------------------------------------------------------
# Step 2: PDL Person Search - named buyer lookup at one company (optional)
# ---------------------------------------------------------------------------
BUYER_TITLE_KEYWORDS = [
    "licensing",
    "intellectual property",
    "general counsel",
    "brand protection",
    "chief ip officer",
]

def find_buyer(company_website):
    if not PDL_API_KEY or not company_website:
        return None

    url = "https://api.peopledatalabs.com/v5/person/search"
    title_clause = " OR ".join([f"job_title LIKE '%{kw}%'" for kw in BUYER_TITLE_KEYWORDS])
    sql = (
        f"SELECT * FROM person WHERE job_company_website='{company_website}' "
        f"AND ({title_clause})"
    )

    body = {"sql": sql, "size": 1}
    resp = requests.post(url, headers=PDL_HEADERS, json=body)
    resp.raise_for_status()
    data = resp.json()
    people = data.get("data", [])
    if not people:
        return None
    p = people[0]
    return {
        "name": p.get("full_name"),
        "title": p.get("job_title"),
        "linkedin_url": p.get("linkedin_url"),
    }


# ---------------------------------------------------------------------------
# Step 3: Gemini Compare step - judge whether a live trigger signal exists
# ---------------------------------------------------------------------------
COMPARE_PROMPT_TEMPLATE = """You are checking whether a company shows a live trigger signal that IP
Signals should act on.

The seven valid trigger signal types are exactly these - do not invent others:
1. An AI licensing or content deal announced or rumoured.
2. IP or copyright litigation filed or joined.
3. A new Chief IP Officer, Head of Licensing, or brand-protection hire.
4. Public executive statements on AI and IP.
5. Funding rounds or M&A in IP-heavy or IP-tech businesses.
6. Industry body membership announcements related to AI/IP.
7. Job postings revealing IP or AI-governance build-out.

Use Google Search to research recent, real news about this company before answering.
Only report a signal you can support with a real, verbatim quote from a source you found.
If you find nothing that fits one of the seven types, say so - do not guess or invent a signal.

Company: {company_name}
Industry: {industry}

Respond with ONLY valid JSON, no other text, in exactly this shape:
{{
  "signal_found": true or false,
  "type": "ai_licensing_deal | litigation | new_hire | public_statement | funding_or_ma | industry_body | job_posting | none",
  "confidence": 1-5,
  "source_url": "string or null",
  "date": "ISO date string or null",
  "quote": "string or null - the exact supporting sentence"
}}"""

def judge_signal(company_name, industry):
    prompt = COMPARE_PROMPT_TEMPLATE.format(company_name=company_name, industry=industry or "unknown")
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
    }
    resp = requests.post(
        GEMINI_URL,
        headers={"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY},
        json=body,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]

    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        print(f"  [warn] Could not parse Gemini response as JSON for {company_name}:")
        print("  " + text[:300])
        return {"signal_found": False, "type": "none", "confidence": 0, "source_url": None, "date": None, "quote": None}


# ---------------------------------------------------------------------------
# Step 4: Group rule - assign tier from signal + buyer presence
# ---------------------------------------------------------------------------
def assign_tier(signal_found, buyer_found):
    if signal_found and buyer_found:
        return 1, "live trigger signal and a named buyer both present"
    if signal_found or buyer_found:
        return 2, "only one of trigger signal / named buyer present - nurture"
    return 3, "no trigger signal or named buyer yet - watch only"


# ---------------------------------------------------------------------------
# Step 5: Supabase writes
# ---------------------------------------------------------------------------
def upsert_company(row):
    url = f"{SUPABASE_URL}/rest/v1/companies"
    resp = requests.post(url, headers=SUPABASE_HEADERS, json=row)
    if resp.status_code >= 400:
        print(f"  [error] Supabase company upsert failed: {resp.status_code} {resp.text}")
    resp.raise_for_status()

def insert_signal(row):
    url = f"{SUPABASE_URL}/rest/v1/signals"
    resp = requests.post(url, headers=SUPABASE_HEADERS, json=row)
    if resp.status_code >= 400:
        print(f"  [error] Supabase signal insert failed: {resp.status_code} {resp.text}")
    resp.raise_for_status()


# ---------------------------------------------------------------------------
# Main - run one buyer-world CSV end to end
# ---------------------------------------------------------------------------
def run(csv_path, employee_min=None, employee_max=None, limit=None):
    print(f"Reading Apollo export: {csv_path} | employees {employee_min}-{employee_max} | limit {limit}")

    companies = read_companies_from_csv(csv_path, employee_min=employee_min, employee_max=employee_max, limit=limit)
    print(f"Loaded {len(companies)} companies from CSV\n")

    for org in companies:
        name = org["name"]
        website = org["website"]
        industry = org["industry"]
        employee_count = org["employee_count"]
        hq_country = org["country"]

        domain = website.replace("https://", "").replace("http://", "").strip("/").split("/")[0]

        print(f"--- {name} ({domain}) ---")

        buyer = org["buyer_from_csv"] or find_buyer(domain)
        if buyer:
            print(f"  Buyer: {buyer['name']} - {buyer['title']}")
        else:
            print("  Buyer: none found")

        signal = judge_signal(name, industry)
        print(f"  Signal: {signal.get('signal_found')} ({signal.get('type')}), confidence {signal.get('confidence')}")

        tier, reason = assign_tier(signal.get("signal_found", False), buyer is not None)
        print(f"  Tier: {tier} - {reason}\n")

        company_row = {
            "domain": domain,
            "name": name,
            "industry": industry,
            "employee_count": employee_count,
            "hq_country": hq_country,
            "tier": tier,
            "tier_reason": reason,
            "delivered": False,
            "buyer_name": buyer["name"] if buyer else None,
            "buyer_title": buyer["title"] if buyer else None,
            "buyer_linkedin_url": buyer["linkedin_url"] if buyer else None,
        }
        upsert_company(company_row)

        signal_row = {
            "company_domain": domain,
            "signal_found": signal.get("signal_found", False),
            "type": signal.get("type"),
            "confidence": signal.get("confidence"),
            "source_url": signal.get("source_url"),
            "date": signal.get("date"),
            "quote": signal.get("quote"),
        }
        insert_signal(signal_row)

        time.sleep(1)  # be polite to both APIs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IP Signals pipeline - Apollo CSV version")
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
    run(
        csv_path=args.csv_path,
        employee_min=args.employee_min,
        employee_max=args.employee_max,
        limit=args.limit,
    )