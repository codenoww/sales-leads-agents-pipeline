"""
IP Signals - Google Alerts RSS poller

Google Alerts has no API to push a notification to you - but every alert has
an RSS feed you can fetch with a plain HTTP GET. This script polls each
feed you've set up, figures out which entries it hasn't seen before (tracked
in a small Supabase table, so it survives GitHub Actions runners being wiped
between runs), and for every genuinely new entry, runs the exact same
single-company research path as `agent_pipeline.py --company` on that
company - so a new alert flows straight into search_web/find_buyer/
save_signal, same as any other research trigger.

--- One-time setup, in order ---

1. Create the Supabase table this script uses to remember which alert
   entries it's already handled. Paste this into Supabase's SQL editor
   (Table Editor -> SQL Editor -> New query) and run it once:

    create table if not exists alert_events (
        id bigserial primary key,
        company text not null,
        domain text not null,
        entry_link text not null,
        seen_at timestamptz not null default now(),
        unique (domain, entry_link)
    );

2. For each company you want to watch, create a Google Alert at
   google.com/alerts with a query like:
       "Acme Corp" AI licensing OR litigation OR IP OR "chief IP officer"
   Under that alert's settings (the gear icon), set "Deliver to" -> RSS feed
   (NOT email) - that gives you a feed URL, something like
   https://www.google.com/alerts/feeds/<id>/<feed-id>

3. Add one entry per company you're watching to alerts_config.json (create
   it next to this script, from alerts_config.example.json) with that
   company's name, domain, and feed URL.

4. Run this script manually to test:
       python alerts_poller.py
   Or on a schedule via the alerts-poller.yml GitHub Actions workflow -
   see that file for the cron schedule and required secrets.

Requires the same env vars as agent_pipeline.py (GOOGLE_API_KEY,
SERPAPI_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_KEY, and optionally
HUBSPOT_ACCESS_TOKEN / APIFY_API_TOKEN) - it imports and reuses
agent_pipeline.py directly rather than duplicating any of that setup.
"""

import os
import sys
import json
import asyncio
import xml.etree.ElementTree as ET

import requests

import agent_pipeline as ap

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alerts_config.json")

# Both namespaces Google Alerts feeds have used - Atom is current, RSS 2.0
# is handled too in case that ever changes back.
ATOM_NS = "{http://www.w3.org/2005/Atom}"


def _load_config(path=CONFIG_PATH):
    if not os.path.exists(path):
        sys.exit(
            f"No alerts_config.json found at {path}. Copy "
            f"alerts_config.example.json to alerts_config.json and fill in "
            f"your real Google Alerts RSS feed URLs first."
        )
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    for entry in config:
        for key in ("company", "domain", "feed_url"):
            if not entry.get(key):
                sys.exit(f"alerts_config.json entry missing required field {key!r}: {entry}")
    return config


def _parse_feed(xml_text):
    """Returns a list of (link, title) tuples from either an Atom or RSS 2.0
    feed - Google Alerts feeds are Atom, but this handles both so a format
    change on Google's end doesn't silently break everything."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        print(f"  [Could not parse feed XML: {e}]")
        return []

    entries = []

    # Atom: <feed><entry><title>...</title><link href="..."/></entry></feed>
    for entry in root.findall(f"{ATOM_NS}entry"):
        title_el = entry.find(f"{ATOM_NS}title")
        link_el = entry.find(f"{ATOM_NS}link")
        title = (title_el.text or "").strip() if title_el is not None else ""
        link = link_el.get("href", "") if link_el is not None else ""
        if link:
            entries.append((link, title))

    # RSS 2.0 fallback: <rss><channel><item><title/><link/></item></channel></rss>
    if not entries:
        for item in root.findall(".//item"):
            title_el = item.find("title")
            link_el = item.find("link")
            title = (title_el.text or "").strip() if title_el is not None else ""
            link = (link_el.text or "").strip() if link_el is not None else ""
            if link:
                entries.append((link, title))

    return entries


def _already_seen(domain, entry_link):
    resp = requests.get(
        f"{ap.SUPABASE_URL}/rest/v1/alert_events",
        headers=ap.SUPABASE_HEADERS,
        params={"domain": f"eq.{domain}", "entry_link": f"eq.{entry_link}", "select": "id", "limit": "1"},
        timeout=15,
    )
    resp.raise_for_status()
    return len(resp.json()) > 0


def _mark_seen(company, domain, entry_link):
    resp = requests.post(
        f"{ap.SUPABASE_URL}/rest/v1/alert_events",
        headers=ap.SUPABASE_HEADERS,
        json={"company": company, "domain": domain, "entry_link": entry_link},
        timeout=15,
    )
    # 409 here means another run already inserted this exact (domain,
    # entry_link) pair between our _already_seen check and now - treat that
    # as success, not a failure, since the goal (don't double-research) is
    # already satisfied either way.
    if resp.status_code not in (200, 201, 409):
        resp.raise_for_status()


async def poll_once():
    config = _load_config()
    print(f"Polling {len(config)} Google Alerts feed(s)\n")

    for entry in config:
        company, domain, feed_url = entry["company"], entry["domain"], entry["feed_url"]
        print(f"--- {company} ({domain}) ---")
        try:
            resp = requests.get(feed_url, timeout=20)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"  [Could not fetch feed: {e}]")
            continue

        items = _parse_feed(resp.text)
        print(f"  {len(items)} entries in feed")

        new_items = []
        for link, title in items:
            try:
                if not _already_seen(domain, link):
                    new_items.append((link, title))
            except requests.RequestException as e:
                print(f"  [Could not check alert_events for {link}: {e}]")

        if not new_items:
            print("  No new entries since last poll.\n")
            continue

        print(f"  {len(new_items)} new entries - researching {company}")
        for link, title in new_items:
            print(f"    new: {title or link}")

        # Mark all new entries seen BEFORE researching, not after - so a
        # crash mid-research doesn't leave this alert permanently stuck
        # re-triggering the same entries forever on retry.
        for link, _title in new_items:
            try:
                _mark_seen(company, domain, link)
            except requests.RequestException as e:
                print(f"  [Could not record alert_events row for {link}: {e}]")

        result = await ap.run_single_company(name=company, domain=domain)
        print(f"  Agent's final response: {result}\n")


if __name__ == "__main__":
    for name, val in [
        ("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY")),
        ("SERPAPI_API_KEY", ap.SERPAPI_API_KEY),
        ("SUPABASE_URL", ap.SUPABASE_URL),
        ("SUPABASE_SERVICE_KEY", ap.SUPABASE_SERVICE_KEY),
    ]:
        if not val:
            sys.exit(f"Missing environment variable: {name}. Set it in this terminal before running.")
    asyncio.run(poll_once())
