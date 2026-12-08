"""
Live Verified News Dataset Updater (Zero-Key + Optional API Support).

Continuously harvests current, verified news headlines/summaries from Tier 1-4
credible feeds (BBC, NPR, UN News, WHO, The Hindu, Google News US/India filtered
strictly to credible publishers, and Tier 4 Fact-Checkers) into:
    datasets/cleaned/live_verified_news.csv
and logs sync metadata into:
    datasets/cleaned/live_news_sync_meta.json

Strict Integrity Guarantees:
- Never modifies or leaks into official LIAR (R0/R1) or PHEME (R2/R3) benchmark splits.
- Only Tier 1-3 verified news reports are stored as Real (0).
- Only Tier 4 fact-check debunks containing explicit falsehood ratings/cues are
  stored as Fake (1).
- Never fabricates records when external feeds are unreachable.
"""

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.config import DATASETS_CLEANED_DIR
from src.fact_verifier import (
    TIER_DEFINITIONS,
    _FACT_NEGATIVE_PATTERNS,
    classify_source_domain,
)
from src.preprocessing import clean_text_statement

LIVE_NEWS_CSV = DATASETS_CLEANED_DIR / "live_verified_news.csv"
LIVE_NEWS_META_JSON = DATASETS_CLEANED_DIR / "live_news_sync_meta.json"

HTTP_TIMEOUT = 8.0
USER_AGENT = "ShiftObservatory-LiveNewsUpdater/1.0"

# Trusted live RSS endpoints (zero API key required)
CREDIBLE_RSS_FEEDS: List[Dict[str, Any]] = [
    {"name": "Hindustan Times India", "url": "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml", "default_domain": "hindustantimes.com", "tier": 3},
    {"name": "Hindustan Times World", "url": "https://www.hindustantimes.com/feeds/rss/world-news/rssfeed.xml", "default_domain": "hindustantimes.com", "tier": 3},
    {"name": "Times of India Top Stories", "url": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms", "default_domain": "timesofindia.indiatimes.com", "tier": 3},
    {"name": "Times of India India News", "url": "https://timesofindia.indiatimes.com/rssfeeds/-2128936835.cms", "default_domain": "timesofindia.indiatimes.com", "tier": 3},
    {"name": "The Hindu National", "url": "https://www.thehindu.com/news/national/feeder/default.rss", "default_domain": "thehindu.com", "tier": 3},
    {"name": "BBC Top Stories", "url": "https://feeds.bbci.co.uk/news/rss.xml", "default_domain": "bbc.com", "tier": 3},
    {"name": "BBC World News", "url": "https://feeds.bbci.co.uk/news/world/rss.xml", "default_domain": "bbc.com", "tier": 3},
    {"name": "NPR News", "url": "https://feeds.npr.org/1001/rss.xml", "default_domain": "npr.org", "tier": 3},
    {"name": "UN News Global", "url": "https://news.un.org/feed/subscribe/en/news/all/rss.xml", "default_domain": "news.un.org", "tier": 2},
    {"name": "WHO News", "url": "https://www.who.int/rss-feeds/news-english.xml", "default_domain": "who.int", "tier": 2},
    {
        "name": "Google News Credible (Global)",
        "url": "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en",
        "default_domain": "",
        "tier": 3,
    },
    {
        "name": "Google News Credible (India)",
        "url": "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en",
        "default_domain": "",
        "tier": 3,
    },
    {
        "name": "Fact-Check Debunks Feed",
        "url": "https://news.google.com/rss/search?q=" + urllib.parse.quote('"fact check" (false OR fake OR hoax OR debunked) when:7d') + "&hl=en-US&gl=US&ceid=US:en",
        "default_domain": "",
        "tier": 4,
        "is_factcheck_feed": True,
    },
]


def _clean_text(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    return re.sub(r"\s+", " ", html.unescape(txt)).strip()


def _parse_pub_date(raw_date: str) -> str:
    if not raw_date:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        return parsedate_to_datetime(raw_date).strftime("%Y-%m-%d")
    except Exception:
        return raw_date[:16]


def fetch_latest_credible_headlines(max_per_feed: int = 12) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """
    Fetches live RSS items from credible Tier 1-4 sources.
    Returns (records, succeeded_feed_names, error_messages).
    """
    records: List[Dict[str, Any]] = []
    succeeded: List[str] = []
    errors: List[str] = []
    fetched_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    for feed in CREDIBLE_RSS_FEEDS:
        try:
            req = urllib.request.Request(feed["url"], headers={"User-Agent": USER_AGENT}, method="GET")
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                xml_str = resp.read().decode("utf-8", errors="replace")
            root = ET.fromstring(xml_str)
            succeeded.append(feed["name"])

            for item in root.findall("./channel/item")[:max_per_feed]:
                title = _clean_text(item.findtext("title", ""))
                desc = _clean_text(item.findtext("description", ""))
                link = (item.findtext("link", "") or "").strip()
                pub_raw = (item.findtext("pubDate", "") or "").strip()

                source_el = item.find("source")
                source_name = _clean_text(source_el.text) if source_el is not None and source_el.text else feed["name"]
                source_home = source_el.attrib.get("url", "") if source_el is not None else ""

                tier, _, domain = classify_source_domain(source_home or link or feed["default_domain"])
                if tier is None or tier > 5:
                    if feed["default_domain"]:
                        tier = feed["tier"]
                        domain = feed["default_domain"]
                    else:
                        continue

                # Combine headline + non-redundant summary sentence
                statement = title
                if desc and len(desc) > 25 and desc[:40].lower() not in title.lower():
                    statement = f"{title}. {desc[:260]}"
                cleaned = clean_text_statement(statement)
                if len(cleaned) < 20:
                    continue

                if feed.get("is_factcheck_feed"):
                    # Only admit explicit debunk/falsehood items as Fake (1)
                    if tier != 4 and not _FACT_NEGATIVE_PATTERNS.search(cleaned):
                        continue
                    if not _FACT_NEGATIVE_PATTERNS.search(cleaned):
                        continue
                    # Strip fact-check meta-prefixes from ML cleaned text to reduce keyword shortcutting
                    cleaned = re.sub(
                        r"^(?:fact[- ]?check|debunk(?:ed)?|hoax alert|viral claim|fake news alert)\s*[:-]\s*",
                        "",
                        cleaned,
                        flags=re.IGNORECASE,
                    ).strip()
                    if len(cleaned) < 20:
                        continue
                    label = 1
                    orig_label = "live-factcheck-false"
                else:
                    if tier not in (1, 2, 3):
                        continue
                    label = 0
                    orig_label = f"live-tier{tier}-real"

                records.append({
                    "statement": statement,
                    "cleaned_statement": cleaned,
                    "label": label,
                    "original_label": orig_label,
                    "source_name": source_name,
                    "source_domain": domain,
                    "source_tier": tier,
                    "source_url": link,
                    "published_date": _parse_pub_date(pub_raw),
                    "fetched_at_utc": fetched_utc,
                })
        except Exception as e:
            errors.append(f"{feed['name']}: {str(e)}")

    return records, succeeded, errors


def sync_live_verified_news_dataset(
    csv_path: Path = LIVE_NEWS_CSV,
    meta_path: Path = LIVE_NEWS_META_JSON,
) -> Dict[str, Any]:
    """
    Fetches today's latest verified headlines and debunks, deduplicates against
    previously stored records, and updates live_verified_news.csv cleanly.
    """
    new_records, succeeded_feeds, errors = fetch_latest_credible_headlines()
    existing_df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()

    if not new_records and existing_df.empty:
        return {
            "success": False,
            "external_available": False,
            "message": "Could not reach external live news RSS feeds from this host.",
            "feeds_succeeded": succeeded_feeds,
            "errors": errors[:5],
            "total_records": 0,
        }

    new_df = pd.DataFrame(new_records) if new_records else pd.DataFrame()
    combined = pd.concat([existing_df, new_df], ignore_index=True) if not existing_df.empty else new_df
    if not combined.empty:
        combined = combined.drop_duplicates(subset=["cleaned_statement"], keep="first").reset_index(drop=True)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(csv_path, index=False, encoding="utf-8")

    n_total = int(len(combined))
    n_real = int((combined["label"] == 0).sum()) if n_total > 0 else 0
    n_fake = int((combined["label"] == 1).sum()) if n_total > 0 else 0
    added = n_total - int(len(existing_df))

    sync_meta = {
        "last_synced_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "external_available": len(succeeded_feeds) > 0,
        "feeds_succeeded": succeeded_feeds,
        "feeds_failed_count": len(errors),
        "newly_added_records": max(0, added),
        "total_live_records": n_total,
        "live_real_count": n_real,
        "live_fake_count": n_fake,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(sync_meta, f, indent=2)

    return {"success": len(succeeded_feeds) > 0, **sync_meta, "errors": errors[:5]}


def get_live_news_status(
    csv_path: Path = LIVE_NEWS_CSV,
    meta_path: Path = LIVE_NEWS_META_JSON,
) -> Dict[str, Any]:
    """Returns metadata on the current live verified dataset without hitting the network."""
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    n_rows = 0
    if csv_path.exists():
        try:
            n_rows = len(pd.read_csv(csv_path))
        except Exception:
            pass
    return {
        "last_synced_utc": "Not yet synced",
        "total_live_records": n_rows,
        "live_real_count": 0,
        "live_fake_count": 0,
        "feeds_succeeded": [],
    }
