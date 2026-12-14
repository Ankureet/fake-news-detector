"""
Real-Time External Fact-Verification Engine.

Independently extracts factual claims and structured entities from a submitted
news article, queries credible external sources (never simulating results or
fabricating URLs), compares evidence against each claim, and assigns one of:
- VERIFIED
- FALSE
- PARTIALLY TRUE
- UNVERIFIED
- UNAVAILABLE (only when external network/APIs cannot be reached)

Supported external backends (standard library HTTPS, zero extra pip installs):
1. Google Fact Check Tools API (optional env var: GOOGLE_FACTCHECK_API_KEY)
2. Serper Google Search API (optional env var: SERPER_API_KEY)
3. Tavily Search API (optional env var: TAVILY_API_KEY)
4. Zero-key Google News RSS scoped to Tier 1-5 credible publisher domains
5. Zero-key CrossRef Academic Works API (peer-reviewed publications & DOIs)
6. Zero-key Wikipedia API (supplementary entity/date context only)
"""

import difflib
import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from src.manipulation_detector import (
    SEMANTIC_OPPOSITE_GROUPS,
    _COMMON_SENTENCE_STARTERS,
    _ROLE_SWAP_VERBS,
    detect_manipulation,
)

# Timeout per external HTTP request (seconds) and total verification budget per article
DEFAULT_HTTP_TIMEOUT = 4.0
MAX_EXTERNAL_BUDGET_SECONDS = 12.0
USER_AGENT = "ShiftObservatory-FactVerifier/1.0 (Academic Research Framework)"
_VERIFIER_CACHE_LOCK = threading.Lock()

# Strict 5-Tier Credible Source Registry (Ordered by Credibility Priority)
TIER_DEFINITIONS: Dict[int, Dict[str, Any]] = {
    1: {
        "label": "Tier 1: Official Government / Public Authority",
        "weight": 5,
        "domains": {
            "whitehouse.gov", "congress.gov", "cdc.gov", "fda.gov", "nih.gov",
            "nasa.gov", "noaa.gov", "bls.gov", "sec.gov", "justice.gov",
            "state.gov", "treasury.gov", "energy.gov", "epa.gov", "supremecourt.gov",
            "gov.uk", "parliament.uk", "nhs.uk", "ons.gov.uk",
            "pib.gov.in", "sansad.in", "rbi.org.in", "eci.gov.in", "icmr.gov.in",
            "mohfw.gov.in", "isro.gov.in", "europa.eu", "ec.europa.eu", "ecb.europa.eu",
            "canada.ca", "australia.gov.au", "nsw.gov.au",
        },
        "suffixes": (".gov", ".gov.in", ".gov.uk", ".gov.au", ".gc.ca", ".europa.eu", ".nic.in"),
    },
    2: {
        "label": "Tier 2: International Organization",
        "weight": 4,
        "domains": {
            "who.int", "un.org", "news.un.org", "unesco.org", "unicef.org",
            "imf.org", "worldbank.org", "wto.org", "ipcc.ch", "iaea.org",
            "oecd.org", "nato.int", "fao.org", "ilo.org", "unhcr.org",
            "wmo.int", "paho.org", "ecdc.europa.eu",
        },
        "suffixes": (".int",),
    },
    3: {
        "label": "Tier 3: Established News Organization",
        "weight": 3,
        "domains": {
            "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org",
            "pbs.org", "nytimes.com", "washingtonpost.com", "theguardian.com",
            "wsj.com", "ft.com", "economist.com", "bloomberg.com", "cnbc.com",
            "abcnews.go.com", "cbsnews.com", "nbcnews.com", "aljazeera.com",
            "dw.com", "france24.com", "cbc.ca", "abc.net.au", "cnn.com",
            "forbes.com", "politico.com", "axios.com", "thehill.com", "usatoday.com",
            "sky.com", "news.sky.com", "thehindu.com", "indianexpress.com",
            "ptinews.com", "livemint.com", "ndtv.com", "hindustantimes.com",
            "timesofindia.indiatimes.com", "timesofindia.com",
            "economictimes.indiatimes.com", "business-standard.com",
            "deccanherald.com", "aninews.in", "news18.com", "scroll.in",
            "theprint.in", "indiatoday.in", "tribuneindia.com",
            "newindianexpress.com", "telegraphindia.com", "cnbctv18.com",
            "moneycontrol.com", "firstpost.com", "timesnownews.com",
        },
        "suffixes": (),
    },
    4: {
        "label": "Tier 4: Recognized Fact-Checking Organization",
        "weight": 3,
        "domains": {
            "snopes.com", "factcheck.org", "altnews.in", "politifact.com",
            "fullfact.org", "boomlive.in", "vishvasnews.com", "factly.in",
            "factcheck.afp.com", "afp.com", "leadstories.com", "checkyourfact.com",
            "truthorfiction.com", "aap.com.au", "newschecker.in",
        },
        "suffixes": (),
    },
    5: {
        "label": "Tier 5: Academic Journal & Research Publication",
        "weight": 2,
        "domains": {
            "doi.org", "nature.com", "science.org", "sciencemag.org",
            "sciencedirect.com", "springer.com", "link.springer.com",
            "thelancet.com", "nejm.org", "bmj.com", "jamanetwork.com",
            "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "arxiv.org",
            "pnas.org", "plos.org", "journals.plos.org", "ieee.org",
            "ieeexplore.ieee.org", "acm.org", "dl.acm.org", "oup.com",
            "cambridge.org", "wiley.com", "tandfonline.com", "jstor.org",
        },
        "suffixes": (".edu", ".ac.uk", ".ac.in"),
    },
}

_SUPPLEMENTARY_DOMAINS = {"en.wikipedia.org", "wikipedia.org"}

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "was", "were", "are",
    "have", "has", "had", "been", "will", "would", "could", "should", "their",
    "they", "them", "there", "these", "those", "which", "who", "whom", "what",
    "when", "where", "into", "onto", "upon", "about", "after", "before", "over",
    "under", "between", "through", "during", "while", "more", "most", "some",
    "such", "than", "then", "also", "very", "just", "only", "its", "it", "is",
    "be", "to", "of", "in", "on", "at", "by", "as", "or", "an", "a", "not", "no",
    "all", "any", "new", "says", "said", "according", "report", "reported",
}

_DATE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:,\s*\d{4})?"
    r"|\d{4}"
    r"|(?:19|20)\d{2}"
    r"|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    r"|yesterday|today|tonight|this week|last week|last month|next month|next quarter"
    r")\b",
    re.IGNORECASE,
)

_STAT_PATTERN = re.compile(
    r"(?:"
    r"(?:₹|\$|€|£|Rs\.?\s?|INR\s?)\s?\d+(?:[.,]\d+)?(?:\s?(?:million|billion|trillion|thousand|lakh|lakhs|crore|crores))?"
    r"|\b\d+(?:[.,]\d+)?\s?(?:percent|%)\b"
    r"|\b\d+(?:,\d{3})+\b"
    r"|\b\d+(?:[.,]\d+)?\s+(?:million|billion|trillion|thousand|lakh|lakhs|crore|crores|people|hostages|deaths|cases|days|hours|years|percent)\b"
    r")",
    re.IGNORECASE,
)

_EVENT_VERB_PATTERN = re.compile(
    r"\b(?:approved|passed|cleared|signed|banned|mandated|confirmed|announced|"
    r"rejected|blocked|froze|frozen|eliminated|reduced|increased|discovered|"
    r"killed|arrested|resigned|launched|leaked|implanted|caused|cured|"
    r"ordered|lost|tabled|published|identified)\b",
    re.IGNORECASE,
)

_FACT_NEGATIVE_PATTERNS = re.compile(
    r"\b(?:false|fake|hoax|debunked|fabricated|baseless|unfounded|myth|scam|untrue|bogus|"
    r"no evidence|zero evidence|no proof|there is no|did not happen|never happened|not true|"
    r"contrary to claims|misinformation|disinformation|rumou?r debunked|doctored|altered|"
    r"fact[- ]check:\s*(?:false|fake|pants on fire|no)|pants on fire|refuted)\b",
    re.IGNORECASE,
)

# For straight news / official reporting (Tiers 1-3), only explicit debunking or
# official denial counts as refuting the claim (not routine crime/fraud stories).
_NEWS_REFUTATION_PATTERNS = re.compile(
    r"\b(?:debunked|fabricated claim|false claim|fake news|viral hoax|not true|"
    r"no evidence|zero evidence|no proof|did not happen|never happened|"
    r"contrary to claims|officials? den(?:y|ied)|govt clarifies|pib fact check|"
    r"fact[- ]check:\s*(?:false|fake|no)|refuted|rumou?r(?:s)? dismissed)\b",
    re.IGNORECASE,
)

# Explicit debunk/hoax labels vs. straight reporting of denials/clarifications
_EXPLICIT_DEBUNK_RE = re.compile(
    r"\b(?:debunked|fabricated claim|false claim|fake news|viral hoax|hoax|myth|scam|"
    r"unfounded|baseless|untrue|bogus|misinformation|disinformation|"
    r"(?:is|are|was|were|rated|found)\s+(?:false|fake|untrue|baseless|unfounded|bogus)|"
    r"fact[- ]check:\s*(?:false|fake|pants on fire|no)|pants on fire|refuted)\b",
    re.IGNORECASE,
)
_DENIAL_REPORT_RE = re.compile(
    r"\b(?:no evidence|zero evidence|no proof|did not happen|never happened|"
    r"not true|contrary to claims|officials? den(?:y|ied)|govt clarifies|"
    r"rumou?r(?:s)? dismissed)\b",
    re.IGNORECASE,
)
_CAUTION_OR_WARNING_RE = re.compile(
    r"\b(?:unproven|unverified|without evidence|speculat(?:e|ion|ive)|"
    r"safely pass(?:es|ed)?|miss(?:es|ed)?\s+earth|no risk|no threat)\b",
    re.IGNORECASE,
)

_PUBLISHER_NAME_MAP: List[Tuple[str, int, str]] = [
    ("press information bureau", 1, "pib.gov.in"),
    ("pib", 1, "pib.gov.in"),
    ("world health organization", 2, "who.int"),
    ("united nations", 2, "un.org"),
    ("reuters", 3, "reuters.com"),
    ("bbc", 3, "bbc.com"),
    ("associated press", 3, "apnews.com"),
    ("hindustan times", 3, "hindustantimes.com"),
    ("times of india", 3, "timesofindia.indiatimes.com"),
    ("the hindu", 3, "thehindu.com"),
    ("indian express", 3, "indianexpress.com"),
    ("economic times", 3, "economictimes.indiatimes.com"),
    ("livemint", 3, "livemint.com"),
    ("mint", 3, "livemint.com"),
    ("ndtv", 3, "ndtv.com"),
    ("india today", 3, "indiatoday.in"),
    ("business standard", 3, "business-standard.com"),
    ("deccan herald", 3, "deccanherald.com"),
    ("news18", 3, "news18.com"),
    ("ani", 3, "aninews.in"),
    ("pti", 3, "ptinews.com"),
    ("moneycontrol", 3, "moneycontrol.com"),
    ("snopes", 4, "snopes.com"),
    ("factcheck.org", 4, "factcheck.org"),
    ("alt news", 4, "altnews.in"),
    ("altnews", 4, "altnews.in"),
    ("politifact", 4, "politifact.com"),
    ("boom", 4, "boomlive.in"),
    ("vishvas", 4, "vishvasnews.com"),
    ("full fact", 4, "fullfact.org"),
]

_DATELINE_PREFIX_PATTERN = re.compile(
    r"^(?:New Delhi|Mumbai|Bengaluru|Chennai|Kolkata|Hyderabad|Pune|Ahmedabad|"
    r"Washington|London|New York|Geneva|Paris|Sydney|Beijing|"
    r"HT Correspondent|HT News Desk|TNN|PTI|ANI|Reuters|AP)\s*(?:\([^)]+\))?\s*[:-]\s*",
    re.IGNORECASE,
)

_FACT_PARTIAL_OR_OUTDATED_PATTERNS = re.compile(
    r"\b(?:partially true|partly true|mostly false|half true|misleading|"
    r"missing context|out of context|lacks context|needs context|outdated|"
    r"old video|old photo|years old|archived|exaggerates|overstates)\b",
    re.IGNORECASE,
)

_FACT_POSITIVE_PATTERNS = re.compile(
    r"\b(?:confirmed|verified|official release|officially announced|passed into law|"
    r"cleared bills|fact[- ]check:\s*true|published data shows|agency confirmed|"
    r"approved by|signed into law|researchers found|study published)\b",
    re.IGNORECASE,
)

_MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_DATE_MD_RE1 = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*,\s*((?:19|20)\d{2}))?\b",
    re.IGNORECASE,
)
_DATE_MD_RE2 = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"(?:\s*,?\s*((?:19|20)\d{2}))?\b",
    re.IGNORECASE,
)
_DATE_ISO_RE = re.compile(r"\b((?:19|20)\d{2})-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])\b")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

_RECENCY_PATTERN = re.compile(
    r"\b(?:today|tonight|yesterday|this morning|this evening|this week|last night|"
    r"just announced|just happened|breaking(?:\s+tonight|\s+now|\s+news)?|"
    r"currently unfolding|hours ago|minutes ago)\b",
    re.IGNORECASE,
)
_FUTURE_MODALS_RE = re.compile(
    r"\b(?:will|would|could|should|may|might|expected|plan(?:s|ned|ning)?|scheduled|"
    r"forecast|projected|target(?:s|ing)?|aims?|set to|due to|by\s+(?:19|20)\d{2}|"
    r"until\s+(?:19|20)\d{2}|upcoming|next\s+(?:year|month|week))\b",
    re.IGNORECASE,
)
_PAST_COMPLETED_VERBS_RE = re.compile(
    r"\b(?:declared|announced|passed|launched|confirmed|signed|died|killed|resigned|"
    r"occurred|happened|approved|banned|won|lost|arrested|convicted|elected|born|"
    r"landed|emerged|erupted|collapsed|struck|voted)\b",
    re.IGNORECASE,
)
_STRICT_HISTORICAL_VERBS_RE = re.compile(
    r"\b(?:died|killed|erupted|collapsed|struck|resigned|born|occurred|happened)\b",
    re.IGNORECASE,
)
_FUTURE_CONTEXT_NOUNS_RE = re.compile(
    r"\b(?:budget|roadmap|target|targets|vision|world cup|olympics|games|tournament|"
    r"election|elections|summit|expo|mission|project|plan|plans|deadline|contract|"
    r"deal|agreement|policy|agenda|framework|schedule|initiative)\b",
    re.IGNORECASE,
)

_WORD_NUMBER_VALUES: Dict[str, float] = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0, "fourteen": 14.0,
    "fifteen": 15.0, "sixteen": 16.0, "seventeen": 17.0, "eighteen": 18.0,
    "nineteen": 19.0, "twenty": 20.0, "thirty": 30.0, "forty": 40.0,
    "fifty": 50.0, "sixty": 60.0, "seventy": 70.0, "eighty": 80.0, "ninety": 90.0,
}

_PLACE_ALIAS_GROUPS: List[Set[str]] = [
    {"us", "usa", "united states", "america"},
    {"uk", "united kingdom", "britain", "england"},
    {"india", "bharat"},
    {"delhi", "new delhi"},
    {"bengaluru", "bangalore"},
]

_NEGATION_CUE_RE = re.compile(
    r"\b(?:not|never|no longer|neither|nor|without|did not|didn't|does not|doesn't|"
    r"has not|hasn't|have not|haven't|will not|won't|cannot|can't|unable to|"
    r"failed to|refused to)\b",
    re.IGNORECASE,
)

_APPROX_HEDGE_WORDS = {
    "about", "nearly", "around", "roughly", "almost", "approximately",
    "over", "more", "above", "below", "under", "least", "up",
}

_SCALE_FACTORS = {
    "thousand": 1_000.0,
    "million": 1_000_000.0,
    "billion": 1_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
}

_UNIT_SYNONYMS = {
    "%": "percent",
    "percent": "percent",
    "$": "usd",
    "usd": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "inr": "inr",
    "₹": "inr",
    "rupee": "inr",
    "rupees": "inr",
    "rs": "inr",
    "€": "eur",
    "eur": "eur",
    "euro": "eur",
    "euros": "eur",
    "£": "gbp",
    "gbp": "gbp",
    "pound": "gbp",
    "pounds": "gbp",
    "day": "days",
    "days": "days",
    "hour": "hours",
    "hours": "hours",
    "month": "months",
    "months": "months",
    "year": "years",
    "years": "years",
    "death": "deaths",
    "deaths": "deaths",
    "case": "cases",
    "cases": "cases",
    "hostage": "hostages",
    "hostages": "hostages",
    "person": "people",
    "people": "people",
    "gunman": "gunmen",
    "gunmen": "gunmen",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
}

_KNOWN_PLACES_AND_ORGS: Dict[str, str] = {
    # Countries
    "india": "country", "usa": "country", "united states": "country", "america": "country",
    "uk": "country", "united kingdom": "country", "britain": "country", "england": "country",
    "china": "country", "russia": "country", "australia": "country", "canada": "country",
    "france": "country", "germany": "country", "japan": "country", "pakistan": "country",
    "bangladesh": "country", "israel": "country", "ukraine": "country", "brazil": "country",
    "mexico": "country", "iran": "country", "italy": "country", "spain": "country",
    # Major Cities
    "new delhi": "city", "delhi": "city", "mumbai": "city", "bengaluru": "city", "bangalore": "city",
    "chennai": "city", "kolkata": "city", "hyderabad": "city", "pune": "city",
    "sydney": "city", "melbourne": "city", "london": "city", "paris": "city", "berlin": "city",
    "washington": "city", "new york": "city", "beijing": "city", "tokyo": "city", "moscow": "city",
    "ottawa": "city", "toronto": "city", "geneva": "city", "brussels": "city",
    # Major Institutions / Agencies
    "who": "org", "un": "org", "unesco": "org", "unicef": "org", "imf": "org",
    "nato": "org", "nasa": "org", "isro": "org", "esa": "org", "rbi": "org",
    "federal reserve": "org", "cdc": "org", "fda": "org", "fbi": "org", "cia": "org",
    "supreme court": "org", "parliament": "org", "congress": "org", "white house": "org",
}


def classify_source_domain(url_or_domain: str) -> Tuple[Optional[int], str, str]:
    """
    Classifies a URL or domain against the 5-Tier Credible Source Registry.
    Returns (tier_number_or_None, tier_label, normalized_domain).
    """
    raw = (url_or_domain or "").strip().lower()
    if not raw:
        return None, "Unknown Source", ""

    if "://" in raw:
        parsed = urllib.parse.urlparse(raw)
        host = parsed.netloc.lower()
    else:
        host = raw.split("/")[0]

    host = host.split(":")[0]
    if host.startswith("www."):
        host = host[4:]

    for tier_num in (1, 2, 3, 4, 5):
        spec = TIER_DEFINITIONS[tier_num]
        domains = spec["domains"]
        suffixes = spec["suffixes"]
        if host in domains or any(host.endswith("." + d) for d in domains):
            return tier_num, spec["label"], host
        if suffixes and any(host.endswith(suf) for suf in suffixes):
            return tier_num, spec["label"], host

    if host in _SUPPLEMENTARY_DOMAINS or host.endswith(".wikipedia.org"):
        return 6, "Supplementary Encyclopedia Reference", host

    return None, "Unverified / General Web Domain", host


def extract_entities_and_claims(article_text: str, max_claims: int = 4) -> Dict[str, Any]:
    """
    Extracts structured entities (names/orgs/locations, dates, statistics, key events)
    and prioritizes up to `max_claims` verifiable factual statements from an article.
    """
    text = re.sub(r"\s+", " ", (article_text or "").strip())
    if not text:
        return {"entities": {}, "claims": []}

    # Named entities: capitalized multi-word spans or acronyms (excluding sentence-leading articles)
    raw_caps = re.findall(r"\b(?:[A-Z][a-zA-Z0-9&.'-]{1,}(?:\s+[A-Z][a-zA-Z0-9&.'-]{1,}){0,4}|[A-Z]{2,6})\b", text)
    skip_caps = {"The", "This", "That", "These", "Those", "When", "Where", "What", "While", "After", "Before", "Under", "According", "Breaking", "However", "Although"}
    entities_list: List[str] = []
    seen_ent = set()
    for ent in raw_caps:
        clean_e = ent.strip(".,;:!?\"'()[]")
        if not clean_e or clean_e in skip_caps or len(clean_e) < 2:
            continue
        low = clean_e.lower()
        if low not in seen_ent:
            seen_ent.add(low)
            entities_list.append(clean_e)

    dates = sorted(set(m.strip() for m in _DATE_PATTERN.findall(text)), key=lambda s: s.lower())
    stats = sorted(set(m.strip() for m in _STAT_PATTERN.findall(text)), key=lambda s: s.lower())
    events = sorted(set(m.lower().strip() for m in _EVENT_VERB_PATTERN.findall(text)))
    quotations = [
        re.sub(r"\s+", " ", q).strip()
        for q in re.findall(r'["“]([^"”]{4,400})["”]', text)
        if q.strip()
    ]

    # Extract headline (first line if multi-line, else first sentence)
    raw_lines = [ln.strip() for ln in (article_text or "").splitlines() if ln.strip()]
    raw_sents_preview = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(\[])", text)
    headline = raw_lines[0] if len(raw_lines) > 1 else (raw_sents_preview[0].strip() if raw_sents_preview else text[:160])

    # Sentence segmentation preserving common abbreviations / decimals
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text)
    sentences = [s.strip() for s in raw_sents if len(s.strip()) >= 12]
    if not sentences and len(text) >= 10:
        sentences = [text]

    scored_claims: List[Tuple[float, str, Dict[str, Any]]] = []
    for idx_sent, sent in enumerate(sentences):
        sent_stats = _STAT_PATTERN.findall(sent)
        sent_dates = _DATE_PATTERN.findall(sent)
        sent_verbs = _EVENT_VERB_PATTERN.findall(sent)
        sent_ents = [e for e in entities_list if re.search(rf"\b{re.escape(e)}\b", sent)]

        word_cnt = len(sent.split())
        lead_boost = 2.5 if idx_sent == 0 else 0.0
        score = (
            lead_boost
            + len(sent_ents) * 2.0
            + len(sent_stats) * 2.5
            + len(sent_dates) * 1.5
            + len(sent_verbs) * 1.8
            + min(word_cnt, 35) * 0.08
        )
        # Fall back to top article-level entities if this sentence references pronouns
        eff_ents = sent_ents if sent_ents else entities_list[:3]
        scored_claims.append((
            score,
            sent,
            {
                "entities": eff_ents[:6],
                "statistics": sent_stats[:4],
                "dates": sent_dates[:4],
                "event_verbs": list(dict.fromkeys([v.lower() for v in sent_verbs]))[:4],
            },
        ))

    scored_claims.sort(key=lambda x: x[0], reverse=True)
    selected = []
    for idx, (sc, sent_text, meta) in enumerate(scored_claims[:max_claims], start=1):
        selected.append({
            "claim_id": f"C{idx}",
            "claim_text": sent_text,
            "salience_score": round(sc, 2),
            "search_query": _build_search_query(sent_text, meta),
            **meta,
        })

    return {
        "entities": {
            "headline": headline[:240],
            "named_entities": entities_list[:12],
            "dates": dates[:8],
            "statistics": stats[:8],
            "event_actions": events[:8],
            "quotations": quotations[:6],
        },
        "claims": selected,
    }


def _build_search_query(claim_text: str, meta: Dict[str, Any], max_terms: int = 6) -> str:
    """Constructs a high-recall keyword query stripping wire datelines and prioritizing entities & numbers."""
    cleaned_claim = _DATELINE_PREFIX_PATTERN.sub("", claim_text or "").strip()
    query_skip = _STOPWORDS | {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "today", "yesterday", "tonight", "percent", "decided", "amid", "keeping", "according",
    }
    parts: List[str] = []
    seen: Set[str] = set()

    for token_group in (meta.get("entities", []), meta.get("statistics", [])):
        for item in token_group:
            for w in re.findall(r"[A-Za-z0-9.%$-]+", str(item)):
                wl = w.lower()
                if wl not in query_skip and wl not in seen and len(wl) >= 2:
                    seen.add(wl)
                    parts.append(w)
                if len(parts) >= max(3, max_terms - 2):
                    break
            if len(parts) >= max(3, max_terms - 2):
                break

    for w in re.findall(r"[A-Za-z0-9'.-]+", cleaned_claim):
        wl = w.lower()
        if wl not in query_skip and wl not in seen and len(wl) >= 3:
            seen.add(wl)
            parts.append(w)
        if len(parts) >= max_terms:
            break

    return " ".join(parts[:max_terms])


def _build_anchor_query(
    claim_text: str,
    meta: Dict[str, Any],
    max_terms: int = 5,
    strip_places: bool = False,
) -> str:
    """
    Constructs a date-free, number-free, negation-free anchor query (and optionally
    strips known places/organizations) so that even if a user alters a year, month/day,
    number, negation, city/org, or breaking timeline tag on real news, credible sources
    describing the underlying real event are still retrieved for comparison.
    """
    cleaned_claim = _DATELINE_PREFIX_PATTERN.sub("", claim_text or "").strip()
    cleaned_claim = _RECENCY_PATTERN.sub(" ", cleaned_claim)
    skip_words = set(_STOPWORDS) | set(_MONTH_MAP.keys()) | {
        "never", "without", "longer", "still", "breaking", "tonight", "today",
        "yesterday", "morning", "week", "month", "year", "years", "failed", "refused",
    }
    if strip_places:
        for p in _KNOWN_PLACES_AND_ORGS:
            for pw in p.split():
                skip_words.add(pw.lower())

    parts: List[str] = []
    seen: Set[str] = set()

    for ent in meta.get("entities", []):
        for w in re.findall(r"[A-Za-z0-9'-]+", str(ent)):
            wl = w.lower()
            if wl not in skip_words and wl not in seen and not wl.isdigit() and len(wl) >= 2:
                seen.add(wl)
                parts.append(w)
            if len(parts) >= max(3, max_terms - 1):
                break
        if len(parts) >= max(3, max_terms - 1):
            break

    for w in re.findall(r"[A-Za-z][A-Za-z'-]+", cleaned_claim):
        wl = w.lower()
        if wl not in skip_words and wl not in seen and len(wl) >= 3:
            seen.add(wl)
            parts.append(w)
        if len(parts) >= max_terms:
            break

    return " ".join(parts[:max_terms])


def _check_internal_timeline_consistency(article_text: str) -> List[str]:
    """
    Detects deterministic calendar impossibilities, future-dated past events, or internal
    chronological inversions within the submitted article itself (works online & offline).
    """
    text = re.sub(r"\s+", " ", (article_text or "").strip())
    if not text:
        return []

    issues: List[str] = []
    now_utc = datetime.now(timezone.utc)

    # 1. Impossible calendar dates (e.g., February 30, April 31)
    max_days = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
    for m_str, d_str, y_str in _DATE_MD_RE1.findall(text):
        m_num = _MONTH_MAP.get(m_str.lower(), 0)
        d_num = int(d_str)
        if m_num and d_num > max_days[m_num]:
            issues.append(f"Impossible calendar date '{m_str} {d_str}' (month {m_num} has at most {max_days[m_num]} days).")
        elif m_num == 2 and d_num == 29 and y_str:
            y = int(y_str)
            if not ((y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)):
                issues.append(f"Impossible leap-year date 'February 29, {y}' ({y} is not a leap year).")

    for d_str, m_str, y_str in _DATE_MD_RE2.findall(text):
        m_num = _MONTH_MAP.get(m_str.lower(), 0)
        d_num = int(d_str)
        if m_num and d_num > max_days[m_num]:
            issues.append(f"Impossible calendar date '{d_str} {m_str}'.")
        elif m_num == 2 and d_num == 29 and y_str:
            y = int(y_str)
            if not ((y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)):
                issues.append(f"Impossible leap-year date '{d_str} February {y}'.")

    # 2. Past-tense event bound to a future year or future month, or recency + distant year
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sent in sentences:
        years_in_sent = [int(y) for y in _YEAR_RE.findall(sent)]
        has_past_verb = bool(_PAST_COMPLETED_VERBS_RE.search(sent))
        has_future_modal = bool(_FUTURE_MODALS_RE.search(sent))
        has_future_context = has_future_modal or (
            bool(_FUTURE_CONTEXT_NOUNS_RE.search(sent))
            and not bool(_STRICT_HISTORICAL_VERBS_RE.search(sent))
        )

        if has_past_verb and not has_future_context:
            for yr in years_in_sent:
                if yr > now_utc.year:
                    issues.append(
                        f"Timeline anomaly: completed past-tense event references future year {yr} "
                        f"(current UTC year is {now_utc.year})."
                    )
            for m_str, d_str, y_str in _DATE_MD_RE1.findall(sent):
                if y_str and int(y_str) == now_utc.year:
                    m_num = _MONTH_MAP.get(m_str.lower(), 0)
                    d_num = int(d_str)
                    if m_num > now_utc.month or (m_num == now_utc.month and d_num > now_utc.day + 1):
                        issues.append(
                            f"Timeline anomaly: past-tense statement claims event occurred on future date "
                            f"'{m_str} {d_str}, {y_str}'."
                        )

        # Recency word immediately paired with old explicit year ("Yesterday in May 2021")
        m_rec_old = re.search(
            r"\b(?:today|tonight|yesterday|this morning|last night)\b[^.!?]{0,25}\bin\s+((?:19|20)\d{2})\b",
            sent,
            re.IGNORECASE,
        )
        if m_rec_old:
            old_yr = int(m_rec_old.group(1))
            if old_yr <= now_utc.year - 2:
                issues.append(
                    f"Internal timeline contradiction: current-day marker paired with historical year {old_yr}."
                )

    # 3. Biographical died-before-born inversion
    died_yrs = [int(m.group(1)) for m in re.finditer(r"\bdied\b[^.!?]{0,40}\bin\s+((?:19|20)\d{2})\b", text, re.IGNORECASE)]
    born_yrs = [int(m.group(1)) for m in re.finditer(r"\bborn\b[^.!?]{0,40}\bin\s+((?:19|20)\d{2})\b", text, re.IGNORECASE)]
    if died_yrs and born_yrs and min(died_yrs) < max(born_yrs):
        issues.append(f"Chronological impossibility: death year ({min(died_yrs)}) precedes birth year ({max(born_yrs)}).")

    return list(dict.fromkeys(issues))


def _extract_factual_slots(text: str) -> Dict[str, Any]:
    """
    Extracts structured factual anchors (years, month-days, scaled numeric quantities,
    negation/polarity cues, antonym group hits, and known places/orgs) for fine-grained
    manipulation detection.
    """
    raw = text or ""
    years = {int(y) for y in _YEAR_RE.findall(raw)}

    month_days: Set[Tuple[int, int]] = set()
    date_spans: List[Tuple[int, int]] = []
    for m in _DATE_MD_RE1.finditer(raw):
        mon = _MONTH_MAP.get(m.group(1).lower(), 0)
        day = int(m.group(2))
        if mon and 1 <= day <= 31:
            month_days.add((mon, day))
            date_spans.append((m.start(), m.end()))
    for m in _DATE_MD_RE2.finditer(raw):
        day = int(m.group(1))
        mon = _MONTH_MAP.get(m.group(2).lower(), 0)
        if mon and 1 <= day <= 31:
            month_days.add((mon, day))
            date_spans.append((m.start(), m.end()))
    for m in _DATE_ISO_RE.finditer(raw):
        years.add(int(m.group(1)))
        month_days.add((int(m.group(2)), int(m.group(3))))
        date_spans.append((m.start(), m.end()))

    # Extract quantities while avoiding years & date numbers (supports ₹/$/€/£, comma-grouped '1,000' and arbitrary units)
    quantities: List[Dict[str, Any]] = []
    q_pattern = re.compile(
        r"(₹\s?|\$\s?|€\s?|£\s?|Rs\.?\s?|INR\s?)?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
        r"(percent|%|thousand|million|billion|trillion|lakh|lakhs|crore|crores|[a-zA-Z]{2,18})?\b",
        re.IGNORECASE,
    )
    for m in q_pattern.finditer(raw):
        pos = m.start()
        if any(s <= pos <= e for s, e in date_spans):
            continue
        prefix = (m.group(1) or "").strip().lower()
        num_str = m.group(2).replace(",", "")
        suffix = (m.group(3) or "").strip().lower()

        if suffix in _MONTH_MAP or suffix in _STOPWORDS:
            suffix = ""

        if not prefix and not suffix:
            # Skip standalone 4-digit years (handled by date comparator)
            if re.match(r"^(?:19|20)\d{2}$", num_str):
                continue

        try:
            base_val = float(num_str)
        except ValueError:
            continue

        scale = _SCALE_FACTORS.get(suffix, 1.0)
        scaled_val = base_val * scale
        if prefix.startswith("$"):
            unit_norm = "usd"
        elif prefix.startswith("₹") or prefix.startswith("rs") or prefix.startswith("inr"):
            unit_norm = "inr"
        elif prefix.startswith("€"):
            unit_norm = "eur"
        elif prefix.startswith("£"):
            unit_norm = "gbp"
        elif suffix in _SCALE_FACTORS:
            # Check trailing unit after scale word (e.g. "$50 million" or "5 billion people")
            tail = raw[m.end():m.end() + 25].lower()
            tail_word_m = re.match(r"\s+([a-z]+)", tail)
            tail_w = tail_word_m.group(1) if tail_word_m else ""
            unit_norm = _UNIT_SYNONYMS.get(tail_w, "count")
        else:
            unit_norm = _UNIT_SYNONYMS.get(suffix, suffix or "count")

        win_left = raw[max(0, m.start() - 25):m.start()].lower()
        win_right = raw[m.end():min(len(raw), m.end() + 25)].lower()
        ctx_words = {
            w for w in re.findall(r"[a-z]{3,}", f"{win_left} {win_right}")
            if w not in _STOPWORDS
        }
        hedged = any(hw in win_left.split()[-3:] for hw in _APPROX_HEDGE_WORDS)

        quantities.append({
            "raw": m.group(0).strip(),
            "scaled_val": scaled_val,
            "unit": unit_norm,
            "context_words": ctx_words,
            "hedged": hedged,
        })

    # Also extract standalone word-numbers paired with scale words or countable units
    word_num_alts = "|".join(_WORD_NUMBER_VALUES.keys())
    wq_pattern = re.compile(
        rf"\b({word_num_alts})\s+(thousand|million|billion|trillion|lakh|lakhs|crore|crores|percent|[a-z]{{2,18}})\b",
        re.IGNORECASE,
    )
    for wm in wq_pattern.finditer(raw):
        w_word = wm.group(1).lower()
        w_next = wm.group(2).lower()
        if w_next in _STOPWORDS or w_next in _MONTH_MAP:
            continue
        if w_word == "one" and w_next not in _SCALE_FACTORS and w_next not in _UNIT_SYNONYMS:
            continue
        base_val = _WORD_NUMBER_VALUES[w_word]
        scale = _SCALE_FACTORS.get(w_next, 1.0)
        scaled_val = base_val * scale
        if w_next in _SCALE_FACTORS:
            tail = raw[wm.end():wm.end() + 25].lower()
            tail_m = re.match(r"\s+([a-z]+)", tail)
            tail_w = tail_m.group(1) if tail_m else ""
            unit_norm = _UNIT_SYNONYMS.get(tail_w, "count")
        else:
            unit_norm = _UNIT_SYNONYMS.get(w_next, w_next)
        win_left = raw[max(0, wm.start() - 25):wm.start()].lower()
        win_right = raw[wm.end():min(len(raw), wm.end() + 25)].lower()
        ctx_words = {
            w for w in re.findall(r"[a-z]{3,}", f"{win_left} {win_right}")
            if w not in _STOPWORDS
        }
        hedged = any(hw in win_left.split()[-3:] for hw in _APPROX_HEDGE_WORDS)
        quantities.append({
            "raw": wm.group(0).strip(),
            "scaled_val": scaled_val,
            "unit": unit_norm,
            "context_words": ctx_words,
            "hedged": hedged,
        })

    tokens_lower = set(re.findall(r"[a-z]+(?:'[a-z]+)?", raw.lower()))
    antonyms: Dict[str, Tuple[str, str]] = {}
    antonym_hits: Dict[str, Set[str]] = {}
    for grp_name, pos_set, neg_set in SEMANTIC_OPPOSITE_GROUPS:
        pos_hit = next((w for w in pos_set if w in tokens_lower), None)
        neg_hit = next((w for w in neg_set if w in tokens_lower), None)
        if pos_hit or neg_hit:
            poles: Set[str] = set()
            if pos_hit:
                poles.add("pos")
            if neg_hit:
                poles.add("neg")
            antonym_hits[grp_name] = poles
        if pos_hit and not neg_hit:
            antonyms[grp_name] = ("pos", pos_hit)
        elif neg_hit and not pos_hit:
            antonyms[grp_name] = ("neg", neg_hit)

    has_no_longer = bool(re.search(r"\bno longer\b", raw, re.IGNORECASE))
    has_still = bool(re.search(r"\bstill\b", raw, re.IGNORECASE))
    neg_match = _NEGATION_CUE_RE.search(raw)
    has_negation = bool(neg_match) and not has_no_longer
    negation_context: Set[str] = set()
    if has_negation and neg_match is not None:
        neg_span = raw[max(0, neg_match.start() - 20):min(len(raw), neg_match.end() + 30)].lower()
        negation_context = {
            w[:5] for w in re.findall(r"[a-z]{4,}", neg_span)
            if w not in _STOPWORDS
        }

    place_org_slots: Dict[str, str] = {}
    raw_lower = raw.lower()
    for term, cat in _KNOWN_PLACES_AND_ORGS.items():
        if re.search(rf"\b{re.escape(term)}\b", raw_lower):
            place_org_slots[term] = cat

    ordered_entities: List[str] = []
    seen_ord: Set[str] = set()
    _weekdays = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
    for ent_tok in re.findall(r"\b[A-Z][a-zA-Z0-9'-]{1,}\b|\b[A-Z]{2,6}\b", raw):
        el = ent_tok.lower()
        if el in _COMMON_SENTENCE_STARTERS or el in _MONTH_MAP or el in _weekdays or el in _STOPWORDS:
            continue
        if el not in seen_ord:
            seen_ord.add(el)
            ordered_entities.append(el)

    return {
        "years": years,
        "month_days": month_days,
        "quantities": quantities,
        "antonyms": antonyms,
        "antonym_hits": antonym_hits,
        "has_no_longer": has_no_longer,
        "has_still": has_still,
        "has_negation": has_negation,
        "negation_context": negation_context,
        "has_recency": bool(_RECENCY_PATTERN.search(raw)),
        "place_org_slots": place_org_slots,
        "ordered_entities": ordered_entities,
        "has_swap_verb": bool(tokens_lower & _ROLE_SWAP_VERBS),
    }


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with urllib.request.urlopen(req, timeout=DEFAULT_HTTP_TIMEOUT) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _http_post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    req_headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=DEFAULT_HTTP_TIMEOUT) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)


def _http_get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
    with urllib.request.urlopen(req, timeout=DEFAULT_HTTP_TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _clean_html_text(raw_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw_html or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _query_google_factcheck_api(query: str, api_key: str) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    """Queries official Google Fact Check Tools API when GOOGLE_FACTCHECK_API_KEY is configured."""
    params = urllib.parse.urlencode({"query": query, "languageCode": "en", "pageSize": 5, "key": api_key})
    url = f"https://factchecktools.googleapis.com/v1alpha1/claims:search?{params}"
    try:
        data = _http_get_json(url)
        results: List[Dict[str, Any]] = []
        for claim_obj in data.get("claims", [])[:5]:
            claim_reviewed = claim_obj.get("text", "")
            for rev in claim_obj.get("claimReview", [])[:2]:
                pub = rev.get("publisher", {}) or {}
                pub_name = pub.get("name") or pub.get("site") or "Fact-Check Publisher"
                rev_url = rev.get("url", "")
                if not rev_url:
                    continue
                tier, tier_label, domain = classify_source_domain(rev_url)
                if tier is None and pub.get("site"):
                    tier, tier_label, domain = classify_source_domain(pub.get("site", ""))
                if tier is None:
                    tier = 4
                    tier_label = TIER_DEFINITIONS[4]["label"]

                results.append({
                    "provider": "Google Fact Check API",
                    "title": rev.get("title") or claim_reviewed,
                    "snippet": f"Claim reviewed: {claim_reviewed} | Rating: {rev.get('textualRating', 'Unrated')}",
                    "explicit_rating": rev.get("textualRating", ""),
                    "url": rev_url,
                    "source_name": pub_name,
                    "source_domain": domain or pub.get("site", ""),
                    "tier": tier,
                    "tier_label": tier_label,
                    "published_date": (rev.get("reviewDate") or "")[:10] or "Not listed",
                })
        return True, results, None
    except Exception as e:
        return False, [], str(e)


def _query_serper_api(query: str, api_key: str) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    """Queries Serper Google Search API scoped toward Tier 1-5 credible domains."""
    scoped_query = (
        f"{query} (site:gov OR site:who.int OR site:un.org OR site:reuters.com OR "
        f"site:bbc.com OR site:apnews.com OR site:snopes.com OR site:factcheck.org OR "
        f"site:altnews.in OR site:politifact.com OR site:nature.com)"
    )
    try:
        data = _http_post_json(
            "https://google.serper.dev/search",
            {"q": scoped_query, "num": 6},
            headers={"X-API-KEY": api_key},
        )
        results: List[Dict[str, Any]] = []
        for item in data.get("organic", [])[:6]:
            link = item.get("link", "")
            tier, tier_label, domain = classify_source_domain(link)
            if tier is None or tier > 5:
                continue
            results.append({
                "provider": "Serper Search API",
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "explicit_rating": "",
                "url": link,
                "source_name": domain,
                "source_domain": domain,
                "tier": tier,
                "tier_label": tier_label,
                "published_date": item.get("date") or "Not listed",
            })
        return True, results, None
    except Exception as e:
        return False, [], str(e)


def _query_tavily_api(query: str, api_key: str) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    """Queries Tavily API scoped toward Tier 1-5 credible domains."""
    include_domains = [
        "reuters.com", "bbc.com", "apnews.com", "who.int", "un.org",
        "snopes.com", "factcheck.org", "altnews.in", "politifact.com",
        "cdc.gov", "nasa.gov", "nih.gov", "nature.com", "science.org",
    ]
    try:
        data = _http_post_json(
            "https://api.tavily.com/search",
            {
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 6,
                "include_domains": include_domains,
            },
        )
        results: List[Dict[str, Any]] = []
        for item in data.get("results", [])[:6]:
            link = item.get("url", "")
            tier, tier_label, domain = classify_source_domain(link)
            if tier is None or tier > 5:
                continue
            results.append({
                "provider": "Tavily Search API",
                "title": item.get("title", ""),
                "snippet": (item.get("content") or "")[:350],
                "explicit_rating": "",
                "url": link,
                "source_name": domain,
                "source_domain": domain,
                "tier": tier,
                "tier_label": tier_label,
                "published_date": item.get("published_date") or "Not listed",
            })
        return True, results, None
    except Exception as e:
        return False, [], str(e)


_DIRECT_RSS_FEEDS = [
    ("Hindustan Times India", "https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml", "hindustantimes.com", 3),
    ("Hindustan Times World", "https://www.hindustantimes.com/feeds/rss/world-news/rssfeed.xml", "hindustantimes.com", 3),
    ("Times of India Top", "https://timesofindia.indiatimes.com/rssfeedstopstories.cms", "timesofindia.indiatimes.com", 3),
    ("Times of India India", "https://timesofindia.indiatimes.com/rssfeeds/-2128936835.cms", "timesofindia.indiatimes.com", 3),
    ("The Hindu National", "https://www.thehindu.com/news/national/feeder/default.rss", "thehindu.com", 3),
    ("BBC Top Stories", "https://feeds.bbci.co.uk/news/rss.xml", "bbc.com", 3),
    ("BBC World News", "https://feeds.bbci.co.uk/news/world/rss.xml", "bbc.com", 3),
    ("NPR News", "https://feeds.npr.org/1001/rss.xml", "npr.org", 3),
    ("UN News Global", "https://news.un.org/feed/subscribe/en/news/all/rss.xml", "news.un.org", 2),
    ("WHO News", "https://www.who.int/rss-feeds/news-english.xml", "who.int", 2),
]

_DIRECT_FEED_CACHE: Dict[str, Any] = {"fetched_ts": 0.0, "items": []}
_RSS_QUERY_CACHE: Dict[str, Tuple[float, Tuple[bool, List[Dict[str, Any]], Optional[str]]]] = {}


def _fetch_single_direct_feed(
    feed_spec: Tuple[str, str, str, int],
) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    src_name, feed_url, default_dom, tier_num = feed_spec
    items: List[Dict[str, Any]] = []
    try:
        xml_text = _http_get_text(feed_url)
        root = ET.fromstring(xml_text)
        for item in root.findall("./channel/item")[:15]:
            title = _clean_html_text(item.findtext("title", ""))
            link = (item.findtext("link", "") or "").strip()
            desc = _clean_html_text(item.findtext("description", ""))
            pub_raw = (item.findtext("pubDate", "") or "").strip()
            pub_date_fmt = "Not listed"
            if pub_raw:
                try:
                    pub_date_fmt = parsedate_to_datetime(pub_raw).strftime("%Y-%m-%d")
                except Exception:
                    pub_date_fmt = pub_raw[:16]
            if title and link:
                items.append({
                    "provider": f"Direct Breaking RSS ({src_name})",
                    "title": title,
                    "snippet": desc or title,
                    "explicit_rating": "",
                    "url": link,
                    "source_name": src_name,
                    "source_domain": default_dom,
                    "tier": tier_num,
                    "tier_label": TIER_DEFINITIONS[tier_num]["label"],
                    "published_date": pub_date_fmt,
                })
        return True, items, None
    except Exception as e:
        return False, [], f"{src_name}: {e}"


def _get_direct_breaking_feed_items() -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    """
    Retrieves and 10-minute-caches live breaking RSS headlines from Tier 2-3 feeds
    concurrently so breaking news does not block request threads.
    """
    now_ts = time.time()
    with _VERIFIER_CACHE_LOCK:
        if _DIRECT_FEED_CACHE["items"] and (now_ts - _DIRECT_FEED_CACHE["fetched_ts"] < 600.0):
            return True, list(_DIRECT_FEED_CACHE["items"]), None

    items: List[Dict[str, Any]] = []
    any_ok = False
    errs: List[str] = []

    pool = ThreadPoolExecutor(max_workers=6)
    try:
        futures = [pool.submit(_fetch_single_direct_feed, spec) for spec in _DIRECT_RSS_FEEDS]
        try:
            for fut in as_completed(futures, timeout=DEFAULT_HTTP_TIMEOUT + 1.5):
                try:
                    ok, feed_items, err = fut.result()
                    if ok:
                        any_ok = True
                        items.extend(feed_items)
                    elif err:
                        errs.append(err)
                except Exception as e:
                    errs.append(str(e))
        except Exception as e:
            errs.append(str(e))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if any_ok:
        with _VERIFIER_CACHE_LOCK:
            _DIRECT_FEED_CACHE["fetched_ts"] = time.time()
            _DIRECT_FEED_CACHE["items"] = items

    return any_ok, items, ("; ".join(errs) if not any_ok and errs else None)


def _fetch_google_news_edition(
    task: Tuple[str, str, str, str, str],
) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    gl, hl, ceid, provider_label, scoped_q = task
    params = urllib.parse.urlencode({"q": scoped_q, "hl": hl, "gl": gl, "ceid": ceid})
    rss_url = f"https://news.google.com/rss/search?{params}"
    collected: List[Dict[str, Any]] = []
    try:
        xml_text = _http_get_text(rss_url)
        root = ET.fromstring(xml_text)
        for item in root.findall("./channel/item")[:10]:
            title = _clean_html_text(item.findtext("title", ""))
            link = (item.findtext("link", "") or "").strip()
            desc = _clean_html_text(item.findtext("description", ""))
            pub_raw = (item.findtext("pubDate", "") or "").strip()

            source_el = item.find("source")
            source_name = _clean_html_text(source_el.text) if source_el is not None and source_el.text else ""
            source_home = source_el.attrib.get("url", "") if source_el is not None else ""

            tier, tier_label, domain = classify_source_domain(source_home or link)
            if tier is None or tier > 5:
                pub_candidates = [source_name.lower()] if source_name else []
                title_pub_m = re.search(r"\s+-\s+([^-]{2,50})$", title)
                if title_pub_m:
                    pub_candidates.append(title_pub_m.group(1).strip().lower())
                matched_pub = None
                for low_pub in pub_candidates:
                    for pub_kw, pub_tier, pub_dom in _PUBLISHER_NAME_MAP:
                        if pub_kw in low_pub:
                            matched_pub = (pub_tier, TIER_DEFINITIONS[pub_tier]["label"], pub_dom)
                            break
                    if matched_pub:
                        break
                if matched_pub:
                    tier, tier_label, domain = matched_pub
                else:
                    continue

            pub_date_fmt = "Not listed"
            if pub_raw:
                try:
                    pub_date_fmt = parsedate_to_datetime(pub_raw).strftime("%Y-%m-%d")
                except Exception:
                    pub_date_fmt = pub_raw[:16]

            if link:
                collected.append({
                    "provider": f"{provider_label} [{gl}]",
                    "title": title,
                    "snippet": desc or title,
                    "explicit_rating": "",
                    "url": link,
                    "source_name": source_name or domain,
                    "source_domain": domain,
                    "tier": tier,
                    "tier_label": tier_label,
                    "published_date": pub_date_fmt,
                })
        return True, collected, None
    except Exception as e:
        return False, [], str(e)


def _query_google_news_rss(
    query: str,
    include_factcheck_pass: bool = True,
) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    """
    Zero-key live search using Google News RSS across US, India, and UK editions
    concurrently plus 10-minute-cached direct Tier 2-3 breaking RSS feeds,
    strictly filtered against the 5-Tier Credible Source Registry.
    """
    cache_key = f"{int(include_factcheck_pass)}::{query.strip().lower()}"
    now_ts = time.time()
    with _VERIFIER_CACHE_LOCK:
        cached = _RSS_QUERY_CACHE.get(cache_key)
        if cached and (now_ts - cached[0] < 600.0):
            ok_c, items_c, err_c = cached[1]
            return ok_c, list(items_c), err_c

    editions = [
        ("US", "en-US", "US:en"),
        ("IN", "en-IN", "IN:en"),
        ("GB", "en-GB", "GB:en"),
    ]
    tasks: List[Tuple[str, str, str, str, str]] = []
    for gl, hl, ceid in editions:
        tasks.append((gl, hl, ceid, "Google News RSS (Credible News & Official)", query))
        if include_factcheck_pass and gl != "GB":
            tasks.append((
                gl, hl, ceid,
                "Google News RSS (Fact-Checkers)",
                f'{query} ("fact check" OR hoax OR fake OR debunked)',
            ))

    any_success = False
    errors: List[str] = []
    collected: List[Dict[str, Any]] = []

    pool = ThreadPoolExecutor(max_workers=5)
    try:
        futures = [pool.submit(_fetch_google_news_edition, t) for t in tasks]
        try:
            for fut in as_completed(futures, timeout=DEFAULT_HTTP_TIMEOUT + 1.5):
                try:
                    ok_ed, ed_items, ed_err = fut.result()
                    if ok_ed:
                        any_success = True
                        collected.extend(ed_items)
                    elif ed_err:
                        errors.append(ed_err)
                except Exception as e:
                    errors.append(str(e))
        except Exception as e:
            errors.append(str(e))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # Merge cached breaking RSS feed headlines containing at least 2 query keywords
    q_words = [w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", query) if len(w) >= 3]
    try:
        dir_ok, dir_items, dir_err = _get_direct_breaking_feed_items()
    except Exception as e:
        dir_ok, dir_items, dir_err = False, [], str(e)
    if dir_ok:
        any_success = True
        for d_item in dir_items:
            hay = f"{d_item['title']} {d_item['snippet']}".lower()
            hits = sum(1 for w in q_words if w in hay)
            if hits >= min(2, len(q_words)):
                collected.append(d_item)
    elif dir_err:
        errors.append(dir_err)

    res_tuple = (any_success, collected, ("; ".join(errors) if not any_success and errors else None))
    with _VERIFIER_CACHE_LOCK:
        if len(_RSS_QUERY_CACHE) >= 128:
            oldest_k = next(iter(_RSS_QUERY_CACHE))
            _RSS_QUERY_CACHE.pop(oldest_k, None)
        _RSS_QUERY_CACHE[cache_key] = (time.time(), res_tuple)

    return res_tuple


def _query_crossref_api(query: str) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    """Zero-key lookup against CrossRef peer-reviewed academic publications (Tier 5)."""
    params = urllib.parse.urlencode({"query": query, "rows": 3})
    url = f"https://api.crossref.org/works?{params}"
    try:
        data = _http_get_json(url)
        items = (data.get("message", {}) or {}).get("items", [])
        results: List[Dict[str, Any]] = []
        for work in items[:3]:
            doi = work.get("DOI", "")
            titles = work.get("title") or []
            title = _clean_html_text(titles[0]) if titles else ""
            if not doi or not title:
                continue
            container = work.get("container-title") or []
            journal = container[0] if container else "Peer-Reviewed Publication"
            abstract = _clean_html_text(work.get("abstract") or "")[:320]
            date_parts = ((work.get("published-print") or work.get("published-online") or work.get("created") or {}).get("date-parts") or [[]])[0]
            pub_date = "-".join(str(x) for x in date_parts[:3]) if date_parts else "Not listed"

            results.append({
                "provider": "CrossRef Academic API",
                "title": title,
                "snippet": abstract or f"{title} ({journal})",
                "explicit_rating": "",
                "url": f"https://doi.org/{doi}",
                "source_name": journal,
                "source_domain": "doi.org",
                "tier": 5,
                "tier_label": TIER_DEFINITIONS[5]["label"],
                "published_date": pub_date,
            })
        return True, results, None
    except Exception as e:
        return False, [], str(e)


def _query_wikipedia_api(query: str) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    """Zero-key lookup against English Wikipedia API for supplementary context."""
    params = urllib.parse.urlencode({
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": 2,
        "format": "json",
    })
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    try:
        data = _http_get_json(url)
        hits = (data.get("query", {}) or {}).get("search", [])
        results: List[Dict[str, Any]] = []
        for hit in hits[:2]:
            title = hit.get("title", "")
            snippet = _clean_html_text(hit.get("snippet", ""))
            if not title:
                continue
            page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            results.append({
                "provider": "Wikipedia Reference API",
                "title": title,
                "snippet": snippet,
                "explicit_rating": "",
                "url": page_url,
                "source_name": "Wikipedia",
                "source_domain": "en.wikipedia.org",
                "tier": 6,
                "tier_label": "Supplementary Encyclopedia Reference",
                "published_date": (hit.get("timestamp") or "")[:10] or "Not listed",
            })
        return True, results, None
    except Exception as e:
        return False, [], str(e)


_CONCEPT_SYNONYM_MAP: Dict[str, str] = {
    "kept": "keep", "keeps": "keep", "keeping": "keep", "held": "keep", "holds": "keep",
    "holding": "keep", "maintained": "keep", "maintains": "keep", "leaves": "keep", "left": "keep",
    "unchanged": "unchanged", "steady": "unchanged", "flat": "unchanged",
    "easing": "ease", "eased": "ease", "moderated": "ease", "moderating": "ease", "cooled": "ease", "cools": "ease",
    "inflation": "inflation", "prices": "inflation", "price": "inflation",
    "lending": "rate", "interest": "rate", "benchmark": "rate", "repo": "rate", "rate": "rate", "rates": "rate",
    "announced": "announce", "announces": "announce", "unveiled": "announce", "unveils": "announce",
    "launched": "launch", "launches": "launch", "started": "launch",
    "approved": "approve", "approves": "approve", "passed": "approve", "cleared": "approve",
    "rejected": "reject", "rejects": "reject", "blocked": "reject", "vetoed": "reject",
    "firm": "company", "company": "company", "corporation": "company",
    "govt": "government", "government": "government", "ministry": "government",
    "central": "bank", "reserve": "bank", "bank": "bank",
}


def _tokenize_concepts(text: str) -> Tuple[Set[str], Set[str]]:
    """Extracts normalized tokens (preserving decimals and stripping possessives) and concept/stem keys."""
    norm = re.sub(r"['’]s\b", "", text or "")
    raw_toks = re.findall(r"\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9-]*", norm)
    tokens: Set[str] = set()
    concepts: Set[str] = set()
    for w in raw_toks:
        wl = w.lower()
        if wl in _STOPWORDS:
            continue
        if len(wl) >= 3 or any(ch.isdigit() for ch in wl):
            tokens.add(wl)
            mapped = _CONCEPT_SYNONYM_MAP.get(wl)
            if mapped:
                concepts.add(f"c:{mapped}")
            elif wl.isalpha() and len(wl) >= 5:
                concepts.add(f"s:{wl[:5]}")
            else:
                concepts.add(wl)
    return tokens, concepts


def _score_evidence_relevance_and_stance(
    claim: Dict[str, Any],
    ev: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluates how relevant an external source item is to the extracted claim and
    whether it SUPPORTS, CONTRADICTS, flags PARTIAL/OUTDATED, or is NEUTRAL.
    """
    claim_text = claim["claim_text"]
    ev_text = f"{ev.get('title', '')} {ev.get('snippet', '')} {ev.get('explicit_rating', '')}".strip()

    claim_tokens, claim_concepts = _tokenize_concepts(claim_text)
    ev_tokens, ev_concepts = _tokenize_concepts(ev_text)

    if not claim_tokens or not ev_tokens:
        return {**ev, "relevance": 0.0, "stance": "NEUTRAL", "stance_reason": "Empty comparison tokens."}

    entity_words = {
        w.lower()
        for ent in claim.get("entities", [])
        for w in re.findall(r"[A-Za-z0-9'-]+", re.sub(r"['’]s\b", "", ent))
        if len(w) >= 2 and w.lower() not in _STOPWORDS
    }
    stat_nums = {
        num
        for st in claim.get("statistics", [])
        for num in re.findall(r"\d+(?:[.,]\d+)?", st)
    }

    shared_tokens = claim_tokens & ev_tokens
    shared_concepts = claim_concepts & ev_concepts
    shared_entities = entity_words & ev_tokens
    shared_nums = {n for n in stat_nums if re.search(rf"\b{re.escape(n)}\b", ev_text)}

    # Weighted topical overlap emphasizing specific entities, figures, and paraphrased concepts
    eff_overlap = max(len(shared_tokens), len(shared_concepts))
    base_overlap = eff_overlap / max(1, min(len(claim_tokens), 10))
    ent_bonus = 0.18 * len(shared_entities) if entity_words else 0.0
    num_bonus = 0.15 * len(shared_nums) if stat_nums else 0.0
    relevance = round(min(1.0, base_overlap + ent_bonus + num_bonus), 3)

    # Require substantive entity match if claim contains named entities
    if entity_words and not shared_entities and base_overlap < 0.40:
        relevance = round(relevance * 0.4, 3)

    ev_slots = _extract_factual_slots(ev_text)
    c_slots = _extract_factual_slots(claim_text)
    pub_date = (ev.get("published_date") or "").strip()
    pub_year: Optional[int] = None
    pub_md: Optional[Tuple[int, int]] = None
    pub_age_days: Optional[int] = None
    m_pub = re.match(r"^((?:19|20)\d{2})(?:-(\d{2})-(\d{2}))?", pub_date)
    if m_pub:
        pub_year = int(m_pub.group(1))
        if m_pub.group(2) and m_pub.group(3):
            try:
                pm, pd = int(m_pub.group(2)), int(m_pub.group(3))
                pub_md = (pm, pd)
                pub_dt = datetime(pub_year, pm, pd, tzinfo=timezone.utc)
                pub_age_days = (datetime.now(timezone.utc) - pub_dt).days
            except ValueError:
                pass

    stance = "NEUTRAL"
    reason = "Topically related reporting without conclusive stance cues."

    explicit_rating = (ev.get("explicit_rating") or "").strip().lower()
    if explicit_rating:
        if any(k in explicit_rating for k in ("false", "fake", "pants", "hoax", "fabricated", "baseless", "incorrect", "scam")):
            stance = "CONTRADICTS"
            reason = f"Recognized fact-checker rated this claim as '{ev['explicit_rating']}'."
        elif any(k in explicit_rating for k in ("part", "mislead", "half", "context", "outdated", "mixed", "exaggerat")):
            stance = "PARTIAL_OR_OUTDATED"
            reason = f"Recognized fact-checker rated this claim as '{ev['explicit_rating']}'."
        elif any(k in explicit_rating for k in ("true", "mostly true", "correct", "accurate", "verified")):
            stance = "SUPPORTS"
            reason = f"Recognized fact-checker rated this claim as '{ev['explicit_rating']}'."

    if stance == "NEUTRAL":
        ev_tier = ev.get("tier", 6)
        claim_has_explicit_debunk = bool(_EXPLICIT_DEBUNK_RE.search(claim_text))
        claim_has_denial = bool(_DENIAL_REPORT_RE.search(claim_text) or _NEGATION_CUE_RE.search(claim_text))

        ev_has_explicit_debunk = bool(_EXPLICIT_DEBUNK_RE.search(ev_text))
        ev_has_denial = bool(_DENIAL_REPORT_RE.search(ev_text))
        ev_has_fact_neg = bool(_FACT_NEGATIVE_PATTERNS.search(ev_text))

        if ev_tier == 4:
            is_contradiction = (
                relevance >= 0.36
                and ev_has_fact_neg
                and not (not ev_has_explicit_debunk and ev_has_denial and claim_has_denial)
                and not (ev_has_explicit_debunk and claim_has_explicit_debunk)
            )
        else:
            is_contradiction = (
                relevance >= 0.36
                and (
                    (ev_has_explicit_debunk and not claim_has_explicit_debunk)
                    or (ev_has_denial and not claim_has_denial)
                )
            )

        if is_contradiction:
            stance = "CONTRADICTS"
            reason = "Source explicitly reports falsehood, hoax, debunking, or no supporting evidence."
        elif _FACT_PARTIAL_OR_OUTDATED_PATTERNS.search(ev_text):
            stance = "PARTIAL_OR_OUTDATED"
            reason = "Source indicates missing context, partial truth, or outdated framing."
        elif ev_tier <= 5 and relevance >= 0.35:
            current_year = datetime.now(timezone.utc).year
            claim_implies_current = bool(_RECENCY_PATTERN.search(claim_text))
            claim_pct_currency = {
                m.lower() for m in re.findall(r"(?:\$\s?\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s?(?:percent|%))", claim_text, re.IGNORECASE)
            }
            ev_pct_currency = {
                m.lower() for m in re.findall(r"(?:\$\s?\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s?(?:percent|%))", ev_text, re.IGNORECASE)
            }

            # Check slot/polarity compatibility before any SUPPORTS assignment
            antonym_conflict = any(
                grp in ev_slots.get("antonyms", {})
                and ev_slots["antonyms"][grp][0] != c_pol
                for grp, (c_pol, _) in c_slots.get("antonyms", {}).items()
            )
            # Paraphrased negation equivalence (e.g., "not change" <-> "unchanged"/"steady")
            not_change_equiv = (
                bool(re.search(r"\bnot\s+(?:change|alter|modify|raise|cut|hike)\b", claim_text, re.I))
                and bool(re.search(r"\b(?:unchanged|steady|kept|leaves|maintains|flat)\b", ev_text, re.I))
            ) or (
                bool(re.search(r"\bnot\s+(?:change|alter|modify|raise|cut|hike)\b", ev_text, re.I))
                and bool(re.search(r"\b(?:unchanged|steady|kept|leaves|maintains|flat)\b", claim_text, re.I))
            )
            negation_conflict = (
                (c_slots["has_negation"] != ev_slots["has_negation"] and relevance >= 0.40 and not not_change_equiv)
                or (c_slots["has_no_longer"] != ev_slots["has_no_longer"] and (c_slots["has_no_longer"] or ev_slots["has_no_longer"]))
            )
            year_conflict = bool(
                c_slots["years"] and ev_slots["years"] and c_slots["years"].isdisjoint(ev_slots["years"])
            )
            caution_conflict = bool(
                _CAUTION_OR_WARNING_RE.search(ev_text) and not _CAUTION_OR_WARNING_RE.search(claim_text)
            )
            slots_compatible = not (antonym_conflict or negation_conflict or year_conflict or caution_conflict)

            seq_sim = difflib.SequenceMatcher(None, claim_text.lower(), (ev.get("title") or ev_text).lower()).ratio()
            if claim_implies_current and seq_sim >= 0.55 and ((pub_year is not None and pub_year <= current_year - 1) or (pub_age_days is not None and pub_age_days > 45)):
                stance = "PARTIAL_OR_OUTDATED"
                reason = (
                    f"Source matches the event from {pub_date}, indicating this is older news "
                    "presented with current/breaking framing."
                )
            elif claim_pct_currency and ev_pct_currency and seq_sim >= 0.55 and claim_pct_currency.isdisjoint(ev_pct_currency):
                stance = "PARTIAL_OR_OUTDATED"
                reason = "Core topic matches credible reporting, though cited figures/percentages differ."
            elif slots_compatible:
                ev_stems = {w[:5] for w in ev_tokens if len(w) >= 4}
                claim_event_verbs = [v.lower() for v in claim.get("event_verbs", [])]
                verb_aligned = (
                    not claim_event_verbs
                    or any(v[:5] in ev_stems for v in claim_event_verbs)
                )
                ent_aligned = (not entity_words) or bool(shared_entities)
                concept_hits = len(shared_tokens | shared_concepts)
                containment = concept_hits / max(1, min(len(claim_tokens), 12))
                ev_containment = concept_hits / max(1, min(len(ev_tokens), 10))

                explicit_pos = bool(_FACT_POSITIVE_PATTERNS.search(ev_text)) and relevance >= 0.42 and ent_aligned
                strong_reporting_match = (
                    ev_tier in (1, 2, 3)
                    and relevance >= 0.45
                    and ent_aligned
                    and concept_hits >= 3
                    and (
                        (max(containment, ev_containment) >= 0.48 and (verb_aligned or seq_sim >= 0.42 or len(shared_concepts) >= 3))
                        or concept_hits >= 5
                    )
                )
                if explicit_pos or strong_reporting_match:
                    stance = "SUPPORTS"
                    reason = f"Credible {ev.get('tier_label', 'source')} reports matching facts and entities."

    return {
        **ev,
        "relevance": relevance,
        "stance": stance,
        "stance_reason": reason,
        "_ev_slots": ev_slots,
        "_pub_year": pub_year,
        "_pub_md": pub_md,
        "_pub_age_days": pub_age_days,
    }


def _detect_claim_manipulations(
    claim: Dict[str, Any],
    deduped_evidence: List[Dict[str, Any]],
) -> List[Tuple[str, str, Set[int]]]:
    """
    Cross-checks extracted claim slots (years, dates, numeric quantities, negation/antonyms,
    role reversals, and major locations/organizations) ONLY against near-verbatim / structurally
    aligned credible reports (never against debunk articles or loosely related topic hits)
    to avoid falsely labeling genuine or fabricated news as MANIPULATED.
    """
    # If credible sources/fact-checkers explicitly debunk this claim, it is FALSE, not MANIPULATED.
    if any(e.get("stance") == "CONTRADICTS" and e.get("relevance", 0.0) >= 0.38 for e in deduped_evidence):
        return []

    c_text = claim["claim_text"]
    c_low = c_text.lower()
    c_tokens = {
        w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", c_text)
        if w.lower() not in _STOPWORDS and len(w) >= 3
    }
    c_slots = _extract_factual_slots(c_text)

    def _is_structurally_derived(ev_item: Dict[str, Any]) -> bool:
        if ev_item.get("tier", 9) == 4 or ev_item.get("stance") == "CONTRADICTS":
            return False
        if ev_item.get("relevance", 0.0) < 0.55:
            return False
        clean_title = re.sub(r"\s+-\s+[^-]+$", "", (ev_item.get("title") or "")).strip()
        snip = (ev_item.get("snippet") or "").strip()
        for cand in (clean_title, snip):
            if not cand or len(cand) < 18:
                continue
            seq = difflib.SequenceMatcher(None, c_low, cand.lower()).ratio()
            ev_toks = {
                w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", cand)
                if w.lower() not in _STOPWORDS and len(w) >= 3
            }
            contain = len(c_tokens & ev_toks) / max(1, min(len(c_tokens), len(ev_toks), 10))
            if seq >= 0.56 or (contain >= 0.72 and len(c_tokens & ev_toks) >= 4):
                return True
        return False

    fact_ev = [
        (idx, e) for idx, e in enumerate(deduped_evidence)
        if e.get("tier", 9) <= 5 and _is_structurally_derived(e)
    ]
    if not fact_ev:
        return []

    findings: List[Tuple[str, str, Set[int]]] = []

    # 1. Year contradiction (only when derived report explicitly states a different event year)
    if c_slots["years"]:
        ev_text_years: Set[int] = set()
        year_idxs: Set[int] = set()
        for idx, e in fact_ev:
            ys = e.get("_ev_slots", {}).get("years", set())
            if ys:
                ev_text_years.update(ys)
                year_idxs.add(idx)

        if ev_text_years:
            for cy in sorted(c_slots["years"]):
                if cy not in ev_text_years and len(c_slots["years"]) == 1:
                    findings.append((
                        "Date/year manipulation",
                        f"Claim states year {cy}, whereas matched credible source reports {sorted(ev_text_years)}.",
                        year_idxs,
                    ))
                    break

    # 2. Specific Month/Day contradiction (only compare explicit event dates found in matched source text)
    if c_slots["month_days"]:
        ev_mds: Set[Tuple[int, int]] = set()
        md_idxs: Set[int] = set()
        for idx, e in fact_ev:
            mds = e.get("_ev_slots", {}).get("month_days", set())
            if mds:
                ev_mds.update(mds)
                md_idxs.add(idx)

        if ev_mds:
            for cm, cd in sorted(c_slots["month_days"]):
                matched = any(em == cm and abs(cd - ed) <= 2 for em, ed in ev_mds)
                if not matched:
                    shown = ", ".join(f"{m:02d}/{d:02d}" for m, d in sorted(ev_mds)[:3])
                    findings.append((
                        "Specific date manipulation",
                        f"Claim cites date {cm:02d}/{cd:02d}, whereas matched credible source reports {shown}.",
                        md_idxs,
                    ))
                    break

    # 3. Numeric / Statistic / Unit contradiction (require matching unit or shared context + no corroboration)
    for qc in c_slots["quantities"]:
        c_val = qc["scaled_val"]
        c_unit = qc["unit"]
        tol = 0.35 if qc["hedged"] else 0.10
        corroborated = False
        conflict_src = None
        conflict_idx = None

        for idx, e in fact_ev:
            ev_quants = e.get("_ev_slots", {}).get("quantities", [])
            for qe in ev_quants:
                same_unit = (c_unit == qe["unit"]) and (c_unit != "count")
                shared_ctx = bool(qc["context_words"] & qe["context_words"])
                single_metric_match = (len(c_slots["quantities"]) == 1 and len(ev_quants) == 1 and same_unit)
                if not ((shared_ctx and (same_unit or c_unit == qe["unit"])) or single_metric_match):
                    continue
                denom = max(abs(qe["scaled_val"]), 1e-9)
                rel_diff = abs(c_val - qe["scaled_val"]) / denom
                if rel_diff <= tol:
                    corroborated = True
                    break
                if rel_diff >= (0.35 if qc["hedged"] else 0.15):
                    conflict_src = qe["raw"]
                    conflict_idx = idx
            if corroborated:
                break

        if not corroborated and conflict_src is not None:
            findings.append((
                "Numeric/statistic manipulation",
                f"Claim states '{qc['raw']}', whereas matched credible source reports '{conflict_src}'.",
                {conflict_idx},
            ))
            break

    # 4. Word Polarity / Antonym / Negation / Role Reversal across structurally derived sources
    for grp, (c_pol, c_word) in c_slots["antonyms"].items():
        agreed = any(
            e.get("_ev_slots", {}).get("antonyms", {}).get(grp, (None, None))[0] == c_pol
            for _, e in fact_ev
        )
        if agreed:
            continue
        opp = next(
            (
                (idx, e.get("_ev_slots", {})["antonyms"][grp][1])
                for idx, e in fact_ev
                if grp in e.get("_ev_slots", {}).get("antonyms", {})
                and e.get("_ev_slots", {})["antonyms"][grp][0] != c_pol
            ),
            None,
        )
        if opp is not None:
            findings.append((
                "Word/polarity manipulation",
                f"Claim uses '{c_word}', whereas matched credible source states '{opp[1]}'.",
                {opp[0]},
            ))
            break

    # Direct predicate negation flip on structurally aligned source (skip paraphrased "not change" <-> "unchanged")
    def _is_not_change_paraphrase(t1: str, t2: str) -> bool:
        return (
            bool(re.search(r"\bnot\s+(?:change|alter|modify|raise|cut|hike)\b", t1, re.I))
            and bool(re.search(r"\b(?:unchanged|steady|kept|leaves|maintains|flat)\b", t2, re.I))
        ) or (
            bool(re.search(r"\bnot\s+(?:change|alter|modify|raise|cut|hike)\b", t2, re.I))
            and bool(re.search(r"\b(?:unchanged|steady|kept|leaves|maintains|flat)\b", t1, re.I))
        )

    neg_ctx = c_slots.get("negation_context") or set()
    if c_slots["has_negation"] and all(not e.get("_ev_slots", {}).get("has_negation") for _, e in fact_ev):
        non_equiv_ev = [
            (idx, e) for idx, e in fact_ev
            if not _is_not_change_paraphrase(c_text, f"{e.get('title', '')} {e.get('snippet', '')}")
        ]
        ev_stems_all = {
            w[:5] for _, e in non_equiv_ev
            for w in re.findall(r"[a-z]{4,}", f"{e.get('title', '')} {e.get('snippet', '')}".lower())
        }
        if non_equiv_ev and neg_ctx and bool(neg_ctx & ev_stems_all):
            findings.append((
                "Negation/polarity manipulation",
                "Claim inserts negation into a statement affirmed by matched credible reporting.",
                {idx for idx, _ in non_equiv_ev},
            ))
    elif not c_slots["has_negation"] and any(e.get("_ev_slots", {}).get("has_negation") for _, e in fact_ev):
        neg_idxs = {
            idx for idx, e in fact_ev
            if e.get("_ev_slots", {}).get("has_negation")
            and not _is_not_change_paraphrase(c_text, f"{e.get('title', '')} {e.get('snippet', '')}")
        }
        if neg_idxs:
            findings.append((
                "Negation/polarity manipulation",
                "Claim omits negation present in the matched credible source.",
                neg_idxs,
            ))

    # Subject-Object Role Reversal check across shared entities
    c_ents = c_slots.get("ordered_entities", [])
    if c_slots.get("has_swap_verb") and len(c_ents) >= 2:
        rev_idxs: Set[int] = set()
        reversed_pair: Optional[Tuple[str, str]] = None
        for idx, e in fact_ev:
            ev_slots_i = e.get("_ev_slots", {})
            ev_ents = ev_slots_i.get("ordered_entities", [])
            shared_ents = [ent for ent in c_ents if ent in ev_ents]
            if ev_slots_i.get("has_swap_verb") and len(shared_ents) >= 2:
                ent_a, ent_b = shared_ents[0], shared_ents[1]
                if ev_ents.index(ent_b) < ev_ents.index(ent_a):
                    rev_idxs.add(idx)
                    reversed_pair = (ent_a, ent_b)
        if rev_idxs and reversed_pair is not None:
            findings.append((
                "Statement / Role Reversal",
                f"Entity roles ('{reversed_pair[0].title()}' vs '{reversed_pair[1].title()}') appear inverted compared to matched credible source.",
                rev_idxs,
            ))

    # 5. Major Place / Organization swap (only on structurally derived source)
    def _place_aliases(term: str) -> Set[str]:
        tl = term.lower()
        for grp in _PLACE_ALIAS_GROUPS:
            if tl in grp:
                return grp
        return {tl}

    if c_slots["place_org_slots"]:
        for p_claim, cat in c_slots["place_org_slots"].items():
            aliases = _place_aliases(p_claim)
            present_in_ev = any(
                any(
                    al in e.get("_ev_slots", {}).get("place_org_slots", {})
                    or re.search(rf"\b{re.escape(al)}\b", f"{e.get('title', '')} {e.get('snippet', '')}", re.IGNORECASE)
                    for al in aliases
                )
                for _, e in fact_ev
            )
            if present_in_ev:
                continue
            competing: List[Tuple[int, str]] = []
            for idx, e in fact_ev:
                for p_ev, ev_cat in e.get("_ev_slots", {}).get("place_org_slots", {}).items():
                    if ev_cat == cat and p_ev not in c_slots["place_org_slots"] and p_ev not in aliases:
                        competing.append((idx, p_ev))
            if competing:
                comp_names = sorted({nm.title() for _, nm in competing})[:3]
                findings.append((
                    "Entity/location manipulation",
                    f"Claim names '{p_claim.title()}', whereas matched credible source cites {', '.join(comp_names)}.",
                    {idx for idx, _ in competing},
                ))
                break

    return findings


def _strip_private_evidence_fields(ev_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Removes internal scoring helper keys before returning evidence items to JSON/templates."""
    return [{k: v for k, v in item.items() if not k.startswith("_")} for item in ev_items]


def _judge_claim_from_evidence(
    claim: Dict[str, Any],
    scored_evidence: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregates credible evidence across independent domains to assign:
    VERIFIED | FALSE | PARTIALLY TRUE | UNVERIFIED, flagging any detected data/timeline manipulation.
    """
    relevant = [e for e in scored_evidence if e["relevance"] >= 0.28 and e.get("tier") is not None]
    # Deduplicate by (source_domain, title) and rank by Tier priority (lower tier # first) then relevance
    seen_keys: Set[Tuple[str, str]] = set()
    deduped: List[Dict[str, Any]] = []
    for e in sorted(relevant, key=lambda x: (x.get("tier", 9), -x["relevance"])):
        k = (e.get("source_domain", ""), e.get("title", "").lower()[:70])
        if k not in seen_keys:
            seen_keys.add(k)
            deduped.append(e)

    manipulations = _detect_claim_manipulations(claim, deduped)
    manip_indices: Set[int] = set()
    if manipulations:
        for m_type, m_reason, idxs in manipulations:
            for i in idxs:
                manip_indices.add(i)
                if 0 <= i < len(deduped):
                    deduped[i] = {
                        **deduped[i],
                        "stance": "CONTRADICTS",
                        "stance_reason": f"{m_type}: {m_reason}",
                    }

    primary_ev = [e for e in deduped if e.get("tier", 9) <= 5][:6]
    # Include Wikipedia item if it exposed a factual manipulation and Tier 1-5 was sparse
    if manip_indices:
        for i in sorted(manip_indices):
            if 0 <= i < len(deduped) and deduped[i] not in primary_ev and len(primary_ev) < 6:
                primary_ev.append(deduped[i])

    sup_domains = {e["source_domain"] for e in primary_ev if e["stance"] == "SUPPORTS"}
    con_items = [
        e for e in primary_ev
        if e["stance"] == "CONTRADICTS"
        and (
            e.get("relevance", 0.0) >= 0.38
            or (bool(e.get("explicit_rating")) and e.get("relevance", 0.0) >= 0.35)
        )
    ]
    con_domains = {e["source_domain"] for e in con_items}
    mix_domains = {e["source_domain"] for e in primary_ev if e["stance"] == "PARTIAL_OR_OUTDATED"}
    tier4_contradicts = any(e["tier"] == 4 for e in con_items)
    single_strong_contradict = (
        len(con_domains) == 1
        and any(
            e.get("relevance", 0.0) >= 0.52
            or bool(_EXPLICIT_DEBUNK_RE.search(f"{e.get('title', '')} {e.get('snippet', '')}"))
            for e in con_items
        )
    )

    tier4_partial = any(e.get("tier") == 4 and e.get("stance") == "PARTIAL_OR_OUTDATED" for e in primary_ev)

    if manipulations:
        status = "MANIPULATED"
        detail_msgs = " ".join(msg for _, msg, _ in manipulations[:2])
        explanation = f"Manipulation detected against credible reporting — {detail_msgs}"
    elif (len(con_domains) >= 2 or tier4_contradicts or single_strong_contradict) and len(sup_domains) == 0:
        status = "FALSE"
        explanation = (
            f"Contradicted by {len(con_domains)} independent credible source(s) "
            f"({', '.join(sorted(con_domains))})."
        )
    elif len(sup_domains) >= 2 and len(con_domains) == 0 and not tier4_partial and len(mix_domains) <= 1:
        status = "VERIFIED"
        explanation = (
            f"Corroborated independently by {len(sup_domains)} credible Tier 1-5 sources "
            f"({', '.join(sorted(sup_domains))})."
        )
    elif (len(sup_domains) >= 1 and (len(con_domains) >= 1 or len(mix_domains) >= 1)) or len(mix_domains) >= 1:
        status = "PARTIALLY TRUE"
        explanation = (
            "Retrieved credible sources show mixed, missing-context, outdated, or partially matching evidence "
            f"({len(sup_domains)} supporting, {len(con_domains)} contradicting, {len(mix_domains)} partial/outdated)."
        )
    elif len(sup_domains) >= 2:
        status = "VERIFIED"
        explanation = (
            f"Corroborated independently by {len(sup_domains)} credible Tier 1-5 sources "
            f"({', '.join(sorted(sup_domains))})."
        )
    elif len(sup_domains) == 1:
        sup_items_only = [e for e in primary_ev if e["stance"] == "SUPPORTS"]
        top_sup = max(sup_items_only, key=lambda e: (-(e.get("tier", 9)), e.get("relevance", 0.0)))
        if (
            top_sup.get("tier") in (1, 2, 3, 4)
            and top_sup.get("relevance", 0.0) >= 0.45
            and len(con_domains) == 0
            and len(mix_domains) == 0
        ):
            status = "VERIFIED"
            explanation = (
                f"Confirmed by authoritative {top_sup.get('tier_label', 'credible')} source "
                f"({top_sup.get('source_domain')})."
            )
        else:
            status = "UNVERIFIED"
            only_dom = next(iter(sup_domains))
            explanation = (
                f"Only one credible source ({only_dom}) returned a partial/weak match; "
                "independent strong corroboration was not established."
            )
    else:
        status = "UNVERIFIED"
        explanation = (
            "Insufficient reliable external evidence found across Tier 1-5 sources to confirm or refute this claim. "
            "Unverified claims are not treated as TRUE."
        )

    return {
        **claim,
        "status": status,
        "is_manipulation": bool(manipulations),
        "manipulation_types": [m_type for m_type, _, _ in manipulations],
        "explanation": explanation,
        "supporting_sources_count": len(sup_domains),
        "contradicting_sources_count": len(con_domains),
        "partial_sources_count": len(mix_domains),
        "evidence_items": _strip_private_evidence_fields(primary_ev),
    }


def verify_article_facts(
    article_text: str,
    reference_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs end-to-end multi-layer external & original-source verification:
    - Original-source word/sentence diff comparison (against external & trusted local sources)
    - Semantic contradiction & internal timeline consistency checks
    - Named entity, date, numeric, negation, and location comparison
    - Tier 1-5 factual claim verification
    Never simulates external sources or fabricates citations.
    """
    internal_issues = _check_internal_timeline_consistency(article_text)
    extracted = extract_entities_and_claims(article_text, max_claims=3)
    claims = extracted["claims"]
    entities = extracted["entities"]
    verify_started_mono = time.monotonic()

    factcheck_key = os.environ.get("GOOGLE_FACTCHECK_API_KEY", "").strip()
    serper_key = os.environ.get("SERPER_API_KEY", "").strip()
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()

    configured_providers = [
        "Google News RSS (Tier 1-4 Credible Domains)",
        "CrossRef Academic API (Tier 5 DOIs)",
        "Wikipedia Reference API (Supplementary)",
        "Trusted Original Source Diff Comparator",
    ]
    if factcheck_key:
        configured_providers.insert(0, "Google Fact Check Tools API (Tier 4)")
    if serper_key:
        configured_providers.insert(0, "Serper Google Search API (Tier 1-5)")
    if tavily_key:
        configured_providers.insert(0, "Tavily Credible Search API (Tier 1-5)")

    if not claims:
        orig_comp = detect_manipulation(article_text, reference_text=reference_text)
        if orig_comp["comparison_status"] == "MANIPULATED":
            return {
                "external_available": False,
                "internal_contradictions": internal_issues,
                "overall_status": "MANIPULATED",
                "manipulation_detected": True,
                "source_verification_status": "MATCHED ORIGINAL — ALTERED",
                "status_message": orig_comp["summary"],
                "original_source_comparison": orig_comp,
                "entities": entities,
                "claims": [],
                "configured_providers": configured_providers,
                "active_providers_succeeded": ["Original Source Diff Comparator"],
                "provider_errors": [],
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
        if internal_issues:
            return {
                "external_available": False,
                "internal_contradictions": internal_issues,
                "overall_status": "FALSE",
                "manipulation_detected": False,
                "source_verification_status": "TIMELINE ANOMALY",
                "status_message": "Timeline/date impossibility detected: " + " ".join(internal_issues),
                "original_source_comparison": orig_comp,
                "entities": entities,
                "claims": [],
                "configured_providers": configured_providers,
                "active_providers_succeeded": ["Internal Timeline Consistency Check"],
                "provider_errors": [],
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
        return {
            "external_available": False,
            "internal_contradictions": [],
            "overall_status": "UNVERIFIED",
            "manipulation_detected": False,
            "source_verification_status": "UNVERIFIED",
            "status_message": "No verifiable factual claims could be extracted from the submitted text.",
            "original_source_comparison": orig_comp,
            "entities": entities,
            "claims": [],
            "configured_providers": configured_providers,
            "active_providers_succeeded": [],
            "provider_errors": [],
            "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }

    total_attempts = 0
    total_successes = 0
    providers_ok: Set[str] = set()
    provider_errors: List[str] = []
    verified_claims: List[Dict[str, Any]] = []
    all_scored_items: List[Dict[str, Any]] = []

    per_claim_budget = max(4.5, MAX_EXTERNAL_BUDGET_SECONDS / max(1, len(claims)))
    hard_budget_cap = MAX_EXTERNAL_BUDGET_SECONDS + 2.5

    for claim in claims:
        claim_started_mono = time.monotonic()
        query = claim["search_query"]
        c_slots = _extract_factual_slots(claim["claim_text"])
        raw_evidence: List[Dict[str, Any]] = []

        def _within_claim_budget() -> bool:
            now_m = time.monotonic()
            return (now_m - claim_started_mono) < per_claim_budget and (now_m - verify_started_mono) < hard_budget_cap

        if factcheck_key:
            total_attempts += 1
            ok, items, err = _query_google_factcheck_api(query, factcheck_key)
            if ok:
                total_successes += 1
                providers_ok.add("Google Fact Check Tools API")
                raw_evidence.extend(items)
            elif err:
                provider_errors.append(f"Google Fact Check API: {err}")

        if serper_key:
            total_attempts += 1
            ok, items, err = _query_serper_api(query, serper_key)
            if ok:
                total_successes += 1
                providers_ok.add("Serper Search API")
                raw_evidence.extend(items)
            elif err:
                provider_errors.append(f"Serper API: {err}")

        if tavily_key:
            total_attempts += 1
            ok, items, err = _query_tavily_api(query, tavily_key)
            if ok:
                total_successes += 1
                providers_ok.add("Tavily Search API")
                raw_evidence.extend(items)
            elif err:
                provider_errors.append(f"Tavily API: {err}")

        total_attempts += 1
        ok, rss_items, rss_err = _query_google_news_rss(query)
        if ok:
            total_successes += 1
            providers_ok.add("Google News RSS & Direct Tier 2-3 Feeds")
            raw_evidence.extend(rss_items)
        elif rss_err:
            provider_errors.append(f"Google News RSS: {rss_err}")

        has_manipulable_slots = bool(
            c_slots["years"] or c_slots["month_days"] or c_slots["quantities"]
            or c_slots["has_recency"] or c_slots["antonyms"] or c_slots["has_negation"]
            or c_slots["place_org_slots"]
        )
        anchor_q = _build_anchor_query(claim["claim_text"], claim, max_terms=5)
        if (
            _within_claim_budget()
            and anchor_q
            and anchor_q.lower() != query.lower()
            and (len(raw_evidence) < 3 or has_manipulable_slots)
        ):
            total_attempts += 1
            ok_anc, rss_anc, _ = _query_google_news_rss(anchor_q, include_factcheck_pass=False)
            if ok_anc:
                total_successes += 1
                providers_ok.add("Google News RSS & Direct Tier 2-3 Feeds")
                raw_evidence.extend(rss_anc)

        if (
            _within_claim_budget()
            and c_slots["place_org_slots"]
            and len(raw_evidence) < 3
        ):
            place_free_q = _build_anchor_query(claim["claim_text"], claim, max_terms=5, strip_places=True)
            if place_free_q and place_free_q.lower() not in (query.lower(), (anchor_q or "").lower()):
                total_attempts += 1
                ok_pf, rss_pf, _ = _query_google_news_rss(place_free_q, include_factcheck_pass=False)
                if ok_pf:
                    total_successes += 1
                    providers_ok.add("Google News RSS & Direct Tier 2-3 Feeds")
                    raw_evidence.extend(rss_pf)

        if _within_claim_budget() and len(raw_evidence) < 2:
            short_q = _build_search_query(claim["claim_text"], claim, max_terms=4)
            if short_q and short_q.lower() not in (query.lower(), (anchor_q or "").lower()):
                total_attempts += 1
                ok2, rss_items2, _ = _query_google_news_rss(short_q, include_factcheck_pass=False)
                if ok2:
                    total_successes += 1
                    raw_evidence.extend(rss_items2)

        if (
            _within_claim_budget()
            and (
                claim.get("statistics")
                or re.search(
                    r"\b(study|research|science|scientist|climate|medical|vaccine|virus|cancer|diabetes|exoplanet|telescope|energy)\b",
                    claim["claim_text"],
                    re.IGNORECASE,
                )
            )
        ):
            total_attempts += 1
            ok, cr_items, cr_err = _query_crossref_api(anchor_q or query)
            if ok:
                total_successes += 1
                providers_ok.add("CrossRef Academic API")
                raw_evidence.extend(cr_items)
            elif cr_err:
                provider_errors.append(f"CrossRef API: {cr_err}")

        if (
            _within_claim_budget()
            and (not raw_evidence or (c_slots["years"] or c_slots["month_days"] or c_slots["quantities"]))
        ):
            wiki_q = anchor_q or query
            total_attempts += 1
            ok, wk_items, wk_err = _query_wikipedia_api(wiki_q)
            if ok:
                total_successes += 1
                providers_ok.add("Wikipedia Reference API")
                raw_evidence.extend(wk_items)
            elif wk_err:
                provider_errors.append(f"Wikipedia API: {wk_err}")

        scored = [_score_evidence_relevance_and_stance(claim, ev) for ev in raw_evidence]
        all_scored_items.extend(scored)
        judged = _judge_claim_from_evidence(claim, scored)

        claim_internal = _check_internal_timeline_consistency(claim["claim_text"])
        if claim_internal:
            judged["status"] = "FALSE"
            judged["explanation"] = "Internal timeline/date anomaly — " + " ".join(claim_internal)

        verified_claims.append(judged)

    # Original-source matching & word/sentence diff across external evidence + trusted local corpus
    orig_comp = detect_manipulation(
        article_text,
        external_evidence_items=all_scored_items,
        reference_text=reference_text,
    )

    if total_successes == 0:
        if orig_comp["comparison_status"] == "MANIPULATED":
            return {
                "external_available": False,
                "internal_contradictions": internal_issues,
                "overall_status": "MANIPULATED",
                "manipulation_detected": True,
                "source_verification_status": "ORIGINAL SOURCE MATCHED — ALTERED",
                "status_message": orig_comp["summary"],
                "original_source_comparison": orig_comp,
                "entities": entities,
                "claims": [
                    {
                        **c,
                        "status": "MANIPULATED",
                        "explanation": orig_comp["summary"],
                        "evidence_items": [],
                    }
                    for c in claims
                ],
                "configured_providers": configured_providers,
                "active_providers_succeeded": ["Trusted Original Source Diff Comparator"],
                "provider_errors": provider_errors[:5],
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
        if orig_comp["comparison_status"] == "INTACT_MATCH":
            return {
                "external_available": False,
                "internal_contradictions": internal_issues,
                "overall_status": "VERIFIED",
                "manipulation_detected": False,
                "source_verification_status": "VERIFIED BY ORIGINAL SOURCE",
                "status_message": orig_comp["summary"],
                "original_source_comparison": orig_comp,
                "entities": entities,
                "claims": [
                    {
                        **c,
                        "status": "VERIFIED",
                        "explanation": orig_comp["summary"],
                        "evidence_items": [],
                    }
                    for c in claims
                ],
                "configured_providers": configured_providers,
                "active_providers_succeeded": ["Trusted Original Source Diff Comparator"],
                "provider_errors": provider_errors[:5],
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
        if internal_issues:
            return {
                "external_available": False,
                "internal_contradictions": internal_issues,
                "overall_status": "FALSE",
                "manipulation_detected": False,
                "source_verification_status": "TIMELINE ANOMALY",
                "status_message": "Timeline/date impossibility detected: " + " ".join(internal_issues),
                "original_source_comparison": orig_comp,
                "entities": entities,
                "claims": [
                    {
                        **c,
                        "status": "FALSE" if _check_internal_timeline_consistency(c["claim_text"]) else "UNAVAILABLE",
                        "explanation": (
                            "Internal timeline/date anomaly — " + " ".join(_check_internal_timeline_consistency(c["claim_text"]))
                            if _check_internal_timeline_consistency(c["claim_text"])
                            else "External search endpoints could not be reached from this environment."
                        ),
                        "evidence_items": [],
                    }
                    for c in claims
                ],
                "configured_providers": configured_providers,
                "active_providers_succeeded": ["Internal Timeline Consistency Check"],
                "provider_errors": provider_errors[:5],
                "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
        return {
            "external_available": False,
            "internal_contradictions": [],
            "overall_status": "UNAVAILABLE",
            "manipulation_detected": False,
            "source_verification_status": "UNAVAILABLE",
            "status_message": "External fact verification is currently unavailable and no matching local original source was found.",
            "original_source_comparison": orig_comp,
            "entities": entities,
            "claims": [
                {
                    **c,
                    "status": "UNAVAILABLE",
                    "explanation": "External search endpoints could not be reached from this environment.",
                    "evidence_items": [],
                }
                for c in claims
            ],
            "configured_providers": configured_providers,
            "active_providers_succeeded": [],
            "provider_errors": provider_errors[:5],
            "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }

    statuses = [c["status"] for c in verified_claims]
    n_verified = statuses.count("VERIFIED")
    n_false = statuses.count("FALSE")
    n_manip = statuses.count("MANIPULATED")
    n_partial = statuses.count("PARTIALLY TRUE")

    has_diff_manip = orig_comp["comparison_status"] == "MANIPULATED"
    has_claim_manip = n_manip > 0 or any(c.get("is_manipulation") for c in verified_claims)
    manipulation_detected = has_diff_manip or has_claim_manip

    strong_false_claims = [
        vc for vc in verified_claims
        if vc.get("status") == "FALSE"
        and (
            vc.get("contradicting_sources_count", 0) >= 2
            or any(e.get("tier") == 4 and e.get("stance") == "CONTRADICTS" for e in vc.get("evidence_items", []))
            or bool(_check_internal_timeline_consistency(vc.get("claim_text", "")))
        )
    ]

    uncorroborated_factual_claims = [
        vc for vc in verified_claims
        if vc.get("status") == "UNVERIFIED"
        and vc.get("supporting_sources_count", 0) == 0
        and (vc.get("statistics") or vc.get("dates") or (vc.get("entities") and vc.get("event_verbs")))
    ]
    all_sup_domains = {
        e.get("source_domain", "")
        for vc in verified_claims
        for e in vc.get("evidence_items", [])
        if e.get("stance") == "SUPPORTS" and e.get("source_domain")
    }
    lead_verified = bool(verified_claims) and verified_claims[0].get("status") == "VERIFIED"
    majority_claims_verified = (
        n_verified == len(claims)
        or (n_verified >= 2 and n_verified > (len(claims) / 2.0))
        or (n_verified >= 1 and not uncorroborated_factual_claims)
        or (lead_verified and n_false == 0 and n_manip == 0 and n_partial == 0)
    )
    orig_word_count = len((orig_comp.get("original_text") or "").split())
    sub_word_count = max(1, len((article_text or "").split()))
    is_explicit_ref = orig_comp.get("source_domain") == "reference-comparison"
    substantive_intact_match = (
        orig_comp.get("comparison_status") == "INTACT_MATCH"
        and (orig_word_count >= sub_word_count * 0.55 or len(claims) <= 1 or is_explicit_ref)
    )
    verified_true_by_sources = (
        ((n_verified > 0 and majority_claims_verified) or (len(all_sup_domains) >= 2 and n_partial == 0) or substantive_intact_match)
        and n_false == 0
        and n_manip == 0
        and not internal_issues
    )

    # Critical Rule: Never allow auto-diff wording differences to override verified TRUE news
    if verified_true_by_sources and not (is_explicit_ref and has_diff_manip):
        manipulation_detected = False
        if orig_comp.get("comparison_status") == "MANIPULATED":
            orig_comp = {
                **orig_comp,
                "comparison_status": "INTACT_MATCH",
                "substantive_changes_count": 0,
                "change_categories": [],
                "summary": "Credible sources verified all core factual claims; wording variations reflect paraphrasing.",
            }
        overall_status = "VERIFIED"
        source_verification_status = "VERIFIED BY CREDIBLE SOURCES"
        if orig_comp.get("comparison_status") == "INTACT_MATCH" and n_verified == 0 and len(all_sup_domains) < 2:
            evidence_assessment = orig_comp["summary"]
        else:
            corroborated_cnt = max(n_verified, 1 if len(all_sup_domains) >= 2 else 0)
            evidence_assessment = (
                f"Multiple independent credible sources ({len(all_sup_domains) or corroborated_cnt} domain(s)) "
                f"corroborated {corroborated_cnt} of {len(claims)} extracted claim(s) with consistent facts."
            )
    elif has_diff_manip or has_claim_manip:
        overall_status = "MANIPULATED"
        source_verification_status = "MANIPULATION DETECTED VS. CREDIBLE SOURCES"
        reasons = []
        if has_diff_manip:
            reasons.append(orig_comp["summary"])
        for vc in verified_claims:
            if vc.get("status") == "MANIPULATED":
                reasons.append(vc["explanation"])
        evidence_assessment = " ".join(reasons[:2])
    elif internal_issues:
        overall_status = "FALSE"
        source_verification_status = "TIMELINE / CALENDAR IMPOSSIBILITY"
        evidence_assessment = "Timeline/date impossibility detected within article text: " + " ".join(internal_issues)
    elif n_false > 0 and (n_verified == 0 or bool(strong_false_claims)):
        overall_status = "FALSE"
        source_verification_status = "CONTRADICTED BY CREDIBLE SOURCES"
        evidence_assessment = (
            f"External credible sources directly refuted {n_false} of {len(claims)} extracted claim(s)."
        )
    elif n_partial > 0 or n_false > 0:
        overall_status = "PARTIALLY TRUE"
        source_verification_status = "PARTIAL / MIXED CONTEXT DETECTED"
        evidence_assessment = (
            f"Retrieved sources show mixed evidence, partial truth, or outdated timeline framing "
            f"({n_verified} verified, {n_false} refuted, {n_partial} partial/outdated)."
        )
    elif (n_verified > 0 and majority_claims_verified) or substantive_intact_match:
        overall_status = "VERIFIED"
        source_verification_status = "VERIFIED BY CREDIBLE SOURCES"
        if orig_comp["comparison_status"] == "INTACT_MATCH" and n_verified == 0:
            evidence_assessment = orig_comp["summary"]
        else:
            evidence_assessment = (
                f"Multiple independent credible sources corroborated {n_verified} of {len(claims)} extracted claim(s) "
                "with zero substantive factual alterations."
            )
    elif n_verified > 0:
        overall_status = "UNVERIFIED"
        source_verification_status = "PARTIAL CORROBORATION ONLY — REMAINING CLAIMS UNVERIFIED"
        evidence_assessment = (
            f"Only {n_verified} of {len(claims)} extracted claim(s) could be corroborated; "
            "other factual claims lack credible source verification."
        )
    else:
        overall_status = "UNVERIFIED"
        source_verification_status = "INSUFFICIENT CREDIBLE EVIDENCE"
        evidence_assessment = (
            "No matching original source or sufficient multi-source corroboration was found; "
            "authenticity cannot be verified."
        )

    return {
        "external_available": True,
        "internal_contradictions": internal_issues,
        "overall_status": overall_status,
        "manipulation_detected": manipulation_detected,
        "source_verification_status": source_verification_status,
        "status_message": evidence_assessment,
        "original_source_comparison": orig_comp,
        "entities": entities,
        "claims": verified_claims,
        "configured_providers": configured_providers,
        "active_providers_succeeded": sorted(providers_ok),
        "provider_errors": provider_errors[:5],
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


def combine_ml_and_fact_verification(
    ml_result: Dict[str, Any],
    fv_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Combines all 6 verification layers into strictly one of 3 outputs:
    REAL | FAKE | MANIPULATED, with a calibrated confidence score,
    original-source details, detected edits, and real supporting sources.
    """
    if not ml_result.get("success"):
        return {}

    ml_pred_short = ml_result.get("predicted_short", "REAL" if ml_result.get("predicted_class") == 0 else "FAKE")
    ml_conf = float(ml_result.get("confidence_pct", 50.0))
    ml_real_pct = float(ml_result.get("real_probability_pct", 50.0))
    ml_fake_pct = float(ml_result.get("fake_probability_pct", 50.0))
    sensational_cues = int(ml_result.get("sensational_cues", 0))

    fv_status = fv_result.get("overall_status", "UNVERIFIED")
    ext_ok = bool(fv_result.get("external_available", False))
    has_internal_err = bool(fv_result.get("internal_contradictions"))
    orig_comp = fv_result.get("original_source_comparison") or {}
    claims = fv_result.get("claims") or []

    max_sup = max([int(c.get("supporting_sources_count", 0)) for c in claims], default=0)
    max_con = max([int(c.get("contradicting_sources_count", 0)) for c in claims], default=0)
    manip_types: List[str] = []
    for c in claims:
        for mt in c.get("manipulation_types", []):
            if mt not in manip_types:
                manip_types.append(mt)
    for cat in orig_comp.get("change_categories", []):
        if cat not in manip_types:
            manip_types.append(cat)

    # Collect unique real retrieved verification sources (never fabricate)
    supporting_verification_sources: List[Dict[str, Any]] = []
    seen_urls: Set[str] = set()
    for c in claims:
        for ev in c.get("evidence_items", []):
            u = (ev.get("url") or "").strip()
            k = u or f"{ev.get('source_domain', '')}::{ev.get('title', '')}"
            if k in seen_urls:
                continue
            seen_urls.add(k)
            supporting_verification_sources.append({
                "source_name": ev.get("source_name", ""),
                "source_domain": ev.get("source_domain", ""),
                "tier_label": ev.get("tier_label", ""),
                "url": u,
                "title": ev.get("title", ""),
                "published_date": ev.get("published_date", ""),
                "stance": ev.get("stance", "NEUTRAL"),
            })

    original_source_info: Optional[Dict[str, Any]] = None
    if orig_comp.get("original_found"):
        original_source_info = {
            "source_name": orig_comp.get("source_name"),
            "source_domain": orig_comp.get("source_domain"),
            "source_url": orig_comp.get("source_url") or "",
            "published_date": orig_comp.get("published_date") or "",
            "similarity_pct": round(float(orig_comp.get("similarity_score", 0.0) or 0.0) * 100.0, 1),
            "original_text": orig_comp.get("original_text"),
        }

    specific_changes_detected: List[Dict[str, Any]] = [
        {
            "category": wc.get("category", "Change"),
            "original": wc.get("original", ""),
            "modified": wc.get("modified", ""),
            "note": wc.get("note", ""),
        }
        for wc in (orig_comp.get("word_changes") or [])
        if wc.get("severity") == "substantive"
    ]

    disagreement = False
    disagreement_note = None
    uncertainty_reason: Optional[str] = None

    # Strict 3-class decision hierarchy: MANIPULATED | FAKE | REAL
    has_explicit_manip = bool(fv_result.get("manipulation_detected", False))
    if fv_status == "MANIPULATED" or (has_explicit_manip and orig_comp.get("comparison_status") == "MANIPULATED"):
        final_verdict = "MANIPULATED"
        final_short = "MANIPULATED"
        final_class = 2
        overall_badge = "badge-warning"
        manipulation_label = "MANIPULATED"
        sim_score = float(orig_comp.get("similarity_score", 0.0) or 0.0)
        n_substantive = int(orig_comp.get("substantive_changes_count", 0))
        n_signals = max(1, max_con + n_substantive)
        if orig_comp.get("original_found"):
            final_confidence_pct = round(min(99.0, 0.55 * (sim_score * 100.0) + 0.45 * min(98.0, 72.0 + 12.0 * n_signals)), 1)
        else:
            final_confidence_pct = round(min(96.0, 70.0 + 10.0 * min(3, n_signals)), 1)
        verdict_basis = "Original-Source Diff & Semantic/Factual Manipulation Check"
        confidence_explanation = (
            f"High confidence ({final_confidence_pct:.1f}%) derived from "
            + (
                f"{round(sim_score * 100, 1)}% overlap with matched original source plus {n_substantive} substantive alteration(s)"
                if orig_comp.get("original_found")
                else f"{n_signals} factual/timeline mismatch(es) against independent credible sources"
            )
            + "."
        )
        if not specific_changes_detected:
            for c in claims:
                if c.get("status") == "MANIPULATED" and c.get("explanation"):
                    specific_changes_detected.append({
                        "category": ", ".join(c.get("manipulation_types") or ["Factual Mismatch"]),
                        "original": "Credible source record",
                        "modified": c.get("claim_text", ""),
                        "note": c.get("explanation", ""),
                    })
        if ml_pred_short == "REAL":
            disagreement = True
            disagreement_note = (
                "Manipulation Alert: Although the writing style resembles genuine news (ML: REAL), "
                "source comparison / claim verification found altered words, dates, quantities, quotes, or entities."
            )
            overall_assessment = "MANIPULATED (Edited Version of Genuine News — ML Style Fooled, Verification Caught Changes)"
        else:
            overall_assessment = "MANIPULATED (Original News Altered & Flagged by Verification Layers)"
    elif fv_status == "FALSE":
        final_verdict = "FAKE"
        final_short = "FAKE"
        final_class = 1
        overall_badge = "badge-danger"
        manipulation_label = "NOT MATCHED TO GENUINE SOURCE"
        if ext_ok and max_con > 0:
            ev_strength = min(98.0, 74.0 + 12.0 * max_con)
            final_confidence_pct = round(0.65 * ev_strength + 0.35 * ml_fake_pct, 1)
            confidence_explanation = (
                f"Derived from {max_con} contradicting credible/fact-check source(s) combined with ML deception score ({ml_fake_pct:.1f}%)."
            )
        else:
            final_confidence_pct = round(max(ml_fake_pct, 85.0) if has_internal_err else ml_fake_pct, 1)
            confidence_explanation = (
                "Deterministic calendar/timeline impossibility detected inside the article text."
                if has_internal_err
                else f"Refuted by factual verification checks (ML deception score: {ml_fake_pct:.1f}%)."
            )
        verdict_basis = (
            "Internal Timeline Consistency Violation"
            if has_internal_err and not ext_ok
            else "Refuted by Independent Fact-Checkers / Credible Sources"
        )
        if ml_pred_short == "REAL":
            disagreement = True
            disagreement_note = (
                "Contradiction Alert: The ML model classified the formal tone as REAL, "
                "but credible external sources directly refute the claims."
            )
            overall_assessment = "FAKE (External Refutation Overrides Formal ML Style)"
        else:
            overall_assessment = "FAKE (Contradicted by Reliable Evidence)"
    elif fv_status == "VERIFIED":
        final_verdict = "REAL"
        final_short = "REAL"
        final_class = 0
        overall_badge = "badge-green"
        manipulation_label = "INTACT / NO MANIPULATION DETECTED"
        sim_score = float(orig_comp.get("similarity_score", 0.0) or 0.0)
        if orig_comp.get("comparison_status") == "INTACT_MATCH" and max_sup < 2:
            final_confidence_pct = round(0.70 * (sim_score * 100.0) + 0.30 * ml_real_pct, 1)
            confidence_explanation = (
                f"Matches verified original source ({round(sim_score * 100, 1)}% alignment) with zero substantive alterations, "
                f"plus ML REAL score ({ml_real_pct:.1f}%)."
            )
        else:
            ev_strength = min(98.0, 75.0 + 10.0 * min(3, max_sup))
            final_confidence_pct = round(0.65 * ev_strength + 0.35 * ml_real_pct, 1)
            confidence_explanation = (
                f"Corroborated by {max_sup} independent credible source(s) with no factual/date/word alterations, "
                f"combined with ML REAL score ({ml_real_pct:.1f}%)."
            )
        verdict_basis = "Supported by Independent Credible Evidence & Clean Manipulation Check"
        if ml_pred_short == "FAKE":
            disagreement = True
            disagreement_note = (
                "ML Disagreement: ML flagged text style as FAKE, but credible sources verified the facts without alterations."
            )
            overall_assessment = "REAL (Verified by Independent Credible Sources)"
        else:
            overall_assessment = "REAL (Confirmed by Credible Sources & Manipulation Checks)"
    elif fv_status == "PARTIALLY TRUE":
        manipulation_label = "MISLEADING / OUTDATED CONTEXT DETECTED"
        final_verdict = "FAKE"
        final_short = "FAKE"
        final_class = 1
        overall_badge = "badge-danger"
        final_confidence_pct = round(max(65.0, 0.55 * 74.0 + 0.45 * ml_fake_pct), 1)
        verdict_basis = "Misleading, Partial, or Outdated Context Detected by Credible Sources"
        confidence_explanation = (
            f"Classified as FAKE ({final_confidence_pct:.1f}%) because credible sources flagged missing context, outdated reporting, or mixed contradictions."
        )
        overall_assessment = "FAKE (Outdated, Partial, or Misleading Framing Detected by Credible Sources)"
    else:
        # No matching external or reference report found -> resolve strictly to REAL or FAKE via ML + sensational check
        manipulation_label = orig_comp.get("comparison_status", "NO_ORIGINAL_FOUND").replace("_", " ")
        if sensational_cues >= 2 and ml_pred_short == "REAL":
            final_verdict = "FAKE"
            final_short = "FAKE"
            final_class = 1
            final_confidence_pct = round(max(ml_fake_pct, 65.0), 1)
            verdict_basis = "Sensational Hoax Cue Detection & Statistical ML Analysis"
            confidence_explanation = (
                f"Classified as FAKE ({final_confidence_pct:.1f}%) due to multiple sensational/hoax linguistic markers with no credible corroboration."
            )
        else:
            final_verdict = "FAKE" if ml_pred_short == "FAKE" else "REAL"
            final_short = final_verdict
            final_class = 1 if final_verdict == "FAKE" else 0
            final_confidence_pct = round(ml_conf, 1)
            verdict_basis = "Calibrated Statistical ML Model (No Matching External/Reference Article Found)"
            confidence_explanation = (
                f"Confidence ({final_confidence_pct:.1f}%) reflects the statistical ML model ({ml_result.get('model_name', 'Combined Robust v3')}) "
                "because no conflicting/supporting external article or original reference was matched."
            )
        overall_badge = "badge-danger" if final_verdict == "FAKE" else "badge-green"
        overall_assessment = (
            f"{final_verdict} ({final_confidence_pct:.1f}% — Statistical ML Assessment; "
            + ("No external contradiction or matching original found)" if ext_ok else "External verification unavailable offline)")
        )

    # 6 explicit multi-layer verification breakdown
    has_semantic_issue = bool(
        has_internal_err
        or any(
            any(k in mt.lower() for k in ("negation", "polarity", "action", "reversal", "timeline"))
            for mt in manip_types
        )
    )
    has_entity_date_issue = bool(
        any(
            any(k in mt.lower() for k in ("date", "year", "entity", "location", "number", "quantity"))
            for mt in manip_types
        )
    )

    verification_layers = {
        "ml_classification": {
            "label": "1. ML Text Classification",
            "status": ml_pred_short,
            "confidence_pct": ml_conf,
            "detail": f"ML model predicted {ml_pred_short} ({ml_conf:.1f}% confidence; Real {ml_real_pct:.1f}% / Fake {ml_fake_pct:.1f}%).",
        },
        "original_source_matching": {
            "label": "2. Original-Source Matching & Diff",
            "status": orig_comp.get("comparison_status", "NO_ORIGINAL_FOUND"),
            "similarity_pct": round(float(orig_comp.get("similarity_score", 0.0) or 0.0) * 100.0, 1),
            "detail": orig_comp.get("summary", "No original source matched."),
        },
        "semantic_contradiction": {
            "label": "3. Semantic Contradiction Detection",
            "status": "CONTRADICTION_DETECTED" if (has_semantic_issue or max_con > 0) else ("CLEAN" if (ext_ok or orig_comp.get("original_found")) else "UNVERIFIED"),
            "detail": (
                "Detected negation, antonym/action reversal, role inversion, or timeline conflict."
                if has_semantic_issue
                else ("Credible sources refute core claim." if max_con > 0 else "No semantic/polarity contradictions detected against available references.")
            ),
        },
        "entity_and_date_comparison": {
            "label": "4. Named Entity, Date & Quantity Comparison",
            "status": "MISMATCH_DETECTED" if has_entity_date_issue else ("CONSISTENT" if (ext_ok or orig_comp.get("original_found")) else "UNVERIFIED"),
            "detail": (
                f"Mismatch flagged in: {', '.join(manip_types)}."
                if has_entity_date_issue
                else "Extracted dates, numbers, locations, and organizations showed no detected discrepancy."
            ),
        },
        "factual_claim_verification": {
            "label": "5. External Factual Claim Verification",
            "status": fv_status,
            "detail": fv_result.get("status_message", ""),
        },
        "confidence_assessment": {
            "label": "6. Evidence & Confidence Assessment",
            "confidence_pct": final_confidence_pct,
            "detail": confidence_explanation,
        },
    }

    return {
        "ml_prediction": ml_pred_short,
        "ml_confidence_pct": ml_conf,
        "ml_real_probability_pct": ml_real_pct,
        "ml_fake_probability_pct": ml_fake_pct,
        "fact_verification_result": fv_status,
        "source_verification_status": fv_result.get("source_verification_status", fv_status),
        "manipulation_status": manipulation_label,
        "manipulation_detected": bool(final_verdict == "MANIPULATED"),
        "manipulation_types": manip_types,
        "external_available": ext_ok,
        "disagreement_detected": disagreement,
        "disagreement_note": disagreement_note,
        "evidence_based_assessment": fv_result.get("status_message", ""),
        "overall_assessment": overall_assessment,
        "overall_badge": overall_badge,
        "final_verdict": final_verdict,
        "final_classification": final_verdict,
        "final_short": final_short,
        "final_class": final_class,
        "final_confidence_pct": final_confidence_pct,
        "confidence_score": final_confidence_pct,
        "explanation": confidence_explanation if fv_status in ("UNVERIFIED", "UNAVAILABLE") else (fv_result.get("status_message") or confidence_explanation),
        "original_source": original_source_info,
        "specific_changes_detected": specific_changes_detected,
        "supporting_verification_sources": supporting_verification_sources,
        "uncertainty_reason": uncertainty_reason,
        "confidence_explanation": confidence_explanation,
        "verdict_basis": verdict_basis,
        "verification_layers": verification_layers,
    }
