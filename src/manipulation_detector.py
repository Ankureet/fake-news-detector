"""
Dedicated Manipulation Detection & Original-Source Comparison Module.

Detects altered versions of genuine news articles by combining:
1. Trusted original-source matching (explicit reference report, retrieved live
   credible sources, and leak-free local verified genuine corpora).
2. Token- and sentence-level alignment (difflib.SequenceMatcher) preserving
   grouped numbers (e.g. '1,000'), dates, negations, and punctuation.
3. Semantic contradiction analysis (approved<->rejected, increased<->decreased,
   won<->lost, announced<->cancelled, role reversals) and factual slot diffs
   (dates, numbers/quantities, named entities, organizations, locations).
4. Strict separation between harmless copy-editing (punctuation, spacing,
   capitalization, minor typos) and substantive factual manipulation.
"""

import difflib
import html
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.config import DATASETS_CLEANED_DIR
from src.preprocessing import clean_text_statement

_CORPUS_LOCK = threading.Lock()

# Keep currency-prefixed numbers (e.g. ₹5,000, $50), comma-formatted numbers (1,000), decimals, and quotes
_DIFF_TOKEN_RE = re.compile(
    r"[₹$€£]\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[₹$€£]\s?\d+(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|[A-Za-z]+(?:['’-][A-Za-z]+)*|[.,!?;:\"“”'()-]"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(\[])")
_URL_STRIP_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

_PUNCT_TOKENS = {".", ",", "!", "?", ";", ":", "\"", "“", "”", "'", "-", "—", "–", "(", ")"}
_MINOR_ARTICLES = {"a", "an", "the"}
_HARMLESS_GRAMMAR_TOKENS = {
    "a", "an", "the", "that", "which", "who", "whom", "also", "currently",
    "is", "was", "are", "were", "has", "have", "had", "been", "be",
}
_HARMLESS_GRAMMAR_PAIRS: List[Set[str]] = [
    {"is", "was"}, {"are", "were"}, {"has", "had"}, {"have", "had"},
    {"which", "that"}, {"who", "that"}, {"among", "between"}, {"in", "at"},
    {"toward", "towards"}, {"while", "whilst"}, {"although", "though"},
    {"says", "said"}, {"say", "said"}, {"announces", "announced"}, {"announce", "announced"},
    {"reports", "reported"}, {"report", "reported"}, {"confirms", "confirmed"}, {"confirm", "confirmed"},
    {"states", "stated"}, {"state", "stated"}, {"will", "would"},
]
_CONTRACTION_EQUIV: Dict[str, str] = {
    "can't": "cannot", "cant": "cannot",
    "won't": "will not", "wont": "will not",
    "didn't": "did not", "didnt": "did not",
    "doesn't": "does not", "doesnt": "does not",
    "don't": "do not", "dont": "do not",
    "isn't": "is not", "isnt": "is not",
    "aren't": "are not", "arent": "are not",
    "wasn't": "was not", "wasnt": "was not",
    "weren't": "were not", "werent": "were not",
    "hasn't": "has not", "hasnt": "has not",
    "haven't": "have not", "havent": "have not",
    "hadn't": "had not", "hadnt": "had not",
    "couldn't": "could not", "couldnt": "could not",
    "wouldn't": "would not", "wouldnt": "would not",
    "shouldn't": "should not", "shouldnt": "should not",
    "it's": "it is", "that's": "that is", "there's": "there is",
    "they're": "they are", "we're": "we are",
}
_MODALITY_REVERSAL_WORDS = {
    "allegedly", "reportedly", "rumored", "rumoured", "unconfirmed", "false",
    "fake", "hoax", "failed", "refused", "denied", "cancelled", "canceled",
}

_NEGATION_WORDS = {
    "no", "not", "never", "neither", "nor", "without", "none", "nothing",
    "cannot", "cant", "can't", "didnt", "didn't", "doesnt", "doesn't",
    "dont", "don't", "wont", "won't", "isnt", "isn't", "arent", "aren't",
    "wasnt", "wasn't", "werent", "weren't", "hasnt", "hasn't", "havent", "haven't",
    "longer",
}

_DATE_TIMELINE_WORDS = {
    "jan", "january", "feb", "february", "mar", "march", "apr", "april", "may",
    "jun", "june", "jul", "july", "aug", "august", "sep", "sept", "september",
    "oct", "october", "nov", "november", "dec", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "today", "tonight", "yesterday", "tomorrow", "before", "after", "during",
    "earlier", "later", "next", "last", "breaking", "morning", "evening",
}

_COMMON_SENTENCE_STARTERS = {
    "the", "a", "an", "this", "that", "these", "those", "however", "meanwhile",
    "moreover", "furthermore", "additionally", "officials", "police", "sources",
    "reports", "according", "after", "before", "during", "while", "when", "where",
    "although", "despite", "in", "on", "at", "by", "for", "with", "from", "and",
    "but", "or", "if", "as", "breaking", "update", "news",
}

_HARMLESS_SYNONYM_GROUPS: List[Set[str]] = [
    {"said", "stated", "told", "noted", "added", "reported", "says", "states"},
    {"us", "usa"},
    {"uk", "britain"},
    {"govt", "government"},
    {"percent", "%"},
    {"approx", "approximately", "around", "about", "nearly", "roughly"},
    {"big", "large", "major"},
    {"firm", "company", "corporation"},
    {"chief", "head", "leader"},
    {"keeps", "holds", "maintains", "kept", "held", "maintained"},
    {"unchanged", "steady", "flat"},
    {"unveils", "announces", "reveals", "unveiled", "announced", "revealed"},
    {"talks", "discussions", "negotiations"},
    {"pledges", "promises", "vows", "pledged", "promised", "vowed"},
    {"warns", "cautions", "warned", "cautioned"},
]

_ROLE_SWAP_VERBS = {
    "defeated", "defeat", "beat", "acquired", "bought", "sued", "arrested",
    "fired", "dismissed", "appointed", "accused", "blamed", "attacked",
    "invaded", "sanctioned", "fined", "banned", "overtook", "replaced",
}

_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
    "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "billion", "trillion", "lakh", "lakhs", "crore",
    "crores", "half", "double", "triple", "percent",
}

# Shared canonical opposite-meaning word groups used across manipulation & fact checks
SEMANTIC_OPPOSITE_GROUPS: List[Tuple[str, Set[str], Set[str]]] = [
    (
        "approve_reject",
        {"approve", "approved", "approves", "approving", "passed", "pass", "passes", "cleared", "clear", "legalized", "legalize", "allowed", "allow", "accepted", "accept"},
        {"reject", "rejected", "rejects", "rejecting", "blocked", "block", "blocks", "banned", "ban", "bans", "prohibited", "vetoed", "refused", "refuse"},
    ),
    (
        "announce_cancel",
        {"announce", "announced", "announces", "launch", "launched", "launches", "started", "start", "initiated", "introduced"},
        {"cancel", "cancelled", "canceled", "cancels", "halted", "halt", "scrapped", "scrap", "suspended", "abandoned", "withdrawn", "retracted"},
    ),
    (
        "increase_decrease",
        {"increase", "increased", "increases", "increasing", "rose", "risen", "rise", "rises", "surged", "surge", "gained", "doubled", "soared", "raised", "expanded"},
        {"decrease", "decreased", "decreases", "decreasing", "fell", "fallen", "fall", "falls", "dropped", "drop", "declined", "decline", "halved", "cut", "reduced", "shrank"},
    ),
    (
        "confirm_deny",
        {"confirm", "confirmed", "confirms", "admitted", "admit", "acknowledged", "verified", "verify", "supported", "backed"},
        {"deny", "denied", "denies", "refuted", "refute", "dismissed", "dismiss", "opposed", "oppose", "disputed"},
    ),
    (
        "convict_acquit",
        {"convict", "convicted", "guilty", "sentenced", "imprisoned", "arrested", "charged"},
        {"acquit", "acquitted", "exonerated", "innocent", "freed", "released"},
    ),
    (
        "survive_die",
        {"survive", "survived", "alive", "recovered", "rescued"},
        {"died", "die", "dead", "deceased", "killed", "perished"},
    ),
    (
        "appoint_resign",
        {"appoint", "appointed", "reappointed", "promoted", "elected", "hired"},
        {"resign", "resigned", "fired", "dismissed", "removed", "ousted"},
    ),
    (
        "win_lose",
        {"win", "won", "wins", "winning", "victory", "triumphed"},
        {"lose", "lost", "loses", "losing", "defeated", "defeat"},
    ),
    (
        "end_continue",
        {"ended", "end", "ends", "ending", "terminated", "ceased", "lifted", "lift", "revoked", "stopped"},
        {"ongoing", "continues", "continue", "continued", "active"},
    ),
    (
        "safe_toxic",
        {"safe", "harmless", "healthy", "benign", "effective", "curative"},
        {"toxic", "harmful", "dangerous", "lethal", "deadly", "poisonous", "ineffective", "fatal"},
    ),
    (
        "legal_illegal",
        {"legal", "lawful", "valid", "authorized", "authorised", "permitted", "constitutional"},
        {"illegal", "unlawful", "invalid", "unauthorized", "unauthorised", "unconstitutional", "prohibited"},
    ),
    (
        "true_false",
        {"true", "real", "genuine", "authentic", "accurate", "factual"},
        {"false", "fake", "fabricated", "hoax", "bogus", "forged", "counterfeit"},
    ),
    (
        "build_destroy",
        {"built", "build", "constructed", "opened", "restored", "repaired", "saved", "protected"},
        {"destroyed", "destroy", "demolished", "collapsed", "damaged", "ruined", "razed"},
    ),
    (
        "peace_war",
        {"peace", "ceasefire", "truce", "treaty", "reconciliation"},
        {"war", "invasion", "attack", "conflict", "airstrike", "bombing"},
    ),
    (
        "free_detain",
        {"free", "freed", "bailed", "pardoned"},
        {"detained", "jailed", "imprisoned", "custody"},
    ),
    (
        "mandatory_optional",
        {"mandatory", "compulsory", "required", "forced"},
        {"optional", "voluntary", "exempt", "waived"},
    ),
    (
        "vaccinated_unvaccinated",
        {"vaccinated", "immunized"},
        {"unvaccinated", "unimmunized"},
    ),
    (
        "profit_loss",
        {"profit", "profits", "profitable", "surplus", "earnings", "gain", "gains"},
        {"loss", "losses", "unprofitable", "deficit", "deficits", "shortfall", "bankruptcy"},
    ),
    (
        "support_oppose",
        {"support", "supports", "supported", "supporting", "endorse", "endorsed", "favor", "favors", "favoured"},
        {"oppose", "opposes", "opposed", "opposing", "condemn", "condemned", "criticize", "criticized"},
    ),
    (
        "open_close",
        {"open", "opened", "opens", "reopen", "reopened"},
        {"close", "closed", "closes", "shut", "shutdown"},
    ),
    (
        "hire_fire",
        {"hire", "hired", "hires", "recruit", "recruited", "employ", "employed"},
        {"fire", "fired", "fires", "layoff", "layoffs", "laid", "dismiss", "dismissed"},
    ),
    (
        "guilty_innocent",
        {"guilty", "convicted", "liable", "culpable"},
        {"innocent", "acquitted", "exonerated"},
    ),
    (
        "peaceful_violent",
        {"peaceful", "calm", "orderly", "nonviolent"},
        {"violent", "riot", "riots", "deadly", "clashes"},
    ),
    (
        "hike_slash",
        {"hike", "hiked", "boost", "boosted", "doubled", "tripled"},
        {"slash", "slashed", "halved", "cut", "cuts"},
    ),
]

_OPPOSITE_WORD_SET: Set[str] = set()
for _grp, _a, _b in SEMANTIC_OPPOSITE_GROUPS:
    _OPPOSITE_WORD_SET.update(_a)
    _OPPOSITE_WORD_SET.update(_b)

_LOCAL_CORPUS_CACHE: Dict[str, Any] = {"loaded": False, "records": [], "index": {}}


def _load_trusted_local_corpus() -> Tuple[List[Dict[str, Any]], Dict[str, List[int]]]:
    """
    Loads verified genuine records strictly from non-test local datasets so genuine
    reports (and any subtle edits of them) can be matched reliably.
    """
    if _LOCAL_CORPUS_CACHE["loaded"]:
        return _LOCAL_CORPUS_CACHE["records"], _LOCAL_CORPUS_CACHE["index"]

    with _CORPUS_LOCK:
        if _LOCAL_CORPUS_CACHE["loaded"]:
            return _LOCAL_CORPUS_CACHE["records"], _LOCAL_CORPUS_CACHE["index"]
        records: List[Dict[str, Any]] = []
        seen_norm: Set[str] = set()

        def _add_record(text: str, source_name: str, domain: str, tier: int, date_str: str, url: str = "") -> None:
            raw = _URL_STRIP_RE.sub("", (text or "")).strip()
            raw = re.sub(r"\s+", " ", raw)
            norm = raw.lower()
            if len(raw) < 20 or norm in seen_norm:
                return
            seen_norm.add(norm)
            tokens = {
                w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", raw)
                if len(w) >= 3
            }
            if len(tokens) < 3:
                return
            records.append({
                "text": raw,
                "tokens": tokens,
                "source_name": source_name,
                "source_domain": domain,
                "tier": tier,
                "published_date": date_str or "Verified Local Corpus",
                "url": url,
            })

        # 1. Live verified news CSV (label == 0 only)
        live_csv = DATASETS_CLEANED_DIR / "live_verified_news.csv"
        if live_csv.exists():
            try:
                ldf = pd.read_csv(live_csv)
                for _, row in ldf[ldf["label"] == 0].iterrows():
                    raw_tier = row.get("source_tier")
                    tier_int = int(raw_tier) if pd.notna(raw_tier) else 3
                    _add_record(
                        str(row.get("statement") or row.get("cleaned_statement") or ""),
                        str(row.get("source_name") or "Live Credible News Feed"),
                        str(row.get("source_domain") or "credible-feed"),
                        tier_int,
                        str(row.get("published_date") or ""),
                        str(row.get("source_url") or ""),
                    )
            except Exception:
                pass

        # 2. PHEME cleaned verified true crisis rumours (label == 0 only)
        pheme_csv = DATASETS_CLEANED_DIR / "pheme_cleaned.csv"
        if pheme_csv.exists():
            try:
                pdf = pd.read_csv(pheme_csv)
                for _, row in pdf[pdf["label"] == 0].iterrows():
                    _add_record(
                        str(row.get("statement") or ""),
                        f"PHEME Verified Source ({row.get('speaker') or row.get('event') or 'Crisis Wire'})",
                        "pheme-verified-corpus",
                        3,
                        str(row.get("timestamp") or "")[:16],
                    )
            except Exception:
                pass

        # 3. LIAR train + valid strictly verified 'true' statements (never test.csv)
        for fname in ("train.csv", "valid.csv"):
            fpath = DATASETS_CLEANED_DIR / fname
            if fpath.exists():
                try:
                    df = pd.read_csv(fpath)
                    if "original_label" in df.columns:
                        sub = df[df["original_label"].astype(str).str.lower() == "true"]
                    else:
                        sub = df[df["label"] == 0]
                    for _, row in sub.iterrows():
                        _add_record(
                            str(row.get("statement") or ""),
                            f"PolitiFact Verified True ({row.get('speaker') or 'Record'})",
                            "politifact-verified-true",
                            3,
                            fname,
                        )
                except Exception:
                    pass

        index: Dict[str, List[int]] = {}
        for idx, rec in enumerate(records):
            for tok in rec["tokens"]:
                index.setdefault(tok, []).append(idx)

        _LOCAL_CORPUS_CACHE["records"] = records
        _LOCAL_CORPUS_CACHE["index"] = index
        _LOCAL_CORPUS_CACHE["loaded"] = True
        return _LOCAL_CORPUS_CACHE["records"], _LOCAL_CORPUS_CACHE["index"]


def search_local_trusted_sources(submitted_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Finds best-matching verified genuine records from local trusted datasets."""
    records, index = _load_trusted_local_corpus()
    if not records:
        return []

    sub_tokens = {
        w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", submitted_text or "")
        if len(w) >= 3
    }
    if len(sub_tokens) < 2:
        return []

    hit_counts: Dict[int, int] = {}
    for tok in sub_tokens:
        for doc_id in index.get(tok, ()):
            hit_counts[doc_id] = hit_counts.get(doc_id, 0) + 1

    if not hit_counts:
        return []

    top_candidates = sorted(hit_counts.items(), key=lambda kv: kv[1], reverse=True)[:30]
    scored: List[Dict[str, Any]] = []
    sub_clean = clean_text_statement(submitted_text).lower()

    for doc_id, overlap in top_candidates:
        rec = records[doc_id]
        union_len = max(1, len(sub_tokens | rec["tokens"]))
        jaccard = overlap / union_len
        containment = overlap / max(1, min(len(sub_tokens), len(rec["tokens"])))
        seq_ratio = difflib.SequenceMatcher(None, rec["text"].lower(), sub_clean).ratio()
        score = 0.45 * seq_ratio + 0.35 * containment + 0.20 * jaccard
        if (score >= 0.68 and seq_ratio >= 0.68 and overlap >= 4) or (seq_ratio >= 0.72 and overlap >= 3):
            scored.append({
                "text": rec["text"],
                "source_name": rec["source_name"],
                "source_domain": rec["source_domain"],
                "tier": rec["tier"],
                "published_date": rec["published_date"],
                "url": rec["url"],
                "match_score": round(score, 3),
                "seq_ratio": round(seq_ratio, 3),
                "is_full_report": True,
            })

    scored.sort(key=lambda x: x["match_score"], reverse=True)
    return scored[:top_k]


def _tokenize_for_diff(text: str) -> List[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    # Normalize currency whitespace like "₹ 500" -> "₹500" before tokenizing
    clean = re.sub(r"([₹$€£])\s+(\d)", r"\1\2", clean)
    return _DIFF_TOKEN_RE.findall(clean)


def _join_tokens(tokens: List[str]) -> str:
    out: List[str] = []
    for tok in tokens:
        if not out:
            out.append(tok)
        elif tok in {".", ",", "!", "?", ";", ":", "”"}:
            out[-1] = out[-1] + tok
        elif out[-1] in {"“", "("}:
            out[-1] = out[-1] + tok
        else:
            out.append(" " + tok)
    return "".join(out)


def _is_contraction_equiv(orig_non_punct: List[str], sub_non_punct: List[str]) -> bool:
    """Returns True when diff only expands/contracts standard contractions (e.g., didn't <-> did not)."""
    o_norm = " ".join(t.lower().replace("’", "'") for t in orig_non_punct)
    s_norm = " ".join(t.lower().replace("’", "'") for t in sub_non_punct)
    if not o_norm or not s_norm:
        return False
    o_exp = " ".join(_CONTRACTION_EQUIV.get(tok, tok) for tok in o_norm.split())
    s_exp = " ".join(_CONTRACTION_EQUIV.get(tok, tok) for tok in s_norm.split())
    return o_exp == s_exp or o_exp.replace(" ", "") == s_exp.replace(" ", "")


def _are_grammatical_variants(w1: str, w2: str) -> bool:
    """Checks whether two lowercase words are harmless grammatical/tense/plural/US-UK variants."""
    l1, l2 = w1.lower(), w2.lower()
    if l1 == l2:
        return True
    if l1 in _OPPOSITE_WORD_SET or l2 in _OPPOSITE_WORD_SET:
        # Only allow strict tense/plural of the EXACT same lemma, never opposite poles
        if are_semantic_opposites(l1, l2):
            return False
    for grp in _HARMLESS_GRAMMAR_PAIRS:
        if l1 in grp and l2 in grp:
            return True
    if not (l1.isalpha() and l2.isalpha()):
        return False
    if l1 in _NEGATION_WORDS or l2 in _NEGATION_WORDS or l1 in _NUMBER_WORDS or l2 in _NUMBER_WORDS:
        return False

    # Singular / plural / regular verb inflections sharing >= 4-char root
    shorter, longer = (l1, l2) if len(l1) <= len(l2) else (l2, l1)
    if len(shorter) >= 4:
        if longer in (shorter + "s", shorter + "es", shorter + "ed", shorter + "d", shorter + "ing"):
            return True
        if shorter.endswith("y") and longer in (shorter[:-1] + "ies", shorter[:-1] + "ied"):
            return True
        if shorter.endswith("e") and longer == shorter[:-1] + "ing":
            return True
    # Common UK/US spelling equivalences (e.g. cancelled/canceled, colour/color, centre/center)
    uk_us_pairs = [
        ("cancelled", "canceled"), ("counsellor", "counselor"), ("defence", "defense"),
        ("offence", "offense"), ("programme", "program"), ("centre", "center"),
        ("colour", "color"), ("labour", "labor"), ("favour", "favor"),
        ("honour", "honor"), ("neighbour", "neighbor"), ("organisation", "organization"),
        ("realise", "realize"), ("recognise", "recognize"), ("analyse", "analyze"),
    ]
    for a, b in uk_us_pairs:
        if {l1, l2} == {a, b}:
            return True
    return False


def _quoted_token_indices(tokens: List[str]) -> Set[int]:
    """Identifies token indices appearing inside double/curly quotation marks."""
    indices: Set[int] = set()
    in_quote = False
    for idx, tok in enumerate(tokens):
        if tok in {'"', '“', '”'}:
            if tok == '“':
                in_quote = True
            elif tok == '”':
                in_quote = False
            else:
                in_quote = not in_quote
            continue
        if in_quote:
            indices.add(idx)
    return indices


def _extract_quotations(text: str) -> List[str]:
    """Extracts quoted text spans from an article."""
    quotes = re.findall(r'["“]([^"”]{4,400})["”]', text or "")
    return [re.sub(r"\s+", " ", q).strip() for q in quotes if q.strip()]


def are_semantic_opposites(w1: str, w2: str) -> bool:
    """Checks whether two words belong to opposing semantic poles or prefix-negated pairs."""
    l1, l2 = w1.lower(), w2.lower()
    if l1 == l2:
        return False
    for _grp, grp_a, grp_b in SEMANTIC_OPPOSITE_GROUPS:
        if (l1 in grp_a and l2 in grp_b) or (l1 in grp_b and l2 in grp_a):
            return True
    if l1.isalpha() and l2.isalpha():
        for pref in ("un", "non", "dis", "in", "im", "ir", "il"):
            if l1.startswith(pref) and len(l1) - len(pref) >= 4 and l1[len(pref):] == l2:
                return True
            if l2.startswith(pref) and len(l2) - len(pref) >= 4 and l2[len(pref):] == l1:
                return True
    return False


def _are_harmless_synonyms(w1: str, w2: str) -> bool:
    l1, l2 = w1.lower(), w2.lower()
    for grp in _HARMLESS_SYNONYM_GROUPS:
        if l1 in grp and l2 in grp:
            return True
    return False


def _parse_simple_number(tokens: List[str]) -> Optional[float]:
    """Parses simple digit or word-number phrases like '500' or 'five hundred' for equivalence checks."""
    if not tokens:
        return None
    word_map = {
        "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
        "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
        "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0, "fourteen": 14.0,
        "fifteen": 15.0, "sixteen": 16.0, "seventeen": 17.0, "eighteen": 18.0,
        "nineteen": 19.0, "twenty": 20.0, "thirty": 30.0, "forty": 40.0,
        "fifty": 50.0, "sixty": 60.0, "seventy": 70.0, "eighty": 80.0, "ninety": 90.0,
    }
    scale_map = {
        "hundred": 100.0, "thousand": 1_000.0, "lakh": 100_000.0, "lakhs": 100_000.0,
        "million": 1_000_000.0, "crore": 10_000_000.0, "crores": 10_000_000.0,
        "billion": 1_000_000_000.0, "trillion": 1_000_000_000_000.0,
    }
    cleaned = [t.lower().lstrip("₹$€£").replace(",", "") for t in tokens if t]
    if len(cleaned) == 1:
        if cleaned[0] in word_map:
            return word_map[cleaned[0]]
        try:
            return float(cleaned[0])
        except ValueError:
            return None
    if len(cleaned) == 2 and cleaned[1] in scale_map:
        base = word_map.get(cleaned[0])
        if base is None:
            try:
                base = float(cleaned[0])
            except ValueError:
                return None
        return base * scale_map[cleaned[1]]
    return None


def _classify_diff_op(
    tag: str,
    orig_slice: List[str],
    sub_slice: List[str],
    context_tokens: Optional[List[str]] = None,
    is_full_report: bool = True,
    in_quote: bool = False,
) -> Tuple[str, str, str]:
    """
    Classifies a SequenceMatcher diff operation into:
    (severity: 'harmless' | 'substantive', category: str, note: str).
    Harmless punctuation, capitalization, formatting, grammar adjustments,
    contraction expansions, synonyms, and minor spelling fixes never trigger MANIPULATED.
    """
    orig_non_punct = [t for t in orig_slice if t not in _PUNCT_TOKENS]
    sub_non_punct = [t for t in sub_slice if t not in _PUNCT_TOKENS]

    # 1. Pure punctuation / formatting changes
    if not orig_non_punct and not sub_non_punct:
        return "harmless", "Punctuation / Formatting", "Minor punctuation adjustment only."

    orig_str = " ".join(orig_non_punct)
    sub_str = " ".join(sub_non_punct)

    # 2. Capitalization-only or contraction expansion equivalence (e.g. didn't <-> did not)
    if orig_str.lower() == sub_str.lower():
        return "harmless", "Capitalization / Formatting", "Case or formatting adjustment only."
    if _is_contraction_equiv(orig_non_punct, sub_non_punct):
        return "harmless", "Contraction / Grammar Formatting", f"Equivalent contraction form ('{orig_str}' <-> '{sub_str}')."

    all_changed = orig_non_punct + sub_non_punct
    all_lower = [t.lower() for t in all_changed]
    ctx_lower = {t.lower() for t in (context_tokens or [])}

    # 3. Negation inserted/deleted/replaced
    if any(w in _NEGATION_WORDS for w in all_lower):
        cat = "Quotation Alteration" if in_quote else "Negation Change"
        return "substantive", cat, f"Negation modified ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."

    # 4. Date or timeline change (when comparing against a full report, or replacing an existing date in a headline)
    is_num_next_to_month = (
        any(any(ch.isdigit() for ch in w) for w in all_lower)
        and bool(ctx_lower & _DATE_TIMELINE_WORDS)
    )
    if is_num_next_to_month or any(w in _DATE_TIMELINE_WORDS or re.match(r"^(?:19|20)\d{2}$", w) for w in all_lower):
        if not is_full_report and tag in ("insert", "delete"):
            return "harmless", "Headline Context / Brevity", f"Additional date/timeline context ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."
        cat = "Quotation Alteration" if in_quote else "Date / Timeline Change"
        return "substantive", cat, f"Date or timeline altered ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."

    # 5. Numeric / currency / quantity change (when comparing against a full report, or replacing an existing figure)
    if any(any(ch.isdigit() for ch in w) or w in _NUMBER_WORDS or w[0] in "₹$€£" for w in all_lower if w):
        if not is_full_report and tag in ("insert", "delete"):
            return "harmless", "Headline Context / Brevity", f"Additional numeric detail ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."
        n_orig = _parse_simple_number(orig_non_punct)
        n_sub = _parse_simple_number(sub_non_punct)
        if n_orig is not None and n_sub is not None and abs(n_orig - n_sub) <= 1e-9:
            o_curr = next((t[0] for t in orig_non_punct if t and t[0] in "₹$€£"), "")
            s_curr = next((t[0] for t in sub_non_punct if t and t[0] in "₹$€£"), "")
            if o_curr == s_curr:
                return "harmless", "Numeric Formatting", f"Equivalent numeric expression ('{orig_str}' <-> '{sub_str}')."
        cat = "Quotation Alteration" if in_quote else "Number / Quantity Change"
        return "substantive", cat, f"Numeric value or currency altered ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."

    # 6. Action / Semantic antonym reversal
    for w1 in orig_non_punct:
        for w2 in sub_non_punct:
            if are_semantic_opposites(w1, w2):
                cat = "Quotation Alteration" if in_quote else "Action / Semantic Reversal"
                return "substantive", cat, f"Meaning reversed ('{w1}' -> '{w2}')."

    # 7. Substantive change inside a direct quotation (strict on full reports; headline brevity allowed on insert/delete)
    if in_quote and (is_full_report or tag == "replace"):
        if len(orig_non_punct) == 1 and len(sub_non_punct) == 1:
            w1, w2 = orig_non_punct[0].lower(), sub_non_punct[0].lower()
            if w1 in _MINOR_ARTICLES and w2 in _MINOR_ARTICLES:
                return "harmless", "Minor Phrasing", f"Article variation ('{orig_str}' -> '{sub_str}')."
            if w1.isalpha() and w2.isalpha() and len(w1) >= 5 and len(w2) >= 5 and difflib.SequenceMatcher(None, w1, w2).ratio() >= 0.84:
                return "harmless", "Spelling Correction", f"Minor spelling normalization ('{orig_str}' -> '{sub_str}')."
        if tag in ("insert", "delete") and all(w in _MINOR_ARTICLES for w in all_lower):
            return "harmless", "Minor Phrasing", f"Minor article adjustment ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."
        return "substantive", "Quotation Alteration", f"Quoted statement altered ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."

    # 8. Harmless insertion/deletion of minor articles or auxiliary/grammar fillers
    if tag in ("insert", "delete") and len(all_lower) <= 2 and all(w in _HARMLESS_GRAMMAR_TOKENS for w in all_lower):
        return "harmless", "Minor Grammatical Adjustment", f"Minor grammatical filler ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."

    # 9. Minor article swap, grammatical variant, or harmless journalistic synonym
    if len(orig_non_punct) == 1 and len(sub_non_punct) == 1:
        w1, w2 = orig_non_punct[0].lower(), sub_non_punct[0].lower()
        if w1 in _MINOR_ARTICLES and w2 in _MINOR_ARTICLES:
            return "harmless", "Minor Phrasing", f"Article variation ('{orig_str}' -> '{sub_str}')."
        if _are_harmless_synonyms(w1, w2):
            return "harmless", "Minor Phrasing / Synonym", f"Equivalent phrasing ('{orig_str}' -> '{sub_str}')."
        if _are_grammatical_variants(w1, w2):
            return "harmless", "Minor Grammatical Adjustment", f"Grammatical/tense variant ('{orig_str}' -> '{sub_str}')."

    # Multi-token auxiliary tense adjustment like "announced" <-> "has announced"
    if tag == "replace" and len(orig_non_punct) <= 2 and len(sub_non_punct) <= 2:
        o_core = [w for w in orig_non_punct if w.lower() not in _HARMLESS_GRAMMAR_TOKENS]
        s_core = [w for w in sub_non_punct if w.lower() not in _HARMLESS_GRAMMAR_TOKENS]
        if len(o_core) == 1 and len(s_core) == 1 and _are_grammatical_variants(o_core[0], s_core[0]):
            return "harmless", "Minor Grammatical Adjustment", f"Tense/aspect adjustment ('{orig_str}' -> '{sub_str}')."

    # 10. Proper noun / person / organization / location change (exclude common sentence starters)
    has_proper = any(
        len(t) >= 2 and t[0].isupper() and t.lower() not in _COMMON_SENTENCE_STARTERS
        for t in all_changed
    )
    if has_proper:
        if not is_full_report and tag in ("insert", "delete"):
            # Headline brevity often omits a location/title that full sentence includes
            return "harmless", "Headline Context / Brevity", f"Additional context token ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."
        return "substantive", "Entity / Name / Location Change", f"Named entity or location altered ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."

    # 11. Minor spelling correction on lowercase non-opposite alphabetic word
    if tag == "replace" and len(orig_non_punct) == 1 and len(sub_non_punct) == 1:
        w1, w2 = orig_non_punct[0].lower(), sub_non_punct[0].lower()
        if w1.isalpha() and w2.isalpha() and len(w1) >= 5 and len(w2) >= 5:
            if w1 not in _OPPOSITE_WORD_SET and w2 not in _OPPOSITE_WORD_SET:
                if difflib.SequenceMatcher(None, w1, w2).ratio() >= 0.78:
                    return "harmless", "Spelling Correction", f"Minor spelling normalization ('{orig_str}' -> '{sub_str}')."

    # 12. Headline brevity / paraphrasing vs full-report factual wording changes
    if not is_full_report:
        if any(w in _MODALITY_REVERSAL_WORDS for w in all_lower):
            return "substantive", "Headline / Modality Alteration", f"Headline framing altered ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."
        if tag in ("insert", "delete"):
            return "harmless", "Headline Context / Brevity", f"Headline-to-sentence context difference ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."
        if len(orig_non_punct) <= 5 and len(sub_non_punct) <= 5:
            return "harmless", "Headline Paraphrasing", f"Non-contradictory headline phrasing ('{orig_str}' -> '{sub_str}')."

    return "substantive", "Word / Factual Claim Alteration", f"Altered wording ('{orig_str or 'none'}' -> '{sub_str or 'none'}')."


def _join_raw_html_tokens(parts: List[str]) -> str:
    """Joins escaped HTML/mark token strings with natural punctuation spacing."""
    out: List[str] = []
    for p in parts:
        plain = re.sub(r"<[^>]+>", "", p).strip()
        if not out:
            out.append(p)
        elif plain in {".", ",", "!", "?", ";", ":"}:
            out[-1] = out[-1] + p
        else:
            out.append(" " + p)
    return "".join(out)


def _align_reordered_sentences(
    orig_sents: List[str],
    sub_sents: List[str],
) -> Tuple[str, str, bool]:
    """
    Aligns sentences 1-to-1 when sentences were rearranged without losing content.
    Returns (aligned_orig, aligned_sub, was_reordered).
    """
    if len(orig_sents) < 2 or len(sub_sents) < 2 or len(orig_sents) != len(sub_sents):
        return " ".join(orig_sents), " ".join(sub_sents), False

    n = len(orig_sents)
    pair_scores: List[Tuple[float, int, int]] = []
    for si, s_txt in enumerate(sub_sents):
        for oi, o_txt in enumerate(orig_sents):
            sim = difflib.SequenceMatcher(None, o_txt.lower(), s_txt.lower()).ratio()
            pair_scores.append((sim, oi, si))
    pair_scores.sort(reverse=True)

    used_o: Set[int] = set()
    used_s: Set[int] = set()
    matched: List[Tuple[int, int, float]] = []
    for sim, oi, si in pair_scores:
        if oi in used_o or si in used_s or sim < 0.45:
            continue
        used_o.add(oi)
        used_s.add(si)
        matched.append((oi, si, sim))

    if len(matched) != n:
        return " ".join(orig_sents), " ".join(sub_sents), False

    matched.sort(key=lambda x: x[1])
    orig_order = [oi for oi, _, _ in matched]
    if orig_order == list(range(n)):
        return " ".join(orig_sents), " ".join(sub_sents), False

    aligned_orig = " ".join(orig_sents[oi] for oi, _, _ in matched)
    aligned_sub = " ".join(sub_sents[si] for _, si, _ in matched)
    return aligned_orig, aligned_sub, True


def _is_passive_voice_paraphrase(
    orig_tokens: List[str],
    sub_tokens: List[str],
    word_changes: List[Dict[str, Any]],
) -> bool:
    """
    Detects active <-> passive voice paraphrasing where all non-grammar content words,
    numbers, entities, and polarity remain identical (e.g., 'X approved Y' <-> 'Y was approved by X').
    """
    substantive = [wc for wc in word_changes if wc["severity"] == "substantive"]
    if not substantive:
        return False
    # Never treat negation, date, number, quote, or semantic reversals as passive paraphrasing
    blocked_cats = {
        "Negation Change", "Date / Timeline Change", "Number / Quantity Change",
        "Action / Semantic Reversal", "Quotation Alteration",
    }
    if any(wc["category"] in blocked_cats for wc in substantive):
        return False

    o_low = [t.lower() for t in orig_tokens if t not in _PUNCT_TOKENS]
    s_low = [t.lower() for t in sub_tokens if t not in _PUNCT_TOKENS]
    passive_markers = {"was", "were", "is", "are", "been", "by"}
    has_passive_shift = ("by" in o_low) != ("by" in s_low)
    if not has_passive_shift:
        return False

    o_content = sorted(w for w in o_low if w not in _HARMLESS_GRAMMAR_TOKENS and w not in passive_markers)
    s_content = sorted(w for w in s_low if w not in _HARMLESS_GRAMMAR_TOKENS and w not in passive_markers)
    if o_content != s_content or len(o_content) < 3:
        return False

    # Verify agent after "by" in the passive form matches the active subject (prevents role-reversal masking)
    passive_seq, active_seq = (s_low, o_low) if "by" in s_low else (o_low, s_low)
    by_idx = passive_seq.index("by")
    agent_words = [w for w in passive_seq[by_idx + 1:] if w not in _HARMLESS_GRAMMAR_TOKENS]
    active_head = [w for w in active_seq[:max(2, len(active_seq) // 2)] if w not in _HARMLESS_GRAMMAR_TOKENS]
    if agent_words and active_head and agent_words[0] == active_head[0]:
        return True
    return False


def compare_against_original_source(
    submitted_text: str,
    original_text: str,
    source_meta: Optional[Dict[str, Any]] = None,
    is_full_report: bool = True,
) -> Dict[str, Any]:
    """
    Compares submitted text against a matched original source at both word and sentence level,
    highlighting exact changes and distinguishing harmless edits from substantive manipulations.
    """
    source_meta = source_meta or {}
    sub_clean = re.sub(r"\s+", " ", (submitted_text or "").strip())
    orig_clean = re.sub(r"\s+", " ", (original_text or "").strip())

    sub_sents = _SENTENCE_SPLIT_RE.split(sub_clean) or [sub_clean]
    orig_sents = _SENTENCE_SPLIT_RE.split(orig_clean) or [orig_clean]

    compare_sub = sub_clean
    compare_orig = orig_clean
    matched_sub_idx: Optional[int] = None
    was_reordered = False
    if not is_full_report and len(sub_sents) > 1 and len(orig_sents) == 1:
        best_s_idx = 0
        best_s_sim = -1.0
        for i, s in enumerate(sub_sents):
            sim = difflib.SequenceMatcher(None, orig_clean.lower(), s.lower()).ratio()
            if sim > best_s_sim:
                best_s_sim = sim
                best_s_idx = i
        compare_sub = sub_sents[best_s_idx]
        matched_sub_idx = best_s_idx
    elif is_full_report and len(orig_sents) >= 2 and len(sub_sents) >= 2:
        compare_orig, compare_sub, was_reordered = _align_reordered_sentences(orig_sents, sub_sents)

    orig_tokens = _tokenize_for_diff(compare_orig)
    sub_tokens = _tokenize_for_diff(compare_sub)
    orig_quote_idxs = _quoted_token_indices(orig_tokens)
    sub_quote_idxs = _quoted_token_indices(sub_tokens)
    sm = difflib.SequenceMatcher(None, [t.lower() for t in orig_tokens], [t.lower() for t in sub_tokens], autojunk=False)

    orig_html_parts: List[str] = []
    sub_html_parts: List[str] = []
    word_changes: List[Dict[str, Any]] = []
    categories_found: Set[str] = set()
    substantive_count = 0
    harmless_count = 0

    if was_reordered:
        harmless_count += 1
        word_changes.append({
            "operation": "reorder",
            "original": "(sentence order)",
            "modified": "(rearranged order)",
            "severity": "harmless",
            "category": "Sentence Rearrangement",
            "note": "Sentences were reordered without altering underlying factual content.",
        })

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        o_slice = orig_tokens[i1:i2]
        s_slice = sub_tokens[j1:j2]
        if tag == "equal":
            for ot, st in zip(o_slice, s_slice):
                orig_html_parts.append(html.escape(ot))
                sub_html_parts.append(html.escape(st))
                if ot != st:
                    harmless_count += 1
            continue

        ctx_tokens = (
            orig_tokens[max(0, i1 - 2):i1]
            + orig_tokens[i2:min(len(orig_tokens), i2 + 2)]
            + sub_tokens[max(0, j1 - 2):j1]
            + sub_tokens[j2:min(len(sub_tokens), j2 + 2)]
        )
        in_quote = any(k in orig_quote_idxs for k in range(i1, i2)) or any(k in sub_quote_idxs for k in range(j1, j2))
        severity, category, note = _classify_diff_op(
            tag, o_slice, s_slice, context_tokens=ctx_tokens, is_full_report=is_full_report, in_quote=in_quote
        )
        o_str = _join_tokens(o_slice)
        s_str = _join_tokens(s_slice)

        if severity == "substantive":
            substantive_count += 1
            categories_found.add(category)
            if o_str:
                orig_html_parts.append(f'<mark class="diff-del">{html.escape(o_str)}</mark>')
            if s_str:
                sub_html_parts.append(f'<mark class="diff-ins">{html.escape(s_str)}</mark>')
        else:
            harmless_count += 1
            if o_str:
                orig_html_parts.append(f'<mark class="diff-harmless">{html.escape(o_str)}</mark>')
            if s_str:
                sub_html_parts.append(f'<mark class="diff-harmless">{html.escape(s_str)}</mark>')

        word_changes.append({
            "operation": tag,
            "original": o_str or "(omitted)",
            "modified": s_str or "(omitted)",
            "severity": severity,
            "category": category,
            "note": note,
        })

    # Downgrade pure active <-> passive syntactic paraphrasing if all content tokens match
    if substantive_count > 0 and _is_passive_voice_paraphrase(orig_tokens, sub_tokens, word_changes):
        for wc in word_changes:
            if wc["severity"] == "substantive":
                wc["severity"] = "harmless"
                wc["category"] = "Voice / Syntactic Paraphrasing"
                wc["note"] = "Active/passive voice rephrasing preserving all entities, actions, and facts."
                substantive_count = max(0, substantive_count - 1)
                harmless_count += 1
        categories_found.clear()

    # Detect role reversals inside sentence (swapped entity/subject-object tokens)
    substantive_changed = [wc for wc in word_changes if wc["severity"] == "substantive"]
    if substantive_changed:
        del_words = {
            w.lower() for wc in substantive_changed
            if wc["original"] != "(omitted)"
            for w in re.findall(r"[A-Za-z0-9]+", wc["original"])
            if w.lower() not in _MINOR_ARTICLES
        }
        ins_words = {
            w.lower() for wc in substantive_changed
            if wc["modified"] != "(omitted)"
            for w in re.findall(r"[A-Za-z0-9]+", wc["modified"])
            if w.lower() not in _MINOR_ARTICLES
        }
        if del_words and del_words == ins_words:
            categories_found.add("Statement / Role Reversal")

    orig_ents_seq = [
        t.lower() for t in orig_tokens
        if len(t) >= 2 and t[0].isupper()
        and t.lower() not in _COMMON_SENTENCE_STARTERS
        and t.lower() not in _DATE_TIMELINE_WORDS
    ]
    sub_ents_seq = [
        t.lower() for t in sub_tokens
        if len(t) >= 2 and t[0].isupper()
        and t.lower() not in _COMMON_SENTENCE_STARTERS
        and t.lower() not in _DATE_TIMELINE_WORDS
    ]
    shared_orig_ents = [e for e in orig_ents_seq if e in sub_ents_seq][:2]
    shared_sub_ents = [e for e in sub_ents_seq if e in orig_ents_seq][:2]
    has_swap_verb = bool({t.lower() for t in orig_tokens} & _ROLE_SWAP_VERBS)
    if has_swap_verb and len(shared_orig_ents) >= 2 and len(shared_sub_ents) >= 2:
        o_low_set = {t.lower() for t in orig_tokens}
        s_low_set = {t.lower() for t in sub_tokens}
        o_passive = ("by" in o_low_set) and bool(o_low_set & {"was", "were", "is", "are", "been"})
        s_passive = ("by" in s_low_set) and bool(s_low_set & {"was", "were", "is", "are", "been"})
        if set(shared_orig_ents) == set(shared_sub_ents):
            # Either active-to-active with swapped entities OR active-to-passive keeping the same entity order
            if (shared_orig_ents != shared_sub_ents and o_passive == s_passive) or (
                shared_orig_ents == shared_sub_ents and o_passive != s_passive
            ):
                categories_found.add("Statement / Role Reversal")
                if substantive_count == 0:
                    substantive_count += 1
                    word_changes.append({
                        "operation": "voice_reversal",
                        "original": _join_tokens(orig_tokens),
                        "modified": _join_tokens(sub_tokens),
                        "severity": "substantive",
                        "category": "Statement / Role Reversal",
                        "note": "Active/passive voice shift inverted subject and object roles.",
                    })

    changed_sentences: List[Dict[str, Any]] = []
    if is_full_report:
        if was_reordered:
            changed_sentences.append({
                "sentence_index": 1,
                "original_sentence": orig_clean,
                "modified_sentence": sub_clean,
                "severity": "substantive" if substantive_count > 0 else "harmless",
            })
        else:
            sent_sm = difflib.SequenceMatcher(
                None,
                [s.lower() for s in orig_sents],
                [s.lower() for s in sub_sents],
                autojunk=False,
            )
            for stag, si1, si2, sj1, sj2 in sent_sm.get_opcodes():
                if stag == "equal":
                    continue
                span = max(si2 - si1, sj2 - sj1)
                for k in range(span):
                    osent = orig_sents[si1 + k] if (si1 + k) < si2 else "(none — inserted sentence)"
                    ssent = sub_sents[sj1 + k] if (sj1 + k) < sj2 else "(deleted sentence)"
                    changed_sentences.append({
                        "sentence_index": (si1 + k + 1) if (si1 + k) < si2 else (sj1 + k + 1),
                        "original_sentence": osent,
                        "modified_sentence": ssent,
                        "severity": "substantive" if substantive_count > 0 else "harmless",
                    })
    elif substantive_count > 0 or harmless_count > 0:
        changed_sentences.append({
            "sentence_index": (matched_sub_idx + 1) if matched_sub_idx is not None else 1,
            "original_sentence": orig_clean,
            "modified_sentence": compare_sub,
            "severity": "substantive" if substantive_count > 0 else "harmless",
        })

    if substantive_count > 0:
        comp_status = "MANIPULATED"
        summary = (
            f"Detected {substantive_count} substantive alteration(s) against trusted original report "
            f"({', '.join(sorted(categories_found))})."
        )
    elif harmless_count > 0:
        comp_status = "INTACT_MATCH"
        summary = (
            f"Matches verified original source ({harmless_count} harmless punctuation/formatting/spelling adjustment(s) only)."
        )
    else:
        comp_status = "INTACT_MATCH"
        summary = "Submitted text matches verified original source verbatim."

    return {
        "original_found": True,
        "is_full_report": is_full_report,
        "comparison_status": comp_status,
        "similarity_score": round(sm.ratio(), 4),
        "source_name": source_meta.get("source_name", "Trusted Reference Source"),
        "source_domain": source_meta.get("source_domain", ""),
        "source_url": source_meta.get("url", ""),
        "published_date": source_meta.get("published_date", ""),
        "original_text": orig_clean,
        "modified_text": compare_sub,
        "original_highlighted_html": _join_raw_html_tokens(orig_html_parts),
        "modified_highlighted_html": _join_raw_html_tokens(sub_html_parts),
        "substantive_changes_count": substantive_count,
        "harmless_changes_count": harmless_count,
        "change_categories": sorted(categories_found),
        "word_changes": word_changes,
        "changed_sentences": changed_sentences,
        "summary": summary,
    }


def detect_manipulation(
    submitted_text: str,
    external_evidence_items: Optional[List[Dict[str, Any]]] = None,
    reference_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Primary manipulation-detection entry point:
    1. If an explicit `reference_text` is provided, performs exact word & sentence comparison.
    2. Otherwise searches verified local trusted corpora and near-verbatim retrieved
       external sources (`seq_ratio >= 0.68` or `jaccard >= 0.58`).
    3. Returns `NO_ORIGINAL_FOUND` cleanly when no matching original exists rather than
       pretending manipulation has been proven.
    """
    sub_clean = clean_text_statement(submitted_text)
    if reference_text and reference_text.strip():
        return compare_against_original_source(
            submitted_text=submitted_text,
            original_text=reference_text.strip(),
            source_meta={
                "source_name": "Provided Original Reference Report",
                "source_domain": "reference-comparison",
                "published_date": "Reference Text",
                "url": "",
            },
            is_full_report=True,
        )

    candidates: List[Dict[str, Any]] = []
    sub_tokens = {
        w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", sub_clean)
        if len(w) >= 3
    }

    for hit in search_local_trusted_sources(sub_clean, top_k=2):
        if hit["match_score"] >= 0.70 and hit.get("seq_ratio", 0.0) >= 0.68:
            candidates.append(hit)

    _debunk_guard_re = re.compile(
        r"\b(?:fact[- ]?check|debunk(?:ed)?|hoax|fabricated|false claim|fake news|"
        r"officials? den(?:y|ied)|no evidence|zero evidence|did not happen|never happened|refuted)\b",
        re.IGNORECASE,
    )
    sub_sents = _SENTENCE_SPLIT_RE.split(sub_clean) or [sub_clean]
    for ev in external_evidence_items or []:
        if ev.get("tier", 9) not in (1, 2, 3, 5, 6):
            continue
        if ev.get("stance") == "CONTRADICTS":
            continue
        title = (ev.get("title") or "").strip()
        snippet = (ev.get("snippet") or "").strip()
        if _debunk_guard_re.search(f"{title} {snippet}") and not _debunk_guard_re.search(sub_clean):
            continue
        clean_title = re.sub(r"\s+-\s+[^-]+$", "", title).strip()
        cand_text = clean_title if len(clean_title) >= len(snippet) else snippet
        if len(cand_text) < 20:
            continue
        cand_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", cand_text) if len(w) >= 3}
        union_len = max(1, len(sub_tokens | cand_tokens))
        overlap = len(sub_tokens & cand_tokens)
        jaccard = overlap / union_len
        best_sent_sim = max(
            difflib.SequenceMatcher(None, cand_text.lower(), s.lower()).ratio()
            for s in sub_sents
        )
        if overlap >= 3 and (best_sent_sim >= 0.65 or jaccard >= 0.56):
            candidates.append({
                "text": cand_text,
                "source_name": ev.get("source_name") or ev.get("source_domain") or "Credible External Source",
                "source_domain": ev.get("source_domain", ""),
                "tier": ev.get("tier", 3),
                "published_date": ev.get("published_date", ""),
                "url": ev.get("url", ""),
                "match_score": round(0.55 * best_sent_sim + 0.45 * jaccard, 3),
                "is_full_report": False,
            })

    if not candidates:
        return {
            "original_found": False,
            "comparison_status": "NO_ORIGINAL_FOUND",
            "similarity_score": 0.0,
            "source_name": None,
            "source_domain": None,
            "source_url": None,
            "published_date": None,
            "original_text": None,
            "modified_text": submitted_text,
            "original_highlighted_html": None,
            "modified_highlighted_html": None,
            "substantive_changes_count": 0,
            "harmless_changes_count": 0,
            "change_categories": [],
            "word_changes": [],
            "changed_sentences": [],
            "summary": (
                "No matching original source article was found in live feeds or verified corpora; "
                "source-diff manipulation cannot be verified."
            ),
        }

    candidates.sort(key=lambda c: (1 if c.get("is_full_report") else 0, c["match_score"]), reverse=True)
    best = candidates[0]
    return compare_against_original_source(
        submitted_text=submitted_text,
        original_text=best["text"],
        source_meta=best,
        is_full_report=bool(best.get("is_full_report", False)),
    )


find_and_compare_original_source = detect_manipulation
