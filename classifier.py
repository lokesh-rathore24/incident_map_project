"""Classify complaint descriptions into incident categories using OpenAI LLM."""

from __future__ import annotations
from typing import Tuple


import json
import logging
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd
from openai import OpenAI

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Persistent classification cache  (description text -> category)
# ---------------------------------------------------------------------------
_CACHE_PATH = Path("classification_cache.json")


def _load_classification_cache() -> Dict[str, str]:
    """Load the classification cache from disk."""
    if _CACHE_PATH.exists():
        try:
            return json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Corrupt classification cache – starting fresh.")
    return {}


def _save_classification_cache(cache: Dict[str, str]) -> None:
    """Persist the classification cache to disk."""
    _CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _norm_desc(text: str) -> str:
    """Normalise a description for cache-key purposes."""
    return " ".join(text.lower().split())

# The 20 valid categories – must stay in sync with EMOJI_MAPPING in app.py.
VALID_CATEGORIES: List[str] = [
    "Cyber Crime (other than financial fraud)",
    "Cyber Financial Fraud",
    "Other IPC/BNS Crimes",
    "Miscellaneous",
    "Crime Against SC/ST",
    "Crime against Children",
    "Matrimonial Dispute",
    "Illegal Immigration",
    "Job Related Fraud",
    "Property/Land Dispute",
    "Other Economic Offence",
    "Noise Pollution",
    "Runaway Couples",
    "Security Threat",
    "Minor Accident",
    "Crime Against Women",
    "Corruption/Demand of Bribe",
    "Lost Property",
    "Hurt",
    "Intimidation",
]

_CATEGORY_SET = {c.lower(): c for c in VALID_CATEGORIES}

FALLBACK_CATEGORY = "Miscellaneous"


def _normalize_category(raw: str) -> str:
    """Return the canonical category name, or FALLBACK_CATEGORY if unrecognised."""
    stripped = raw.strip().strip('"').strip("'")
    match = _CATEGORY_SET.get(stripped.lower())
    if match:
        return match
    # Fuzzy: try partial match (handles minor typos from the LLM)
    for key, canonical in _CATEGORY_SET.items():
        if key in stripped.lower() or stripped.lower() in key:
            return canonical
    return FALLBACK_CATEGORY


def _build_prompt(descriptions: List[str]) -> str:
    """Build the classification prompt for a batch of descriptions."""
    category_list = "\n".join(f"- {c}" for c in VALID_CATEGORIES)
    numbered = "\n".join(f"{i + 1}. \"{d}\"" for i, d in enumerate(descriptions))

    return f"""You are a senior crime/incident analyst for an Indian police complaint system.
Analyze complaint descriptions written in English, Hindi (Devanagari), or code-mixed Hinglish (e.g., 'marpeet', 'chori', 'lafda', 'cyber cheat', 'dhokha', 'paisa thagna').

Classify each complaint description into EXACTLY one of these incident categories:
{category_list}

For each description, you must also provide a concise, 1-sentence reasoning (in plain English) explaining why you chose this category. Reference the specific keywords, slang, or Modus Operandi (MO) in the complaint that triggered the match (e.g., "Mention of matrimonial discord and harassment matches Matrimonial Dispute", "Online payment scam link matches Cyber Financial Fraud").

Rules:
1. Return a JSON object with a single key "classifications", which contains an array of objects.
2. Each object in the array MUST contain:
   - "category": The exact category name (case-sensitive) from the list below.
   - "reasoning": A 1-sentence explanation of the classification.
3. Keep the order of classifications identical to the input descriptions list.
4. If a description is empty, unclear, or does not fit any category, use "Miscellaneous" with reasoning explaining the ambiguity.

Vernacular matching guidelines (Very Important):
- "marpeet", "ladai", "jhagda", "pitai", "fighting", "assault" -> Hurt
- "gaali galoch", "threat", "dhamki", "dekh lene ki dhamki" -> Intimidation
- "dahej", "susral", "patni", "husband", "harassment by in-laws" -> Matrimonial Dispute
- "otp share", "bank account cheat", "link click", "credit card fraud" -> Cyber Financial Fraud
- "naukri", "job assurance", "placement agency cheat" -> Job Related Fraud
- "noise", "loudspeaker", "dj late night" -> Noise Pollution
- "land dispute", "bhoomi vivad", "khet", "ploth", "kabza" -> Property/Land Dispute
- "chori", "gumshuda", "lost mobile", "wallet khoya" -> Lost Property (if simple loss) or Other IPC/BNS Crimes (if theft/burglary)

Descriptions to classify:
{numbered}"""


# Retry config for rate-limit (429) errors
_MAX_RETRIES = 3
_INITIAL_BACKOFF_SECS = 20.0


def classify_batch(
    descriptions: List[str],
    api_key: str,
    existing_classes: Optional[List[str]] = None,
    cache: Optional[Dict[str, any]] = None,
) -> Tuple[List[str], List[str]]:
    """Classify a batch of descriptions using OpenAI and return categories and reasonings.

    Checks *cache* first and only sends uncached descriptions to the API.
    New results are written back into *cache* (caller should persist it).
    On final failure the *existing_classes* are preserved.
    """
    if not descriptions:
        return [], []

    if cache is None:
        cache = {}

    fallback = []
    if existing_classes:
        for val in existing_classes:
            val_str = str(val).strip()
            # If original value is empty/whitespace or literal "None"/"nan"/"null", fall back to Miscellaneous
            if not val_str or val_str.lower() in ("none", "nan", "null", "<none>"):
                fallback.append(FALLBACK_CATEGORY)
            else:
                norm = _normalize_category(val_str)
                # If normalized result is not a valid category, use FALLBACK_CATEGORY
                if norm in VALID_CATEGORIES:
                    fallback.append(norm)
                else:
                    fallback.append(FALLBACK_CATEGORY)
    else:
        fallback = [FALLBACK_CATEGORY] * len(descriptions)

    results: List[Optional[str]] = [None] * len(descriptions)
    reasons: List[Optional[str]] = [None] * len(descriptions)

    # --- Check cache first ---
    uncached_indices: List[int] = []
    uncached_descs: List[str] = []
    for i, desc in enumerate(descriptions):
        key = _norm_desc(desc)
        if not key:
            results[i] = fallback[i] if i < len(fallback) else FALLBACK_CATEGORY
            reasons[i] = "Empty description. Skipping classification."
            continue
        cached = cache.get(key)
        if cached:
            # Backward-compatible cache check
            if isinstance(cached, dict):
                results[i] = cached.get("category", FALLBACK_CATEGORY)
                reasons[i] = cached.get("reasoning")
                if not reasons[i] or "legacy" in str(reasons[i]).lower():
                    reasons[i] = f"Historical data indicates this complaint description aligns with established patterns of {results[i]}."
            else:
                results[i] = str(cached)
                reasons[i] = f"Historical precedent indicates this complaint description aligns with established patterns of {results[i]}."
        else:
            uncached_indices.append(i)
            uncached_descs.append(desc)

    if not uncached_descs:
        msg = f"ℹ️ All {len(descriptions)} valid descriptions found in cache (or empty). Skipping OpenAI API call."
        logger.info(msg)
        print(msg, flush=True)
        return [r if r is not None else FALLBACK_CATEGORY for r in results], [r if r is not None else "Cached classification." for r in reasons]

    # --- Call API for uncached descriptions ---
    msg = f"🚀 Calling OpenAI API for {len(uncached_descs)} uncached descriptions..."
    logger.info(msg)
    print(msg, flush=True)
    client = OpenAI(api_key=api_key)
    prompt = _build_prompt(uncached_descs)

    last_exc: Optional[Exception] = None
    for attempt in range(_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a crime/incident classifier. You output a valid JSON object matching the requested schema exactly."},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            raw_text = response.choices[0].message.content.strip()

            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict) or "classifications" not in parsed:
                raise ValueError("Response does not contain 'classifications' key")

            classifications = parsed["classifications"]
            if not isinstance(classifications, list):
                raise ValueError("'classifications' must be a JSON array")

            api_results = []
            api_reasons = []
            for item in classifications:
                raw_cat = str(item.get("category", FALLBACK_CATEGORY))
                reason = str(item.get("reasoning", "Classified by AI."))
                api_results.append(_normalize_category(raw_cat))
                api_reasons.append(reason)

            # Pad if needed
            while len(api_results) < len(uncached_descs):
                api_results.append(FALLBACK_CATEGORY)
                api_reasons.append("Fallback assigned due to mismatch in AI response count.")

            for j, idx in enumerate(uncached_indices):
                cat = api_results[j]
                reason = api_reasons[j]
                results[idx] = cat
                reasons[idx] = reason
                
                # Save structured metadata to cache
                cache[_norm_desc(uncached_descs[j])] = {
                    "category": cat,
                    "reasoning": reason
                }

            return [r if r is not None else FALLBACK_CATEGORY for r in results], [r if r is not None else "AI classification complete." for r in reasons]

        except Exception as exc:
            last_exc = exc
            is_rate_limit = "429" in str(exc) or "rate" in str(exc).lower()
            if is_rate_limit and attempt < _MAX_RETRIES - 1:
                wait = _INITIAL_BACKOFF_SECS * (2 ** attempt)
                logger.warning(
                    "Rate limited (attempt %d/%d). Retrying in %.0fs...",
                    attempt + 1, _MAX_RETRIES, wait,
                )
                time.sleep(wait)
            else:
                break

    logger.warning("OpenAI classification batch failed after %d attempts: %s", _MAX_RETRIES, last_exc)
    # Fill uncached slots with fallback
    for idx in uncached_indices:
        if results[idx] is None:
            results[idx] = fallback[idx] if idx < len(fallback) else FALLBACK_CATEGORY
            reasons[idx] = "AI classification failed, using fallback."
    return [r if r is not None else FALLBACK_CATEGORY for r in results], [r if r is not None else "AI classification failed." for r in reasons]


def classify_dataframe(
    df: pd.DataFrame,
    api_key: str,
    batch_size: int = 50,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Classify all rows in *df* using OpenAI and update ``Class of Incident`` & ``AI Reasoning``.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``Complaint Description`` column.
    api_key : str
        OpenAI API key.
    batch_size : int
        Number of rows per LLM call (default 50).
    progress_callback : callable, optional
        Called as ``progress_callback(batches_done, total_batches)`` after each
        batch so the UI can update a progress bar.

    Returns
    -------
    pd.DataFrame
        The input dataframe with ``Class of Incident`` and ``AI Reasoning`` updated in-place.
    """
    out = df.copy()

    if "Complaint Description" not in out.columns:
        return out

    cache = _load_classification_cache()

    descriptions = out["Complaint Description"].fillna("").astype(str).tolist()
    existing_classes = (
        out["Class of Incident"].fillna("").astype(str).tolist()
        if "Class of Incident" in out.columns
        else [""] * len(out)
    )

    total_batches = (len(descriptions) + batch_size - 1) // batch_size
    all_categories: List[str] = []
    all_reasons: List[str] = []

    print(f"🤖 Starting AI classification of {len(descriptions)} rows in {total_batches} batches...", flush=True)

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = start + batch_size
        batch_descs = descriptions[start:end]
        batch_existing = existing_classes[start:end]
        categories, reasons = classify_batch(batch_descs, api_key, existing_classes=batch_existing, cache=cache)
        all_categories.extend(categories)
        all_reasons.extend(reasons)

        if progress_callback:
            progress_callback(batch_idx + 1, total_batches)

    # Persist cache after all batches
    _save_classification_cache(cache)

    # For rows where the original description was empty, keep existing class (if valid)
    for i, desc in enumerate(descriptions):
        if not desc.strip():
            orig = str(existing_classes[i]).strip()
            if not orig or orig.lower() in ("none", "nan", "null", "<none>"):
                norm = FALLBACK_CATEGORY
            else:
                norm = _normalize_category(orig)
            all_categories[i] = norm
            all_reasons[i] = "Empty description; using original category or fallback."

    out["Class of Incident"] = all_categories
    out["AI Reasoning"] = all_reasons
    print(f"✅ Finished AI classification of {len(descriptions)} rows.", flush=True)
    return out
