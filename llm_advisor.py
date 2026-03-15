"""
llm_advisor.py
--------------
Sends structured spending analysis to Google Gemini and returns
personalised budgeting advice as a Markdown-formatted string.

Priority order:
  1. Google Gemini 2.0 Flash  (GEMINI_API_KEY in .env)
  2. Google Gemini 1.5 Flash  (automatic fallback if 2.0 is unavailable)
  3. Rule-based advisor        (fallback if API key is missing or both calls fail)
"""

import os
import pathlib
from typing import Dict, Any, Tuple


# ─────────────────────────────────────────────
# Load .env — resolved relative to THIS file so
# it always works regardless of launch directory.
# ─────────────────────────────────────────────

def _load_env() -> None:
    """
    Load .env from the project folder with robust handling for:
    - UTF-8 BOM (Windows Notepad adds this silently)
    - Values wrapped in quotes: GEMINI_API_KEY="abc123"
    - Spaces around equals:    GEMINI_API_KEY = abc123
    - Windows CRLF line endings
    """
    env_path = pathlib.Path(__file__).resolve().parent / ".env"

    if not env_path.exists():
        print(f"[llm_advisor] WARNING: .env file not found at: {env_path}")
        print("[llm_advisor] Create it with a single line: GEMINI_API_KEY=your_key_here")
        return

    # Manually parse the .env to handle all formatting edge cases FIRST,
    # then call load_dotenv as a safety net. Manual parse runs last so it
    # always wins and is never overwritten by dotenv's own parser.
    raw = env_path.read_text(encoding="utf-8-sig")  # utf-8-sig strips Windows BOM
    parsed_keys = []

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")  # remove surrounding quotes
        if key and val:
            os.environ[key] = val   # always overwrite so latest value wins
            parsed_keys.append(key)

    # Safety net: also call python-dotenv if installed
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(dotenv_path=env_path, override=False)  # override=False: manual parse wins
    except ImportError:
        pass

    # Re-apply manual parse results one more time to guarantee they win
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val:
            os.environ[key] = val

    # Diagnostic output
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    print(f"[llm_advisor] .env path:  {env_path}")
    print(f"[llm_advisor] .env exists: {env_path.exists()}")
    print(f"[llm_advisor] Keys found in .env: {parsed_keys}")
    if api_key:
        print(f"[llm_advisor] GEMINI_API_KEY loaded — last 4 chars: ...{api_key[-4:]}")
        print(f"[llm_advisor] Key length: {len(api_key)} characters")
    else:
        print("[llm_advisor] ERROR: GEMINI_API_KEY is still empty after loading .env!")
        print(f"[llm_advisor] Raw .env content (first 200 chars): {repr(raw[:200])}")


_load_env()


# ─────────────────────────────────────────────
# Prompt Builder
# ─────────────────────────────────────────────

def build_prompt(analysis: Dict[str, Any]) -> str:
    """Construct a structured prompt for Gemini from the analysis dict."""
    items           = analysis.get("items", [])
    category_totals = analysis.get("category_totals", {})
    category_pcts   = analysis.get("category_percentages", {})
    grand_total     = analysis.get("grand_total", 0)
    anomalies       = analysis.get("anomalies", [])
    stats           = analysis.get("summary_stats", {})

    item_lines = "\n".join(
        f"  - {i['item_name']} | Qty: {i['quantity']} | "
        f"Unit: ${i['unit_price']:.2f} | Total: ${i['total_price']:.2f} | "
        f"Category: {i['category']}"
        for i in items
    )

    category_lines = "\n".join(
        f"  - {cat}: ${amt:.2f} ({category_pcts.get(cat, 0):.1f}%)"
        for cat, amt in sorted(category_totals.items(), key=lambda x: -x[1])
    )

    anomaly_text = "\n".join(f"  {a}" for a in anomalies)
    most_exp = stats.get("most_expensive_item", {})

    return f"""You are a friendly, knowledgeable personal finance advisor helping
a customer analyse their grocery or retail receipt.

=== RECEIPT SUMMARY ===
Total Items Purchased : {stats.get('item_count', len(items))}
Grand Total Spent     : ${grand_total:.2f}
Average Item Price    : ${stats.get('avg_item_price', 0):.2f}
Most Expensive Item   : {most_exp.get('item_name', 'N/A')} (${most_exp.get('unit_price', 0):.2f})
Biggest Spend Category: {stats.get('top_category', 'N/A')}

=== ITEMS PURCHASED ===
{item_lines if item_lines else '  (No items detected)'}

=== SPENDING BY CATEGORY ===
{category_lines if category_lines else '  (No categories)'}

=== SYSTEM-DETECTED ALERTS ===
{anomaly_text if anomaly_text else '  None'}

=== YOUR TASK ===
Provide a clear, concise, and actionable financial advisory report with these sections:

1. **Overall Assessment** - Evaluate the overall spending pattern briefly.
2. **Category Insights** - Comment on the top 2-3 categories.
3. **Smart Saving Tips** - 3-5 specific, practical cost-reduction suggestions.
4. **Healthier Choices** - Healthier or more balanced purchasing recommendations.
5. **Budget Goal** - A realistic budget target for the next shopping trip.

Tone: encouraging, supportive, non-judgmental. Use clear headings. ~350-400 words.
"""


# ─────────────────────────────────────────────
# Gemini API Call
# ─────────────────────────────────────────────

def _get_available_models(api_key: str) -> list:
    """
    Call the ListModels endpoint to discover which models are actually
    available for this API key. Returns list of model IDs that support
    generateContent, sorted so fastest/cheapest models come first.
    Falls back to a hardcoded list if the request fails.
    """
    import urllib.request
    import urllib.error
    import json

    list_url = f"https://generativelanguage.googleapis.com/v1/models?key={api_key}&pageSize=50"
    try:
        with urllib.request.urlopen(list_url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        # Extract model IDs that support generateContent
        available = []
        for m in data.get("models", []):
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" in methods:
                # name is like "models/gemini-2.0-flash" — strip the prefix
                model_id = m["name"].replace("models/", "")
                available.append(model_id)

        print(f"[llm_advisor] Models available for this key: {available}")

        # Sort: prefer flash models, put experimental/pro last
        def sort_key(name):
            if "flash" in name and "lite" in name:    return 0
            if "flash" in name and "2.0" in name:     return 1
            if "flash" in name:                        return 2
            if "pro" in name:                          return 3
            return 4

        available.sort(key=sort_key)
        return available

    except Exception as e:
        print(f"[llm_advisor] ListModels failed ({e}), using hardcoded fallback list")
        # Hardcoded fallback — ordered by likelihood of availability on free tier
        return [
            "gemini-2.0-flash-lite",
            "gemini-2.0-flash",
            "gemini-1.5-flash-8b",
            "gemini-1.5-flash-001",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
        ]


def _call_gemini(api_key: str) -> Tuple[str, str]:
    """
    Call Gemini via direct HTTPS REST to the stable v1 endpoint.
    First discovers which models are actually available for this API key,
    then tries them in order until one succeeds.
    No SDK dependency — works regardless of which google package is installed.
    Returns (advice_text, model_used) on success.
    Raises RuntimeError with details if all models fail.
    """
    import urllib.request
    import urllib.error
    import json

    prompt = _current_prompt
    base_url = "https://generativelanguage.googleapis.com/v1/models/{model}:generateContent?key={key}"

    # Dynamically discover which models work for this key
    models_to_try = _get_available_models(api_key)
    if not models_to_try:
        raise RuntimeError("No generateContent-capable models found for this API key.")

    errors = []
    for model_name in models_to_try:
        url = base_url.format(model=model_name, key=api_key)
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 1024},
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            print(f"[llm_advisor] Trying: {model_name}")
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))

            # Check for blocked content
            candidates = body.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"No candidates in response: {body}")

            text = candidates[0]["content"]["parts"][0]["text"]
            print(f"[llm_advisor] ✓ Success with: {model_name}")
            return text, model_name

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            msg = f"{model_name}: HTTP {e.code} — {err_body[:150]}"
            print(f"[llm_advisor] ✗ {msg}")
            errors.append(msg)
            continue
        except Exception as e:
            msg = f"{model_name}: {e}"
            print(f"[llm_advisor] ✗ {msg}")
            errors.append(msg)
            continue

    raise RuntimeError(
        "All Gemini models failed.\n" + "\n".join(errors[:3])
    )


# Module-level variable to pass prompt into _call_gemini without changing signature
_current_prompt = ""


# ─────────────────────────────────────────────
# Rule-Based Fallback
# ─────────────────────────────────────────────

def _rule_based_advice(analysis: Dict[str, Any]) -> str:
    """Rule-based fallback when Gemini is unavailable."""
    grand_total = analysis.get("grand_total", 0)
    pcts        = analysis.get("category_percentages", {})
    stats       = analysis.get("summary_stats", {})
    anomalies   = analysis.get("anomalies", [])

    top_cat = stats.get("top_category", "Miscellaneous")
    top_pct = pcts.get(top_cat, 0)

    lines = [
        "## AI Budgeting Advice (Rule-Based Mode)",
        "",
        "### 1. Overall Assessment",
        f"Your total spend for this receipt is **${grand_total:.2f}** across "
        f"{stats.get('item_count', 0)} items. "
        "This is a solid baseline for tracking your monthly grocery budget.",
        "",
        "### 2. Category Insights",
        f"Your highest spending category is **{top_cat}** at {top_pct:.1f}% of the total. "
        "Review whether this aligns with your dietary or household priorities.",
        "",
        "### 3. Smart Saving Tips",
        "- Buy non-perishables in bulk to reduce per-unit cost.",
        "- Compare store-brand alternatives for frequently purchased items.",
        "- Plan meals before shopping to minimise impulse purchases.",
        "- Use loyalty cards or cashback apps at your retailer.",
        "- Buy seasonal fruits and vegetables to reduce the produce bill.",
        "",
        "### 4. Healthier Choices",
        "- Aim for at least 20-25% of your food budget toward Fruits & Vegetables.",
        "- Limit Snacks to under 10% of your grocery spend.",
        "- Choose low-fat or reduced-sugar dairy options where available.",
        "",
        "### 5. Budget Goal",
        f"Based on this receipt, a realistic target for your next trip is "
        f"**${grand_total * 0.9:.2f}** — a 10% reduction achievable through the tips above.",
        "",
    ]

    if anomalies and "well-balanced" not in anomalies[0]:
        lines += ["### Alerts Detected", *anomalies, ""]

    lines.append(
        "*Set GEMINI_API_KEY in your .env file to receive full AI-powered personalised advice.*"
    )

    return "\n".join(lines)


# ─────────────────────────────────────────────
# Public Entry Point
# ─────────────────────────────────────────────

def get_llm_advice(analysis: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    Generate budgeting advice from the spending analysis dict.

    Returns a tuple: (advice_markdown, status, error_detail)
      - status is "gemini" if Gemini responded, "fallback" if rule-based was used
      - error_detail is "" on success, or the exception message on failure
    """
    global _current_prompt
    _current_prompt = build_prompt(analysis)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        msg = "GEMINI_API_KEY not found in environment."
        print(f"[llm_advisor] {msg}")
        return _rule_based_advice(analysis), "fallback", msg

    print(f"[llm_advisor] API key found (...{api_key[-4:]}), calling Gemini...")
    try:
        advice, model_used = _call_gemini(api_key)
        return advice, "gemini", f"Powered by {model_used}"
    except Exception as e:
        error_msg = str(e)
        print(f"[llm_advisor] All Gemini models failed. Error: {error_msg}")
        return _rule_based_advice(analysis), "fallback", error_msg


# Alias for backwards compatibility
get_budgeting_advice = get_llm_advice