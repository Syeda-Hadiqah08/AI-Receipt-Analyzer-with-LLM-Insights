"""
data_parser.py
--------------
Cleans raw OCR output and converts it into a structured list of
receipt line items: { item_name, quantity, unit_price, total_price }.

Challenges handled:
  • OCR character substitutions  (0↔O, 1↔l, S→$ near prices)
  • Missing or garbled quantities
  • Subtotal / tax / total footer lines (filtered out)
  • Store headers, addresses, supermarket names (filtered out)
  • Multi-word item names split across columns
"""

import re
from typing import List, Dict, Any, Optional


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

# Keywords that indicate a line is NOT a product item.
# Searched ANYWHERE in the line (not just at the start) so garbled OCR
# output like "Us Store 123" or "Ag Total- 52.79" is still caught.
SKIP_PATTERN = re.compile(
    r"\b(sub\s*total|subtotal|total|tax|vat|gst|discount|change|cash|"
    r"credit|debit|card|balance|amount\s*due|thank\s*you|receipt|"
    r"store|address|phone|tel|fax|website|www|date|time|cashier|register|"
    r"invoice|loyalty|points|member|supermarket|market|grocery|hypermarket|"
    r"welcome|visit|saving|you\s*saved|approved|auth|transaction|"
    r"operator|terminal|bag\s*fee|bag|server|order|table|pos|"
    r"opening|closing|change\s*due)\b",
    re.IGNORECASE,
)

# STRICT price pattern: requires a decimal point with exactly 2 digits (X.XX).
# This rejects whole numbers like 123 or 244 that are store/register numbers
# misread by OCR as prices.  Real grocery prices always have cents (e.g. 8.17).
PRICE_PATTERN = re.compile(r"\$?\s*(\d{1,4}\.\d{2})\b")

# Leading quantity marker (e.g. "2x", "3 x", "2@")
QTY_PATTERN = re.compile(r"^(\d+)\s*[xX@]\s*")

# Known OCR character mis-reads — applied conservatively to avoid corrupting
# legitimate text.  Only fix digits embedded in numbers, not whole words.
OCR_FIXES = [
    (re.compile(r"(?<!\w)O(?=\d)|(?<=\d)O(?!\w)"), "0"),  # letter O → 0 next to digits
    (re.compile(r"(?<!\w)l(?=\d)|(?<=\d)l(?!\w)"), "1"),  # lowercase l → 1 next to digits
    (re.compile(r"\bS(?=\d{1,2}\.\d{2})"), "$"),           # S before price → $
]


# ─────────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────────

def clean_ocr_text(raw_text: str) -> List[str]:
    """
    Apply OCR error corrections line-by-line and return a list of
    non-empty, meaningful lines.
    """
    lines = []
    for line in raw_text.splitlines():
        for pattern, replacement in OCR_FIXES:
            line = pattern.sub(replacement, line)
        line = re.sub(r"\s{2,}", " ", line).strip()
        if len(line) >= 3:
            lines.append(line)
    return lines


# ─────────────────────────────────────────────
# Individual Line Parsers
# ─────────────────────────────────────────────

def _extract_price(text: str) -> Optional[float]:
    """Return the last (rightmost) price-like float found in text, or None.
    Only matches prices in X.XX format (requires decimal point + 2 digits).
    """
    prices = PRICE_PATTERN.findall(text)
    for p in reversed(prices):
        try:
            val = float(p.replace(",", "").replace(" ", ""))
            # Sanity-check: single grocery item should cost between $0.01 and $200
            if 0.01 <= val <= 200.0:
                return val
        except ValueError:
            pass
    return None


def _extract_quantity(text: str) -> int:
    """Return the leading quantity if a 'Nx' / 'N@' marker is present, else 1."""
    m = QTY_PATTERN.match(text)
    return int(m.group(1)) if m else 1


def _clean_item_name(raw: str) -> str:
    """Strip non-alphabetic clutter from a raw item name and title-case it."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-&]", "", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.title()


def parse_line(line: str) -> Optional[Dict[str, Any]]:
    """
    Attempt to parse a single OCR text line into a structured item dict.

    Returns a dict with keys: item_name, quantity, unit_price, total_price
    Returns None if the line does not represent a product item.
    """
    # Reject any line that contains a known non-item keyword anywhere
    if SKIP_PATTERN.search(line):
        return None

    total_price = _extract_price(line)
    if total_price is None:
        return None

    quantity   = _extract_quantity(line)
    unit_price = round(total_price / quantity, 2)

    # Extract item name: everything before the first price occurrence
    first_price_match = PRICE_PATTERN.search(line)
    raw_name = line[: first_price_match.start()]

    # Strip leading quantity marker from name
    qty_match = QTY_PATTERN.match(raw_name)
    if qty_match:
        raw_name = raw_name[qty_match.end():]

    item_name = _clean_item_name(raw_name)

    # Discard lines where the name is empty, too short, or purely numeric
    if not item_name or len(item_name) < 2 or re.fullmatch(r"[\d\W]+", item_name):
        return None

    return {
        "item_name":   item_name,
        "quantity":    quantity,
        "unit_price":  round(unit_price, 2),
        "total_price": round(total_price, 2),
    }


# ─────────────────────────────────────────────
# High-Level Entry Points
# ─────────────────────────────────────────────

def parse_receipt_text(raw_text: str) -> List[Dict[str, Any]]:
    """
    Full pipeline: clean raw OCR text → parse each line → return list of items.
    Handles deduplication of consecutive identical entries.
    """
    cleaned_lines = clean_ocr_text(raw_text)
    items = []
    for line in cleaned_lines:
        item = parse_line(line)
        if item:
            items.append(item)
    return _deduplicate(items)


def compute_item_totals(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Recompute total_price from quantity × unit_price (data integrity pass)."""
    for item in items:
        item["total_price"] = round(item["quantity"] * item["unit_price"], 2)
    return items


def get_structured_data(raw_text: str) -> List[Dict[str, Any]]:
    """
    Convenience wrapper: parse text and recompute totals in one call.
    Equivalent to: compute_item_totals(parse_receipt_text(raw_text))
    """
    return compute_item_totals(parse_receipt_text(raw_text))


def extract_grand_total(raw_text: str) -> Optional[float]:
    """
    Search the raw OCR text for the receipt's grand total line.
    Returns the float value if found, else None.
    """
    for line in raw_text.splitlines():
        if re.search(r"\b(total|amount\s*due|grand\s*total)\b", line, re.IGNORECASE):
            price = _extract_price(line)
            if price:
                return price
    return None


# ─────────────────────────────────────────────
# Internal Helpers
# ─────────────────────────────────────────────

def _deduplicate(items: List[Dict]) -> List[Dict]:
    """Remove consecutive duplicate entries that can arise from OCR repetition."""
    if not items:
        return items
    deduped = [items[0]]
    for item in items[1:]:
        last = deduped[-1]
        if item["item_name"] != last["item_name"] or item["total_price"] != last["total_price"]:
            deduped.append(item)
    return deduped