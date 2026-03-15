"""
utils.py
--------
Shared utility functions used across the receipt_analyzer pipeline.
Keeps helper logic DRY and out of the main processing modules.
"""

import os
import io
from typing import List, Dict, Any, Tuple
from PIL import Image


# ─────────────────────────────────────────────
# Environment / Configuration
# ─────────────────────────────────────────────

def load_env_file(env_path: str = ".env") -> None:
    """
    Parse a simple .env file and inject variables into os.environ.
    Avoids a hard dependency on python-dotenv.
    Format: KEY=VALUE  (lines starting with # are ignored)
    """
    if not os.path.exists(env_path):
        return
    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key   = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


# ─────────────────────────────────────────────
# Image Utilities
# ─────────────────────────────────────────────

def load_image_from_bytes(data: bytes) -> Image.Image:
    """Convert a raw bytes object into a PIL Image."""
    return Image.open(io.BytesIO(data))


def pil_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Serialise a PIL Image to bytes in the specified format."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def resize_image_for_display(image: Image.Image, max_width: int = 600) -> Image.Image:
    """Proportionally resize an image so its width does not exceed max_width."""
    if image.width <= max_width:
        return image
    ratio    = max_width / image.width
    new_size = (max_width, int(image.height * ratio))
    return image.resize(new_size, Image.LANCZOS)


# ─────────────────────────────────────────────
# Data Formatting
# ─────────────────────────────────────────────

def format_currency(amount: float, symbol: str = "$") -> str:
    """Return a human-readable currency string, e.g. '$12.50'."""
    return f"{symbol}{amount:,.2f}"


def items_to_display_rows(items: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Convert parsed item dicts into display-friendly rows for Streamlit tables."""
    rows = []
    for item in items:
        rows.append({
            "Item":        item.get("item_name", "Unknown"),
            "Category":    item.get("category",  "Miscellaneous"),
            "Qty":         str(item.get("quantity", 1)),
            "Unit Price":  format_currency(item.get("unit_price",  0.0)),
            "Total Price": format_currency(item.get("total_price", 0.0)),
        })
    return rows


def category_summary_rows(
    totals: Dict[str, float],
    percentages: Dict[str, float],
) -> List[Dict[str, str]]:
    """Build display-ready rows for the category summary table (sorted by spend)."""
    rows = []
    for cat, amount in sorted(totals.items(), key=lambda x: -x[1]):
        rows.append({
            "Category":     cat,
            "Amount Spent": format_currency(amount),
            "% of Total":   f"{percentages.get(cat, 0):.1f}%",
        })
    return rows


# ─────────────────────────────────────────────
# DataFrame Helpers (used by app.py)
# ─────────────────────────────────────────────

def items_to_dataframe(items: List[Dict[str, Any]]):
    """Convert a list of item dicts into a pandas DataFrame for Streamlit tables."""
    import pandas as pd
    rows = [
        {
            "Item":       item.get("item_name", "Unknown"),
            "Category":   item.get("category",  "Miscellaneous"),
            "Qty":        item.get("quantity",   1),
            "Unit Price": round(item.get("unit_price",  0.0), 2),
            "Total":      round(item.get("total_price", 0.0), 2),
        }
        for item in items
    ]
    return pd.DataFrame(rows)


def category_totals_to_dataframe(
    totals: Dict[str, float],
    percentages: Dict[str, float],
):
    """Convert category totals and percentages into a pandas DataFrame."""
    import pandas as pd
    rows = [
        {
            "Category":       cat,
            "Amount":         round(amount, 2),
            "Percentage (%)": round(percentages.get(cat, 0.0), 1),
        }
        for cat, amount in sorted(totals.items(), key=lambda x: -x[1])
    ]
    return pd.DataFrame(rows)


def get_top_n_items(items: List[Dict[str, Any]], n: int = 5) -> List[Dict[str, Any]]:
    """Return the top-n most expensive items sorted by unit price descending."""
    return sorted(items, key=lambda x: x.get("unit_price", 0.0), reverse=True)[:n]


def is_analysis_empty(analysis: Dict[str, Any]) -> bool:
    """Return True if the analysis dict contains no usable item data."""
    return not analysis.get("items") or analysis.get("grand_total", 0) == 0


# ─────────────────────────────────────────────
# Pipeline Validation
# ─────────────────────────────────────────────

def validate_items(items: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """
    Sanity-check the parsed items list.
    Returns (is_valid, message).
    """
    if not items:
        return False, "No items were extracted from the receipt."
    bad_prices = [i for i in items if i.get("total_price", 0) <= 0]
    if len(bad_prices) == len(items):
        return False, "All extracted items have zero or negative prices. OCR may have failed."
    return True, f"{len(items)} item(s) extracted successfully."


# ─────────────────────────────────────────────
# Sample / Demo Data
# ─────────────────────────────────────────────

SAMPLE_ITEMS: List[Dict[str, Any]] = [
    {"item_name": "Whole Milk 2L",       "quantity": 2, "unit_price": 2.49, "total_price": 4.98},
    {"item_name": "Cheddar Cheese 200g", "quantity": 1, "unit_price": 3.75, "total_price": 3.75},
    {"item_name": "Chicken Breast 500g", "quantity": 1, "unit_price": 6.99, "total_price": 6.99},
    {"item_name": "White Bread Loaf",    "quantity": 1, "unit_price": 1.89, "total_price": 1.89},
    {"item_name": "Potato Chips",        "quantity": 3, "unit_price": 1.50, "total_price": 4.50},
    {"item_name": "Orange Juice 1L",     "quantity": 1, "unit_price": 2.99, "total_price": 2.99},
    {"item_name": "Banana Bunch",        "quantity": 1, "unit_price": 1.20, "total_price": 1.20},
    {"item_name": "Greek Yogurt",        "quantity": 2, "unit_price": 1.79, "total_price": 3.58},
    {"item_name": "Frozen Pizza",        "quantity": 1, "unit_price": 5.49, "total_price": 5.49},
    {"item_name": "Dish Soap",           "quantity": 1, "unit_price": 2.10, "total_price": 2.10},
]


def get_sample_analysis() -> Dict[str, Any]:
    """
    Return a complete pre-computed analysis using SAMPLE_ITEMS.
    Used in demo mode when no image is uploaded.
    """
    from expense_analyzer import analyze_spending   # local import avoids circular dependency
    return analyze_spending(SAMPLE_ITEMS)