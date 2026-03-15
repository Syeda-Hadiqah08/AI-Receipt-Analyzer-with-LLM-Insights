"""
expense_analyzer.py
-------------------
Classifies parsed receipt items into expense categories and performs
quantitative spending analysis.

Categories: Dairy, Meat & Seafood, Bakery, Snacks, Beverages,
            Fruits & Vegetables, Frozen Foods, Personal Care,
            Household, Miscellaneous
"""

import re
from typing import List, Dict, Any


# ─────────────────────────────────────────────
# Category Keyword Mapping
# ─────────────────────────────────────────────

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Dairy": [
        "milk", "cheese", "yogurt", "yoghurt", "butter", "cream",
        "curd", "ghee", "paneer", "whey", "lactose", "dairy",
        "mozzarella", "cheddar", "parmesan", "skimmed", "eggs",
    ],
    "Meat & Seafood": [
        "chicken", "beef", "mutton", "lamb", "pork", "fish",
        "shrimp", "prawn", "salmon", "tuna", "meat", "sausage",
        "bacon", "steak", "mince", "keema", "seafood", "crab",
        "lobster", "turkey", "duck",
    ],
    "Bakery": [
        "bread", "bun", "roll", "cake", "muffin", "cookie",
        "biscuit", "croissant", "donut", "doughnut", "pastry",
        "rusk", "toast", "loaf", "bagel", "bakery", "brownie",
        "naan", "chapati", "roti", "pita",
    ],
    "Snacks": [
        "chips", "crisps", "popcorn", "snack", "nuts", "peanut",
        "almond", "cashew", "pistachio", "pretzel", "cracker",
        "nachos", "pringles", "lays", "doritos", "wafer",
        "candy", "chocolate", "toffee", "gummy",
    ],
    "Beverages": [
        "water", "juice", "soda", "cola", "pepsi", "coke",
        "coffee", "tea", "latte", "espresso", "cappuccino",
        "energy drink", "red bull", "monster", "sparkling",
        "lemon", "orange drink", "milk tea", "smoothie",
        "mineral", "soft drink", "beverage", "drink",
    ],
    "Fruits & Vegetables": [
        "apple", "banana", "bananas", "mango", "orange", "grape", "berry",
        "strawberry", "watermelon", "pineapple", "peach", "cherry",
        "tomato", "tomatoes", "potato", "onion", "garlic", "carrot",
        "spinach", "lettuce", "cucumber", "capsicum", "pepper",
        "broccoli", "cauliflower", "corn", "pea", "bean",
        "lemon", "lime", "kiwi", "plum", "pear", "fruit",
        "vegetable", "veg", "salad", "aubergine"
    ],
    "Frozen Foods": [
        "frozen", "ice cream", "gelato", "sorbet", "popsicle",
        "nugget", "fish finger", "frozen pizza", "frozen meal", "ice",
    ],
    "Personal Care": [
        "shampoo", "conditioner", "soap", "face wash", "lotion", "toothpaste",
        "toothbrush", "razor", "deodorant", "perfume", "cologne",
        "moisturizer", "sunscreen", "tissue", "cotton", "sanitary",
        "pad", "tampon", "diaper", "nappy", "wipe", "wipes",
    ],
    "Household": [
        "detergent", "cleaner", "bleach", "washing", "dish",
        "mop", "broom", "trash bag", "garbage bag", "foil",
        "cling wrap", "paper towel", "toilet paper", "sponge",
        "brush", "cloth", "floor", "surface spray", "insect",
        "candle", "bulb", "battery", "plug",
    ],
}

# Thresholds for anomaly detection
OVERSPEND_THRESHOLD_PCT  = 40.0   # category > 40% of total spend
HIGH_ITEM_MULTIPLIER     = 2.5    # item unit price > 2.5× category average


# ─────────────────────────────────────────────
# Categorisation
# ─────────────────────────────────────────────

def categorize_item(item_name: str) -> str:
    """
    Assign a category to a single item via keyword matching.
    Returns 'Miscellaneous' if no keyword matches.
    """
    name_lower = item_name.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            if re.search(r"\b" + re.escape(keyword) + r"\b", name_lower):
                return category
    return "Miscellaneous"


def categorize_all_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add a 'category' key to each item dict in-place and return the list."""
    for item in items:
        item["category"] = categorize_item(item["item_name"])
    return items


# ─────────────────────────────────────────────
# Spending Calculations
# ─────────────────────────────────────────────

def compute_category_totals(items: List[Dict[str, Any]]) -> Dict[str, float]:
    """Sum total_price per category. Returns {category: total_spent}."""
    totals: Dict[str, float] = {}
    for item in items:
        cat = item.get("category", "Miscellaneous")
        totals[cat] = round(totals.get(cat, 0.0) + item["total_price"], 2)
    return totals


def compute_overall_total(items: List[Dict[str, Any]]) -> float:
    """Sum all item total_prices."""
    return round(sum(i["total_price"] for i in items), 2)


def compute_category_percentages(
    category_totals: Dict[str, float],
    grand_total: float,
) -> Dict[str, float]:
    """Compute each category's share of overall spend as a percentage."""
    if grand_total == 0:
        return {cat: 0.0 for cat in category_totals}
    return {
        cat: round((amount / grand_total) * 100, 2)
        for cat, amount in category_totals.items()
    }


# ─────────────────────────────────────────────
# Anomaly Detection
# ─────────────────────────────────────────────

def detect_anomalies(
    items: List[Dict[str, Any]],
    category_totals: Dict[str, float],
    category_percentages: Dict[str, float],
) -> List[str]:
    """
    Identify overspending areas and expensive outlier items.

    Rules:
      1. Any category > OVERSPEND_THRESHOLD_PCT% of total is flagged.
      2. Any item costing > HIGH_ITEM_MULTIPLIER × its category's average is flagged.

    Returns a list of human-readable warning strings.
    """
    warnings = []

    # Rule 1 – category overspend
    for cat, pct in category_percentages.items():
        if pct > OVERSPEND_THRESHOLD_PCT:
            warnings.append(
                f"⚠️  '{cat}' accounts for {pct:.1f}% of your total spend "
                f"(${category_totals[cat]:.2f}), which is unusually high."
            )

    # Rule 2 – expensive single items relative to their category average
    cat_unit_prices: Dict[str, List[float]] = {}
    for item in items:
        cat_unit_prices.setdefault(item["category"], []).append(item["unit_price"])

    cat_avg = {cat: sum(ps) / len(ps) for cat, ps in cat_unit_prices.items()}

    for item in items:
        cat = item["category"]
        avg = cat_avg.get(cat, 0)
        if avg > 0 and item["unit_price"] > HIGH_ITEM_MULTIPLIER * avg:
            warnings.append(
                f"⚠️  '{item['item_name']}' (${item['unit_price']:.2f}) is "
                f"{item['unit_price'] / avg:.1f}× more expensive than the average "
                f"{cat} item on this receipt."
            )

    if not warnings:
        warnings.append("✅  Spending looks well-balanced across categories.")

    return warnings


# ─────────────────────────────────────────────
# Master Entry Point
# ─────────────────────────────────────────────

def analyze_spending(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Run the complete spending analysis pipeline:
      1. Categorise items
      2. Compute category totals and grand total
      3. Compute percentage breakdown
      4. Detect anomalies
      5. Build summary statistics

    Returns a comprehensive analysis dict consumed by app.py and llm_advisor.py.
    """
    if not items:
        return {
            "items": [],
            "category_totals": {},
            "category_percentages": {},
            "grand_total": 0.0,
            "anomalies": ["No items were detected in the receipt."],
            "summary_stats": {},
        }

    categorized        = categorize_all_items(items)
    category_totals    = compute_category_totals(categorized)
    grand_total        = compute_overall_total(categorized)
    category_pcts      = compute_category_percentages(category_totals, grand_total)
    anomalies          = detect_anomalies(categorized, category_totals, category_pcts)

    summary_stats = {
        "grand_total":          grand_total,
        "item_count":           len(categorized),
        "avg_item_price":       round(grand_total / len(categorized), 2),
        "most_expensive_item":  max(categorized, key=lambda x: x["unit_price"]),
        "cheapest_item":        min(categorized, key=lambda x: x["unit_price"]),
        "top_category":         max(category_totals, key=category_totals.get),
    }

    return {
        "items":                categorized,
        "category_totals":      category_totals,
        "category_percentages": category_pcts,
        "grand_total":          grand_total,
        "anomalies":            anomalies,
        "summary_stats":        summary_stats,
    }
