"""Feature definitions and validation for the churn predictor.

Every customer is described by the same eight numbers, in the same order.
Keeping the order in one place means the Python model, the REST API and
the browser demo all read a customer the same way.
"""

FEATURES = [
    "tenure_months",        # how long they have been a customer
    "monthly_charges",      # rupees per month
    "support_tickets_6m",   # complaints / help requests in 6 months
    "late_payments_12m",    # bills paid late in the last year
    "contract_type",        # 0 = month-to-month, 1 = one year, 2 = two years
    "usage_gb",             # average monthly data usage
    "discount_percent",     # discount they currently get
    "services_count",       # how many services they subscribe to
]

CONTRACT_NAMES = {0: "month-to-month", 1: "one-year", 2: "two-year"}

# Sensible ranges, used to reject nonsense input instead of predicting on it.
RANGES = {
    "tenure_months": (0, 120),
    "monthly_charges": (0, 10000),
    "support_tickets_6m": (0, 50),
    "late_payments_12m": (0, 12),
    "contract_type": (0, 2),
    "usage_gb": (0, 2000),
    "discount_percent": (0, 90),
    "services_count": (1, 10),
}


def validate_customer(customer):
    """Check a customer dict and return it as a list of floats in order."""
    if not isinstance(customer, dict):
        raise ValueError("customer must be an object with named fields")
    row = []
    for name in FEATURES:
        if name not in customer:
            raise ValueError(f"missing field: {name}")
        value = customer[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        low, high = RANGES[name]
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}")
        row.append(float(value))
    if customer["contract_type"] not in (0, 1, 2):
        raise ValueError("contract_type must be 0, 1 or 2")
    return row


def row_to_customer(row):
    """Turn a feature row back into a named dict (for display)."""
    return {name: row[i] for i, name in enumerate(FEATURES)}
