"""Train the forest once, then answer: will this customer leave?

The prediction comes with plain-English risk drivers and a suggested
retention action, because a probability alone does not tell a business
what to do next.
"""

from .data import load_customers
from .features import CONTRACT_NAMES, validate_customer
from .forest import RandomForest

_model = None


def get_model():
    """Train on the bundled sample data the first time it is needed."""
    global _model
    if _model is None:
        _, rows, labels = load_customers()
        _model = RandomForest().fit(rows, labels)
    return _model


def risk_band(probability):
    if probability >= 0.65:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


def risk_drivers(customer):
    """The obvious warning signs in this customer's own numbers."""
    drivers = []
    if customer["contract_type"] == 0:
        drivers.append("month-to-month contract — free to leave any time")
    if customer["tenure_months"] < 6:
        drivers.append(f"only {customer['tenure_months']} months with the company")
    if customer["support_tickets_6m"] >= 4:
        drivers.append(f"{customer['support_tickets_6m']} support tickets in 6 months")
    if customer["late_payments_12m"] >= 3:
        drivers.append(f"{customer['late_payments_12m']} late payments in a year")
    if customer["monthly_charges"] >= 1500 and customer["discount_percent"] == 0:
        drivers.append("high monthly bill with no discount")
    if customer["usage_gb"] < 25:
        drivers.append("very low usage — may not see the value")
    if customer["services_count"] <= 1:
        drivers.append("uses only one service — little holding them")
    return drivers


def suggested_action(band, customer):
    if band == "high":
        if customer["support_tickets_6m"] >= 4:
            return "Call them, fix the open issues first, then offer a loyalty discount."
        return "Offer a retention discount or a longer contract with a price lock."
    if band == "medium":
        return "Send a check-in message and a small loyalty offer before renewal."
    return "No action needed — keep the normal service quality."


def predict(customer):
    row = validate_customer(customer)
    probability = get_model().predict_proba_one(row)
    band = risk_band(probability)
    return {
        "churn_probability": round(probability, 4),
        "risk_band": band,
        "contract": CONTRACT_NAMES[customer["contract_type"]],
        "risk_drivers": risk_drivers(customer),
        "suggested_action": suggested_action(band, customer),
    }
