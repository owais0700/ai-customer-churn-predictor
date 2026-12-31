"""Sample customer data.

The bundled customers are invented sample data, generated with a fixed
seed so everyone who runs the project gets the same numbers. The
generation rule is written out in the open: churn becomes more likely
with more support tickets, late payments and a month-to-month contract,
and less likely with longer tenure, more services and a good discount.
That mirrors how churn behaves in real telecom/subscription businesses,
but no real customer is in here.
"""

import json
import math
import os
import random

from .features import FEATURES, validate_customer

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "customers.json")


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def generate_customers(count=600, seed=42):
    """Create `count` invented customers with a churn label each."""
    rng = random.Random(seed)
    customers = []
    for _ in range(count):
        tenure = int(rng.expovariate(1 / 26)) + 1
        tenure = min(tenure, 96)
        contract = rng.choices([0, 1, 2], weights=[0.55, 0.27, 0.18])[0]
        services = rng.randint(1, 6)
        charges = round(299 + services * rng.uniform(120, 320) + rng.uniform(-60, 160))
        tickets = max(0, int(rng.gauss(1.6, 1.7)))
        late = max(0, int(rng.gauss(1.1, 1.5)))
        usage = round(max(2, rng.gauss(85 + services * 35, 70)), 1)
        discount = rng.choice([0, 0, 5, 10, 10, 15, 20, 25])
        # The hidden rule the model has to rediscover from the data.
        score = (
            -0.55
            - 0.05 * tenure
            + 0.0016 * charges
            + 0.5 * tickets
            + 0.45 * late
            - 0.95 * contract
            - 0.004 * usage
            - 0.035 * discount
            - 0.28 * services
        )
        churned = 1 if rng.random() < _sigmoid(score) else 0
        customers.append(
            {
                "tenure_months": tenure,
                "monthly_charges": charges,
                "support_tickets_6m": tickets,
                "late_payments_12m": late,
                "contract_type": contract,
                "usage_gb": usage,
                "discount_percent": discount,
                "services_count": services,
                "churned": churned,
            }
        )
    return customers


def load_customers(path=DATA_PATH):
    """Load the bundled sample file, falling back to regeneration."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            customers = json.load(handle)
    else:
        customers = generate_customers()
    rows, labels = [], []
    for customer in customers:
        rows.append(validate_customer(customer))
        labels.append(int(customer["churned"]))
    return customers, rows, labels


def split_train_test(rows, labels, test_fraction=0.25, seed=7):
    """Stratified split: churned and stayed customers split separately,
    so both parts keep roughly the same churn rate."""
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for index, label in enumerate(labels):
        by_label[label].append(index)
    train_idx, test_idx = [], []
    for indices in by_label.values():
        rng.shuffle(indices)
        cut = int(len(indices) * test_fraction)
        test_idx.extend(indices[:cut])
        train_idx.extend(indices[cut:])
    pick = lambda idx: ([rows[i] for i in idx], [labels[i] for i in idx])
    return pick(train_idx), pick(test_idx)
