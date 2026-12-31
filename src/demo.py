"""Command-line demo: three customers, three risk levels.

Run: python3 -m src.demo
"""

from .model import predict

EXAMPLES = [
    ("New, unhappy, month-to-month", {
        "tenure_months": 3, "monthly_charges": 1499, "support_tickets_6m": 6,
        "late_payments_12m": 4, "contract_type": 0, "usage_gb": 18,
        "discount_percent": 0, "services_count": 1,
    }),
    ("Settled family plan", {
        "tenure_months": 48, "monthly_charges": 999, "support_tickets_6m": 1,
        "late_payments_12m": 0, "contract_type": 2, "usage_gb": 320,
        "discount_percent": 15, "services_count": 4,
    }),
    ("Middle of the road", {
        "tenure_months": 12, "monthly_charges": 1199, "support_tickets_6m": 3,
        "late_payments_12m": 1, "contract_type": 0, "usage_gb": 90,
        "discount_percent": 10, "services_count": 2,
    }),
]


def main():
    for title, customer in EXAMPLES:
        result = predict(customer)
        print(f"\n{title}")
        print(f"  churn probability: {result['churn_probability']:.1%} "
              f"({result['risk_band']} risk)")
        for driver in result["risk_drivers"]:
            print(f"  - {driver}")
        print(f"  action: {result['suggested_action']}")


if __name__ == "__main__":
    main()
