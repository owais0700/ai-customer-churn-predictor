import unittest

from src.data import generate_customers, load_customers, split_train_test
from src.evaluate import metrics, roc_auc
from src.features import FEATURES, validate_customer
from src.forest import RandomForest
from src.model import predict, risk_band, risk_drivers
from src.tree import DecisionTree, gini

RISKY = {
    "tenure_months": 3, "monthly_charges": 1499, "support_tickets_6m": 6,
    "late_payments_12m": 4, "contract_type": 0, "usage_gb": 18,
    "discount_percent": 0, "services_count": 1,
}
LOYAL = {
    "tenure_months": 48, "monthly_charges": 999, "support_tickets_6m": 1,
    "late_payments_12m": 0, "contract_type": 2, "usage_gb": 320,
    "discount_percent": 15, "services_count": 4,
}


class TestGiniAndTree(unittest.TestCase):
    def test_gini_pure_is_zero(self):
        self.assertEqual(gini([1, 1, 1]), 0.0)
        self.assertEqual(gini([0, 0]), 0.0)

    def test_gini_even_mix_is_half(self):
        self.assertAlmostEqual(gini([0, 1]), 0.5)

    def test_tree_learns_simple_rule(self):
        rows = [[float(i)] for i in range(40)]
        labels = [1 if i > 20 else 0 for i in range(40)]
        tree = DecisionTree(max_depth=3, min_samples_leaf=2).fit(rows, labels)
        self.assertGreater(tree.predict_proba_one([35.0]), 0.9)
        self.assertLess(tree.predict_proba_one([5.0]), 0.1)

    def test_tree_export_shape(self):
        tree = DecisionTree().fit([[1.0], [9.0]] * 10, [0, 1] * 10)
        exported = tree.root.to_dict()
        self.assertIn("f", exported)


class TestData(unittest.TestCase):
    def test_generation_is_deterministic(self):
        self.assertEqual(generate_customers(20), generate_customers(20))

    def test_sample_has_both_classes(self):
        _, _, labels = load_customers()
        self.assertGreater(sum(labels), 50)
        self.assertGreater(len(labels) - sum(labels), 50)

    def test_split_keeps_all_rows(self):
        _, rows, labels = load_customers()
        (tr_rows, tr_y), (te_rows, te_y) = split_train_test(rows, labels)
        self.assertEqual(len(tr_rows) + len(te_rows), len(rows))
        self.assertEqual(len(tr_y) + len(te_y), len(labels))


class TestValidation(unittest.TestCase):
    def test_valid_customer_becomes_row_in_order(self):
        row = validate_customer(RISKY)
        self.assertEqual(len(row), len(FEATURES))
        self.assertEqual(row[0], 3.0)

    def test_missing_field_rejected(self):
        bad = dict(RISKY)
        del bad["tenure_months"]
        with self.assertRaises(ValueError):
            validate_customer(bad)

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            validate_customer({**RISKY, "late_payments_12m": 99})

    def test_bad_contract_rejected(self):
        with self.assertRaises(ValueError):
            validate_customer({**RISKY, "contract_type": 5})


class TestForestAndModel(unittest.TestCase):
    def test_forest_probability_in_range(self):
        _, rows, labels = load_customers()
        forest = RandomForest(n_trees=9).fit(rows[:200], labels[:200])
        p = forest.predict_proba_one(validate_customer(RISKY))
        self.assertTrue(0.0 <= p <= 1.0)

    def test_risky_customer_scores_higher_than_loyal(self):
        self.assertGreater(
            predict(RISKY)["churn_probability"],
            predict(LOYAL)["churn_probability"] + 0.3,
        )

    def test_prediction_shape(self):
        result = predict(RISKY)
        self.assertIn(result["risk_band"], ("low", "medium", "high"))
        self.assertTrue(result["risk_drivers"])
        self.assertTrue(result["suggested_action"])

    def test_risk_bands(self):
        self.assertEqual(risk_band(0.9), "high")
        self.assertEqual(risk_band(0.5), "medium")
        self.assertEqual(risk_band(0.1), "low")

    def test_loyal_customer_has_no_drivers(self):
        self.assertEqual(risk_drivers(LOYAL), [])


class TestMetrics(unittest.TestCase):
    def test_perfect_auc(self):
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)

    def test_random_auc_near_half(self):
        self.assertAlmostEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_metrics_counts(self):
        result = metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1])
        self.assertEqual(result["confusion"], {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        self.assertEqual(result["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
