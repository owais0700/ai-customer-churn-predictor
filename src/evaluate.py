"""Honest evaluation on customers the model never trained on.

Run: python3 -m src.evaluate
"""

from .data import load_customers, split_train_test
from .features import FEATURES
from .forest import RandomForest


def roc_auc(labels, scores):
    """Area under the ROC curve, computed by ranking (Mann-Whitney).

    0.5 is coin-flip, 1.0 is perfect separation.
    """
    ranked = sorted(zip(scores, labels))
    ranks = {}
    i = 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2  # ranks are 1-based, ties share
        for k in range(i, j):
            ranks[k] = average_rank
        i = j
    positives = sum(labels)
    negatives = len(labels) - positives
    rank_sum_pos = sum(ranks[i] for i, (_, y) in enumerate(ranked) if y == 1)
    return (rank_sum_pos - positives * (positives + 1) / 2) / (positives * negatives)


def metrics(labels, scores, threshold=0.5):
    tp = sum(1 for y, s in zip(labels, scores) if y == 1 and s >= threshold)
    fp = sum(1 for y, s in zip(labels, scores) if y == 0 and s >= threshold)
    fn = sum(1 for y, s in zip(labels, scores) if y == 1 and s < threshold)
    tn = sum(1 for y, s in zip(labels, scores) if y == 0 and s < threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round((tp + tn) / len(labels), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc(labels, scores), 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def main():
    customers, rows, labels = load_customers()
    (train_rows, train_labels), (test_rows, test_labels) = split_train_test(rows, labels)
    forest = RandomForest().fit(train_rows, train_labels)
    scores = [forest.predict_proba_one(row) for row in test_rows]
    result = metrics(test_labels, scores)
    churn_rate = sum(labels) / len(labels)
    print(f"Sample customers: {len(customers)} (invented data, churn rate {churn_rate:.1%})")
    print(f"Train: {len(train_rows)}  Test (never seen): {len(test_rows)}")
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"{name:>10}: {result[name]}")
    print(f"confusion : {result['confusion']}")
    print("\nFeature importance (accuracy drop when shuffled):")
    importance = forest.feature_importance(test_rows, test_labels)
    for name, value in sorted(zip(FEATURES, importance), key=lambda p: -p[1]):
        print(f"  {name:<20} {value:+.4f}")
    return result


if __name__ == "__main__":
    main()
