"""A decision tree classifier written from scratch.

The idea in one line: keep asking the yes/no question that best separates
customers who left from customers who stayed, until the groups are clean
enough or the tree is deep enough.

"Best" is measured with Gini impurity. A group where everyone did the
same thing has impurity 0. A 50/50 mix has impurity 0.5, the worst.
Each split is scored by how much it lowers the weighted impurity.
"""

import random


def gini(labels):
    """Impurity of a label list: 0 = pure, 0.5 = evenly mixed."""
    if not labels:
        return 0.0
    positives = sum(labels)
    p = positives / len(labels)
    return 2 * p * (1 - p)


class Node:
    """One question in the tree, or a leaf holding a churn probability."""

    __slots__ = ("feature", "threshold", "left", "right", "probability", "samples")

    def __init__(self, probability, samples):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.probability = probability
        self.samples = samples

    @property
    def is_leaf(self):
        return self.feature is None

    def to_dict(self):
        if self.is_leaf:
            return {"p": round(self.probability, 4), "n": self.samples}
        return {
            "f": self.feature,
            "t": round(self.threshold, 4),
            "l": self.left.to_dict(),
            "r": self.right.to_dict(),
        }


class DecisionTree:
    def __init__(self, max_depth=6, min_samples_leaf=5, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng or random.Random(0)
        self.root = None

    def fit(self, rows, labels):
        self.root = self._build(rows, labels, depth=0)
        return self

    def _candidate_features(self, n_features):
        if not self.max_features or self.max_features >= n_features:
            return list(range(n_features))
        return self.rng.sample(range(n_features), self.max_features)

    def _best_split(self, rows, labels):
        """Try every feature and a handful of thresholds; keep the best."""
        n = len(rows)
        parent = gini(labels)
        best = None  # (gain, feature, threshold)
        for feature in self._candidate_features(len(rows[0])):
            values = sorted({row[feature] for row in rows})
            if len(values) < 2:
                continue
            # Midpoints between neighbouring values are the only places
            # where the split result can change. Cap the count so
            # training stays fast on continuous features.
            if len(values) > 25:
                step = len(values) / 25
                picked = [values[int(i * step)] for i in range(25)]
                thresholds = [(a + b) / 2 for a, b in zip(picked, picked[1:])]
            else:
                thresholds = [(a + b) / 2 for a, b in zip(values, values[1:])]
            for threshold in thresholds:
                left = [y for row, y in zip(rows, labels) if row[feature] <= threshold]
                right = [y for row, y in zip(rows, labels) if row[feature] > threshold]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                weighted = (len(left) * gini(left) + len(right) * gini(right)) / n
                gain = parent - weighted
                if best is None or gain > best[0]:
                    best = (gain, feature, threshold)
        return best

    def _build(self, rows, labels, depth):
        probability = sum(labels) / len(labels) if labels else 0.0
        node = Node(probability, len(labels))
        # Stop when the group is pure, too small, or deep enough.
        if (
            depth >= self.max_depth
            or len(labels) < 2 * self.min_samples_leaf
            or probability in (0.0, 1.0)
        ):
            return node
        split = self._best_split(rows, labels)
        if split is None or split[0] <= 0:
            return node
        _, feature, threshold = split
        left_rows, left_labels, right_rows, right_labels = [], [], [], []
        for row, label in zip(rows, labels):
            if row[feature] <= threshold:
                left_rows.append(row)
                left_labels.append(label)
            else:
                right_rows.append(row)
                right_labels.append(label)
        node.feature = feature
        node.threshold = threshold
        node.left = self._build(left_rows, left_labels, depth + 1)
        node.right = self._build(right_rows, right_labels, depth + 1)
        return node

    def predict_proba_one(self, row):
        node = self.root
        while not node.is_leaf:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.probability
