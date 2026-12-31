"""A random forest, from scratch: many decision trees voting together.

One deep tree memorises its training data and wobbles on new customers.
A forest fixes that with two tricks:

1. Bagging — each tree trains on a bootstrap sample (rows drawn with
   replacement), so every tree sees a slightly different dataset.
2. Feature randomness — at each split a tree may only consider a random
   subset of features, so the trees disagree in useful ways.

Averaging many such trees gives a steadier probability than any one tree.
"""

import random

from .tree import DecisionTree


class RandomForest:
    def __init__(self, n_trees=41, max_depth=7, min_samples_leaf=4,
                 max_features=3, seed=11):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.trees = []

    def fit(self, rows, labels):
        rng = random.Random(self.seed)
        n = len(rows)
        self.trees = []
        for _ in range(self.n_trees):
            sample = [rng.randrange(n) for _ in range(n)]  # bootstrap
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                rng=random.Random(rng.random()),
            )
            tree.fit([rows[i] for i in sample], [labels[i] for i in sample])
            self.trees.append(tree)
        return self

    def predict_proba_one(self, row):
        if not self.trees:
            raise RuntimeError("forest is not trained yet")
        votes = [tree.predict_proba_one(row) for tree in self.trees]
        return sum(votes) / len(votes)

    def feature_importance(self, rows, labels, seed=3):
        """Permutation importance: shuffle one feature and see how much
        accuracy drops. A big drop means the forest leans on that feature.
        """
        rng = random.Random(seed)

        def accuracy(data):
            correct = sum(
                1 for row, y in zip(data, labels)
                if (self.predict_proba_one(row) >= 0.5) == bool(y)
            )
            return correct / len(labels)

        baseline = accuracy(rows)
        importance = []
        for feature in range(len(rows[0])):
            shuffled = [row[:] for row in rows]
            column = [row[feature] for row in rows]
            rng.shuffle(column)
            for row, value in zip(shuffled, column):
                row[feature] = value
            importance.append(round(baseline - accuracy(shuffled), 4))
        return importance

    def export_trees(self):
        """Trees as plain dicts, so the browser demo runs the same model."""
        return [tree.root.to_dict() for tree in self.trees]
