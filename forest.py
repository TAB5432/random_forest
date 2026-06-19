import numpy as np
import pandas as pd
import random
from collections import Counter

def entropy(y):
    counts = np.bincount(y)
    probs = counts / len(y)
    return -np.sum([p * np.log2(p) for p in probs if p > 0])


def information_gain(parent, left, right):
    if len(left) == 0 or len(right) == 0:
        return 0

    p = len(left) / len(parent)
    return entropy(parent) - p * entropy(left) - (1 - p) * entropy(right)

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.root = None

    def best_split(self, X, y, features):
        best_gain = -1
        split = None

        for feature in features:
            thresholds = np.unique(X[:, feature])

            for t in thresholds:
                left_mask = X[:, feature] <= t
                right_mask = ~left_mask

                if len(y[left_mask]) == 0 or len(y[right_mask]) == 0:
                    continue

                gain = information_gain(y, y[left_mask], y[right_mask])

                if gain > best_gain:
                    best_gain = gain
                    split = (feature, t)

        return split

    def build(self, X, y, depth=0):
        n_samples, n_features = X.shape

        if (depth >= self.max_depth or
            n_samples < self.min_samples_split or
            len(np.unique(y)) == 1):

            value = Counter(y).most_common(1)[0][0]
            return Node(value=value)

        feat_count = self.max_features or int(np.sqrt(n_features))
        features = np.random.choice(n_features, feat_count, replace=False)

        best = self.best_split(X, y, features)

        if best is None:
            value = Counter(y).most_common(1)[0][0]
            return Node(value=value)

        feature, threshold = best

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        left = self.build(X[left_mask], y[left_mask], depth + 1)
        right = self.build(X[right_mask], y[right_mask], depth + 1)

        return Node(feature, threshold, left, right)

    def fit(self, X, y):
        self.root = self.build(X, y)

    def predict_one(self, x, node):
        if node.is_leaf():
            return node.value

        if x[node.feature] <= node.threshold:
            return self.predict_one(x, node.left)
        else:
            return self.predict_one(x, node.right)

    def predict(self, X):
        return np.array([self.predict_one(x, self.root) for x in X])

class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, max_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    def bootstrap(self, X, y):
        n = X.shape[0]
        idxs = np.random.choice(n, n, replace=True)
        return X[idxs], y[idxs]

    def fit(self, X, y):
        self.trees = []

        for _ in range(self.n_trees):
            X_s, y_s = self.bootstrap(X, y)

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features
            )

            tree.fit(X_s, y_s)
            self.trees.append(tree)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees]).T

        return np.array([
            Counter(row).most_common(1)[0][0]
            for row in tree_preds
        ])

df = pd.read_csv("train.csv")

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']

df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Fare'] = df['Fare'].fillna(df['Fare'].mean())
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

X = df[features].values
y = df['Survived'].values

split = int(0.8 * len(df))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

rf = RandomForest(n_trees=50, max_depth=10, max_features=3)
rf.fit(X_train, y_train)

preds = rf.predict(X_test)

acc = np.mean(preds == y_test)
print("Accuracy:", acc)