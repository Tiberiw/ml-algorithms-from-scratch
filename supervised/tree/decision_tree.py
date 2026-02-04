import math

class Node():

    def __init__(self):
        self.left: Node | None = None
        self.right: Node | None = None
        self.label: int | None = None
        self.cls = None
        self.entropy = -1

class DecisionTreeClassifier:

    def __init__(self):
        self.root = None

    def _create_tree(self, X, y):
        # here we decide if the ndoe is leaf or decision node
        current_node = Node()
        p_root = sum(y) / len(X[0])
        current_node.entropy = self._get_entropy(p_root)
        if self._all_have_same_class(y):
            current_node.cls = self._get_majority_vote(y)
        else:
            X_left, X_right, y_left, y_right, label, info_gain = self._get_best_split(X, y)
            current_node.label = label
            # if info_gain < ..
            # Here we do the checks:
            # if height > MAX, if info_gain < LOW, if LEAFES > MAX
            # if n_samples here < MIN
            current_node.left = self._create_tree(X_left, y_left)
            current_node.right = self._create_tree(X_right, y_right)

        return current_node
    
    def _get_best_split(self, X, y):
        p_root = sum(y) / len(X[0])
        entropy_root = self._get_entropy(p_root)

        best_info_gain = 0
        best_label = -1
        for label in range(len(X[1])):
            X_true_with_label = [X[i] for i in range(len(X[0])) if X[i][label] == True]
            X_false_with_label = [X[i] for i in range(len(X[0])) if X[i][label] == False]
            w1 = len(X_true_with_label) / len(X)
            w2 = len(X_false_with_label) / len(X)
            y_true_with_label = [y[i] for i in range(len([X[0]])) if X[i][label] == True]
            y_false_with_label = [y[i] for i in range(len([X[0]])) if X[i][label] == False]
            p1 = sum(y_true_with_label) / len(X_true_with_label)
            p2 = sum(y_false_with_label) / len(X_false_with_label)
            score_label = w1 * self._get_entropy(p1) + w2 * self._get_entropy(p2)
            info_gain = entropy_root - score_label
            if info_gain > best_info_gain:
                best_info_gain = info_gain
                best_label = label
        X_left = [X[i] for i in range(len(X[0])) if X[i][best_label] == True]
        y_left = [y[i] for i in range(len(X[0])) if X[i][best_label] == True ]
        X_right = [X[i] for i in range(len(X[0])) if X[i][best_label] == False]
        y_right = [y[i] for i in range(len(X[0])) if X[i][best_label] == False]
        return X_left, X_right, y_left, y_right, best_label, best_info_gain

    def _get_entropy(self, p):
        entropy = -1
        if p == 0 or p == 1:
            entropy = 0
        else:
            entropy = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
        print(f"P: {p}; entropy: {entropy}")
        return entropy
        
    def _all_have_same_class(self, y):
        return len(set(y)) == 1

    def _get_majority_vote(self, y):
        freq = {}
        for it in y:
            freq[it] = freq.get(it, 0) + 1
        return max(freq, key=lambda k: freq[k])

    def fit(self, X, y):
        self.root = self._create_tree(X, y)

    def predict(self, X):
        pass