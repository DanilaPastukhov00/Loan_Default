import numpy as np
from tqdm import tqdm

class OneRuleClassifier:
    def __init__(self, n_bins=5):
        self.n_bins = n_bins  # Количество бинов для дискретизации числовых признаков
        self.best_feature = None  # Лучший признак для классификации
        self.rules = None  # Правила классификации
        self.majority_class = None  # наиболее частый класс
        self.class_counts = None  # Количество объектов каждого класса
        self.feature_value_counts = None  # Распределение значений признаков
        self.classes = None  # Уникальные классы в данных
        
    # Дискретизация числовых признаков
    def _discretize(self, X):
        X_discretized = np.zeros_like(X, dtype=str)  # Создание массива для дискретизированных данных
        for i in range(X.shape[1]):
            if np.issubdtype(X[:, i].dtype, np.number):  # Если признак числовой
                bins = np.linspace(X[:, i].min(), X[:, i].max() + 1e-10, self.n_bins + 1)  # Создание бинов
                X_discretized[:, i] = np.digitize(X[:, i], bins[:-1], right=False).astype(str)  # Дискретизация
            else:
                X_discretized[:, i] = X[:, i].astype(str)  # Категориальные признаки остаются неизменными
        return X_discretized
    
    def fit(self, X, y):
        # Обучение классификатора
        X_discretized = self._discretize(X)  # Дискретизация признаков
        self.classes = np.unique(y)  # Сохранение уникальных классов
        self.class_counts = np.bincount(y)  # Подсчет объектов каждого класса
        self.majority_class = np.argmax(self.class_counts)  # Определение мажоритарного класса
        
        min_error = float('inf')  # Минимальная ошибка (для выбора лучшего признака)
        n_features = X_discretized.shape[1]  # Количество признаков
        self.feature_value_counts = {}  # Инициализация словаря для распределения значений признаков
        
        for feature_idx in tqdm(range(n_features)):  # Перебор всех признаков
            feature_values = np.unique(X_discretized[:, feature_idx])  # Уникальные значения признака
            rules = {}  # Правила для текущего признака
            error = 0  # Ошибки для текущего признака
            value_counts = {}  # Распределение классов для значений признака
            
            for value in feature_values:  # Перебор значений признака
                mask = X_discretized[:, feature_idx] == value  # Маска для текущего значения
                if np.sum(mask) == 0:  # Если значение отсутствует
                    continue
                labels = y[mask]  # Метки классов для текущего значения
                class_counts = np.bincount(labels, minlength=len(self.classes))  # Подсчет классов
                most_frequent_class = np.argmax(class_counts)  # Наиболее частый класс
                rules[value] = most_frequent_class  # Сохранение правила
                value_counts[value] = class_counts  # Сохранение распределения классов
                error += np.sum(labels != most_frequent_class)  # Подсчет ошибок
                
            if error < min_error:  # Если текущий признак лучше
                min_error = error
                self.best_feature = feature_idx  # Сохранение лучшего признака
                self.rules = rules  # Сохранение правил
                self.feature_value_counts = value_counts  # Сохранение распределения значений
        
        if self.rules is None:  # Если правила не созданы
            self.rules = {}
            self.best_feature = None
            self.feature_value_counts = {}

    def predict(self, X):
        # Предсказание классов
        X_discretized = self._discretize(X)  # Дискретизация признаков
        predictions = np.zeros(X.shape[0], dtype=int)  # Инициализация массива предсказаний
        
        if self.best_feature is None:  # Если нет правил, предсказывать мажоритарный класс
            return np.full(X.shape[0], self.majority_class)
        
        for i in range(X.shape[0]):  # Перебор всех объектов
            feature_value = X_discretized[i, self.best_feature]  # Значение лучшего признака
            if feature_value in self.rules:  # Если значение есть в правилах
                predictions[i] = self.rules[feature_value]
            else:
                predictions[i] = self.majority_class  # Иначе предсказывать мажоритарный класс
        
        return predictions
    
    def predict_proba(self, X):
        # Предсказание вероятностей классов
        X_discretized = self._discretize(X)  # Дискретизация признаков
        probabilities = np.zeros((X.shape[0], len(self.classes)))  # Инициализация массива вероятностей
        
        if self.best_feature is None:  # Если нет правил, возвращать равномерные вероятности
            total_count = max(np.sum(self.class_counts), 1e-10)
            default_proba = self.class_counts / total_count
            return np.tile(default_proba, (X.shape[0], 1))
        
        for i in range(X.shape[0]):  # Перебор всех объектов
            feature_value = X_discretized[i, self.best_feature]  # Значение лучшего признака
            if feature_value in self.feature_value_counts:  # Если значение есть в распределении
                class_counts = self.feature_value_counts[feature_value]
                total_count = max(np.sum(class_counts), 1e-10)
                probabilities[i] = class_counts / total_count
            else:
                total_count = max(np.sum(self.class_counts), 1e-10)
                probabilities[i] = self.class_counts / total_count  # Иначе использовать общее распределение классов
        
        return probabilities


class NaiveBayesClassifier:
    def __init__(self):
        self.class_probs = {}
        self.feature_probs = {}
        self.classes = None
        
    def fit(self, X, y):
        self.classes = np.unique(y)
        n_features = X.shape[1]
        
        # Calculate class probabilities
        for c in self.classes:
            class_mask = (y == c)
            self.class_probs[c] = np.mean(class_mask)
            
            # Calculate feature probabilities for each class
            self.feature_probs[c] = {
                'mean': np.zeros(n_features),
                'std': np.zeros(n_features)
            }
            
            class_features = X[class_mask]
            self.feature_probs[c]['mean'] = np.mean(class_features, axis=0)
            self.feature_probs[c]['std'] = np.std(class_features, axis=0) + 1e-6  # Add small constant to avoid division by zero
    
    def _gaussian_probability(self, x, mean, std):
        exponent = -((x - mean) ** 2) / (2 * (std ** 2))
        return (1 / (np.sqrt(2 * np.pi) * std)) * np.exp(exponent)
    
    def predict(self, X):
        predictions = []
        
        for x in X:
            class_scores = {}
            
            for c in self.classes:
                # Start with class prior probability
                score = np.log(self.class_probs[c])
                
                # Add log probabilities of features
                for i in range(len(x)):
                    mean = self.feature_probs[c]['mean'][i]
                    std = self.feature_probs[c]['std'][i]
                    score += np.log(self._gaussian_probability(x[i], mean, std))
                
                class_scores[c] = score
            
            # Select class with highest score
            predicted_class = max(class_scores, key=class_scores.get)
            predictions.append(predicted_class)
        
        return np.array(predictions)
    
    def predict_proba(self, X):
        probabilities = []

        for x in X:
            class_scores = {}
            total_score = 0

            for c in self.classes:
                # Start with class prior probability
                score = np.log(max(self.class_probs[c], 1e-10))  # Avoid log(0)

                # Add log probabilities of features
                for i in range(len(x)):
                    mean = self.feature_probs[c]['mean'][i]
                    std = self.feature_probs[c]['std'][i]
                    prob = self._gaussian_probability(x[i], mean, std)
                    score += np.log(max(prob, 1e-10))  # Avoid log(0)

                class_scores[c] = np.exp(score)
                total_score += class_scores[c]

            # Normalize probabilities, avoid division by zero
            total_score = max(total_score, 1e-10)  # Avoid division by zero
            prob = [class_scores[c] / total_score for c in self.classes]
            probabilities.append(prob)

        return np.array(probabilities)


class LogisticRegression:
    def __init__(self, learning_rate=0.01, max_iterations=1000, l2_lambda=0.0):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.l2_lambda = l2_lambda
        self.weights = None
        self.bias = None
        
    def _sigmoid(self, z):
        # Clip z to avoid overflow in exp
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        
        # Gradient descent
        for _ in tqdm(range(self.max_iterations)):
            # Forward pass
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)
            
            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            # Add L2 regularization term to weights gradient
            if self.l2_lambda > 0:
                dw += (self.l2_lambda / n_samples) * self.weights
            
            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    
    def predict_proba(self, X):
        # Compute sigmoid output (probability of class 1)
        linear_model = np.dot(X, self.weights) + self.bias
        proba_class_1 = self._sigmoid(linear_model)
        
        # Return probabilities for both classes
        return np.vstack((1 - proba_class_1, proba_class_1)).T
    
    def predict(self, X):
        # Get probabilities for class 1
        proba = self.predict_proba(X)[:, 1]
        
        # Return class with higher probability (threshold = 0.5)
        return (proba >= 0.5).astype(int)


class DecisionTreeClassifier:
    def __init__(self, max_depth=5, min_samples_split=2, regression_mode=False):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.regression_mode = regression_mode
        self.tree = None
        self.classes = None
    
    def _gini_impurity(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities ** 2)
    
    def _mse(self, y):
        if len(y) == 0:
            return 0.0
        return np.mean((y - np.mean(y)) ** 2)
    
    def _find_best_split(self, X, y):
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None, -np.inf
        
        # Use Gini for classification, MSE for regression
        current_score = self._gini_impurity(y) if not self.regression_mode else self._mse(y)
        best_gain = -np.inf
        best_feature = None
        best_threshold = None
        
        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            thresholds = np.sort(thresholds)[:100]  # Limit thresholds
            
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_split or np.sum(right_mask) < self.min_samples_split:
                    continue
                
                # Calculate score for left and right splits
                if self.regression_mode:
                    score_left = self._mse(y[left_mask])
                    score_right = self._mse(y[right_mask])
                else:
                    score_left = self._gini_impurity(y[left_mask])
                    score_right = self._gini_impurity(y[right_mask])
                
                # Weighted average of scores
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)
                score_split = (n_left * score_left + n_right * score_right) / n_samples
                
                # Information gain
                gain = current_score - score_split
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)
        
        # Stopping criteria
        if (depth >= self.max_depth or 
            n_samples < self.min_samples_split or 
            (not self.regression_mode and len(np.unique(y)) == 1)):
            if self.regression_mode:
                # Regression leaf: store mean value
                return {
                    'is_leaf': True,
                    'value': np.mean(y) if len(y) > 0 else 0.0
                }
            else:
                # Classification leaf: store class and probabilities
                class_counts = np.bincount(y, minlength=len(self.classes))
                return {
                    'is_leaf': True,
                    'class': np.argmax(class_counts),
                    'proba': class_counts / max(np.sum(class_counts), 1e-10)
                }
        
        # Find best split
        feature, threshold, gain = self._find_best_split(X, y)
        if feature is None or gain <= 0:
            if self.regression_mode:
                return {
                    'is_leaf': True,
                    'value': np.mean(y) if len(y) > 0 else 0.0
                }
            else:
                class_counts = np.bincount(y, minlength=len(self.classes))
                return {
                    'is_leaf': True,
                    'class': np.argmax(class_counts),
                    'proba': class_counts / max(np.sum(class_counts), 1e-10)
                }
        
        # Split data
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[right_mask], y[right_mask]
        
        # Create internal node
        return {
            'is_leaf': False,
            'feature': feature,
            'threshold': threshold,
            'left': self._build_tree(X_left, y_left, depth + 1),
            'right': self._build_tree(X_right, y_right, depth + 1)
        }
    
    def fit(self, X, y):
        if not self.regression_mode:
            self.classes = np.unique(y)
        self.tree = self._build_tree(X, y)
    
    def _predict_one(self, x, node):
        if node['is_leaf']:
            return node['value'] if self.regression_mode else node['class']
        
        if x[node['feature']] <= node['threshold']:
            return self._predict_one(x, node['left'])
        else:
            return self._predict_one(x, node['right'])
    
    def _predict_proba_one(self, x, node):
        if node['is_leaf']:
            return node['proba']
        
        if x[node['feature']] <= node['threshold']:
            return self._predict_proba_one(x, node['left'])
        else:
            return self._predict_proba_one(x, node['right'])
    
    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_one(x, self.tree) for x in X])
    
    def predict_proba(self, X):
        X = np.asarray(X)
        return np.array([self._predict_proba_one(x, self.tree) for x in X])


class SupportVectorMachineClassifier:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, max_iterations=1000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.max_iterations = max_iterations
        self.weights = None
        self.bias = None
        
    def _hinge_loss(self, X, y, weights, bias):
        n_samples = X.shape[0]
        distances = y * (np.dot(X, weights) + bias)
        losses = np.maximum(0, 1 - distances)
        return np.sum(losses) / n_samples + 0.5 * self.lambda_param * np.sum(weights ** 2)
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Convert labels to {-1, 1}
        y_ = np.where(y == 0, -1, 1)
        
        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        
        # Gradient descent
        for _ in tqdm(range(self.max_iterations)):
            # Compute distances
            distances = y_ * (np.dot(X, self.weights) + self.bias)
            
            # Gradient for weights
            condition = distances < 1  # Where hinge loss is non-zero
            dw = self.lambda_param * self.weights - np.dot(X.T, y_ * condition) / n_samples
            db = -np.sum(y_ * condition) / n_samples
            
            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    
    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def predict(self, X):
        # Compute decision function
        decision = np.dot(X, self.weights) + self.bias
        return (decision >= 0).astype(int)
    
    def predict_proba(self, X):
        # Compute decision function (distance to hyperplane)
        decision = np.dot(X, self.weights) + self.bias
        
        # Convert distances to probabilities using sigmoid
        proba_class_1 = self._sigmoid(decision)
        
        # Return probabilities for both classes
        return np.vstack((1 - proba_class_1, proba_class_1)).T


class DecisionTreeClassifier:
    def __init__(self, max_depth=5, min_samples_split=2, regression_mode=False):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.regression_mode = regression_mode
        self.tree = None
        self.classes = None
    
    
    def _gini_impurity(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities ** 2)
    
    def _mse(self, y):
        if len(y) == 0:
            return 0.0
        return np.mean((y - np.mean(y)) ** 2)
    
    def _find_best_split(self, X, y):
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None, -np.inf
        
        # Use Gini for classification, MSE for regression
        current_score = self._gini_impurity(y) if not self.regression_mode else self._mse(y)
        best_gain = -np.inf
        best_feature = None
        best_threshold = None
        
        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            thresholds = np.sort(thresholds)[:100]  # Limit thresholds
            
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_split or np.sum(right_mask) < self.min_samples_split:
                    continue
                
                # Calculate score for left and right splits
                if self.regression_mode:
                    score_left = self._mse(y[left_mask])
                    score_right = self._mse(y[right_mask])
                else:
                    score_left = self._gini_impurity(y[left_mask])
                    score_right = self._gini_impurity(y[right_mask])
                
                # Weighted average of scores
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)
                score_split = (n_left * score_left + n_right * score_right) / n_samples
                
                # Information gain
                gain = current_score - score_split
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)
        
        # Stopping criteria
        if (depth >= self.max_depth or 
            n_samples < self.min_samples_split or 
            (not self.regression_mode and len(np.unique(y)) == 1)):
            if self.regression_mode:
                # Regression leaf: store mean value
                return {
                    'is_leaf': True,
                    'value': np.mean(y) if len(y) > 0 else 0.0
                }
            else:
                # Classification leaf: store class and probabilities
                class_counts = np.bincount(y, minlength=len(self.classes))
                return {
                    'is_leaf': True,
                    'class': np.argmax(class_counts),
                    'proba': class_counts / max(np.sum(class_counts), 1e-10)
                }
        
        # Find best split
        feature, threshold, gain = self._find_best_split(X, y)
        if feature is None or gain <= 0:
            if self.regression_mode:
                return {
                    'is_leaf': True,
                    'value': np.mean(y) if len(y) > 0 else 0.0
                }
            else:
                class_counts = np.bincount(y, minlength=len(self.classes))
                return {
                    'is_leaf': True,
                    'class': np.argmax(class_counts),
                    'proba': class_counts / max(np.sum(class_counts), 1e-10)
                }
        
        # Split data
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[right_mask], y[right_mask]
        
        # Create internal node
        return {
            'is_leaf': False,
            'feature': feature,
            'threshold': threshold,
            'left': self._build_tree(X_left, y_left, depth + 1),
            'right': self._build_tree(X_right, y_right, depth + 1)
        }
    
    def fit(self, X, y):
        if not self.regression_mode:
            self.classes = np.unique(y)
        self.tree = self._build_tree(X, y)
    
    def _predict_one(self, x, node):
        if node['is_leaf']:
            return node['value'] if self.regression_mode else node['class']
        
        if x[node['feature']] <= node['threshold']:
            return self._predict_one(x, node['left'])
        else:
            return self._predict_one(x, node['right'])
    
    def _predict_proba_one(self, x, node):
        if node['is_leaf']:
            return node['proba']
        
        if x[node['feature']] <= node['threshold']:
            return self._predict_proba_one(x, node['left'])
        else:
            return self._predict_proba_one(x, node['right'])
    
    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_one(x, self.tree) for x in X])
    
    def predict_proba(self, X):
        if self.regression_mode:
            raise ValueError("predict_proba is not supported in regression mode.")
        X = np.asarray(X)
        return np.array([self._predict_proba_one(x, self.tree) for x in X])


class RandomForestClassifier:
    def __init__(self, n_estimators=100, max_depth=5, min_samples_split=2, max_features='sqrt', random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.feature_subsets = []
        self.classes = None
        self.n_features = None
        self.feature_importances_ = None
    
    def _get_feature_subset(self):
        if isinstance(self.max_features, int):
            n = min(self.max_features, self.n_features)
        elif self.max_features == 'sqrt':
            n = int(np.sqrt(self.n_features))
        elif self.max_features == 'log2':
            n = int(np.log2(self.n_features))
        else:
            raise ValueError("max_features must be 'sqrt', 'log2', or an integer")
        
        return np.random.choice(self.n_features, n, replace=False)
    
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.n_features = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features)
        
        # Set random seed
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Build each tree
        for _ in tqdm(range(self.n_estimators)):
            # Bootstrap sample
            indices = np.random.choice(X.shape[0], size=X.shape[0], replace=True)
            X_bootstrap = X[indices]
            y_bootstrap = y[indices]
            
            # Select random feature subset
            feature_subset = self._get_feature_subset()
            self.feature_subsets.append(feature_subset)
            
            # Train decision tree
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )
            tree.fit(X_bootstrap[:, feature_subset], y_bootstrap)
            self.trees.append(tree)
            
            # Update feature importances (based on Gini impurity reduction)
            self._update_feature_importances(X_bootstrap, y_bootstrap, tree, feature_subset)
        
        # Normalize feature importances
        if np.sum(self.feature_importances_) > 0:
            self.feature_importances_ /= np.sum(self.feature_importances_)
    
    def _update_feature_importances(self, X, y, tree, feature_subset):
        def traverse_tree(node):
            if not node['is_leaf']:
                left_mask = X[:, node['feature']] <= node['threshold']
                n_left = np.sum(left_mask)
                n_right = X.shape[0] - n_left
                if n_left > 0 and n_right > 0:
                    gini_parent = DecisionTreeClassifier()._gini_impurity(y)
                    gini_left = DecisionTreeClassifier()._gini_impurity(y[left_mask])
                    gini_right = DecisionTreeClassifier()._gini_impurity(y[~left_mask])
                    importance = X.shape[0] * gini_parent - n_left * gini_left - n_right * gini_right
                    global_feature_idx = feature_subset[node['feature']]
                    self.feature_importances_[global_feature_idx] += importance
                traverse_tree(node['left'])
                traverse_tree(node['right'])
        
        traverse_tree(tree.tree)
    
    def predict(self, X):
        # Get predictions from all trees
        predictions = np.array([tree.predict(X[:, subset]) for tree, subset in zip(self.trees, self.feature_subsets)])
        
        # Majority voting
        return np.apply_along_axis(lambda x: np.bincount(x, minlength=len(self.classes)).argmax(), axis=0, arr=predictions)
    
    def predict_proba(self, X):
        # Get probability predictions from all trees
        probas = np.array([tree.predict_proba(X[:, subset]) for tree, subset in zip(self.trees, self.feature_subsets)])
        
        # Average probabilities across trees
        return np.mean(probas, axis=0)



try:
    from scipy.spatial import KDTree
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

class KNeighborsClassifier:
    def __init__(self, n_neighbors=5, metric='euclidean', weights='uniform', use_kdtree=True):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.use_kdtree = use_kdtree and SCIPY_AVAILABLE
        self.X_train = None
        self.y_train = None
        self.classes = None
        self.kdtree = None
    
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        
        self.X_train = X
        self.y_train = y
        self.classes = np.unique(y)
        
        # Build KDTree if enabled and metric is Euclidean
        if self.use_kdtree and self.metric == 'euclidean':
            self.kdtree = KDTree(self.X_train)
    
    def _compute_distances(self, X):
        X = np.array(X)
        if self.metric == 'euclidean':
            # Vectorized Euclidean distance
            dot_product = np.dot(X, self.X_train.T)
            sq_X = np.sum(X ** 2, axis=1, keepdims=True)
            sq_X_train = np.sum(self.X_train ** 2, axis=1)
            distances = np.sqrt(np.maximum(sq_X - 2 * dot_product + sq_X_train, 0))
        elif self.metric == 'manhattan':
            distances = np.sum(np.abs(X[:, np.newaxis] - self.X_train), axis=2)
        elif self.metric == 'minkowski':
            # Use p=3 for Minkowski as a default
            p = 3
            distances = np.power(np.sum(np.power(np.abs(X[:, np.newaxis] - self.X_train), p), axis=2), 1/p)
        return distances
    
    def _get_neighbors(self, X):
        if self.use_kdtree and self.kdtree is not None:
            distances, indices = self.kdtree.query(X, k=self.n_neighbors)
        else:
            distances = self._compute_distances(X)
            indices = np.argsort(distances, axis=1)[:, :self.n_neighbors]
            distances = np.take_along_axis(distances, indices, axis=1)
        
        return indices, distances
    
    def predict(self, X):
        X = np.array(X)
        
        predictions = np.zeros(X.shape[0], dtype=int)
        
        # Get neighbors
        neighbor_indices, neighbor_distances = self._get_neighbors(X)
        
        # Compute weights
        if self.weights == 'uniform':
            weights = np.ones_like(neighbor_distances)
        else:  # distance
            weights = 1 / np.maximum(neighbor_distances, 1e-10)  # Avoid division by zero
        
        for i in range(X.shape[0]):
            labels = self.y_train[neighbor_indices[i]]
            class_weights = np.zeros(len(self.classes))
            
            # Aggregate weights for each class
            for j, label in enumerate(labels):
                class_idx = np.where(self.classes == label)[0][0]
                class_weights[class_idx] += weights[i, j]
            
            predictions[i] = self.classes[np.argmax(class_weights)]
        
        return predictions
    
    def predict_proba(self, X):
        X = np.array(X)
        
        probabilities = np.zeros((X.shape[0], len(self.classes)))
        
        # Get neighbors
        neighbor_indices, neighbor_distances = self._get_neighbors(X)
        
        # Compute weights
        if self.weights == 'uniform':
            weights = np.ones_like(neighbor_distances)
        else:  # distance
            weights = 1 / np.maximum(neighbor_distances, 1e-10)
        
        for i in range(X.shape[0]):
            labels = self.y_train[neighbor_indices[i]]
            class_weights = np.zeros(len(self.classes))
            
            # Aggregate weights for each class
            for j, label in enumerate(labels):
                class_idx = np.where(self.classes == label)[0][0]
                class_weights[class_idx] += weights[i, j]
            
            # Normalize to get probabilities
            total_weight = max(np.sum(class_weights), 1e-10)
            probabilities[i] = class_weights / total_weight
        
        return probabilities


class GBMClassifier:
    def __init__(self, logitboost=False, learning_rate=0.1, n_estimators=100,
                max_depth=3, random_state=0, min_samples_split=2):
        self.logitboost = logitboost
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.min_samples_split = min_samples_split
        self.K = None
        self.trees = None
        self.classes_ = None
    
    def _one_hot_encode(self, y):
        classes = np.unique(y)
        n_classes = len(classes)
        one_hot = np.zeros((y.shape[0], n_classes))
        for i, c in enumerate(classes):
            one_hot[y == c, i] = 1
        return one_hot, classes
    
    def _softmax(self, predictions):
        exp = np.exp(predictions - np.max(predictions, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)
    
    def _compute_gammas(self, residuals, leaf_values):
        gammas = np.zeros_like(residuals)
        unique_leaves = np.unique(leaf_values)
        for leaf_value in unique_leaves:
            mask = leaf_values == leaf_value
            if np.sum(mask) == 0:
                continue
            numerator = np.sum(residuals[mask])
            denominator = np.sum(np.abs(residuals[mask]) * (1 - np.abs(residuals[mask]))) + 1e-4
            gamma = (self.K - 1) / self.K * numerator / denominator
            gammas[mask] = gamma
        return gammas
    
    def fit(self, X, y):
        self.K = len(np.unique(y))
        self.trees = {k: [] for k in range(self.K)}
        one_hot_y, self.classes_ = self._one_hot_encode(y)
        predictions = np.zeros(one_hot_y.shape)
        
        for _ in tqdm(range(self.n_estimators)):
            probabilities = self._softmax(predictions)
            
            for k in range(self.K):
                if self.logitboost:
                    numerator = (one_hot_y[:, k] - probabilities[:, k])
                    denominator = probabilities[:, k] * (1 - probabilities[:, k]) + 1e-4
                    residuals = (self.K - 1) / self.K * numerator / denominator
                    weights = denominator
                else:
                    residuals = one_hot_y[:, k] - probabilities[:, k]
                    weights = None
                
                tree = DecisionTreeClassifier(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    regression_mode=True
                )
                tree.fit(X, residuals)
                self.trees[k].append(tree)
                
                leaf_values = tree.predict(X)
                gammas = np.zeros_like(residuals) if self.logitboost else self._compute_gammas(residuals, leaf_values)
                predictions[:, k] += self.learning_rate * leaf_values + gammas
    
    def predict(self, samples):
        samples = np.asarray(samples)
        predictions = np.zeros((len(samples), self.K))
        
        for i in range(self.n_estimators):
            for k in range(self.K):
                predictions[:, k] += self.learning_rate * self.trees[k][i].predict(samples)
        
        return self.classes_[np.argmax(predictions, axis=1)]
    
    def predict_proba(self, samples):
        samples = np.asarray(samples)
        predictions = np.zeros((len(samples), self.K))
        
        for i in range(self.n_estimators):
            for k in range(self.K):
                predictions[:, k] += self.learning_rate * self.trees[k][i].predict(samples)
        
        return self._softmax(predictions)


class BaggingClassifier:
    def __init__(self, base_estimator, n_estimators=10, max_samples=1.0, max_features=1.0, 
                bootstrap=True, bootstrap_features=False, random_state=None):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.random_state = random_state
        self.models = []
        self.feature_indices = []
        self.classes = None
    
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        self.classes = np.unique(y)
        n_samples, n_features = X.shape
        n_samples_sub = int(self.max_samples * n_samples)
        n_features_sub = int(self.max_features * n_features)
        
        self.models = []
        self.feature_indices = []
        
        # Train each base estimator
        for i in tqdm(range(self.n_estimators), desc="Training estimators"):
            # Sample features
            if self.bootstrap_features:
                feature_idx = np.random.choice(n_features, n_features_sub, replace=True)
            else:
                feature_idx = np.random.choice(n_features, n_features_sub, replace=False)
            self.feature_indices.append(feature_idx)
            
            # Sample data
            if self.bootstrap:
                sample_idx = np.random.choice(n_samples, n_samples_sub, replace=True)
            else:
                sample_idx = np.random.choice(n_samples, n_samples_sub, replace=False)
            
            X_sub = X[sample_idx][:, feature_idx]
            y_sub = y[sample_idx]
            
            # Train base estimator
            model = self.base_estimator()
            model.fit(X_sub, y_sub)
            self.models.append(model)
    
    def predict(self, X):
        X = np.array(X)
        
        n_samples = X.shape[0]
        # Collect predictions from all models
        predictions = np.zeros((n_samples, len(self.models)), dtype=int)
        
        for i, (model, feature_idx) in enumerate(zip(self.models, self.feature_indices)):
            X_sub = X[:, feature_idx]
            predictions[:, i] = model.predict(X_sub)
        
        # Majority voting
        y_pred = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=1, arr=predictions)
        return y_pred
    
    def predict_proba(self, X):
        X = np.array(X)

        n_samples = X.shape[0]
        n_classes = len(self.classes)
        
        # Initialize array to store summed probabilities
        proba_sum = np.zeros((n_samples, n_classes))
        
        # Collect probabilities from all models
        for model, feature_idx in zip(self.models, self.feature_indices):
            X_sub = X[:, feature_idx]
            proba = model.predict_proba(X_sub)
            # Ensure proba has correct shape and class order
            for i, cls in enumerate(model.classes):
                global_idx = np.where(self.classes == cls)[0][0]
                proba_sum[:, global_idx] += proba[:, i]
        
        # Average probabilities
        proba_avg = proba_sum / len(self.models)
        return proba_avg


class Perceptron:
    def __init__(self, hidden_layers=[10], learning_rate=0.01, max_iterations=1000, l2_lambda=0.0, random_state=None):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.random_state = random_state
        self.l2_lambda = l2_lambda
        self.weights = None
        self.biases = None
        self.classes = None
    
    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _sigmoid_derivative(self, z):
        return z * (1 - z)

    def _relu(self, z):
        return np.maximum(0, z)

    def _relu_derivative(self, z):
        return (z > 0).astype(float)

    # def _binary_cross_entropy(self, y_true, y_pred):
    #     eps = 1e-15
    #     y_pred = np.clip(y_pred, eps, 1 - eps)
    #     return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    def _initialize_parameters(self, n_features):
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Network architecture: input -> hidden layers -> output (1 neuron for binary classification)
        layer_sizes = [n_features] + self.hidden_layers + [1]
        self.weights = []
        self.biases = []
        
        # Initialize weights and biases for each layer
        for i in range(len(layer_sizes) - 1):
            # He initialization for weights
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def _forward_propagation(self, X):
        activations = [X]
        pre_activations = []

        for i in range(len(self.weights)):
            z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
            pre_activations.append(z)
            if i == len(self.weights) - 1:
                a = self._sigmoid(z)
            else:
                a = self._relu(z)
            activations.append(a)

        return activations, pre_activations
    
    def _backward_propagation(self, X, y, activations, pre_activations):
        m = y.shape[0]
        dw = [np.zeros_like(w) for w in self.weights]
        db = [np.zeros_like(b) for b in self.biases]

        # Output layer
        output = activations[-1]
        delta = (output - y.reshape(-1, 1)) * self._sigmoid_derivative(output)

        for i in reversed(range(len(self.weights))):
            dw[i] = np.dot(activations[i].T, delta) / m + self.l2_lambda * self.weights[i]
            db[i] = np.sum(delta, axis=0, keepdims=True) / m

            if i != 0:
                delta = np.dot(delta, self.weights[i].T) * self._relu_derivative(pre_activations[i - 1])

        return dw, db
    
    def fit(self, X, y):
        self.classes = np.unique(y)
    
        n_samples, n_features = X.shape
        self._initialize_parameters(n_features)
    
        # Adam parameters
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
    
        # Initialize moment estimates for weights and biases
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
    
        for t in tqdm(range(1, self.max_iterations + 1)):
            activations, pre_activations = self._forward_propagation(X)
            dw, db = self._backward_propagation(X, y, activations, pre_activations)
    
            for i in range(len(self.weights)):
                # Update biased first moment estimate
                m_w[i] = beta1 * m_w[i] + (1 - beta1) * dw[i]
                m_b[i] = beta1 * m_b[i] + (1 - beta1) * db[i]
    
                # Update biased second raw moment estimate
                v_w[i] = beta2 * v_w[i] + (1 - beta2) * (dw[i] ** 2)
                v_b[i] = beta2 * v_b[i] + (1 - beta2) * (db[i] ** 2)
    
                # Compute bias-corrected moment estimates
                m_w_hat = m_w[i] / (1 - beta1 ** t)
                v_w_hat = v_w[i] / (1 - beta2 ** t)
                m_b_hat = m_b[i] / (1 - beta1 ** t)
                v_b_hat = v_b[i] / (1 - beta2 ** t)
    
                # Update parameters
                self.weights[i] -= self.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + epsilon)
                self.biases[i] -= self.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + epsilon)

    def predict(self, X):
        # Get probabilities
        proba = self.predict_proba(X)[:, 1]
        
        # Apply threshold
        return (proba >= 0.5).astype(int)
    
    def predict_proba(self, X):
        # Forward propagation to get output
        activations, _ = self._forward_propagation(X)
        proba_class_1 = activations[-1].flatten()
        
        # Return probabilities for both classes
        return np.vstack((1 - proba_class_1, proba_class_1)).T