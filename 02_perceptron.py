# Program 2: Perceptron Learning Algorithm
import numpy as np


class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0

        for epoch in range(self.epochs):
            for i in range(X.shape[0]):
                prediction = self.predict(X[i])
                error = y[i] - prediction
                self.weights += self.learning_rate * error * X[i]
                self.bias += self.learning_rate * error

    def predict(self, x):
        weighted_sum = np.dot(x, self.weights) + self.bias
        return 1 if weighted_sum >= 0 else 0


# Example dataset for binary classification
X_train = np.array([
    [2, 3],
    [1, 4],
    [3, 5],
    [4, 2]
])
y_train = np.array([0, 0, 1, 1])

perceptron = Perceptron(learning_rate=0.01, epochs=100)
perceptron.fit(X_train, y_train)

new_data_point = np.array([2, 4])
prediction = perceptron.predict(new_data_point)

print(f"Prediction for {new_data_point}: {prediction}")
print("Learned weights:", perceptron.weights)
print("Learned bias:", perceptron.bias)
