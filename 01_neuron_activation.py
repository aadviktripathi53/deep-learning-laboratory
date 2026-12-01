# Program 1: Basic Neuron and Activation Functions
import numpy as np
import matplotlib.pyplot as plt


class Neuron:
    def __init__(self, input_size):
        self.weights = np.random.rand(input_size)
        self.bias = np.random.rand()

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward(self, inputs):
        weighted_sum = np.dot(inputs, self.weights) + self.bias
        return self.sigmoid(weighted_sum)


# A) Basic neuron
input_size = 5
num_samples = 100
inputs = np.random.rand(num_samples, input_size)

neuron = Neuron(input_size)
outputs = np.zeros(num_samples)

for i in range(num_samples):
    outputs[i] = neuron.forward(inputs[i])

print("Neuron outputs:")
print(outputs)

x_values = np.linspace(-10, 10, 100)
plt.figure(figsize=(8, 6))
plt.plot(x_values, neuron.sigmoid(x_values), label="Sigmoid")
plt.title("Sigmoid Activation Function")
plt.xlabel("Input")
plt.ylabel("Output")
plt.legend()
plt.grid(True)
plt.show()


# B) Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def hyperbolic_tan(x):
    return np.tanh(x)


def relu(x):
    return np.maximum(0, x)


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


x = np.linspace(-5, 5, 200)

plt.figure(figsize=(8, 5))
plt.plot(x, sigmoid(x))
plt.title("Sigmoid Function")
plt.xlabel("x")
plt.ylabel("Sigmoid(x)")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x, hyperbolic_tan(x))
plt.title("Hyperbolic Tangent Activation Function")
plt.xlabel("x")
plt.ylabel("tanh(x)")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x, relu(x))
plt.title("Rectified Linear Unit (ReLU)")
plt.xlabel("x")
plt.ylabel("ReLU(x)")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x, softmax(x))
plt.title("Softmax Activation Function")
plt.xlabel("x")
plt.ylabel("Softmax(x)")
plt.grid(True)
plt.show()
