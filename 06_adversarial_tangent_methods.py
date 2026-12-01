# Program 6: Adversarial Training, Tangent Distance, Tangent Prop and Classifier
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Layer

# Load Fashion-MNIST and use a smaller subset for faster demonstration
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
subset_size = 1000
x_train = x_train[:subset_size].astype("float32") / 255.0
y_train = y_train[:subset_size]
x_test = x_test[:200].astype("float32") / 255.0
y_test = y_test[:200]


def create_model():
    model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(64, activation="relu"),
        Dense(10, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# Adversarial examples using random sign perturbations
def generate_adversarial_examples(x, epsilon=0.1):
    np.random.seed(100)
    perturbations = np.sign(np.random.randn(*x.shape))
    return np.clip(x + epsilon * perturbations, 0, 1)


# Tangent perturbation layer (simple noise-based demonstration)
class TangentProp(Layer):
    def call(self, inputs, training=None):
        if training:
            perturbation = tf.random.normal(
                shape=tf.shape(inputs), stddev=0.1
            )
            return inputs + perturbation
        return inputs


def tangent_distance(x1, x2):
    return np.linalg.norm(x1 - x2)


# Train with adversarial examples
x_adv = generate_adversarial_examples(x_train)
x_combined = np.concatenate([x_train, x_adv], axis=0)
y_combined = np.concatenate([y_train, y_train], axis=0)

model_adv = create_model()
history_adv = model_adv.fit(
    x_combined, y_combined, epochs=5,
    validation_data=(x_test, y_test), verbose=0
)
loss_adv, accuracy_adv = model_adv.evaluate(x_test, y_test, verbose=0)
print(f"Adversarial model accuracy: {accuracy_adv * 100:.2f}%")


# Tangent perturbation model: apply perturbation to input before classifier
model_tangent = Sequential([
    TangentProp(input_shape=(28, 28)),
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])
model_tangent.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
history_tangent = model_tangent.fit(
    x_train, y_train, epochs=5,
    validation_data=(x_test, y_test), verbose=0
)
loss_tangent, accuracy_tangent = model_tangent.evaluate(
    x_test, y_test, verbose=0
)
print(f"Tangent perturbation model accuracy: {accuracy_tangent * 100:.2f}%")


# Tangent-distance nearest-neighbour classifier
def classify_with_tangent_distance(x_train, y_train, x_test):
    x_train_flat = x_train.reshape(x_train.shape[0], -1)
    x_test_flat = x_test.reshape(x_test.shape[0], -1)
    predictions = []

    for sample in x_test_flat:
        distances = [
            tangent_distance(sample, train_sample)
            for train_sample in x_train_flat
        ]
        nearest_index = np.argmin(distances)
        predictions.append(y_train[nearest_index])

    return np.array(predictions)


y_pred = classify_with_tangent_distance(x_train, y_train, x_test)
accuracy_classifier = np.mean(y_pred == y_test)
print(f"Tangent-distance classifier accuracy: {accuracy_classifier * 100:.2f}%")

plt.plot(history_adv.history["loss"], label="Adversarial Training Loss")
plt.plot(history_tangent.history["loss"], label="Tangent Perturbation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.legend()
plt.show()
