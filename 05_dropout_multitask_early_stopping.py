# Program 5: Dropout, Gradient Clipping, Multitasking and Early Stopping
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# A) Dropout and Gradient Clipping
X, y = make_classification(
    n_samples=1000, n_features=20, n_classes=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


def create_dropout_model(dropout_rate=0.2):
    model = Sequential([
        Dense(64, input_shape=(X_train.shape[1],), activation="relu"),
        Dropout(dropout_rate),
        Dense(32, activation="relu"),
        Dropout(dropout_rate),
        Dense(1, activation="sigmoid")
    ])
    return model


dropout_model = create_dropout_model()
dropout_model.compile(
    optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
)
dropout_history = dropout_model.fit(
    X_train, y_train, epochs=50, batch_size=32,
    validation_data=(X_test, y_test), verbose=0
)


def create_gradient_clip_model(clip_norm=1.0):
    model = Sequential([
        Dense(64, input_shape=(X_train.shape[1],), activation="relu"),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    optimizer = Adam(clipnorm=clip_norm)
    model.compile(
        optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"]
    )
    return model


gradient_clip_model = create_gradient_clip_model()
gradient_clip_history = gradient_clip_model.fit(
    X_train, y_train, epochs=50, batch_size=32,
    validation_data=(X_test, y_test), verbose=0
)

plt.figure(figsize=(10, 6))
plt.plot(dropout_history.history["accuracy"], "--", label="Dropout Training")
plt.plot(dropout_history.history["val_accuracy"], label="Dropout Validation")
plt.plot(gradient_clip_history.history["accuracy"], "--", label="Gradient Clip Training")
plt.plot(gradient_clip_history.history["val_accuracy"], label="Gradient Clip Validation")
plt.title("Dropout and Gradient Clipping Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# B) Multitasking and Early Stopping using MNIST
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Secondary task: predict whether the sum of the digit's digits is odd/even
y_train_parity = np.array([
    sum(map(int, str(label))) % 2 for label in y_train
])
y_test_parity = np.array([
    sum(map(int, str(label))) % 2 for label in y_test
])

plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(x_train[i], cmap=plt.cm.binary)
    plt.xlabel(y_train[i])
plt.show()

inputs = keras.Input(shape=(28, 28))
x = layers.Flatten()(inputs)
x = layers.Dense(128, activation="relu")(x)
digit_output = layers.Dense(10, activation="softmax", name="digit")(x)
parity_output = layers.Dense(1, activation="sigmoid", name="parity")(x)

model = keras.Model(inputs=inputs, outputs=[digit_output, parity_output])
model.compile(
    optimizer="adam",
    loss={
        "digit": "sparse_categorical_crossentropy",
        "parity": "binary_crossentropy"
    },
    metrics={"digit": ["accuracy"], "parity": ["accuracy"]}
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

history = model.fit(
    x_train,
    {"digit": y_train, "parity": y_train_parity},
    epochs=20,
    validation_split=0.2,
    callbacks=[early_stopping]
)

early_stopping_epoch = np.argmin(history.history["val_loss"]) + 1
print("Early stopping/best validation epoch:", early_stopping_epoch)

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Multitask Model: Training and Validation Loss")
plt.axvline(
    x=early_stopping_epoch, color="red", linestyle="--",
    label="Best validation epoch"
)
plt.legend()
plt.show()
