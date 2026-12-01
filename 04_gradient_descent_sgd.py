# Program 4: Gradient Descent and Stochastic Gradient Descent
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD

iris_data = load_iris()
X = iris_data.data
y = iris_data.target

# One-hot encode target labels (works with current and older scikit-learn)
try:
    encoder = OneHotEncoder(sparse_output=False)
except TypeError:
    encoder = OneHotEncoder(sparse=False)

y_onehot = encoder.fit_transform(y.reshape(-1, 1))

X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def create_model():
    model = Sequential([
        Dense(64, input_shape=(X_train_scaled.shape[1],), activation="relu"),
        Dense(32, activation="relu"),
        Dense(3, activation="softmax")
    ])
    return model


# Batch Gradient Descent (batch_size = complete training set)
gd_model = create_model()
gd_model.compile(
    optimizer=SGD(learning_rate=0.01),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
gd_history = gd_model.fit(
    X_train_scaled, y_train,
    epochs=50, batch_size=len(X_train_scaled),
    validation_data=(X_test_scaled, y_test), verbose=0
)

# Stochastic Gradient Descent (batch_size = 1)
sgd_model = create_model()
sgd_model.compile(
    optimizer=SGD(learning_rate=0.01),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
sgd_history = sgd_model.fit(
    X_train_scaled, y_train,
    epochs=50, batch_size=1,
    validation_data=(X_test_scaled, y_test), verbose=0
)


def plot_history(history, label):
    plt.figure(figsize=(10, 6))
    plt.plot(history.history["loss"], label=f"Training Loss ({label})")
    plt.plot(history.history["val_loss"], label=f"Validation Loss ({label})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training and Validation Loss ({label})")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(history.history["accuracy"], label=f"Training Accuracy ({label})")
    plt.plot(history.history["val_accuracy"], label=f"Validation Accuracy ({label})")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Training and Validation Accuracy ({label})")
    plt.legend()
    plt.show()


plot_history(gd_history, "Batch GD")
plot_history(sgd_history, "SGD")
