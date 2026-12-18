# Program 7: Hugging Face Hub, NumPy Convolution and Max-Pooling, and Basic CNN for CIFAR-10
# Install: python -m pip install numpy matplotlib torch datasets huggingface_hub pillow
# Colab: %pip install -q datasets huggingface_hub pillow matplotlib (keep the preinstalled PyTorch)
# Run: python 07_cnn_cifar10_huggingface.py
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
from huggingface_hub import HfApi, ModelCard, ModelCardData

SEED = 42
DATASET_ID = "uoft-cs/cifar10"
EXAMPLE_MODEL_ID = "microsoft/resnet-18"
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 10000, 2000, 2000
BATCH_SIZE, EPOCHS, LEARNING_RATE = 64, 10, 1e-3

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# A) Hugging Face Hub, model card and dataset loading
def explore_hub():
    info = HfApi().dataset_info(DATASET_ID)
    print("Dataset on the Hub:", info.id, "| downloads:", info.downloads)

    card = ModelCard.load(EXAMPLE_MODEL_ID)
    print("Model card:", EXAMPLE_MODEL_ID)
    print("License:", card.data.license)
    print("Tags:", card.data.tags)
    print("Card preview:", card.text.strip()[:300], "...")


def to_arrays(split):
    images = np.stack([np.array(img.convert("RGB")) for img in split["img"]])
    return images, np.array(split["label"])


def load_cifar10():
    dataset = load_dataset(DATASET_ID)
    print(dataset)
    class_names = dataset["train"].features["label"].names

    # Training and validation images are disjoint parts of the training split
    train = dataset["train"].shuffle(seed=SEED)
    test = dataset["test"].shuffle(seed=SEED)
    train_data = to_arrays(train.select(range(TRAIN_SIZE)))
    val_data = to_arrays(train.select(range(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE)))
    test_data = to_arrays(test.select(range(TEST_SIZE)))
    return train_data, val_data, test_data, class_names


# B) Convolution and max-pooling using NumPy
def conv2d_numpy(image, kernel, stride=1, padding=0):
    # As in CNN libraries, the kernel is not flipped (cross-correlation)
    image = np.pad(image, padding)
    kh, kw = kernel.shape
    out_h = (image.shape[0] - kh) // stride + 1
    out_w = (image.shape[1] - kw) // stride + 1
    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r, c = i * stride, j * stride
            output[i, j] = np.sum(image[r:r + kh, c:c + kw] * kernel)
    return output


def max_pool2d_numpy(image, pool_size=2, stride=2):
    out_h = (image.shape[0] - pool_size) // stride + 1
    out_w = (image.shape[1] - pool_size) // stride + 1
    output = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r, c = i * stride, j * stride
            output[i, j] = np.max(image[r:r + pool_size, c:c + pool_size])
    return output


def numpy_demo(image):
    gray = image.astype(float).mean(axis=2) / 255.0
    edge_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    feature_map = conv2d_numpy(gray, edge_kernel, padding=1)
    pooled = max_pool2d_numpy(feature_map)

    # Verify the NumPy results against PyTorch
    x = torch.tensor(gray)[None, None]
    k = torch.tensor(edge_kernel)[None, None]
    torch_conv = F.conv2d(x, k, padding=1)
    torch_pool = F.max_pool2d(torch_conv, 2)
    print("\nConvolution matches PyTorch:",
          np.allclose(feature_map, torch_conv[0, 0].numpy()))
    print("Max-pooling matches PyTorch:",
          np.allclose(pooled, torch_pool[0, 0].numpy()))

    plots = [(image, "Original"), (feature_map, "Convolution"),
             (pooled, "Max-Pooling")]
    plt.figure(figsize=(10, 4))
    for i, (data, title) in enumerate(plots):
        plt.subplot(1, 3, i + 1)
        plt.imshow(data, cmap="gray")
        plt.title(f"{title} {data.shape[0]}x{data.shape[1]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()
    return gray


# C) Effect of kernel size, stride and padding
def explore_parameters(gray):
    settings = [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 0), (5, 1, 2), (7, 2, 3)]
    n = gray.shape[0]
    print("\nOutput size = floor((N + 2P - K) / S) + 1")
    print(f"{'Kernel':>6} {'Stride':>6} {'Padding':>7} {'Formula':>8} {'Actual':>8}")
    plt.figure(figsize=(10, 7))
    for i, (k, s, p) in enumerate(settings):
        kernel = np.ones((k, k)) / (k * k)
        output = conv2d_numpy(gray, kernel, stride=s, padding=p)
        size = (n + 2 * p - k) // s + 1
        print(f"{k:>6} {s:>6} {p:>7} {f'{size}x{size}':>8} "
              f"{f'{output.shape[0]}x{output.shape[1]}':>8}")
        plt.subplot(2, 3, i + 1)
        plt.imshow(output, cmap="gray")
        plt.title(f"K={k}, S={s}, P={p}: {output.shape[0]}x{output.shape[1]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# D) Basic CNN for CIFAR-10 classification
class BasicCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                       # 32 x 16 x 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                       # 64 x 8 x 8
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)                                        # 128 x 4 x 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def make_loader(data, shuffle=False):
    images, labels = data
    x = torch.tensor(images).permute(0, 3, 1, 2).float() / 255.0
    x = (x - 0.5) / 0.5
    y = torch.tensor(labels).long()
    return DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=shuffle)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (outputs.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def train_model(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_accuracy, best_state = -1.0, None
    for epoch in range(EPOCHS):
        loss, acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        for key, value in zip(history, (loss, val_loss, acc, val_acc)):
            history[key].append(value)
        if val_acc > best_accuracy:
            best_accuracy, best_state = val_acc, copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch + 1}/{EPOCHS}: loss={loss:.4f}, accuracy={acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_accuracy={val_acc:.4f}")
    model.load_state_dict(best_state)  # keep the best validation epoch
    return history


def plot_history(history):
    plt.figure(figsize=(10, 4))
    for i, key in enumerate(("loss", "accuracy")):
        plt.subplot(1, 2, i + 1)
        plt.plot(history[key], label="Training")
        plt.plot(history["val_" + key], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(key.capitalize())
        plt.title(f"CNN {key.capitalize()}")
        plt.legend()
    plt.tight_layout()
    plt.show()


def show_predictions(model, test_data, class_names):
    x, _ = next(iter(make_loader(test_data)))
    model.eval()
    with torch.no_grad():
        predictions = model(x[:10].to(device)).argmax(1).cpu().numpy()
    plt.figure(figsize=(11, 5))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(test_data[0][i])
        plt.title(f"True: {class_names[test_data[1][i]]}\n"
                  f"Pred: {class_names[predictions[i]]}", fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# E) Model card for the trained CNN
def create_model_card(test_accuracy):
    data = ModelCardData(license="mit", library_name="pytorch",
                         datasets=[DATASET_ID], tags=["image-classification", "cnn"])
    card = ModelCard(f"""---
{data.to_yaml()}
---
# Basic CNN for CIFAR-10

**Architecture:** three convolution and max-pooling blocks with two dense layers.
**Training data:** {TRAIN_SIZE} CIFAR-10 images, {EPOCHS} epochs, Adam optimizer.
**Test accuracy:** {test_accuracy * 100:.2f}% on {TEST_SIZE} images.
**Intended use:** laboratory demonstration only.
**Limitations:** small training subset and low-resolution 32x32 images.
""")
    print("\nModel card for the trained CNN:\n")
    print(card.content)


def main():
    print("Device:", device)
    explore_hub()
    train_data, val_data, test_data, class_names = load_cifar10()
    print("Train:", len(train_data[1]), "Validation:", len(val_data[1]),
          "Test:", len(test_data[1]))

    gray = numpy_demo(train_data[0][0])
    explore_parameters(gray)

    model = BasicCNN(len(class_names)).to(device)
    print("\n", model)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    history = train_model(model, make_loader(train_data, shuffle=True),
                          make_loader(val_data))
    test_loss, test_accuracy = run_epoch(
        model, make_loader(test_data), nn.CrossEntropyLoss())
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    plot_history(history)
    show_predictions(model, test_data, class_names)
    create_model_card(test_accuracy)


if __name__ == "__main__":
    main()
