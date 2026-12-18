# Program 8: Residual Connections, Transfer Learning, Feature Maps and Grad-CAM on CIFAR-10
# Install: python -m pip install numpy matplotlib torch torchvision datasets pillow
# Colab: %pip install -q datasets pillow matplotlib (keep the preinstalled PyTorch)
# Run: python 08_residual_cnn_transfer_gradcam.py
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from datasets import load_dataset

SEED = 42
DATASET_ID = "uoft-cs/cifar10"
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 10000, 2000, 2000
BATCH_SIZE = 64
SCRATCH_EPOCHS, TRANSFER_EPOCHS = 15, 5
TRANSFER_IMAGE_SIZE = 128
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)


# A) CIFAR-10 subset and data augmentation
class ImageDataset(Dataset):
    def __init__(self, split, transform):
        self.images = [img.convert("RGB") for img in split["img"]]
        self.labels = list(split["label"])
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.images[index]), self.labels[index]


def make_transforms(mean, std, image_size=32):
    resize = [transforms.Resize(image_size)] if image_size != 32 else []
    to_tensor = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    augment = [transforms.RandomCrop(32, padding=4),
               transforms.RandomHorizontalFlip()]
    # Only training images are augmented
    return (transforms.Compose(augment + resize + to_tensor),
            transforms.Compose(resize + to_tensor))


def load_splits():
    dataset = load_dataset(DATASET_ID)
    train = dataset["train"].shuffle(seed=SEED)
    test = dataset["test"].shuffle(seed=SEED)
    splits = (train.select(range(TRAIN_SIZE)),
              train.select(range(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE)),
              test.select(range(TEST_SIZE)))
    return splits, dataset["train"].features["label"].names


def make_loaders(splits, mean, std, image_size=32):
    train_tf, eval_tf = make_transforms(mean, std, image_size)
    train, val, test = splits
    return (DataLoader(ImageDataset(train, train_tf), BATCH_SIZE, shuffle=True),
            DataLoader(ImageDataset(val, eval_tf), BATCH_SIZE),
            DataLoader(ImageDataset(test, eval_tf), BATCH_SIZE))


def show_augmentation(image):
    augment = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                  transforms.RandomHorizontalFlip()])
    plt.figure(figsize=(10, 2.5))
    for i in range(6):
        plt.subplot(1, 6, i + 1)
        plt.imshow(image if i == 0 else augment(image))
        plt.title("Original" if i == 0 else f"Augmented {i}", fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# B) Plain and residual CNNs with batch normalization
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, residual=True):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        if residual and (stride != 1 or in_channels != out_channels):
            # 1x1 convolution matches the shortcut shape to the main path
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)  # residual connection: F(x) + x
        return F.relu(out)


class SmallCNN(nn.Module):
    def __init__(self, residual, blocks=3, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU()
        )
        self.stage1 = self.make_stage(32, 32, blocks, 1, residual)    # 32 x 32 x 32
        self.stage2 = self.make_stage(32, 64, blocks, 2, residual)    # 64 x 16 x 16
        self.stage3 = self.make_stage(64, 128, blocks, 2, residual)   # 128 x 8 x 8
        self.classifier = nn.Linear(128, num_classes)

    @staticmethod
    def make_stage(in_channels, out_channels, blocks, stride, residual):
        layers = [ConvBlock(in_channels, out_channels, stride, residual)]
        for _ in range(blocks - 1):
            layers.append(ConvBlock(out_channels, out_channels, 1, residual))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.classifier(x.mean(dim=(2, 3)))  # global average pooling


# C) Pretrained MobileNetV2: frozen feature extraction and partial fine-tuning
def create_mobilenet(fine_tune_blocks=0, num_classes=10):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for parameter in model.parameters():
        parameter.requires_grad = False
    if fine_tune_blocks:
        for parameter in model.features[-fine_tune_blocks:].parameters():
            parameter.requires_grad = True
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def set_train_mode(model):
    model.train()
    if isinstance(model, models.MobileNetV2):
        # Keep the pretrained batch normalization statistics fixed
        for module in model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


# D) Training and evaluation
def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    if training:
        set_train_mode(model)
    else:
        model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = F.cross_entropy(outputs, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (outputs.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def train_model(name, model, loaders, parameter_groups, epochs):
    print(f"\nTraining {name}")
    train_loader, val_loader, test_loader = loaders
    optimizer = torch.optim.Adam(parameter_groups)
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_accuracy, best_state = -1.0, None
    for epoch in range(epochs):
        results = (*run_epoch(model, train_loader, optimizer),
                   *run_epoch(model, val_loader))
        for key, value in zip(history, results):
            history[key].append(value)
        if results[3] > best_accuracy:
            best_accuracy = results[3]
            best_state = copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch + 1}/{epochs}: loss={results[0]:.4f}, "
              f"accuracy={results[1]:.4f}, val_loss={results[2]:.4f}, "
              f"val_accuracy={results[3]:.4f}")
    model.load_state_dict(best_state)  # keep the best validation epoch
    _, test_accuracy = run_epoch(model, test_loader)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"name": name, "history": history, "test_accuracy": test_accuracy,
            "total": total, "trainable": trainable}


def plot_comparison(results, title):
    plt.figure(figsize=(10, 4))
    for i, key in enumerate(("loss", "val_accuracy")):
        plt.subplot(1, 2, i + 1)
        for result in results:
            values = result["history"][key]
            plt.plot(range(1, len(values) + 1), values, label=result["name"])
        plt.xlabel("Epoch")
        plt.ylabel("Training Loss" if key == "loss" else "Validation Accuracy")
        plt.title(title)
        plt.legend()
    plt.tight_layout()
    plt.show()


# E) Feature maps and Grad-CAM
def show_feature_maps(model, x):
    model.eval()
    with torch.no_grad():
        stem = model.stem(x)
        stage1 = model.stage1(stem)
        stage2 = model.stage2(stage1)
        stage3 = model.stage3(stage2)
    layers = [("Stem", stem), ("Stage 1", stage1),
              ("Stage 2", stage2), ("Stage 3", stage3)]
    plt.figure(figsize=(12, 6.5))
    for row, (name, output) in enumerate(layers):
        for column in range(8):
            plt.subplot(4, 8, row * 8 + column + 1)
            plt.imshow(output[0, column].cpu().numpy(), cmap="viridis")
            plt.title(f"{name}, ch {column}", fontsize=8)
            plt.axis("off")
    plt.suptitle("Residual CNN feature maps")
    plt.tight_layout()
    plt.show()


def grad_cam(model, layer, x):
    model.eval()
    saved = {}

    def save_activation(module, inputs, output):
        output.retain_grad()
        saved["activation"] = output

    handle = layer.register_forward_hook(save_activation)
    # Input gradients allow Grad-CAM to work even when layers are frozen
    outputs = model(x.clone().requires_grad_(True))
    handle.remove()
    prediction = outputs.argmax(1).item()
    model.zero_grad()
    outputs[0, prediction].backward()

    activation = saved["activation"]
    weights = activation.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    return cam / (cam.max() + 1e-8), prediction


def show_grad_cam(test_split, class_names, entries, count=6):
    rows = len(entries) + 1
    plt.figure(figsize=(12, 2.8 * rows))
    for i in range(count):
        image = test_split[i]["img"].convert("RGB")
        plt.subplot(rows, count, i + 1)
        plt.imshow(image)
        plt.title(f"True: {class_names[test_split[i]['label']]}", fontsize=9)
        plt.axis("off")
        for row, (name, model, layer, transform) in enumerate(entries, start=1):
            cam, prediction = grad_cam(
                model, layer, transform(image).unsqueeze(0).to(device))
            plt.subplot(rows, count, row * count + i + 1)
            plt.imshow(image)
            plt.imshow(cam, cmap="jet", alpha=0.45)
            plt.title(f"{name}\nPred: {class_names[prediction]}", fontsize=9)
            plt.axis("off")
    plt.suptitle("Grad-CAM explanations")
    plt.tight_layout()
    plt.show()


def main():
    set_seed()
    print("Device:", device)
    splits, class_names = load_splits()
    print("Train:", len(splits[0]), "Validation:", len(splits[1]),
          "Test:", len(splits[2]))
    show_augmentation(splits[0][0]["img"].convert("RGB"))

    # Plain and residual CNNs: same depth, width, data and optimizer
    loaders = make_loaders(splits, CIFAR_MEAN, CIFAR_STD)
    scratch_results = []
    for name, residual in (("Plain CNN", False), ("Residual CNN", True)):
        set_seed()
        scratch_model = SmallCNN(residual).to(device)
        scratch_results.append(train_model(
            name, scratch_model, loaders,
            [{"params": scratch_model.parameters(), "lr": 1e-3}], SCRATCH_EPOCHS))
    residual_model = scratch_model
    plot_comparison(scratch_results, "Plain vs Residual CNN")

    # Frozen feature extraction and partial fine-tuning
    loaders = make_loaders(splits, IMAGENET_MEAN, IMAGENET_STD, TRANSFER_IMAGE_SIZE)
    transfer_results = []
    for name, blocks in (("Frozen MobileNetV2", 0), ("Fine-tuned MobileNetV2", 4)):
        set_seed()
        transfer_model = create_mobilenet(blocks).to(device)
        groups = [{"params": transfer_model.classifier.parameters(), "lr": 1e-3}]
        if blocks:
            # A smaller learning rate protects the pretrained weights
            groups.append({"params": transfer_model.features[-blocks:].parameters(),
                           "lr": 1e-4})
        transfer_results.append(train_model(
            name, transfer_model, loaders, groups, TRANSFER_EPOCHS))
    fine_tuned_model = transfer_model
    plot_comparison(transfer_results, "Frozen vs Fine-Tuned")

    print("\nCOMPARISON")
    print(f"{'Model':<24}{'Parameters':>12}{'Trainable':>12}{'Test accuracy':>15}")
    for result in scratch_results + transfer_results:
        print(f"{result['name']:<24}{result['total']:>12,}{result['trainable']:>12,}"
              f"{result['test_accuracy'] * 100:>14.2f}%")

    _, cifar_tf = make_transforms(CIFAR_MEAN, CIFAR_STD)
    _, imagenet_tf = make_transforms(IMAGENET_MEAN, IMAGENET_STD, TRANSFER_IMAGE_SIZE)
    sample = splits[2][0]["img"].convert("RGB")
    show_feature_maps(residual_model, cifar_tf(sample).unsqueeze(0).to(device))
    show_grad_cam(splits[2], class_names, [
        ("Residual CNN", residual_model, residual_model.stage3, cifar_tf),
        ("MobileNetV2", fine_tuned_model, fine_tuned_model.features[-1], imagenet_tf)
    ])


if __name__ == "__main__":
    main()
