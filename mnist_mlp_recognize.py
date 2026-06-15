import os
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, utils


@dataclass
class Config:
    data_dir: str = "data"
    batch_size: int = 128
    epochs: int = 5
    lr: float = 0.01
    momentum: float = 0.9
    seed: int = 42
    num_workers: int = 0
    val_ratio: float = 0.1
    model_path: str = "mnist_mlp.pth"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def save_image_folders(data_root: str, train_dataset, test_dataset, samples_per_class: int = 20):
    def export_split(split_name: str, dataset):
        split_root = os.path.join(data_root, split_name)
        for label in range(10):
            os.makedirs(os.path.join(split_root, str(label)), exist_ok=True)

        counters = {label: 0 for label in range(10)}
        for idx in range(len(dataset)):
            image, label = dataset[idx]
            if counters[label] >= samples_per_class:
                continue
            img = image.clone()
            if img.dim() == 3 and img.size(0) == 1:
                img = img.repeat(3, 1, 1)
            save_path = os.path.join(split_root, str(label), f"{label}_{counters[label]:04d}.png")
            utils.save_image(img, save_path)
            counters[label] += 1
            if all(count >= samples_per_class for count in counters.values()):
                break

    export_split("train", train_dataset)
    export_split("test", test_dataset)


def save_test_preview(data_root: str, test_dataset, count: int = 25):
    preview_dir = os.path.join(data_root, "test_preview")
    os.makedirs(preview_dir, exist_ok=True)

    images = []
    labels = []
    for idx in range(min(count, len(test_dataset))):
        image, label = test_dataset[idx]
        images.append(image)
        labels.append(label)

    grid = utils.make_grid(torch.stack(images), nrow=5, padding=2, normalize=True)
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis("off")
    plt.title("MNIST Test Preview")
    plt.tight_layout()
    plt.savefig(os.path.join(preview_dir, "test_preview.png"), dpi=200)
    plt.close()

    with open(os.path.join(preview_dir, "labels.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(map(str, labels)))


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataloaders(cfg: Config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(cfg.data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=transform)

    val_size = int(len(train_dataset) * cfg.val_ratio)
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    return train_loader, val_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def save_curve(train_losses, val_losses, train_accs, val_accs):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="train loss")
    plt.plot(val_losses, label="val loss")
    plt.legend()
    plt.title("Loss Curve")

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="train acc")
    plt.plot(val_accs, label="val acc")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=200)
    plt.close()


def main():
    cfg = Config()
    set_seed(cfg.seed)
    os.makedirs(cfg.data_dir, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(cfg)
    save_image_folders("img", train_loader.dataset.dataset, test_loader.dataset)
    save_test_preview("img", test_loader.dataset)
    model = MLP().to(cfg.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    best_val_acc = 0.0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, cfg.device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch [{epoch}/{cfg.epochs}] "
            f"Train Loss: {train_loss:.4f} Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), cfg.model_path)

    save_curve(train_losses, val_losses, train_accs, val_accs)

    model.load_state_dict(torch.load(cfg.model_path, map_location=cfg.device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, cfg.device)
    print(f"Test Loss: {test_loss:.4f} Test Acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()
