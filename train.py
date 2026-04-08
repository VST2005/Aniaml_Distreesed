import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets.video_dataset import VideoFolderDataset
from models.video_cnn_lstm import CNNLSTMVideoClassifier


def get_dataloaders(data_root, batch_size=4, sequence_length=16, num_workers=2):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")

    print("📁 Train dir:", train_dir, "| exists:", os.path.isdir(train_dir))
    print("📁 Val dir  :", val_dir,   "| exists:", os.path.isdir(val_dir))

    train_ds = VideoFolderDataset(train_dir, sequence_length=sequence_length, transform=transform)
    val_ds = VideoFolderDataset(val_dir, sequence_length=sequence_length, transform=transform)

    print("📊 Train dataset size:", len(train_ds))
    print("📊 Val dataset size  :", len(val_ds))

    if len(train_ds) == 0:
        raise RuntimeError("Train dataset is empty. Check data_root, folder structure, and sequence_length.")

    if len(val_ds) == 0:
        print("⚠️ Warning: Validation dataset is empty. Evaluation will be meaningless.")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for frames, labels in loader:
        frames = frames.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(frames)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * frames.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    if total == 0:
        return 0.0, 0.0

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for frames, labels in loader:
        frames = frames.to(device)
        labels = labels.to(device)

        outputs = model(frames)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * frames.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    if total == 0:
        return 0.0, 0.0

    return running_loss / total, correct / total


def main():
    # Make data_root relative to this file's location
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.join(base_dir, "data")

    num_epochs = 10
    batch_size = 2
    sequence_length = 16
    lr = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader = get_dataloaders(
        data_root,
        batch_size=batch_size,
        sequence_length=sequence_length
    )

    model = CNNLSTMVideoClassifier(
        hidden_size=256,
        num_layers=1,
        num_classes=2,
        train_cnn=False
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    best_val_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print("  ✅ Saved best model")

    print("Training finished. Best Val Acc:", best_val_acc)


if __name__ == "__main__":
    main()
