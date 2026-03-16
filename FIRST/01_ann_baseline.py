# =============================================================================
# FILE: 01_ann_baseline.py
# PURPOSE: Train a standard CNN on MNIST — this is ANN baseline.
#          We save the model weights, then use them in 02_ann2snn_convert.py
#
# WHAT YOU LEARN HERE:
#   - How a normal CNN works on MNIST
#   - Accuracy and inference time baseline
#   - How to save a model for ANN→SNN conversion
#
# RUN: python3 01_ann_baseline.py
# =============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import os
import json

# ─────────────────────────────────────────────
# CONFIGURATION — change these if needed
# ─────────────────────────────────────────────
CONFIG = {
    "batch_size": 128,
    "epochs": 10,
    "learning_rate": 1e-3,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "./data",
    "save_dir": "./checkpoints",
    "model_name": "ann_cnn_mnist.pth",
}

os.makedirs(CONFIG["save_dir"], exist_ok=True)
os.makedirs(CONFIG["data_dir"], exist_ok=True)

print(f"Using device: {CONFIG['device']}")
if CONFIG["device"] == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ─────────────────────────────────────────────
# STEP 1: Define the CNN Architecture
#
# IMPORTANT: For ANN→SNN conversion to work well, we follow these rules:
#   - Use ReLU (not GELU, Sigmoid etc.) — ReLU maps cleanly to LIF firing rates
#   - Use Average Pooling (not Max Pooling) — averages map to spike rates better
#   - Avoid Batch Normalization OR fold BN into weights before conversion
#   - Keep architecture simple — deeper = harder to convert accurately
# ─────────────────────────────────────────────
class MNIST_CNN(nn.Module):
    """
    Simple CNN for MNIST — designed to be SNN-conversion-friendly.
    
    Architecture:
        Conv2d(1→32) → ReLU → AvgPool
        Conv2d(32→64) → ReLU → AvgPool  
        Flatten → Linear(1600→256) → ReLU
        Linear(256→10)
    """
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1: Input (1, 28, 28) → Output (32, 13, 13)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),                          # ← Use ReLU, not other activations
            nn.AvgPool2d(kernel_size=2),        # ← AvgPool, not MaxPool
            
            # Block 2: Input (32, 13, 13) → Output (64, 6, 6)
            # Wait — let's recalculate:
            # After Conv(3x3, pad=1): 28→28, after AvgPool(2): 28→14
            # After Conv(3x3, pad=1): 14→14, after AvgPool(2): 14→7
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),
        )
        
        self.classifier = nn.Sequential(
            # Flatten: 64 * 7 * 7 = 3136
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Linear(256, 10),  # 10 classes for MNIST (digits 0-9)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x


# ─────────────────────────────────────────────
# STEP 2: Load MNIST Dataset
# ─────────────────────────────────────────────
def get_dataloaders():
    """Download and prepare MNIST train/test loaders."""
    
    # Normalize: mean=0.1307, std=0.3081 are the official MNIST statistics
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(
        root=CONFIG["data_dir"], train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=CONFIG["data_dir"], train=False, download=True, transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2
    )
    
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Test samples:  {len(test_dataset):,}")
    
    return train_loader, test_loader


# ─────────────────────────────────────────────
# STEP 3: Training Loop
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
        
        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f} "
                  f"Acc: {100.*correct/total:.2f}%")
    
    return total_loss / len(loader), 100. * correct / total


# ─────────────────────────────────────────────
# STEP 4: Evaluation Loop
# ─────────────────────────────────────────────
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    start_time = time.time()
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    inference_time = time.time() - start_time
    accuracy = 100. * correct / total
    avg_loss = total_loss / len(loader)
    
    return avg_loss, accuracy, inference_time


# ─────────────────────────────────────────────
# MAIN TRAINING SCRIPT
# ─────────────────────────────────────────────
def main():
    device = torch.device(CONFIG["device"])
    
    # Load data
    print("\n--- Loading MNIST Dataset ---")
    train_loader, test_loader = get_dataloaders()
    
    # Build model
    model = MNIST_CNN().to(device)
    print(f"\n--- Model Architecture ---")
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    # Training
    print(f"\n--- Training for {CONFIG['epochs']} epochs ---")
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0
    
    total_train_start = time.time()
    
    for epoch in range(1, CONFIG["epochs"] + 1):
        print(f"\nEpoch [{epoch}/{CONFIG['epochs']}]")
        
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc, inf_time = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Test  Loss: {test_loss:.4f} | Test  Acc: {test_acc:.2f}%")
        print(f"  Inference time (test set): {inf_time:.3f}s")
        
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(CONFIG["save_dir"], CONFIG["model_name"])
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Saved best model (acc={best_acc:.2f}%) → {save_path}")
    
    total_train_time = time.time() - total_train_start
    
    # Final evaluation
    print("\n--- Final Evaluation ---")
    model.load_state_dict(torch.load(os.path.join(CONFIG["save_dir"], CONFIG["model_name"])))
    final_loss, final_acc, final_inf_time = evaluate(model, test_loader, criterion, device)
    
    # Save metrics for comparison later
    results = {
        "model_type": "ANN (CNN)",
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_acc,
        "total_training_time_sec": total_train_time,
        "inference_time_sec": final_inf_time,
        "total_parameters": total_params,
        "epochs": CONFIG["epochs"],
        "device": CONFIG["device"],
    }
    
    with open("./checkpoints/ann_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*50}")
    print(f"  ANN BASELINE RESULTS")
    print(f"{'='*50}")
    print(f"  Best Test Accuracy  : {best_acc:.2f}%")
    print(f"  Total Training Time : {total_train_time:.1f}s")
    print(f"  Inference Time      : {final_inf_time:.3f}s (full test set)")
    print(f"  Parameters          : {total_params:,}")
    print(f"{'='*50}")
    print(f"\n  Results saved → ./checkpoints/ann_results.json")
    print(f"  Model saved    → ./checkpoints/ann_cnn_mnist.pth")
    print(f"\n  NEXT STEP: Run python3 02_ann2snn_convert.py")


if __name__ == "__main__":
    main()