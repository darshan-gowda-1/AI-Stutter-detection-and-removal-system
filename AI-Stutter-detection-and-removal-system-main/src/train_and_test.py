"""
Training & Testing Pipeline for Stutter Detection
- Full training loop with loss/accuracy tracking
- Validation during training
- Testing with classification report
- Model checkpoint saving
- Learning curve visualization
"""

import os
import sys
import time
import json
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support,
)

from model import StutterCNN, FusionNet
from dataset_loader import get_data_loaders, generate_synthetic_dataset
from embedded_optimize import optimize_and_report


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch. Returns average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * features.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    """Evaluate model on a data loader. Returns loss, accuracy, all preds & labels."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * features.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / total if total > 0 else 0
    accuracy = correct / total if total > 0 else 0
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def train_model(model, train_loader, test_loader, device,
                epochs=30, lr=0.001, output_dir="output"):
    """
    Full training loop with:
    - CrossEntropy loss
    - Adam optimizer with weight decay
    - ReduceLROnPlateau scheduler
    - Best model checkpoint saving
    - Training history logging
    """
    os.makedirs(output_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )

    model = model.to(device)
    best_acc = 0.0
    best_model_state = None
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': [],
    }

    print("\n" + "=" * 70)
    print("                    TRAINING STARTED")
    print("=" * 70)
    print(f"  Device:         {device}")
    print(f"  Epochs:         {epochs}")
    print(f"  Learning Rate:  {lr}")
    print(f"  Train batches:  {len(train_loader)}")
    print(f"  Test batches:   {len(test_loader)}")
    print("=" * 70)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Evaluate
        test_loss, test_acc, _, _ = evaluate(
            model, test_loader, criterion, device
        )

        # LR scheduler
        scheduler.step(test_loss)

        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state,
                       os.path.join(output_dir, "best_model.pth"))

        epoch_time = time.time() - epoch_start
        print(f"  Epoch {epoch:3d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | "
              f"Time: {epoch_time:.1f}s"
              + (" *" if test_acc >= best_acc else ""))

    total_time = time.time() - start_time
    print("=" * 70)
    print(f"  Training complete in {total_time:.1f}s")
    print(f"  Best Test Accuracy: {best_acc:.4f}")
    print("=" * 70)

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Save training history
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    return model, history


def test_model(model, test_loader, device, output_dir="output"):
    """
    Final test evaluation with detailed classification report.
    """
    os.makedirs(output_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    model = model.to(device)

    test_loss, test_acc, all_preds, all_labels = evaluate(
        model, test_loader, criterion, device
    )

    # Classification report
    class_names = ['Fluent', 'Stutter']
    report = classification_report(
        all_labels, all_preds, target_names=class_names, digits=4
    )
    cm = confusion_matrix(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted'
    )

    print("\n" + "=" * 70)
    print("                    TEST RESULTS")
    print("=" * 70)
    print(f"\n  Test Loss:      {test_loss:.4f}")
    print(f"  Test Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print(f"  F1-Score:       {f1:.4f}")
    print(f"\n  Classification Report:")
    print(report)
    print(f"  Confusion Matrix:")
    print(f"                Predicted")
    print(f"              Fluent  Stutter")
    print(f"  Actual Fluent  {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"  Actual Stutter {cm[1][0]:5d}  {cm[1][1]:5d}")
    print("=" * 70)

    # Save results
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
    }
    with open(os.path.join(output_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results


def plot_training_history(history, output_dir="output"):
    """
    Generate and save training history plots.
    Uses matplotlib if available, otherwise prints summary.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss plot
        axes[0].plot(history['train_loss'], label='Train Loss', color='#2196F3', linewidth=2)
        axes[0].plot(history['test_loss'], label='Test Loss', color='#FF5722', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training & Test Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy plot
        axes[1].plot(history['train_acc'], label='Train Accuracy', color='#4CAF50', linewidth=2)
        axes[1].plot(history['test_acc'], label='Test Accuracy', color='#9C27B0', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training & Test Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(output_dir, "training_curves.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n[OK] Training curves saved to {plot_path}")

    except ImportError:
        print("\n[INFO] matplotlib not available, skipping plot generation.")
        print("  Install with: pip install matplotlib")


# ============================================================================
#  MAIN EXECUTION
# ============================================================================

def main():
    """
    Complete training + testing + optimization pipeline.
    """
    # ── Configuration ──
    INPUT_DIM = 768        # Wav2Vec 2.0 Base Model embedding size
    BATCH_SIZE = 32
    EPOCHS = 30
    LR = 0.001
    DATA_DIR = "dataset"
    OUTPUT_DIR = "output"
    MODEL_TYPE = "fusionnet"  # "cnn" or "fusionnet"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Config] Device: {device}")

    # ── Step 1: Prepare Dataset ──
    if not os.path.isdir(DATA_DIR):
        print(f"\n[INFO] Dataset directory '{DATA_DIR}' not found.")
        print("[INFO] Generating synthetic dataset for demonstration...")
        generate_synthetic_dataset(DATA_DIR, n_samples=200)

    # ── Step 2: Load Data ──
    train_loader, test_loader = get_data_loaders(
        DATA_DIR, batch_size=BATCH_SIZE
    )

    # ── Step 3: Create Model ──
    if MODEL_TYPE == "cnn":
        model = StutterCNN(input_dim=INPUT_DIM)
        print(f"\n[Model] StutterCNN (input_dim={INPUT_DIM})")
    else:
        model = FusionNet(input_dim=INPUT_DIM)
        print(f"\n[Model] FusionNet (input_dim={INPUT_DIM})")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # ── Step 4: Train ──
    model, history = train_model(
        model, train_loader, test_loader, device,
        epochs=EPOCHS, lr=LR, output_dir=OUTPUT_DIR
    )

    # ── Step 5: Test ──
    test_results = test_model(model, test_loader, device, output_dir=OUTPUT_DIR)

    # ── Step 6: Plot Training History ──
    plot_training_history(history, output_dir=OUTPUT_DIR)

    # ── Step 7: Embedded Optimization & Memory Metrics ──
    model.cpu()
    model.eval()
    all_metrics = optimize_and_report(
        model, input_dim=INPUT_DIM, output_dir=OUTPUT_DIR
    )

    print("\n" + "=" * 70)
    print("              PROJECT EXECUTION COMPLETE")
    print("=" * 70)
    print(f"  Best Test Accuracy:  {max(history['test_acc']):.4f}")
    print(f"  Final Test F1-Score: {test_results['f1_score']:.4f}")
    print(f"  Compression Ratio:   "
          f"{all_metrics['quantized_metrics']['compression_ratio']:.2f}x")
    print(f"  Memory Reduction:    "
          f"{all_metrics['quantized_metrics']['memory_reduction_pct']:.2f}%")
    print(f"\n  Output files saved to: {os.path.abspath(OUTPUT_DIR)}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
