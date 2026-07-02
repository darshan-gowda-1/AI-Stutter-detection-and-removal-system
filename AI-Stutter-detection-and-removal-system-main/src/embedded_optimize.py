"""
Embedded Optimization Module
- Dynamic INT8 Quantization
- Structured Weight Pruning
- ONNX Export
- Memory metrics computation & display
"""

import os
import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from model import StutterCNN, FusionNet
from memory_metrics import compute_memory_metrics, print_memory_metrics


def apply_quantization(model):
    """
    Apply dynamic INT8 quantization to all Linear layers.
    This reduces model size and speeds up inference on CPU.
    """
    quantized = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    return quantized


def apply_pruning(model, amount=0.3):
    """
    Apply L1 unstructured pruning to all Linear layers.
    Removes `amount` fraction of the smallest weights (sets them to 0).
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')  # Make pruning permanent
    return model


def export_onnx(model, input_dim, output_path, model_name="model"):
    """Export a model to ONNX format for edge deployment."""
    model.eval()
    dummy_input = torch.randn(1, input_dim)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["audio_features"],
        output_names=["stutter_prediction"],
        dynamic_axes={
            "audio_features": {0: "batch_size"},
            "stutter_prediction": {0: "batch_size"},
        },
        opset_version=13,
    )
    onnx_size = os.path.getsize(output_path) / 1024
    print(f"[ONNX] Exported {model_name} -> {output_path} ({onnx_size:.2f} KB)")


def optimize_and_report(model, input_dim=12000, output_dir="output"):
    """
    Full optimization pipeline:
    1. Original model baseline
    2. Pruned model (30% sparsity)
    3. Quantized model (INT8)
    4. Pruned + Quantized model
    5. ONNX export
    6. Memory metrics for all variants
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("       EMBEDDED OPTIMIZATION and MEMORY METRICS ANALYSIS")
    print("=" * 70)

    # ── 1. Original model ──
    original_model = copy.deepcopy(model)
    original_model.eval()

    # ── 2. Pruned model ──
    pruned_model = copy.deepcopy(model)
    pruned_model = apply_pruning(pruned_model, amount=0.3)
    pruned_model.eval()

    # ── 3. Quantized model ──
    quantized_model = apply_quantization(copy.deepcopy(model))

    # ── 4. Pruned + Quantized ──
    pruned_quantized_model = apply_quantization(copy.deepcopy(pruned_model))

    # ── Memory Metrics: Original vs Quantized ──
    print("\n\n>>> [1] Original vs INT8 Quantized:")
    metrics_quant = compute_memory_metrics(
        original_model, quantized_model,
        bits_per_weight_original=32,
        bits_per_weight_modified=8,
    )
    print_memory_metrics(metrics_quant)

    # ── Memory Metrics: Original vs Pruned ──
    print("\n\n>>> [2] Original vs Pruned (30% sparsity):")
    metrics_prune = compute_memory_metrics(
        original_model, pruned_model,
        bits_per_weight_original=32,
        bits_per_weight_modified=32,  # same precision, just sparser
    )
    print_memory_metrics(metrics_prune)

    # ── Memory Metrics: Original vs Pruned + Quantized ──
    print("\n\n>>> [3] Original vs Pruned + Quantized:")
    metrics_pq = compute_memory_metrics(
        original_model, pruned_quantized_model,
        bits_per_weight_original=32,
        bits_per_weight_modified=8,
    )
    print_memory_metrics(metrics_pq)

    # -- ONNX Exports --
    print("\n-- ONNX Exports --")
    export_onnx(original_model, input_dim,
                os.path.join(output_dir, "model_original.onnx"), "Original")
    export_onnx(pruned_model, input_dim,
                os.path.join(output_dir, "model_pruned.onnx"), "Pruned")

    # Save all models as .pth
    torch.save(original_model.state_dict(),
               os.path.join(output_dir, "model_original.pth"))
    torch.save(pruned_model.state_dict(),
               os.path.join(output_dir, "model_pruned.pth"))
    torch.save(quantized_model.state_dict(),
               os.path.join(output_dir, "model_quantized.pth"))

    print(f"\n[OK] All models saved to {output_dir}/")

    return {
        'quantized_metrics': metrics_quant,
        'pruned_metrics': metrics_prune,
        'pruned_quantized_metrics': metrics_pq,
    }


if __name__ == "__main__":
    # Demo: optimize FusionNet
    input_dim = 12000  # 3 * 40 (n_mfcc) * 100 (max_len)
    model = FusionNet(input_dim=input_dim)
    optimize_and_report(model, input_dim=input_dim, output_dir="output")