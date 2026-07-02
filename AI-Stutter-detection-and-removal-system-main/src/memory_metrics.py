"""
Memory Metrics Module
Implements all memory metrics from the project specification:
  - Original Memory (M_orig = N * B_w)
  - Modified Memory (M_mod) after compression
  - Memory Saving (M_saved = M_orig - M_mod)
  - Memory Reduction (%) = (M_orig - M_mod) / M_orig * 100
  - Compression Ratio = M_orig / M_mod
  - Compression Fraction = M_mod / M_orig
  - Memory Efficiency = M_saved / M_orig
  - Sparse memory = non-zero values + indices
"""

import os
import torch
import numpy as np


def count_parameters(model):
    """Count total number of parameters (N) in a PyTorch model."""
    return sum(p.numel() for p in model.parameters())


def count_nonzero_parameters(model):
    """Count non-zero parameters (for sparsity analysis)."""
    total_nonzero = 0
    for p in model.parameters():
        total_nonzero += torch.count_nonzero(p.data).item()
    return total_nonzero


def get_model_size_bytes(model, save_path=None):
    """
    Get the actual model size in bytes by saving to disk.
    If save_path is None, uses a temporary file.
    """
    if save_path is None:
        save_path = "__temp_model_size.pth"

    torch.save(model.state_dict(), save_path)
    size = os.path.getsize(save_path)

    if save_path == "__temp_model_size.pth":
        os.remove(save_path)

    return size


def compute_memory_metrics(original_model, modified_model,
                           bits_per_weight_original=32,
                           bits_per_weight_modified=8):
    """
    Compute all memory metrics between original and modified (compressed) models.

    Parameters:
        original_model: The original PyTorch model
        modified_model: The modified (quantized/pruned/compressed) model
        bits_per_weight_original: Bits per weight in original model (float32 = 32)
        bits_per_weight_modified: Bits per weight in modified model (int8 = 8)

    Returns:
        dict with all memory metrics
    """
    # Count parameters
    N_orig = count_parameters(original_model)
    N_mod = count_parameters(modified_model)
    N_nonzero_orig = count_nonzero_parameters(original_model)
    N_nonzero_mod = count_nonzero_parameters(modified_model)

    # ── Original Memory: M_orig = N * B_w ──
    bytes_per_weight_orig = bits_per_weight_original / 8
    bytes_per_weight_mod = bits_per_weight_modified / 8

    M_orig = N_orig * bytes_per_weight_orig          # bytes
    M_mod = N_mod * bytes_per_weight_mod              # bytes

    # ── Actual file sizes on disk ──
    M_orig_disk = get_model_size_bytes(original_model)
    M_mod_disk = get_model_size_bytes(modified_model)

    # ── Memory Saving (absolute): M_saved = M_orig - M_mod ──
    M_saved = M_orig - M_mod
    M_saved_disk = M_orig_disk - M_mod_disk

    # ── Memory Reduction (%): (M_orig - M_mod) / M_orig * 100 ──
    if M_orig > 0:
        mem_reduction_pct = (M_saved / M_orig) * 100
    else:
        mem_reduction_pct = 0.0

    if M_orig_disk > 0:
        mem_reduction_disk_pct = (M_saved_disk / M_orig_disk) * 100
    else:
        mem_reduction_disk_pct = 0.0

    # ── Compression Ratio = M_orig / M_mod ──
    if M_mod > 0:
        compression_ratio = M_orig / M_mod
    else:
        compression_ratio = float('inf')

    if M_mod_disk > 0:
        compression_ratio_disk = M_orig_disk / M_mod_disk
    else:
        compression_ratio_disk = float('inf')

    # ── Compression Fraction = M_mod / M_orig ──
    if M_orig > 0:
        compression_fraction = M_mod / M_orig
    else:
        compression_fraction = 0.0

    # ── Memory Efficiency = M_saved / M_orig ──
    if M_orig > 0:
        memory_efficiency = M_saved / M_orig
    else:
        memory_efficiency = 0.0

    # ── Sparse Memory: non-zero values + indices ──
    # For sparse representation, we need:
    #   Storage = nonzero_count * (bytes_per_value + bytes_per_index)
    bytes_per_index = 4  # int32 for indices
    sparse_memory_orig = N_nonzero_orig * (bytes_per_weight_orig + bytes_per_index)
    sparse_memory_mod = N_nonzero_mod * (bytes_per_weight_mod + bytes_per_index)

    # Sparsity ratio
    if N_orig > 0:
        sparsity_orig = 1.0 - (N_nonzero_orig / N_orig)
    else:
        sparsity_orig = 0.0

    if N_mod > 0:
        sparsity_mod = 1.0 - (N_nonzero_mod / N_mod)
    else:
        sparsity_mod = 0.0

    return {
        # Parameter counts
        'num_params_original': N_orig,
        'num_params_modified': N_mod,
        'num_nonzero_original': N_nonzero_orig,
        'num_nonzero_modified': N_nonzero_mod,

        # Theoretical memory (based on bit-width)
        'bits_per_weight_original': bits_per_weight_original,
        'bits_per_weight_modified': bits_per_weight_modified,
        'M_orig_bytes': M_orig,
        'M_mod_bytes': M_mod,
        'M_orig_KB': M_orig / 1024,
        'M_mod_KB': M_mod / 1024,
        'M_orig_MB': M_orig / (1024 * 1024),
        'M_mod_MB': M_mod / (1024 * 1024),

        # Actual disk size
        'M_orig_disk_bytes': M_orig_disk,
        'M_mod_disk_bytes': M_mod_disk,
        'M_orig_disk_KB': M_orig_disk / 1024,
        'M_mod_disk_KB': M_mod_disk / 1024,

        # Memory Saving
        'M_saved_bytes': M_saved,
        'M_saved_KB': M_saved / 1024,
        'M_saved_disk_bytes': M_saved_disk,
        'M_saved_disk_KB': M_saved_disk / 1024,

        # Memory Reduction (%)
        'memory_reduction_pct': mem_reduction_pct,
        'memory_reduction_disk_pct': mem_reduction_disk_pct,

        # Compression Ratio & Fraction
        'compression_ratio': compression_ratio,
        'compression_ratio_disk': compression_ratio_disk,
        'compression_fraction': compression_fraction,

        # Memory Efficiency
        'memory_efficiency': memory_efficiency,

        # Sparse Memory
        'sparse_memory_orig_bytes': sparse_memory_orig,
        'sparse_memory_mod_bytes': sparse_memory_mod,
        'sparse_memory_orig_KB': sparse_memory_orig / 1024,
        'sparse_memory_mod_KB': sparse_memory_mod / 1024,
        'sparsity_original': sparsity_orig,
        'sparsity_modified': sparsity_mod,
    }


def print_memory_metrics(metrics):
    """Pretty-print all memory metrics in a formatted table."""
    print("\n" + "=" * 70)
    print("                    MEMORY METRICS REPORT")
    print("=" * 70)

    print("\n-- Parameter Counts --")
    print(f"  Original model parameters (N):      {metrics['num_params_original']:,}")
    print(f"  Modified model parameters (N):      {metrics['num_params_modified']:,}")
    print(f"  Original non-zero parameters:       {metrics['num_nonzero_original']:,}")
    print(f"  Modified non-zero parameters:       {metrics['num_nonzero_modified']:,}")

    print("\n-- Original Memory: M_orig = N x B_w --")
    print(f"  Bits per weight (original):         {metrics['bits_per_weight_original']}")
    print(f"  Bits per weight (modified):         {metrics['bits_per_weight_modified']}")
    print(f"  M_orig (theoretical):               {metrics['M_orig_KB']:.2f} KB")
    print(f"  M_mod  (theoretical):               {metrics['M_mod_KB']:.2f} KB")

    print("\n-- Actual Disk Size --")
    print(f"  M_orig (on disk):                   {metrics['M_orig_disk_KB']:.2f} KB")
    print(f"  M_mod  (on disk):                   {metrics['M_mod_disk_KB']:.2f} KB")

    print("\n-- Memory Saving: M_saved = M_orig - M_mod --")
    print(f"  Theoretical saving:                 {metrics['M_saved_KB']:.2f} KB")
    print(f"  Disk saving:                        {metrics['M_saved_disk_KB']:.2f} KB")

    print("\n-- Memory Reduction (%%): (M_orig - M_mod) / M_orig x 100 --")
    print(f"  Theoretical reduction:              {metrics['memory_reduction_pct']:.2f}%")
    print(f"  Disk reduction:                     {metrics['memory_reduction_disk_pct']:.2f}%")

    print("\n-- Compression Ratio: M_orig / M_mod --")
    print(f"  Theoretical:                        {metrics['compression_ratio']:.2f}x")
    print(f"  Disk:                               {metrics['compression_ratio_disk']:.2f}x")

    print("\n-- Compression Fraction: M_mod / M_orig --")
    print(f"  Compression fraction:               {metrics['compression_fraction']:.4f}")

    print("\n-- Memory Efficiency: M_saved / M_orig --")
    print(f"  Memory efficiency:                  {metrics['memory_efficiency']:.4f} ({metrics['memory_efficiency']*100:.2f}%)")

    print("\n-- Sparse Memory: Non-zero values + indices --")
    print(f"  Sparse memory (original):           {metrics['sparse_memory_orig_KB']:.2f} KB")
    print(f"  Sparse memory (modified):           {metrics['sparse_memory_mod_KB']:.2f} KB")
    print(f"  Sparsity (original):                {metrics['sparsity_original']*100:.2f}%")
    print(f"  Sparsity (modified):                {metrics['sparsity_modified']*100:.2f}%")

    print("\n" + "=" * 70)
