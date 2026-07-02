"""
Main Entry Point
Optimized Embedded AI System for Voice Activity Detection
and Automatic Stuttering Removal

Usage:
    # Run inference on an audio file:
    python src/main.py --mode inference --input sample.wav

    # Run training + testing pipeline:
    python src/main.py --mode train --data-dir dataset --epochs 30

    # Run embedded optimization only:
    python src/main.py --mode optimize
"""

import argparse
import json
import os
import sys


def run_inference(args):
    """Run the sliding-window neural stutter removal inference on a single audio file."""
    from remove_stutter import remove_stutter

    print("\n" + "=" * 60)
    print("    STUTTER DETECTION & REMOVAL -- INFERENCE")
    print("=" * 60)

    # Step 1: Preprocess and Run Inference
    print(f"\n[1/2] Loading audio and running inference on: {args.input}")
    output_audio = args.output or "clean_output.wav"
    model_path = os.path.join(args.output_dir, "best_model.pth")
    
    try:
        stuttered_intervals = remove_stutter(
            input_path=args.input,
            output_path=output_audio,
            model_path=model_path,
            window_sec=args.window_size,
            threshold=args.threshold
        )
        
        print(f"\n[2/2] Saved cleaned audio to: {output_audio}")
        print(f"  Detected & muted {len(stuttered_intervals)} stutter events.")
        
        # Save results to json
        output_json = output_audio.replace('.wav', '_results.json')
        results = {
            "input_file": args.input,
            "output_file": output_audio,
            "threshold": args.threshold,
            "window_size": args.window_size,
            "total_stutters_muted": len(stuttered_intervals),
            "muted_intervals": stuttered_intervals
        }
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Results dashboard/JSON saved to: {output_json}")
        
    except Exception as e:
        print(f"[ERROR] Inference failed: {e}")
        
    print(f"{'='*60}\n")


def run_training(args):
    """Run the full training + testing + optimization pipeline."""
    from train_and_test import main as train_main
    train_main()


def run_optimize(args):
    """Run embedded optimization with memory metrics."""
    from model import FusionNet
    from embedded_optimize import optimize_and_report

    input_dim = 768
    model = FusionNet(input_dim=input_dim)

    # Load trained weights if available
    model_path = os.path.join(args.output_dir, "best_model.pth")
    if os.path.exists(model_path):
        import torch
        try:
            model.load_state_dict(torch.load(model_path, map_location="cpu"))
            print(f"[OK] Loaded trained model from {model_path}")
        except RuntimeError as e:
            print(f"[WARNING] Could not load model due to shape mismatch (likely old MFCC weights): {e}")
            print("[INFO] Using randomly initialized model instead.")
    else:
        print("[INFO] No trained model found. Using randomly initialized model.")

    optimize_and_report(model, input_dim=input_dim, output_dir=args.output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Embedded AI System for Stutter Detection & Removal"
    )
    parser.add_argument(
        "--mode", choices=["inference", "train", "optimize"],
        default="train",
        help="Operation mode: 'inference' for single file, "
             "'train' for training pipeline, 'optimize' for model compression"
    )
    parser.add_argument("--input", type=str, help="Input audio file (for inference mode)")
    parser.add_argument("--output", type=str, default=None, help="Output audio file path")
    parser.add_argument("--data-dir", type=str, default="dataset", help="Dataset directory")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--reference", type=str, default="", help="Reference text (optional)")
    parser.add_argument("--threshold", type=float, default=0.85, help="Stutter detection threshold (default: 0.85)")
    parser.add_argument("--window-size", type=float, default=0.3, help="Mute chunk size in seconds (default: 0.3)")

    args = parser.parse_args()

    if args.mode == "inference":
        if not args.input:
            parser.error("--input is required for inference mode")
        if not os.path.exists(args.input):
            parser.error(f"Input file not found: {args.input}")
        run_inference(args)

    elif args.mode == "train":
        run_training(args)

    elif args.mode == "optimize":
        run_optimize(args)


if __name__ == "__main__":
    main()