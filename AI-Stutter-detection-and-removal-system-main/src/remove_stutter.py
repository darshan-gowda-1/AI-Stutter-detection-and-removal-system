import torch
import librosa
import soundfile as sf
import numpy as np
import os
import sys

# Ensure local imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import FusionNet
from preprocess import extract_features, preprocess_audio

def remove_stutter(input_path, output_path, model_path="output/best_model.pth", window_sec=1.0, threshold=0.5):
    """
    Sliding window stutter removal.
    Loads audio, extracts Wav2Vec features in 1-second chunks,
    and silences chunks that are classified as stutter.
    """
    # Initialize the FusionNet model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FusionNet(input_dim=768).to(device)
    
    # Load weights safely
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Please train the model first.")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Load and normalize audio
    audio, sr = preprocess_audio(input_path)
    
    window_samples = int(window_sec * sr)
    cleaned_audio = np.copy(audio)
    
    stuttered_intervals = []
    
    # Process audio in sliding windows
    for start_idx in range(0, len(audio), window_samples):
        end_idx = min(start_idx + window_samples, len(audio))
        chunk = audio[start_idx:end_idx]
        
        # Skip tiny fragments at the end of the audio
        if len(chunk) < sr * 0.1: 
            continue
            
        # Extract Wav2Vec 2.0 acoustic features
        features = extract_features(chunk, sr=sr)
        features_tensor = torch.tensor(features).unsqueeze(0).to(device) # Shape: (1, 768)
        
        # Get AI prediction
        with torch.no_grad():
            outputs = model(features_tensor)
            probs = torch.softmax(outputs, dim=1).squeeze()
            stutter_prob = probs[1].item() # Class 1 is Stutter
            
        # If AI is highly confident it's a stutter, mute it
        if stutter_prob > threshold:
            cleaned_audio[start_idx:end_idx] = 0
            
            # Record the timestamp for the UI dashboard
            start_time = start_idx / sr
            end_time = end_idx / sr
            stuttered_intervals.append({
                "start": start_time,
                "end": end_time,
                "confidence": stutter_prob
            })
            
    # Save the cleaned audio output
    sf.write(output_path, cleaned_audio, sr)
    
    return stuttered_intervals

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AI Stutter Removal Utility")
    parser.add_argument("--input", type=str, required=True, help="Path to input audio file")
    parser.add_argument("--output", type=str, default="clean_output.wav", help="Path to save cleaned audio")
    parser.add_argument("--threshold", type=float, default=0.5, help="Stutter detection threshold (0.0 to 1.0)")
    args = parser.parse_args()
    
    print(f"[INFO] Processing {args.input}...")
    intervals = remove_stutter(args.input, args.output, threshold=args.threshold)
    print(f"[SUCCESS] Cleaned audio saved to {args.output}!")
    print(f"[INFO] Found {len(intervals)} stutters: {intervals}")
