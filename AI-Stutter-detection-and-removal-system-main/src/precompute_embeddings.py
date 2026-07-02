"""
Precompute Wav2Vec 2.0 embeddings for the UCLASS dataset.
Reads `dataset/clips/labels.csv`, processes all audio files,
and saves the embeddings to a single `dataset/embeddings_cache.pt` file.
"""

import os
import pandas as pd
import torch
import librosa
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

def precompute_uclass_embeddings(dataset_dir="dataset", cache_file="dataset/embeddings_cache.pt"):
    labels_csv_path = os.path.join(dataset_dir, "clips", "labels.csv")
    if not os.path.exists(labels_csv_path):
        print(f"[ERROR] Labels file not found at {labels_csv_path}")
        return

    print(f"[INFO] Loading labels from {labels_csv_path}...")
    df = pd.read_csv(labels_csv_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    print("[INFO] Loading Wav2Vec 2.0 model...")
    processor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device)
    model.eval()

    all_features = []
    all_labels = []

    print(f"[INFO] Extracting features for {len(df)} clips...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        # Construct path relative to dataset directory
        filepath = os.path.join(dataset_dir, row['filepath'])
        if not os.path.exists(filepath):
            print(f"[WARNING] File not found: {filepath}")
            continue

        # NoStutteredWords = 1 means Fluent (label 0)
        # NoStutteredWords = 0 means Stutter (label 1)
        is_fluent = row['NoStutteredWords'] == 1
        label = 0 if is_fluent else 1

        # Load audio
        try:
            audio, sr = librosa.load(filepath, sr=16000)
            if audio is None or len(audio) < 16000 * 0.01: # Skip very short audio
                 continue
            audio = librosa.util.normalize(audio)
            
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
            
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu()
            all_features.append(embedding)
            all_labels.append(label)
        except Exception as e:
            print(f"[WARNING] Error processing {filepath}: {e}")

    if len(all_features) == 0:
        print("[ERROR] No features were extracted.")
        return

    print(f"[INFO] Saving {len(all_features)} embeddings to {cache_file}...")
    features_tensor = torch.stack(all_features)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long)

    torch.save({
        'features': features_tensor,
        'labels': labels_tensor
    }, cache_file)
    
    print(f"[SUCCESS] Cache saved! (Features shape: {features_tensor.shape})")

if __name__ == "__main__":
    precompute_uclass_embeddings()
