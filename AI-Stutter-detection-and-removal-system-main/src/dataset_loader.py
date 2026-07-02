"""
Dataset Loader for Stutter Detection
- Loads audio files from a directory structure:
    dataset/
      fluent/  *.wav
      stutter/ *.wav
- Extracts features and returns PyTorch Dataset
- Also supports synthetic dataset generation for demo/testing
"""

import os
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from preprocess import extract_features
import pandas as pd


class StutterDataset(Dataset):
    """
    PyTorch Dataset for stutter detection.
    Can load from precomputed embeddings cache or from directory structure:
        root_dir/fluent/*.wav
        root_dir/stutter/*.wav
    """

    def __init__(self, root_dir, sr=16000, cache_file="dataset/embeddings_cache.pt"):
        self.sr = sr
        self.use_cache = os.path.exists(cache_file)
        
        if self.use_cache:
            print(f"[Dataset] Loading precomputed embeddings from {cache_file}...")
            cache = torch.load(cache_file, weights_only=True)
            self.features = cache['features']
            self.labels = cache['labels']
            num_fluent = (self.labels == 0).sum().item()
            num_stutter = (self.labels == 1).sum().item()
            print(f"[Dataset] Loaded {len(self.features)} cached samples "
                  f"({num_fluent} fluent, {num_stutter} stutter)")
        else:
            self.samples = []
            self.labels_list = []

            labels_csv_path = os.path.join(root_dir, "clips", "labels.csv")
            if os.path.exists(labels_csv_path):
                print(f"[Dataset] Loading raw paths from {labels_csv_path}...")
                df = pd.read_csv(labels_csv_path)
                for _, row in df.iterrows():
                    filepath = os.path.join(root_dir, row['filepath'])
                    if os.path.exists(filepath):
                        self.samples.append(filepath)
                        # NoStutteredWords=1 -> Fluent (0), else Stutter (1)
                        is_fluent = row['NoStutteredWords'] == 1
                        self.labels_list.append(0 if is_fluent else 1)
                
                print(f"[Dataset] Loaded {len(self.samples)} raw samples from CSV "
                      f"({self.labels_list.count(0)} fluent, {self.labels_list.count(1)} stutter)")
            else:
                class_dirs = {
                    'fluent': 0,
                    'stutter': 1,
                }

                for class_name, label in class_dirs.items():
                    class_path = os.path.join(root_dir, class_name)
                    if not os.path.isdir(class_path):
                        print(f"[WARNING] Directory not found: {class_path}")
                        continue

                    for fname in os.listdir(class_path):
                        if fname.lower().endswith('.wav'):
                            filepath = os.path.join(class_path, fname)
                            self.samples.append(filepath)
                            self.labels_list.append(label)

                print(f"[Dataset] Loaded {len(self.samples)} raw samples from dirs "
                      f"({self.labels_list.count(0)} fluent, {self.labels_list.count(1)} stutter)")

    def __len__(self):
        if self.use_cache:
            return len(self.features)
        return len(self.samples)

    def __getitem__(self, idx):
        if self.use_cache:
            return self.features[idx], self.labels[idx]
            
        audio, sr = librosa.load(self.samples[idx], sr=self.sr)
        features = extract_features(audio, sr)
        return (
            torch.from_numpy(features).float(),
            torch.tensor(self.labels_list[idx], dtype=torch.long),
        )


def generate_synthetic_dataset(output_dir, n_samples=200, sr=16000, duration=1.0):
    """
    Generate a synthetic dataset for demonstration / testing.
    Creates 'fluent' and 'stutter' audio samples.
    - Fluent: smooth sine wave speech-like signals
    - Stutter: repeated short segments to simulate repetition stuttering
    """
    os.makedirs(os.path.join(output_dir, 'fluent'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'stutter'), exist_ok=True)

    import soundfile as sf

    for i in range(n_samples):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)

        # --- Fluent sample: smooth varying frequency sine ---
        freq = np.random.uniform(200, 600)
        phase = np.random.uniform(0, 2 * np.pi)
        fluent_audio = 0.5 * np.sin(2 * np.pi * freq * t + phase)
        # Add slight frequency modulation for natural variation
        fluent_audio += 0.1 * np.sin(2 * np.pi * (freq * 1.5) * t)
        # Add noise
        fluent_audio += np.random.normal(0, 0.02, len(t))
        fluent_audio = librosa.util.normalize(fluent_audio)
        sf.write(os.path.join(output_dir, 'fluent', f'fluent_{i:04d}.wav'),
                 fluent_audio, sr)

        # --- Stutter sample: repeated segments ---
        freq = np.random.uniform(200, 600)
        segment_len = int(sr * 0.05)  # 50ms segment
        segment = 0.5 * np.sin(2 * np.pi * freq * t[:segment_len])
        # Repeat the segment multiple times (stutter pattern)
        n_repeats = np.random.randint(3, 8)
        stutter_audio = np.tile(segment, n_repeats)
        # Pad or truncate to full duration
        if len(stutter_audio) < len(t):
            stutter_audio = np.pad(stutter_audio, (0, len(t) - len(stutter_audio)))
        else:
            stutter_audio = stutter_audio[:len(t)]
        stutter_audio += np.random.normal(0, 0.03, len(t))
        stutter_audio = librosa.util.normalize(stutter_audio)
        sf.write(os.path.join(output_dir, 'stutter', f'stutter_{i:04d}.wav'),
                 stutter_audio, sr)

    print(f"[Synthetic] Generated {n_samples} fluent + {n_samples} stutter samples in {output_dir}")


def get_data_loaders(root_dir, batch_size=32, train_ratio=0.8):
    """
    Create train and test DataLoaders from the dataset directory.
    """
    dataset = StutterDataset(root_dir)

    if len(dataset) == 0:
        raise ValueError(f"No samples found in {root_dir}. "
                         "Expected subdirs: fluent/ and stutter/")

    train_size = int(len(dataset) * train_ratio)
    test_size = len(dataset) - train_size

    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    print(f"[DataLoader] Train: {train_size}, Test: {test_size}")
    return train_loader, test_loader