"""
Audio Preprocessing Module
- Load, resample, normalize audio
- Extract Wav2Vec 2.0 features for the classifier
"""

import librosa
import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

print("[INFO] Loading Wav2Vec 2.0 model for feature extraction...")
try:
    processor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
    wav2vec_model.eval()
except Exception as e:
    print(f"[ERROR] Failed to load Wav2Vec 2.0 model: {e}")
    processor = None
    wav2vec_model = None

def preprocess_audio(path, sr=16000):
    """Load and normalize an audio file."""
    audio, sr = librosa.load(path, sr=sr)
    audio = librosa.util.normalize(audio)
    return audio, sr


def extract_features(audio, sr=16000):
    """
    Extract a flattened feature vector from audio using Wav2Vec 2.0.
    Returns a 768-dimensional mean-pooled embedding.
    """
    # Guard against empty or very short audio
    if audio is None or len(audio) < sr * 0.01:
        return np.zeros(768, dtype=np.float32)

    if processor is None or wav2vec_model is None:
        raise RuntimeError("Wav2Vec 2.0 model is not loaded. Please check your internet connection and transformers installation.")

    # Process audio
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    
    with torch.no_grad():
        outputs = wav2vec_model(**inputs)
    
    # outputs.last_hidden_state shape: (1, seq_length, 768)
    # Mean pooling across the time dimension to get a fixed-size vector
    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    
    return embeddings.astype(np.float32)