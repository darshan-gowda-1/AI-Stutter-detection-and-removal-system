# 🎙️ Stutter Remover AI: Neural Speech Disfluency Detection and Muting

<div align="center">
  <img src="docs/images/page_1_img_1.png" alt="IIIT Raichur Logo / Cover" width="150"/>
  <p><strong>Indian Institute of Information Technology Raichur</strong></p>
  
  [![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-orange.svg)](https://huggingface.co/facebook/wav2vec2-base)
  [![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
  [![ONNX](https://img.shields.io/badge/ONNX-005C99?logo=onnx&logoColor=white)](https://onnx.ai/)
</div>

---

**Stutter Remover AI** is an end-to-end, optimized, and locally deployable machine learning pipeline that automatically detects stuttering events (repetitions, prolongations, and silent blocks) in speech audio files and mutes them, producing clean, fluent audio outputs. 

By leveraging **Facebook's Wav2Vec 2.0** self-supervised speech representation model as a frozen feature extractor and training a custom lightweight classifier head (**FusionNet**), this system is designed to run efficiently on standard consumer CPUs, featuring aggressive post-training edge optimization (INT8 dynamic quantization and weight pruning).

---

## 📖 Table of Contents
1. [Project Overview](#-project-overview)
2. [Proposed Methodology & Workflow](#-proposed-methodology--workflow)
3. [Model Architecture](#-model-architecture)
4. [Edge Optimization & Memory Metrics](#-edge-optimization--memory-metrics)
5. [Installation & Setup](#%EF%B8%8F-installation--setup)
6. [How to Run the Code](#-how-to-run-the-code)
7. [Expected Outputs](#-expected-outputs)
8. [Contributions & Team](#-contributions--team)

---

## 🌟 Project Overview
Manual audio editing for stutter removal (using tools like Audacity) is highly tedious, while simple acoustic/energy-based rules fail to differentiate natural silence from stuttering blocks. 

This project solves this by using neural representations:
* **Deep Acoustic Embeddings:** Extracting contextual phonetics using Wav2Vec 2.0.
* **Intelligent Muting:** Replacing detected stutter intervals with zero-amplitude silence while maintaining natural-sounding transitions.
* **Edge Deployment Ready:** Dynamically quantizing the model to INT8 to reduce memory footprint by **over 73%** and achieve **3.81x model compression** (from 1.87 MB to 0.49 MB) for the classification head.
* **Interactive Dashboard:** An easy-to-use Streamlit web app for adjustments to detection sensitivity and sliding window size.

---

## 🔄 Proposed Methodology & Workflow

The system processes raw audio waveforms in a 4-stage pipeline:

```mermaid
graph TD
    A[Input WAV Audio] --> B[Stage 1: Preprocessing & 16kHz Resampling]
    B --> C[Stage 2: Sliding Window Chunking 0.3s]
    C --> D[Stage 3: Feature Extraction via Wav2Vec 2.0 Base]
    D --> E[Stage 4: Binary Classification FusionNet]
    E --> F{Stutter Detected? Prob > Threshold}
    F -- Yes --> G[Mute Chunk Zero Amplitude]
    F -- No --> H[Keep Original Chunk]
    G --> I[Combine Chunks & Save Cleaned WAV]
    H --> I
    I --> J[Streamlit Interface / CLI Log Output]
```

### Overall Pipeline Architecture
Below is the full system architecture diagram from the project report, illustrating how speech frames pass through the feature extractor to classification:

<div align="center">
  <img src="docs/images/page_5_img_1.png" alt="Overall Workflow Pipeline" width="750"/>
  <p><em>Figure 1: Overall workflow of the Stutter Remover AI pipeline.</em></p>
</div>

---

## 🧠 Model Architecture

We employ a two-stage classification strategy to minimize computing overhead:
1. **Feature Extraction:** Raw speech waveforms are passed through the pre-trained `facebook/wav2vec2-base` model. Mean pooling across the time dimension compresses frame-level outputs into a fixed-size **768-dimensional context embedding** representing each audio chunk. Wav2Vec 2.0 parameters are kept **frozen**.
2. **Classification (FusionNet):** A custom fully-connected neural network trained on the UCL Archive of Stuttered Speech (UCLASS) dataset. It consists of:
   * `Linear(768 → 512)` + `BatchNorm` + `ReLU` + `Dropout(0.3)`
   * `Linear(512 → 128)` + `BatchNorm` + `ReLU` + `Dropout(0.2)`
   * `Linear(128 → 32)` + `ReLU`
   * `Linear(32 → 2)` (Fluent vs. Stutter output logits)

Because Wav2Vec 2.0 is frozen, the deployed model requires training and storing only the ~65,000 parameters of the classifier head. This results in a distributable model size that is **1,452.71× smaller** than the full encoder, providing a **99.93% memory reduction** for deployment.

---

## ⚡ Edge Optimization & Memory Metrics

To make the classifier suitable for real-time running on edge devices (low-power microprocessors/CPUs), we applied structured post-training optimization:
* **INT8 Dynamic Quantization:** Replaces Float32 weights in Linear layers with 8-bit integers.
* **Weight Pruning:** L1 unstructured pruning to introduce 30% sparsity by zeroing out the smallest weight coefficients.
* **ONNX Export:** Compiles model formats for high-performance inference engines.

### Quantitative Metrics Comparison
The following table highlights the compression achieved on the FusionNet model:

| Model Variant | Theoretical Memory (KB) | Disk Size (KB) | Compression Ratio (vs. Original) | Memory Reduction (%) | Non-Zero Parameters |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Original (Float32)** | 1,827.24 KB | 1,827.24 KB | 1.00x | 0.00% | 467,778 (100%) |
| **Pruned (30% Sparsity)** | 1,827.24 KB | 1,827.24 KB | 1.00x | 0.00% | 327,446 (70%) |
| **Quantized (INT8)** | **456.81 KB** | **473.77 KB** | **3.86x** | **73.80%** | 467,778 (100%) |
| **Pruned + Quantized** | 456.81 KB | 473.77 KB | 3.86x | 73.80% | 327,446 (70%) |

---

## 🛠️ Installation & Setup

### Prerequisites
* Python 3.9 or higher installed.
* Standard audio recording utilities on your OS (Librosa depends on soundfile/audioread).

### Setup Steps
1. Clone this repository to your local workspace:
   ```bash
   git clone https://github.com/your-username/stutter-remover-ai.git
   cd stutter-remover-ai
   ```
2. Install all necessary dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run the Code

> [!NOTE]
> **Pre-trained Weights Included:** The production weights for both the baseline (`best_model.pth`) and the INT8 quantized model (`model_quantized.pth`) are pre-packaged in the `output/` folder. You can immediately run inference without retraining.

### 1. Launch the Streamlit Web Application (Recommended)
Launch the interactive web interface in your local browser:
```bash
streamlit run src/app_ai.py
```
* **Adjust settings:** Control the sensitivity threshold slider (default: `0.85`, lower values mute more aggressively) and chunk size (default: `0.3s`).
* **Clean audio:** Upload a `.wav` file, press the "Clean Audio with AI" button, and listen/inspect the output dashboard.

### 2. Run Stutter Removal via CLI (Command Line)
Perform sliding window inference on any audio track directly from the command line:
```bash
python src/main.py --mode inference --input sample.wav --output clean_output.wav --threshold 0.85 --window-size 0.3
```
This generates:
1. `clean_output.wav`: The processed audio file.
2. `clean_output_results.json`: A JSON report containing the timestamp ranges of all muted intervals and confidence scores.

### 3. Retrain Classifier from Scratch (Optional)
To retrain the model (automatically generates synthetic data if raw UCLASS datasets are missing):
```bash
python src/main.py --mode train --epochs 30
```
This runs the training pipeline, generates `output/training_curves.png`, and writes accuracy metrics to `output/test_results.json`.

### 4. Regenerate Compression & Optimization Metrics (Optional)
To rerun weight pruning, INT8 dynamic quantization, ONNX compilation, and print out memory tables:
```bash
python src/main.py --mode optimize
```

---

## 📊 Expected Outputs

### A. Streamlit Web App Interface
The Streamlit interface offers a clean dashboard showing the audio players, total muted count, and timestamp listings:

<div align="center">
  <img src="docs/images/page_6_img_1.png" alt="Streamlit Input settings" width="600"/>
  <p><em>Figure 2: Streamlit web interface and settings panel.</em></p>
</div>

<div align="center">
  <img src="docs/images/page_8_img_1.png" alt="Streamlit Output Audio Player" width="600"/>
  <p><em>Figure 3: Cleaned audio output display with total muted counts.</em></p>
</div>

<div align="center">
  <img src="docs/images/page_8_img_2.png" alt="Muted Timestamps Table" width="600"/>
  <p><em>Figure 4: Complete muted intervals list with model confidence scores.</em></p>
</div>

### B. Training Progress and Loss Curves
Retraining the model generates loss and accuracy histories saved in the output directory:

<div align="center">
  <img src="docs/images/training_curves.png" alt="Training Curves" width="600"/>
  <p><em>Figure 5: Loss and Accuracy curves for training and testing splits.</em></p>
</div>

### C. Optimization Terminal Log
Running `--mode optimize` outputs detailed memory savings reports and saves the compressed models:

<div align="center">
  <img src="docs/images/page_7_img_1.png" alt="Optimization Command Line Output" width="600"/>
  <p><em>Figure 6: Command Line interface outputs during edge optimization analysis.</em></p>
</div>

---

