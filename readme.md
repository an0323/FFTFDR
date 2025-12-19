# FFTFDR: Fast Fourier Transform-based Frequency Decomposition and Reconstruction

**FFTFDR** is a robust framework for time series anomaly detection that leverages frequency domain analysis. By integrating **Fast Fourier Transform (FFT)** decomposition with **Diffusion Models** and **Attention Mechanisms**, this project offers a high-performance solution for detecting anomalies in multivariate time series data.

## 🚀 Key Features

*   **Frequency Domain Decomposition:** Utilizes FFT to separate time series into low, medium, and high-frequency components for granular analysis.
*   **Diffusion-based Reconstruction:** Employs a diffusion process to reconstruct data patterns, using reconstruction error as a robust anomaly indicator.
*   **Multi-Domain Attention:** A hybrid attention mechanism that captures dependencies in both time and frequency domains.
*   **Dynamic Decomposition:** Automatically separates time series into stable components and trend components.
*   **Adaptive Thresholding:** Implements the **SPOT (Streaming Peaks Over Threshold)** algorithm for automatic and dynamic anomaly threshold determination.

## 📂 Project Structure

```text
FFTFDR/
├── data/                    # Data handling
│   ├── dataset.py           # Dataset class definitions
│   └── preprocess.py        # Preprocessing and feature engineering
├── model/                   # Model architecture
│   ├── attention.py         # Attention mechanisms
│   ├── diffusion.py         # Diffusion model implementation
│   ├── fftdr.py             # Main model assembly
│   ├── frequency_decomposition.py  # FFT-based decomposition
│   └── ...                  # Embeddings, blocks, etc.
├── utils/                   # Utilities
│   ├── affiliation/         # Evaluation metrics
│   ├── spot.py              # SPOT threshold algorithm
│   └── ...                  # Early stopping, evaluation, seeding
├── exp/                     # Experiment management
│   └── exp.py               # Training and testing loops
├── main.py                  # Entry point
└── requirements.txt         # Dependencies
```

## 🧠 Core Algorithms

### 1. Frequency Decomposition
The model transforms input sequences into the frequency domain using FFT. Learnable masks isolate specific frequency components before an inverse FFT reconstructs the time-domain signal, allowing the model to focus on relevant signal characteristics.

### 2. Dynamic Decomposition
The framework dynamically splits data into:
*   **Stable Component:** Extracted via data and time encoders.
*   **Trend Component:** Learned via spectral trend analysis on the residual data.

### 3. Diffusion Reconstruction
*   **Forward Process:** Noise is added to the trend component: `noise_data = diffusion.q_sample(data, trend, t, noise)`.
*   **Reverse Process:** The network learns to denoise and reconstruct the original data.
*   **Scoring:** The reconstruction error serves as the anomaly score.

### 4. Anomaly Detection
*   **Thresholding:** The SPOT algorithm calculates adaptive thresholds based on the reconstruction error distribution.
*   **Evaluation:** Supports standard metrics (Precision, Recall, F1) and affiliation-based metrics for event-wise evaluation.

## ⚡ Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Data Preparation
The project supports standard datasets like **PSM** and **SWaT**. Ensure your data directory contains:
*   `*_train_data.npy` / `*_test_data.npy`
*   `*_test_label.npy`
*   `*_train_date.npy` / `*_test_date.npy`

### Training & Evaluation

**Basic Usage:**
```bash
python main.py --dataset PSM --data_dir ./dataset/
```

**Custom Configuration:**
```bash
python main.py \
    --dataset SWaT \
    --data_dir ./dataset/ \
    --window_size 64 \
    --model_dim 512 \
    --batch_size 8 \
    --epochs 8 \
    --lr 0.0001
```

### Key Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--dataset` | PSM | Target dataset name |
| `--window_size` | 64 | Sliding window size |
| `--model_dim` | 512 | Hidden dimension of the model |
| `--time_steps` | 1000 | Total diffusion steps |
| `--t` | 500 | Noise addition time step for reconstruction |
| `--q` | 0.01 | SPOT probability threshold |

## 📊 Visualization & Evaluation

Upon completion, the model generates:
1.  **Metric Reports:** Precision, Recall, F1-score, and Affiliation-based metrics.
2.  **Visual Plots:**
    *   Anomaly detection results vs. Ground Truth.
    *   Decomposition breakdown (Stable vs. Trend).
    *   Reconstruction comparison.

## 📄 License

This project is licensed under the MIT License.

---
**Contact:** For questions or suggestions, please open an Issue or submit a Pull Request.