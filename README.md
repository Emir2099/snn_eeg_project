# Spiking Neural Networks (SNN) for EEG Classification

This repository contains a complete pipeline for exploring Spiking Neural Networks (SNNs), starting from a proof-of-concept on the MNIST dataset and scaling up to complex, multi-subject Brain-Computer Interface (BCI) EEG signal classification.

The primary goal of this project is to demonstrate the conversion of Artificial Neural Networks (ANNs) to SNNs, train SNNs directly, and ultimately prove the computational efficiency of SNNs (via Synaptic Operations vs. MACs) on real-world EEG motor imagery tasks.

## 📂 Project Structure

The codebase is structured sequentially in the `FIRST/` directory. It is divided into two distinct phases:

### Phase 1: Proof of Concept (MNIST)
These scripts establish the mathematical baseline and validate the PyTorch and SpikingJelly setup using a simple visual dataset.
*   **`01_ann_baseline.py`**: Trains a standard CNN on MNIST. Saves the weights for later conversion. Must use SNN-friendly architecture choices (e.g., Average Pooling instead of Max Pooling).
*   **`02_ann2snn_convert.py`**: Loads the ANN weights from Step 1 and converts the model into an SNN using rate-coding.
*   **`03_snn_direct_training.py`**: Bypasses conversion entirely and strictly trains a Leaky Integrate-and-Fire (LIF) SNN directly using surrogate gradients.
*   **`04_compare_and_visualize.py`**: Evaluates and graphs the performance, inference time, and accuracy of the ANN, Converted SNN, and Directly Trained SNN on MNIST. 

### Phase 2: Core Application & Analysis (EEG)
These scripts represent the main research application applying SNNs to the **BCI Competition IV-2a Dataset** (9 subjects, 22 EEG channels, 4 motor imagery classes).
*   **`05_eeg_snn_pipeline.py`**: The central application. It loads `.gdf` EEG data using `mne`, preprocesses it (bandpass filtering, epoching), and trains several models (LSTM, baseline SNN, and SNN-EEGNet) across all 9 subjects.
*   **`06_measure_synops.py`**: The analytical script. It calculates the theoretical hardware efficiency of the models by measuring Multiply-Accumulate operations (MACs) for standard ANNs and Synaptic Operations (SynOps) for SNNs across various time-steps (T).
*   **`statistical_tests.py`**: Runs Wilcoxon signed-rank tests on the previously computed EEG accuracy results to determine statistical significance between the different models.

## 📊 Data Directory Structure
To run the EEG pipeline, ensure your BCI Competition data is placed properly:
```text
data/
  ├── eeg/
  │    ├── A01T.gdf ... A09T.gdf  (Training sets)
  │    ├── A01E.gdf ... A09E.gdf  (Evaluation sets)
  └── MNIST/                      (Auto-downloaded by script 01)
```

## 🚀 Getting Started

### Prerequisites
Make sure your environment has the following libraries installed. The recommended environment uses PyTorch along with `spikingjelly` for SNN simulation.

```bash
pip install torch torchvision
pip install spikingjelly
pip install mne
pip install thop          # Required for MAC profiling in Script 06
pip install scikit-learn pandas matplotlib scipy
```

*(Note: The code dynamically detects if `cuda` is available. If using CPU, things will run fine but slower).*

### How to Run

**If you want to validate the library setup and SNN logic:**
Simply run the scripts in order from `01` to `04`:
```bash
python FIRST/01_ann_baseline.py
python FIRST/02_ann2snn_convert.py
python FIRST/03_snn_direct_training.py
python FIRST/04_compare_and_visualize.py
```

**If you want to run the core EEG experiments:**
You can skip 01-04 and run directly:
```bash
python FIRST/05_eeg_snn_pipeline.py
python FIRST/06_measure_synops.py
python FIRST/statistical_tests.py
```

## 📈 Outputs & Checkpoints
*   **`checkpoints/`**: Contains all `.pth` model weights and `.json` logs of the accuracy and training metrics.
*   **`results/summary_table.csv`**: A structured aggregate of the tests if enabled in visualization.

---
*Note: Scripts `05` and `06` operate completely independently of `01-04`. The initial four scripts are prototyping stepping stones.*