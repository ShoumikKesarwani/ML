# ML

A collection of PyTorch machine learning experiments covering feedforward neural networks, convolutional neural networks (CNNs), a Tkinter training GUI, and a side-by-side comparison of underfitting, best fit, and overfitting.

## Contents

- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Datasets](#datasets)
- [Projects & Scripts](#projects--scripts)
  - [1. Iris Classification (Neural Network)](#1-iris-classification-neural-network)
  - [2. CuberBrain GUI](#2-cuberbrain-gui)
  - [3. MNIST Digit Classification (CNN)](#3-mnist-digit-classification-cnn)
  - [4. Underfitting vs. Best Fit vs. Overfitting](#4-underfitting-vs-best-fit-vs-overfitting)
  - [5. FSOCO Cone Classification (CNN)](#5-fsoco-cone-classification-cnn)
- [Saved Model Weights](#saved-model-weights)

## Repository Structure

```text
ML/
├── CNN.py                       # MNIST CNN architecture & setup
├── conv&poolinglayer.py         # Conv2d / MaxPool2d shape walkthrough on MNIST
├── importImages.py              # Downloads and prints MNIST train/test sets
├── trainCNN.py                  # Trains MNIST CNN (5 epochs) and saves mnist_cnn.pt
├── plotLossCNN.py               # Trains MNIST CNN and plots epoch loss & accuracy
├── inputImageCNN.py             # MNIST CNN training, plots, and single-image prediction
├── save&load.py                 # Minimal snippet for saving/loading state_dict
├── neural_network.py            # Iris MLP class definition (4 -> 8 -> 9 -> 3)
├── trainNN.py                   # Trains Iris MLP (1000 epochs) and plots loss
├── testNN.py                    # Trains & evaluates Iris MLP (4 -> 20 -> 20 -> 3)
├── gui.py                       # Tkinter GUI training CuberBrain to learn f(x) = x³
├── cones.py                     # RGB CNN trainer on cropped FSOCO cone boxes
├── temp.py                      # Verifies local fsoco_data/data path
├── cuber_brain.pth              # Saved CuberBrain weights
├── mnist_cnn.pt                 # Saved MNIST CNN weights
├── model_fitting/
│   ├── underfitting.py          # Tiny MLP (high bias) on MNIST
│   ├── bestfit.py               # Regularized CNN (balanced) on MNIST
│   ├── overfitting.py           # Large unregularized MLP (high variance) on MNIST
│   ├── plot_models.py           # Generates curves & comparison bar charts
│   ├── plot_loss.py             # Generates loss-only comparison chart
│   ├── show_plots.py            # Loads saved .pt models and shows plots (no retrain)
│   ├── *_model.pt               # Saved model checkpoints
│   └── *.png                    # Generated comparison plots
└── .gitignore                   # Excludes datasets and Python cache
```

## Setup

Install the required Python packages:

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib pillow
```

> `gui.py` also uses `tkinter`, which is bundled with standard Python installers on Windows (on some Linux distros install `python3-tk`).

## Datasets

Local datasets are excluded from Git via `.gitignore`:

| Folder | Dataset | How to get it |
| --- | --- | --- |
| `cnn_data/` | MNIST | Automatically downloaded when running `importImages.py`, `CNN.py`, `trainCNN.py`, or `plotLossCNN.py` (`download=True`). |
| `fsoco_data/` | FSOCO (YOLO format) | Place locally at `fsoco_data/data/` with `config.yaml`, `train/{images,labels}`, and `val/{images,labels}`. |
| *(remote URL)* | Iris | Loaded directly via `pandas.read_csv()` from GitHub Gist in `trainNN.py` and `testNN.py`. |

> Scripts inside `model_fitting/` use `download=False`, so run `python importImages.py` once first if `cnn_data/` does not exist yet.

## Projects & Scripts

### 1. Iris Classification (Neural Network)

Classifies Iris flowers (`Setosa`, `Versicolor`, `Virginica`) from 4 input features using `CrossEntropyLoss` and `Adam(lr=0.01)` with an 80/20 train-test split.

- `neural_network.py` — Defines the `Model` class (`4 → 8 → 9 → 3`, ReLU).
- `trainNN.py` — Trains for 1,000 epochs and plots training loss.
- `testNN.py` — Trains a wider network (`4 → 20 → 20 → 3`) for 100 epochs and prints per-sample predictions and accuracy on the test split.

```bash
python trainNN.py
python testNN.py
```

### 2. CuberBrain GUI

Interactive Tkinter app (`gui.py`) that trains a 4-hidden-layer MLP (`1 → 64 → 64 → 64 → 64 → 1`, ReLU) to approximate $f(x) = x^3$ for $x \in [-10, 10]$ (normalized) using `MSELoss` and `Adam(lr=0.005)` for 30,000 epochs, saves weights to `cuber_brain.pth`, and lets you enter numbers to compare predicted vs. actual cubes.

```bash
python gui.py
```

### 3. MNIST Digit Classification (CNN)

Builds and trains a 2-layer convolutional network (`Conv2d(1, 6, 3)` → `MaxPool` → `Conv2d(6, 16, 3)` → `MaxPool` → fully connected layers) with `Adam(lr=0.001)` and `CrossEntropyLoss`:

- `importImages.py` — Downloads and inspects the MNIST dataset.
- `conv&poolinglayer.py` — Prints tensor shapes after each convolution and pooling layer (`28×28 → 26×26 → 13×13 → 11×11 → 5×5`).
- `CNN.py` — Defines the `ConvolutionalNetwork` model and prints its architecture.
- `trainCNN.py` — Trains for 5 epochs (`fc2` size `90`) and saves `mnist_cnn.pt`.
- `plotLossCNN.py` — Trains for 5 epochs with `model.train()` / `model.eval()` and raw logits, plots epoch-averaged loss and accuracy, and evaluates on all 10,000 test images.
- `inputImageCNN.py` — Full flow including single-image inference on a test sample (`img_index = 4143`).
  *(Note: the file contains an early plotting/evaluation block at lines 17–47 copied before the training loop; run `plotLossCNN.py` for a clean end-to-end run.)*
- `save&load.py` — Reference snippet for saving/loading `state_dict` with `weights_only=True`.

```bash
python importImages.py
python trainCNN.py
python plotLossCNN.py
```

### 4. Underfitting vs. Best Fit vs. Overfitting

Located in `model_fitting/`, comparing three models on MNIST:

| Script | Model | Train Subset | Epochs | Optimizer | Purpose |
| --- | --- | --- | --- | --- | --- |
| `underfitting.py` | `UnderfitNet` (`784 → 4 → 10` MLP) | 5,000 | 3 | `SGD(lr=0.01)` | High bias (low train & test accuracy) |
| `bestfit.py` | `BestFitCNN` (2-conv CNN + `Dropout(0.3)`) | 10,000 | 8 | `Adam(lr=0.001, weight_decay=1e-4)` | Balanced fit (high accuracy, small gap) |
| `overfitting.py` | `OverfitNet` (`784 → 512 → 256 → 10` MLP) | 200 | 60 | `Adam(lr=0.005)` | High variance (~100% train, rising test loss) |

Plot and inspect results:

```bash
# View charts using the saved .pt checkpoints (no retraining)
python model_fitting/show_plots.py

# Retrain and regenerate plots
python model_fitting/plot_models.py
python model_fitting/plot_loss.py
```

#### Generated Plots

![Training vs Test Curves](model_fitting/model_fitting_curves.png)

![Loss Comparison](model_fitting/model_fitting_loss.png)

![Saved Model Comparison Summary](model_fitting/model_comparison_summary.png)

### 5. FSOCO Cone Classification (CNN)

- `temp.py` — Quick check to confirm `fsoco_data/data` exists and list its contents.
- `cones.py` — Reads class names from `config.yaml` (without requiring PyYAML), crops cone bounding boxes from YOLO labels via `FSOCOCropDataset`, resizes each crop to `64×64` RGB, trains a 2-conv CNN for 5 epochs (uses CUDA automatically when available), and saves `cones_cnn.pt`.

```bash
python temp.py
python cones.py
```

## Saved Model Weights

| File | Produced By |
| --- | --- |
| `cuber_brain.pth` | `gui.py` |
| `mnist_cnn.pt` | `trainCNN.py` |
| `model_fitting/underfitting_model.pt` | `model_fitting/underfitting.py` |
| `model_fitting/bestfit_model.pt` | `model_fitting/bestfit.py` |
| `model_fitting/overfitting_model.pt` | `model_fitting/overfitting.py` |
