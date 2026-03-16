#!/bin/bash
# =============================================================================
# SNN MNIST + EEG Project - Environment Setup Script
# Usage: bash setup.sh
# =============================================================================

echo "============================================"
echo " SNN Research Project - Environment Setup"
echo "============================================"

# --- Step 1: Check Python and CUDA ---
echo ""
echo "[1/6] Checking Python version..."
python3 --version

echo "[1/6] Checking CUDA availability..."
python3 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

# --- Step 2: Upgrade pip ---
echo ""
echo "[2/6] Upgrading pip..."
python3 -m pip install --upgrade pip

# --- Step 3: Install core deep learning libraries ---
echo ""
echo "[3/6] Installing PyTorch (if not already installed)..."
# CUDA 12.4 (compatible with CUDA driver 12.7+)
python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# --- Step 4: Install SpikingJelly ---
echo ""
echo "[4/6] Installing SpikingJelly (SNN framework)..."
python3 -m pip install spikingjelly

# --- Step 5: Install supporting libraries ---
echo ""
echo "[5/6] Installing supporting libraries..."
python3 -m pip install matplotlib numpy pandas scikit-learn tqdm tensorboard seaborn

# --- Step 6: Verify installation ---
echo ""
echo "[6/6] Verifying SpikingJelly installation..."
python3 -c "
import spikingjelly
import torch
print('SpikingJelly version:', spikingjelly.__version__)
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('')
print('All imports successful! Ready to run experiments.')
"

echo ""
echo "============================================"
echo " Setup Complete!"
echo " Next: python3 01_ann_baseline.py"
echo "============================================"