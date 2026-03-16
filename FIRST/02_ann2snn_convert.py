# =============================================================================
# FILE: 02_ann2snn_convert.py
# PURPOSE: Convert the trained CNN (from 01_ann_baseline.py) into an SNN
#          using SpikingJelly's ANN2SNN pipeline.
#
# WHAT YOU LEARN HERE:
#   - How ANN→SNN conversion works (weight normalization + ReLU→LIF swap)
#   - Effect of timesteps T on accuracy (the core SNN tradeoff)
#   - How to measure Synaptic Operations (SynOps) — the energy proxy metric
#
# KEY CONCEPT:
#   In an SNN, neurons communicate via SPIKES (0 or 1 events).
#   Energy ∝ number of spike events (synaptic operations = SynOps).
#   Fewer SynOps = less energy = SNN advantage over CNN.
#
# RUN: python3 02_ann2snn_convert.py
# =============================================================================

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import os
import json
import numpy as np

# SpikingJelly imports
from spikingjelly.activation_based import ann2snn
from spikingjelly.activation_based import neuron, functional, monitor

# Import our ANN model definition
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from importlib import import_module
_baseline = import_module("01_ann_baseline")
MNIST_CNN = _baseline.MNIST_CNN

# Suppress info logs for cleaner output
import logging
logging.basicConfig(level=logging.WARNING)


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CONFIG = {
    "batch_size": 128,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "./data",
    "checkpoint_dir": "./checkpoints",
    "ann_model_path": "./checkpoints/ann_cnn_mnist.pth",
    
    # T = number of timesteps — KEY HYPERPARAMETER for SNNs
    # Higher T → more spike events → better accuracy but higher energy cost
    # We test multiple T values to show the tradeoff
    "timesteps_to_test": [4, 8, 16, 32, 64, 100],
    
    # How many batches to use for weight normalization calibration
    "calibration_batches": 10,
}

print(f"Using device: {CONFIG['device']}")


# ─────────────────────────────────────────────
# STEP 1: Understand ANN→SNN Conversion
# ─────────────────────────────────────────────
"""
HOW ANN→SNN CONVERSION WORKS (theoretical basis):

1. RATE CODING IDEA:
   In a regular ANN, ReLU(x) outputs a continuous value.
   In an SNN, a LIF neuron outputs a SPIKE RATE (spikes per timestep).
   
   The key insight: if a ReLU outputs 0.7 in the ANN,
   the corresponding LIF neuron should fire ~70% of the time over T timesteps.
   
   So: spike_rate ≈ ReLU_activation / normalization_factor

2. WEIGHT NORMALIZATION:
   We scale the weights so that the maximum activation in each layer
   maps to a firing rate of 1.0 (fires every timestep).
   
   max_weight_scale = max(|activations|) in that layer
   normalized_weight = weight / max_weight_scale

3. REPLACE RELU WITH LIF:
   After normalization, every ReLU is swapped with a LIF neuron.
   The LIF neuron integrates input current and fires when membrane potential
   exceeds threshold Vth = 1.0 (standard for ANN2SNN).

4. TIMESTEP TRADEOFF:
   More timesteps T → better approximation of the original ANN activations
   But: more timesteps = more spike events = more energy used
   This is the fundamental SNN design tradeoff.
"""


# ─────────────────────────────────────────────
# STEP 2: Load Data
# ─────────────────────────────────────────────
def get_dataloaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Calibration data: used to compute normalization factors
    calib_dataset = datasets.MNIST(
        root=CONFIG["data_dir"], train=True, download=True, transform=transform
    )
    # Test data: used to evaluate converted SNN
    test_dataset = datasets.MNIST(
        root=CONFIG["data_dir"], train=False, download=True, transform=transform
    )
    
    calib_loader = DataLoader(
        calib_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2
    )
    
    return calib_loader, test_loader


# ─────────────────────────────────────────────
# STEP 3: Synaptic Operations Counter
#
# SynOps = number of spike events × weight magnitude
# This is the standard energy proxy metric for SNNs
# On neuromorphic hardware (like Intel Loihi), each SynOp costs ~10 fJ
# ─────────────────────────────────────────────
class SynOpsCounter:
    """
    Counts synaptic operations during SNN inference.
    
    A synaptic operation happens when:
    - A neuron fires (outputs a spike = 1)
    - That spike travels through a weight connection to the next layer
    
    SynOps per sample = sum over all layers of (spikes × fan_out)
    """
    def __init__(self):
        self.total_synops = 0
        self.layer_synops = {}
        self.hooks = []
    
    def register_hooks(self, model):
        """Attach hooks to all spiking neuron layers."""
        for name, module in model.named_modules():
            if isinstance(module, neuron.IFNode):  # IF = Integrate-and-Fire (base of LIF)
                hook = module.register_forward_hook(
                    self._make_hook(name)
                )
                self.hooks.append(hook)
    
    def _make_hook(self, layer_name):
        def hook(module, input, output):
            # output is the spike tensor: shape (batch, channels, H, W) or (batch, features)
            # Count total spikes across all neurons in this layer
            spikes = output.float()
            n_spikes = spikes.sum().item()
            
            # For fully connected: SynOps = spikes × out_features
            # For conv: SynOps = spikes × kernel_size^2 × out_channels (approximate)
            # Simplified: just count total spike events
            self.layer_synops[layer_name] = self.layer_synops.get(layer_name, 0) + n_spikes
            self.total_synops += n_spikes
        return hook
    
    def reset(self):
        self.total_synops = 0
        self.layer_synops = {}
    
    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


# ─────────────────────────────────────────────
# STEP 4: Evaluate SNN at a given timestep T
# ─────────────────────────────────────────────
def evaluate_snn(snn_model, test_loader, T, device):
    """
    Evaluate the converted SNN model.
    
    For each input image:
    1. Run the SNN for T timesteps
    2. Accumulate output spikes over all timesteps
    3. The class with most spikes is the prediction
    4. Count total synaptic operations (energy proxy)
    """
    snn_model.eval()
    correct = 0
    total = 0
    total_synops = 0
    
    # Initialize SynOps counter
    counter = SynOpsCounter()
    counter.register_hooks(snn_model)
    
    start_time = time.time()
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            batch_size = data.size(0)
            
            # Reset neuron states between samples — CRITICAL for SNNs!
            # Neurons must start fresh for each new input
            functional.reset_net(snn_model)
            
            # Accumulate output votes over T timesteps
            # Each timestep processes the SAME input image
            output_accumulator = torch.zeros(batch_size, 10).to(device)
            
            for t in range(T):
                # Forward pass at this timestep
                # Input is repeated each timestep (rate coding)
                output = snn_model(data)
                output_accumulator += output  # accumulate spike votes
            
            # Predict: class with highest accumulated spike count
            pred = output_accumulator.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += batch_size
            total_synops += counter.total_synops
            counter.reset()
    
    inference_time = time.time() - start_time
    accuracy = 100. * correct / total
    avg_synops_per_sample = total_synops / total
    
    counter.remove_hooks()
    
    return accuracy, inference_time, avg_synops_per_sample


# ─────────────────────────────────────────────
# MAIN CONVERSION + EVALUATION
# ─────────────────────────────────────────────
def main():
    device = torch.device(CONFIG["device"])
    
    # Load calibration and test data
    print("\n--- Loading Data ---")
    calib_loader, test_loader = get_dataloaders()
    
    # Load the pre-trained ANN
    print("\n--- Loading Pre-trained ANN ---")
    ann_model = MNIST_CNN()
    ann_model.load_state_dict(
        torch.load(CONFIG["ann_model_path"], map_location=device)
    )
    ann_model.to(device)
    ann_model.eval()
    print(f"  Loaded: {CONFIG['ann_model_path']}")
    
    # ── ANN2SNN Conversion Pipeline ──
    # SpikingJelly handles:
    #   1. Parsing the ANN architecture
    #   2. Computing normalization factors from calibration data
    #   3. Replacing ReLU layers with LIF/IF neurons
    #   4. Returning the converted SNN model
    
    print("\n--- Converting ANN → SNN (SpikingJelly ANN2SNN) ---")
    print("  Step 1: Running calibration to compute weight normalization factors...")
    
    converter = ann2snn.Converter(mode='max', dataloader=calib_loader)
    # mode='max': normalize weights by max activation (most common approach)
    # mode='99.9%': normalize by 99.9th percentile (avoids outlier effects)
    
    snn_model = converter(ann_model)
    snn_model.to(device)
    
    print("  Step 2: ReLU layers replaced with IF (Integrate-and-Fire) neurons ✓")
    print("  Step 3: Weights normalized for spike-rate coding ✓")
    print(f"\n  Converted SNN model:")
    print(snn_model)
    
    # Save the converted SNN model
    torch.save(snn_model.state_dict(), 
               os.path.join(CONFIG["checkpoint_dir"], "snn_converted_mnist.pth"))
    
    # ── Evaluate at Multiple Timesteps ──
    print(f"\n--- Evaluating SNN at Different Timesteps ---")
    print(f"  Testing T = {CONFIG['timesteps_to_test']}")
    print(f"  (Higher T = more accurate but more energy)")
    print()
    
    all_results = []
    
    print(f"  {'T':>6} | {'Accuracy':>10} | {'Inference(s)':>14} | {'SynOps/sample':>15}")
    print(f"  {'-'*6}-+-{'-'*10}-+-{'-'*14}-+-{'-'*15}")
    
    for T in CONFIG["timesteps_to_test"]:
        acc, inf_time, synops = evaluate_snn(snn_model, test_loader, T, device)
        
        result = {
            "T": T,
            "accuracy": acc,
            "inference_time_sec": inf_time,
            "avg_synops_per_sample": synops,
            # Energy estimate assuming 10 fJ per SynOp on neuromorphic HW
            "estimated_energy_nJ": synops * 10e-9 * 1e9  # convert to nJ
        }
        all_results.append(result)
        
        print(f"  T={T:>4} | {acc:>9.2f}% | {inf_time:>13.3f}s | {synops:>15.1f}")
    
    # ── Load ANN baseline results for comparison ──
    print("\n--- Comparison: ANN vs SNN ---")
    try:
        with open("./checkpoints/ann_results.json") as f:
            ann_results = json.load(f)
        ann_acc = ann_results["best_test_accuracy"]
        ann_inf = ann_results["inference_time_sec"]
        print(f"\n  ANN (CNN) Baseline: {ann_acc:.2f}% accuracy, {ann_inf:.3f}s inference")
        print()
        for r in all_results:
            acc_diff = r["accuracy"] - ann_acc
            print(f"  SNN T={r['T']:>3}: {r['accuracy']:.2f}% "
                  f"({acc_diff:+.2f}% vs ANN) | "
                  f"SynOps: {r['avg_synops_per_sample']:.1f} | "
                  f"Energy est: {r['estimated_energy_nJ']:.4f} nJ/sample")
    except FileNotFoundError:
        print("  (ANN results not found — run 01_ann_baseline.py first)")
    
    # Save all SNN results
    results_path = "./checkpoints/snn_conversion_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"  ANN → SNN CONVERSION COMPLETE")
    print(f"{'='*60}")
    print(f"  Best SNN accuracy: {max(r['accuracy'] for r in all_results):.2f}%")
    print(f"  At T={max(all_results, key=lambda x: x['accuracy'])['T']} timesteps")
    print(f"  Results saved → {results_path}")
    print(f"\n  NEXT STEP: Run python3 03_snn_direct_training.py")
    print(f"  (Direct SNN training using STBP — usually gives better accuracy)")


if __name__ == "__main__":
    main()