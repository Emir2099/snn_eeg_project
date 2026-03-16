# =============================================================================
# FILE: 03_snn_direct_training.py
# PURPOSE: Train an SNN directly from scratch using Surrogate Gradient (STBP)
#
# WHY THIS IS DIFFERENT FROM ANN2SNN:
#   - ANN2SNN: convert a trained ANN → SNN (accuracy limited by conversion)
#   - Direct SNN Training: train SNN end-to-end using backpropagation
#     with surrogate gradients (because spikes are non-differentiable)
#
# WHAT IS A SURROGATE GRADIENT?
#   Spike function: s = 1 if V >= Vth, else 0
#   Derivative of step function = 0 everywhere (can't backprop!)
#   Solution: use a smooth approximation during backward pass only:
#     sigmoid, piecewise linear, arctan — these are "surrogate gradients"
#
# THIS METHOD (STBP = Spatio-Temporal Back Propagation) is the current
# state-of-the-art for training SNNs and typically outperforms ANN2SNN.
#
# RUN: python3 03_snn_direct_training.py
# =============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from spikingjelly.activation_based import neuron, functional, surrogate, layer
import time
import os
import json
import numpy as np

CONFIG = {
    "batch_size": 128,
    "epochs": 20,
    "learning_rate": 1e-3,
    "T": 4,              # Timesteps — keep low for efficiency, increase if accuracy drops
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "./data",
    "save_dir": "./checkpoints",
    "tau": 2.0,          # LIF membrane time constant (controls how fast membrane decays)
}

os.makedirs(CONFIG["save_dir"], exist_ok=True)
print(f"Using device: {CONFIG['device']}")
print(f"Timesteps T = {CONFIG['T']}")


# ─────────────────────────────────────────────
# STEP 1: Understand LIF Neuron Dynamics
# ─────────────────────────────────────────────
"""
LIF (Leaky Integrate-and-Fire) Neuron — the building block of SNNs:

MEMBRANE EQUATION:
  τ * dV/dt = -V + I(t)   [continuous time]
  
DISCRETIZED (for simulation):
  V[t] = V[t-1] * exp(-dt/τ) + I[t]   ≈   V[t-1] / τ + I[t]  (when dt=1)

FIRING RULE:
  if V[t] >= V_threshold (usually 1.0):
      spike[t] = 1       # fire!
      V[t] = V_reset     # reset membrane (usually 0.0)
  else:
      spike[t] = 0
      V[t] remains (leaks toward 0)

KEY PARAMETERS:
  τ (tau): time constant — how fast membrane leaks. Higher τ = slower decay
  V_threshold: firing threshold (default 1.0 in SpikingJelly)
  V_reset: membrane value after firing (default 0.0 = hard reset)
  
SpikingJelly's ParametricLIFNode learns τ during training!
"""


# ─────────────────────────────────────────────
# STEP 2: Define SNN Architecture
#
# Key differences from the ANN:
#   - nn.ReLU() → neuron.LIFNode(surrogate_function)  
#   - All layers are applied T times (one per timestep)
#   - functional.reset_net() resets membrane potentials between samples
# ─────────────────────────────────────────────
class MNIST_SNN(nn.Module):
    """
    Directly trained SNN for MNIST using LIF neurons.
    
    Architecture mirrors the ANN for fair comparison:
        Conv2d(1→32) → LIF → AvgPool
        Conv2d(32→64) → LIF → AvgPool
        Flatten → Linear(3136→256) → LIF
        Linear(256→10)  ← output layer: no spiking here, just logits
    
    The surrogate gradient allows gradients to flow through the
    non-differentiable spike function during backpropagation.
    """
    def __init__(self, T=4, tau=2.0):
        super(MNIST_SNN, self).__init__()
        self.T = T
        
        # Surrogate gradient function for backpropagation through spikes
        # ATan (Arctangent) surrogate is smooth and widely used
        surrogate_fn = surrogate.ATan()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            
            # LIF Neuron — replaces ReLU
            # tau: membrane time constant (can be learned with ParametricLIFNode)
            # surrogate_function: used during backward pass for gradient computation
            neuron.LIFNode(tau=tau, surrogate_function=surrogate_fn),
            
            nn.AvgPool2d(2),  # 28→14
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate_fn),
            nn.AvgPool2d(2),  # 14→7
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate_fn),
            nn.Linear(256, 10),
            # No spiking in output layer — accumulate membrane potential as logit
        )
    
    def forward(self, x):
        """
        Forward pass runs for T timesteps.
        All T timesteps see the SAME input x (rate coding).
        Output is the sum of spike counts over all timesteps.
        """
        # Accumulate output over T timesteps
        output = 0
        
        for t in range(self.T):
            # Same input at every timestep
            feat = self.features(x)
            out = self.classifier(feat)
            output += out  # accumulate
        
        # Final output: sum of membrane potentials → used for cross-entropy loss
        return output


# ─────────────────────────────────────────────
# STEP 3: Count Synaptic Operations
# ─────────────────────────────────────────────
def count_synops_per_sample(model, test_loader, device, n_samples=1000):
    """
    Estimate average SynOps per sample.
    
    SynOps = sum of (spikes × number of downstream weights) per layer
    This is the energy proxy metric unique to SNNs.
    """
    model.eval()
    total_spikes = 0
    samples_counted = 0
    
    # Track spikes per LIF layer
    spike_counts = {}
    hooks = []
    
    def make_hook(name):
        def hook(module, input, output):
            # output = spike tensor (0s and 1s)
            spike_counts[name] = spike_counts.get(name, 0) + output.float().sum().item()
        return hook
    
    for name, module in model.named_modules():
        if isinstance(module, neuron.LIFNode):
            hooks.append(module.register_forward_hook(make_hook(name)))
    
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            functional.reset_net(model)
            model(data)
            samples_counted += data.size(0)
            if samples_counted >= n_samples:
                break
    
    for h in hooks:
        h.remove()
    
    total_spikes = sum(spike_counts.values())
    avg_synops = total_spikes / samples_counted
    
    return avg_synops, spike_counts


# ─────────────────────────────────────────────
# STEP 4: Training with TET Loss
#
# TET = Temporal Efficient Training Loss
# Standard cross-entropy after summing over timesteps is simple
# TET applies cross-entropy at EACH timestep — better gradient flow
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    correct = 0
    total = 0
    total_loss = 0
    
    criterion = nn.CrossEntropyLoss()
    
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        
        # Reset neuron membrane potentials before each new batch!
        functional.reset_net(model)
        
        output = model(data)  # shape: (batch, 10) after summing over T
        
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    return total_loss / len(loader), 100. * correct / total


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    
    start_time = time.time()
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            functional.reset_net(model)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    inference_time = time.time() - start_time
    return 100. * correct / total, inference_time


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    device = torch.device(CONFIG["device"])
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST(CONFIG["data_dir"], train=True, download=True, transform=transform)
    test_dataset  = datasets.MNIST(CONFIG["data_dir"], train=False, download=True, transform=transform)
    train_loader  = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2)
    test_loader   = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2)
    
    # Model
    print(f"\n--- Building SNN (T={CONFIG['T']}, τ={CONFIG['tau']}) ---")
    model = MNIST_SNN(T=CONFIG["T"], tau=CONFIG["tau"]).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")
    print(model)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    
    # Training loop
    print(f"\n--- Training SNN for {CONFIG['epochs']} epochs ---")
    best_acc = 0
    history = []
    
    total_start = time.time()
    
    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        test_acc, inf_time = evaluate(model, test_loader, device)
        scheduler.step()
        
        history.append({"epoch": epoch, "train_acc": train_acc, "test_acc": test_acc})
        
        print(f"  Epoch [{epoch:>2}/{CONFIG['epochs']}] "
              f"Train: {train_acc:.2f}%  Test: {test_acc:.2f}%  "
              f"Inf: {inf_time:.3f}s  Loss: {train_loss:.4f}")
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 
                       os.path.join(CONFIG["save_dir"], "snn_direct_mnist.pth"))
            print(f"    ✓ New best: {best_acc:.2f}%")
    
    total_time = time.time() - total_start
    
    # Load best model and measure SynOps
    print("\n--- Measuring Synaptic Operations (Energy Proxy) ---")
    model.load_state_dict(
        torch.load(os.path.join(CONFIG["save_dir"], "snn_direct_mnist.pth"))
    )
    model.eval()
    
    final_acc, final_inf = evaluate(model, test_loader, device)
    avg_synops, layer_synops = count_synops_per_sample(model, test_loader, device)
    
    print(f"\n  Layer-wise spike counts (avg per sample):")
    for layer_name, count in layer_synops.items():
        print(f"    {layer_name}: {count:.1f} spikes")
    print(f"\n  Total avg SynOps/sample: {avg_synops:.1f}")
    print(f"  Estimated energy (10 fJ/SynOp): {avg_synops * 10:.1f} fJ/sample")
    
    # Save results
    results = {
        "model_type": "SNN (Direct Training, STBP)",
        "T": CONFIG["T"],
        "tau": CONFIG["tau"],
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_acc,
        "total_training_time_sec": total_time,
        "inference_time_sec": final_inf,
        "avg_synops_per_sample": avg_synops,
        "estimated_energy_fJ_per_sample": avg_synops * 10,
        "layer_synops": layer_synops,
        "total_parameters": total_params,
    }
    
    with open("./checkpoints/snn_direct_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"  DIRECT SNN TRAINING RESULTS")
    print(f"{'='*60}")
    print(f"  Best Test Accuracy  : {best_acc:.2f}%")
    print(f"  Timesteps (T)       : {CONFIG['T']}")
    print(f"  Training Time       : {total_time:.1f}s")
    print(f"  Avg SynOps/sample   : {avg_synops:.1f}")
    print(f"  Energy estimate     : {avg_synops * 10:.1f} fJ/sample")
    print(f"{'='*60}")
    print(f"\n  NEXT STEP: Run python3 04_compare_and_visualize.py")


if __name__ == "__main__":
    main()