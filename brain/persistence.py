"""
Brain Persistence - Save and load brain state across sessions.

Stores synapse weights, neuromodulators, development stage, working memory,
hippocampus memories, and step count so the brain remembers everything.
"""

import os
import json
import time
import numpy as np
from scipy import sparse


SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "brain_state")


def ensure_save_dir():
    os.makedirs(SAVE_DIR, exist_ok=True)


def save_brain(brain, path=None):
    """Save complete brain state to disk."""
    if path is None:
        path = SAVE_DIR
    ensure_save_dir()

    state = {
        "step_count": brain.step_count,
        "total_neurons": brain.total_neurons,
        "development_stage": brain.development_stage,
        "neuromodulators": brain.neuromodulators,
        "saved_at": time.time(),
        "uptime": time.time() - brain.start_time,
    }

    # Save metadata
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(state, f, indent=2)

    # Save synapse weights (sparse matrices)
    syn_dir = os.path.join(path, "synapses")
    os.makedirs(syn_dir, exist_ok=True)
    for (src, dst), syn in brain.connections.items():
        if syn.nnz > 0:
            fname = f"{src}__{dst}.npz"
            sparse.save_npz(os.path.join(syn_dir, fname), syn.weights)
            # Save traces
            np.savez_compressed(
                os.path.join(syn_dir, f"{src}__{dst}_traces.npz"),
                pre_trace=syn.pre_trace,
                post_trace=syn.post_trace,
                modulation=np.array([syn.modulation]),
            )

    # Save region-specific state
    reg_dir = os.path.join(path, "regions")
    os.makedirs(reg_dir, exist_ok=True)

    for name, region in brain.regions.items():
        reg_state = {}

        # Save neuron state
        reg_state["v"] = region.neurons.v.tolist()
        reg_state["u"] = region.neurons.u.tolist()

        # Region-specific data
        if name == "hippocampus" and hasattr(region, "memory_buffer"):
            memories = [m.tolist() for m in region.memory_buffer[-100:]]  # Last 100
            reg_state["memory_buffer"] = memories

        if name == "prefrontal" and hasattr(region, "working_memory"):
            reg_state["working_memory"] = region.working_memory.tolist()

        if name == "predictive" and hasattr(region, "prediction"):
            reg_state["prediction"] = region.prediction.tolist()

        if name == "association" and hasattr(region, "binding_strength"):
            reg_state["binding_strength"] = region.binding_strength.tolist()

        if name == "brainstem":
            reg_state["energy"] = float(region.energy)
            reg_state["arousal"] = float(region.arousal)

        with open(os.path.join(reg_dir, f"{name}.json"), "w") as f:
            json.dump(reg_state, f)

    print(f"[PERSIST] Brain saved ({brain.step_count} steps, {len(brain.connections)} connections)")
    return True


def load_brain(brain, path=None):
    """Load brain state from disk. Returns True if successful."""
    if path is None:
        path = SAVE_DIR

    meta_path = os.path.join(path, "meta.json")
    if not os.path.exists(meta_path):
        print("[PERSIST] No saved state found")
        return False

    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)

        # Verify compatibility
        if meta["total_neurons"] != brain.total_neurons:
            print(f"[PERSIST] Neuron count mismatch: saved={meta['total_neurons']}, current={brain.total_neurons}")
            return False

        # Restore metadata
        brain.step_count = meta["step_count"]
        brain.development_stage = meta["development_stage"]
        brain.neuromodulators = meta["neuromodulators"]

        # Restore synapse weights
        syn_dir = os.path.join(path, "synapses")
        if os.path.exists(syn_dir):
            for (src, dst), syn in brain.connections.items():
                fname = os.path.join(syn_dir, f"{src}__{dst}.npz")
                if os.path.exists(fname) and syn.nnz > 0:
                    loaded = sparse.load_npz(fname)
                    if loaded.shape == syn.weights.shape:
                        syn.weights = loaded
                    traces_path = os.path.join(syn_dir, f"{src}__{dst}_traces.npz")
                    if os.path.exists(traces_path):
                        traces = np.load(traces_path)
                        syn.pre_trace = traces["pre_trace"]
                        syn.post_trace = traces["post_trace"]
                        syn.modulation = float(traces["modulation"][0])

        # Restore region state
        reg_dir = os.path.join(path, "regions")
        if os.path.exists(reg_dir):
            for name, region in brain.regions.items():
                reg_path = os.path.join(reg_dir, f"{name}.json")
                if not os.path.exists(reg_path):
                    continue
                with open(reg_path, "r") as f:
                    reg_state = json.load(f)

                # Restore neuron state
                if "v" in reg_state:
                    v = np.array(reg_state["v"], dtype=np.float64)
                    if len(v) == region.n_neurons:
                        region.neurons.v = v
                if "u" in reg_state:
                    u = np.array(reg_state["u"], dtype=np.float64)
                    if len(u) == region.n_neurons:
                        region.neurons.u = u

                # Region-specific
                if name == "hippocampus" and "memory_buffer" in reg_state:
                    region.memory_buffer = [
                        np.array(m, dtype=bool) for m in reg_state["memory_buffer"]
                    ]

                if name == "prefrontal" and "working_memory" in reg_state:
                    wm = np.array(reg_state["working_memory"], dtype=np.float32)
                    if len(wm) == region.n_neurons:
                        region.working_memory = wm

                if name == "predictive" and "prediction" in reg_state:
                    pred = np.array(reg_state["prediction"], dtype=np.float32)
                    if len(pred) == region.n_neurons:
                        region.prediction = pred

                if name == "association" and "binding_strength" in reg_state:
                    bs = np.array(reg_state["binding_strength"], dtype=np.float64)
                    if len(bs) == region.n_neurons:
                        region.binding_strength = bs

                if name == "brainstem":
                    if "energy" in reg_state:
                        region.energy = reg_state["energy"]
                    if "arousal" in reg_state:
                        region.arousal = reg_state["arousal"]

        print(f"[PERSIST] Brain loaded (step {brain.step_count}, stage {brain.development_stage})")
        return True

    except Exception as e:
        print(f"[PERSIST] Load error: {e}")
        return False


def get_save_info(path=None):
    """Get info about saved brain state without loading it."""
    if path is None:
        path = SAVE_DIR
    meta_path = os.path.join(path, "meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r") as f:
        return json.load(f)
