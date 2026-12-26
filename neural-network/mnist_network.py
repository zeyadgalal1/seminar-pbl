"""Nielsen Ch. 1: a sigmoid network for MNIST, from scratch in NumPy.

Quadratic cost, mini-batch stochastic gradient descent, backpropagation.
Adapted to find and read raw MNIST IDX files anywhere in your workspace.
Usage: Run python mnist_network.py in your terminal.
"""
import json
import os
import time

import numpy as np


def load_data():
    """Finds and loads raw MNIST IDX files anywhere in the workspace."""
    def read_idx_images(filename):
        with open(filename, 'rb') as f:
            magic = int.from_bytes(f.read(4), 'big')
            if magic != 2051:
                raise ValueError(f"Invalid magic number {magic} for images in {filename}")
            num_images = int.from_bytes(f.read(4), 'big')
            rows = int.from_bytes(f.read(4), 'big')
            cols = int.from_bytes(f.read(4), 'big')
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data.reshape(num_images, rows * cols).astype(np.float32) / 255.0

    def read_idx_labels(filename):
        with open(filename, 'rb') as f:
            magic = int.from_bytes(f.read(4), 'big')
            if magic != 2049:
                raise ValueError(f"Invalid magic number {magic} for labels in {filename}")
            num_items = int.from_bytes(f.read(4), 'big')
            return np.frombuffer(f.read(), dtype=np.uint8)

    # Search current directory and all subdirectories for the required files
    target_names = {
        "train_img": ["train-images.idx3-ubyte", "train-images-idx3-ubyte"],
        "train_lbl": ["train-labels.idx1-ubyte", "train-labels-idx1-ubyte"],
        "test_img": ["t10k-images.idx3-ubyte", "t10k-images-idx3-ubyte"],
        "test_lbl": ["t10k-labels.idx1-ubyte", "t10k-labels-idx1-ubyte"],
    }

    found_paths = {}
    
    # Walk through workspace folder to locate files
    for root, dirs, files in os.walk("."):
        for file in files:
            for key, keywords in target_names.items():
                if file in keywords:
                    found_paths[key] = os.path.join(root, file)

    # Check if all four files were found
    missing = [k for k in target_names if k not in found_paths]
    if missing:
        print("Download the four MNIST IDX files and extract them into this project folder.")
        raise FileNotFoundError(f"Could not locate MNIST files {missing} in current directory.")

    print(f"Located MNIST files:")
    for k, v in found_paths.items():
        print(f"  - {k}: {v}")

    print("Loading data...")
    train_x = read_idx_images(found_paths["train_img"])
    train_y = read_idx_labels(found_paths["train_lbl"])
    test_x = read_idx_images(found_paths["test_img"])
    test_y = read_idx_labels(found_paths["test_lbl"])

    # Nielsen's network uses 50,000 images for training (leaving 10,000 for validation)
    train_set = (train_x[:50000], train_y[:50000])
    test_set = (test_x, test_y)
    print(f"Loaded {len(train_set[0])} training samples and {len(test_set[0])} test samples successfully!\n")
    return train_set, test_set


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def forward(weights, biases, x):
    """Return the activations of every layer (one image per row)."""
    activations = [x]
    for w, b in zip(weights, biases):
        activations.append(sigmoid(activations[-1] @ w + b))
    return activations


def accuracy(weights, biases, x, y):
    return 100.0 * np.mean(forward(weights, biases, x)[-1].argmax(axis=1) == y)


def train(hidden, eta, seed, train_set, test_set, epochs=30, batch=10):
    rng = np.random.default_rng(seed)
    sizes = [784, hidden, 10]
    weights = [rng.standard_normal((i, o)) for i, o in zip(sizes[:-1], sizes[1:])]
    biases = [rng.standard_normal(o) for o in sizes[1:]]
    x, y = train_set
    targets = np.eye(10, dtype=x.dtype)[y]
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            a = forward(weights, biases, x[idx])
            # Backpropagation for the quadratic cost
            delta = (a[-1] - targets[idx]) * a[-1] * (1 - a[-1])
            for layer in range(len(weights) - 1, -1, -1):
                grad_w = a[layer].T @ delta
                grad_b = delta.sum(axis=0)
                if layer > 0:  # use the old weights before updating them
                    delta = (delta @ weights[layer].T) * a[layer] * (1 - a[layer])
                weights[layer] -= eta / len(idx) * grad_w
                biases[layer] -= eta / len(idx) * grad_b
        history.append(round(float(accuracy(weights, biases, *test_set)), 2))
    return history


def average_darkness(train_set, test_set):
    """Baseline: pick the digit whose mean darkness is closest to the image's."""
    x, y = train_set
    dark = x.sum(axis=1)
    means = np.array([dark[y == d].mean() for d in range(10)])
    test_x, test_y = test_set
    guess = np.abs(test_x.sum(axis=1)[:, None] - means).argmin(axis=1)
    return 100.0 * np.mean(guess == test_y)


if __name__ == "__main__":
    train_set, test_set = load_data()
    results = {"average_darkness": round(float(average_darkness(train_set, test_set)), 2)}
    print("Average-darkness baseline:", results["average_darkness"])
    runs = [(30, 3.0, s) for s in (0, 1, 2)] + [(100, 3.0, s) for s in (0, 1, 2)]
    runs += [(100, 0.001, 0), (30, 100.0, 0)]
    for hidden, eta, seed in runs:
        t = time.time()
        h = train(hidden, eta, seed, train_set, test_set)
        results[f"hidden={hidden} eta={eta} seed={seed}"] = h
        print(f"hidden={hidden:3d} eta={eta:<6} seed={seed}  final={h[-1]:.2f}%  "
              f"best={max(h):.2f}%  ({time.time() - t:.0f}s)", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("\nSaved all training runs to mnist_results.json!")