# Week 1: a neural network for MNIST

A sigmoid network written from scratch in NumPy: quadratic cost, backpropagation,
mini-batch SGD (batch size 10, 30 epochs, 50,000 training and 10,000 test images).

## Run
Download the four MNIST IDX files (train and t10k images and labels), extract them
into the repository root, then run from the root:

```powershell
python neural-network/mnist_network.py
```

## Results (test accuracy after 30 epochs)

| Hidden neurons | Learning rate | Seeds | Accuracy (%) |
|---|---|---|---|
| 30 | 3.0 | 0, 1, 2 | 94.79, 86.25, 94.84 |
| 100 | 3.0 | 0, 1, 2 | 87.04, 96.43, 76.15 |
| 100 | 0.001 | 0 | 23.71 |
| 30 | 100 | 0 | 10.35 |

Average-darkness baseline: 22.25%. Per-epoch values are in `mnist_results.json`.
Some random starting points stall well below the others.
