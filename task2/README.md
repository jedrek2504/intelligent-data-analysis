# Task 2 - Chain rule and vectorization

**What the task is about:** implementing a single neuron (logistic regression, i.e. the simplest neural network) in pure *numpy* with fully vectorized operations (no per-sample loops) and using the chain rule to derive the gradients.

The network classifies 32x32 colour images as "bird" / "non-bird" (2000 training images, 3072 features each). Implemented in [Perceptron_vectorization.ipynb](Perceptron_vectorization.ipynb):

1. `sigmoid(u) = 1/(1+exp(-u))`
2. weight initialisation (`w` of shape `(1,n)`, scalar bias `b`)
3. forward pass `u = w·Xᵀ + b`, `ŷ = sigmoid(u)`
4. binary cross-entropy cost `-1/m Σ [y log ŷ + (1-y) log(1-ŷ)]`
5. gradient descent loop; by the chain rule `dL/du = ŷ - y`, so `dw = (ŷ - y)·X / m`, `db = mean(ŷ - y)`

Result: all `ex2_tests.py` checks pass, training accuracy 88.4 % after 12000 epochs (eta = 0.01).

Files: `ex2_tests.py` (provided checks), `test1-3.png` (sample images), `train_data.npz` (training set, not tracked in git because of its size - take it from the task zip).
