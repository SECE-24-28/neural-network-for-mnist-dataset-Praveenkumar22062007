import random
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    return sigmoid(z) * (1 - sigmoid(z))


class Network:

    def __init__(self, sizes):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])]

    def feedforward(self, a):
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def SGD(self, training_data, epochs, mini_batch_size, eta, test_data=None):
        training_data = list(training_data)
        n = len(training_data)
        if test_data:
            test_data = list(test_data)

        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [
                training_data[k:k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)

            if test_data:
                print(f"Epoch {j}: {self.evaluate(test_data)} / {len(test_data)}")
            else:
                print(f"Epoch {j} complete")

    def update_mini_batch(self, mini_batch, eta):
        # Stack inputs as columns: shape (input_size, m)
        # Stack labels as columns: shape (output_size, m)
        X = np.hstack([x for x, y in mini_batch])
        Y = np.hstack([y for x, y in mini_batch])
        m = X.shape[1]

        nabla_b, nabla_w = self.backprop(X, Y)

        # Average gradients over the mini-batch and update
        self.weights = [w - (eta / m) * nw for w, nw in zip(self.weights, nabla_w)]
        self.biases  = [b - (eta / m) * nb for b, nb in zip(self.biases, nabla_b)]

    def backprop(self, X, Y):
        """
        Matrix-based backprop for a full mini-batch.

        X: shape (n_in, m)  — mini-batch inputs as columns
        Y: shape (n_out, m) — mini-batch labels as columns

        Returns (nabla_b, nabla_w): summed gradients over all m examples.
        nabla_b[l] shape: (n_{l+1}, 1)   — sum over batch, keepdims
        nabla_w[l] shape: (n_{l+1}, n_l) — sum over batch
        """
        # --- Forward pass: store all z and activation matrices ---
        activation = X
        activations = [X]   # list of activation matrices, one per layer
        zs = []             # list of z matrices

        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b   # b broadcasts over m columns
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)

        # --- Backward pass ---
        # Output layer error: delta shape (n_out, m)
        delta = (activations[-1] - Y) * sigmoid_prime(zs[-1])

        nabla_b = [None] * (self.num_layers - 1)
        nabla_w = [None] * (self.num_layers - 1)

        # Sum over batch dimension; keep shape (n, 1) for biases
        nabla_b[-1] = delta.sum(axis=1, keepdims=True)
        nabla_w[-1] = np.dot(delta, activations[-2].T)

        # Hidden layers
        for l in range(2, self.num_layers):
            delta = np.dot(self.weights[-l + 1].T, delta) * sigmoid_prime(zs[-l])
            nabla_b[-l] = delta.sum(axis=1, keepdims=True)
            nabla_w[-l] = np.dot(delta, activations[-l - 1].T)

        return nabla_b, nabla_w

    def evaluate(self, test_data):
        results = [(np.argmax(self.feedforward(x)), y) for x, y in test_data]
        return sum(int(pred == label) for pred, label in results)
