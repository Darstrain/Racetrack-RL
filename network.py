import numpy as np
class Network:
    def __init__(self):
        self.input_size = 8
        self.hidden_size1 = 64
        self.hidden_size2 = 64
        self.output_size = 3

        self.W1 = np.random.randn(self.input_size, self.hidden_size1) * 0.01
        self.W2 = np.random.randn(self.hidden_size1, self.hidden_size2) * 0.01
        self.W3 = np.random.randn(self.hidden_size2, self.output_size) * 0.01

        self.B1 = np.zeros((1, self.hidden_size1))
        self.B2 = np.zeros((1, self.hidden_size2))
        self.B3 = np.zeros((1, self.output_size))

        self.learning_rate = 0.01

    def forward_propagation(self,X):
        self.X = X

        self.Z1 = X @ self.W1 + self.B1
        self.A1 = np.maximum(0, self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.B2
        self.A2 = np.maximum(0, self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.B3

        return self.Z3

    def back_propagation(self, targets, actions):
        batch_size = self.X.shape[0]

        # Gradient of loss with respect to output
        predictions = self.Z3
        dZ3 = np.zeros_like(predictions)
        rows = np.arange(batch_size)

        dZ3[rows, actions] = (
            2 * (predictions[rows, actions] - targets)
        ) / batch_size

        # Output layer gradients
        dW3 = self.A2.T @ dZ3
        dB3 = np.sum(dZ3, axis=0, keepdims=True)

        # Second hidden layer gradients
        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (self.Z2 > 0)

        dW2 = self.A1.T @ dZ2
        dB2 = np.sum(dZ2, axis=0, keepdims=True)

        # First hidden layer gradients
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)

        dW1 = self.X.T @ dZ1
        dB1 = np.sum(dZ1, axis=0, keepdims=True)

        # Update weights and biases
        self.W1 -= self.learning_rate * dW1
        self.B1 -= self.learning_rate * dB1

        self.W2 -= self.learning_rate * dW2
        self.B2 -= self.learning_rate * dB2

        self.W3 -= self.learning_rate * dW3
        self.B3 -= self.learning_rate * dB3

