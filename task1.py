import numpy as np
import matplotlib.pyplot as plt
import torch

#XOR DATA

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# ACTIVATION FUNCTIONS

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


print("Softmax:", softmax(np.array([2.0, 1.0, 0.1])))

# LOSS FUNCTIONS


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-9, 1 - 1e-9)
    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )


print("MSE:", mse(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))

print("Cross Entropy:", cross_entropy(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))

np.random.seed(42)

W1 = np.random.randn(2, 4) * np.sqrt(2 / 6)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1) * np.sqrt(2 / 5)
b2 = np.zeros((1, 1))

# PART 5: TRAINING FUNCTION

def train_network(learning_rate, epochs=5000):

    np.random.seed(42)

    w1 = np.random.randn(2, 4) * np.sqrt(2 / 6)
    bias1 = np.zeros((1, 4))

    w2 = np.random.randn(4, 1) * np.sqrt(2 / 5)
    bias2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        # Forward propagation
        z1 = np.dot(X, w1) + bias1
        a1 = relu(z1)

        z2 = np.dot(a1, w2) + bias2
        a2 = sigmoid(z2)

        # Binary Cross Entropy Loss
        loss = cross_entropy(y, a2)
        losses.append(loss)

        # Backpropagation
        dz2 = (a2 - y) / len(X)

        dw2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        dz1 = np.dot(dz2, w2.T) * (z1 > 0)

        dw1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient Descent
        w2 -= learning_rate * dw2
        bias2 -= learning_rate * db2

        w1 -= learning_rate * dw1
        bias1 -= learning_rate * db1

    # Final predictions
    z1 = np.dot(X, w1) + bias1
    a1 = relu(z1)

    z2 = np.dot(a1, w2) + bias2
    predictions = sigmoid(z2)

    return losses, predictions

#TRAIN MODEL

print("\nTraining XOR Neural Network...")

losses, predictions = train_network(0.5, 5000)

print("\nTraining Completed!")
print("\nXOR Predictions:")

print(np.round(predictions, 2))

#HAND CALCULATION

w = 1
x = 2
b = 0
t = 10

loss = (w * x + b - t) ** 2

gradient_w = 2 * (w * x + b - t) * x
gradient_b = 2 * (w * x + b - t)

print("\nHand Calculation:")
print("Loss:", loss)
print("Gradient W:", gradient_w)
print("Gradient B:", gradient_b)

# PYTORCH AUTOGRAD

w_torch = torch.tensor(1.0, requires_grad=True)
b_torch = torch.tensor(0.0, requires_grad=True)

x_torch = torch.tensor(2.0)
t_torch = torch.tensor(10.0)

torch_loss = (w_torch * x_torch + b_torch - t_torch) ** 2

torch_loss.backward()

print("\nPyTorch Autograd:")
print("W Gradient:", w_torch.grad.item())
print("B Gradient:", b_torch.grad.item())

# LEARNING RATE COMPARISON

loss_005, _ = train_network(0.5)
loss_001, _ = train_network(0.01)
loss_5, _ = train_network(5)

plt.figure(figsize=(9, 5))

plt.plot(loss_005, label="Learning Rate 0.5")
plt.plot(loss_001, label="Learning Rate 0.01")
plt.plot(loss_5, label="Learning Rate 5")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Learning Rate Comparison")

plt.legend()
plt.grid(True)
plt.show()

# REGULARISATION CONCEPTS

print("\nRegularisation Concepts:")

print("Dropout: Randomly disables neurons during training.")

print("BatchNorm: Normalizes layer inputs to stabilize training.")

print("Early Stopping: Stops training when validation performance stops improving.")

print("\nTASK 1 COMPLETED SUCCESSFULLY!")
