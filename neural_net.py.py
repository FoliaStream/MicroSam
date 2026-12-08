# Neural network 
import numpy as np

# Data
X = np.array([[1,0], [1,1], [0,1], [1,0], [0,0]])
y = np.array([[1], [0], [1], [1], [0]])

# Network: 2 inputs, 2 hidden, 1 output
rng = np.random.default_rng(1)  # random numbers
W1 = rng.normal(size=(2,2))     # hidden weights
W2 = rng.normal(size=(2,1))     # output weights
b1 = np.zeros(2)                # hidden bias
b2 = np.zeros(1)                # output bias

# Activation functions
def relu(z):
    return np.maximum(0,z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Training 
lr = 1.0 # training rate
print("step loss")
for step in range(1, 1501):
        

    # Forward pass (@ - matrix application)
    h = relu(X @ W1 + b1)           # hidden layer
    y_hat = sigmoid(h @ W2 + b2)    # prediction

    # Loss
    loss = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    # Backward pass: gradient 
    d2 = (y_hat - y) / 4
    d1 = (d2 @ W2.T) * (h > 0)

    # Update: step downhill
    W2 -= lr * h.T @ d2
    b2 -= lr * d2.sum(axis=0)
    W1 -= lr * X.T @ d1
    b1 -= lr * d1.sum(axis=0)

    if step == 1 or step % 150 == 0:
        print(f"{step:4d}   {loss:.3f}")

print(f"\n{y_hat.round(2)}") #result



### Inference ###

# new = np.array([[0,0.01]])
# h = relu(new @ W1 + b1)

# print(f"Test {new}: {sigmoid(h @ W2 + b2)}")

for p in [[0, 0.99], [1, 0.01], [0.5, 0.5], [2, 0], [5, 5]]:
    new = np.array([p])
    h = relu(new @ W1 + b1)
    print(p, sigmoid(h @ W2 + b2))