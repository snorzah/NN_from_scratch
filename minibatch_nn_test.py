import numpy as np
import torchvision
import matplotlib.pyplot as plt


class minibatch_NN:
    def __init__(self, n_input, n_hidden, n_output):
        self.W1 = (np.random.randn(n_hidden, n_input) * np.sqrt(2 / n_input)).astype(np.float32)
        self.b1 = np.zeros(n_hidden, dtype=np.float32)
        self.W2 = (np.random.randn(n_output, n_hidden) * np.sqrt(2 / n_hidden)).astype(np.float32)
        self.b2 = np.zeros(n_output, dtype=np.float32)

    def forward(self, X):                      # X: (B, n_input)
        Z1 = X @ self.W1.T + self.b1
        H = np.maximum(0, Z1)
        Z2 = H @ self.W2.T + self.b2
        Z2 -= Z2.max(axis=1, keepdims=True)
        E = np.exp(Z2)
        return Z1, H, E / E.sum(axis=1, keepdims=True)

    def loss(self, X, y):                      # y: integer labels, shape (B,)
        P = self.forward(X)[2]
        return -np.mean(np.log(P[np.arange(len(y)), y] + 1e-12))

    def step(self, X, y, lr):
        B = len(y)
        Z1, H, P = self.forward(X)

        D2 = P
        D2[np.arange(B), y] -= 1               # P - onehot(y), without building one-hot
        D2 /= B                                # mean loss over the batch
        D1 = (D2 @ self.W2) * (Z1 > 0)

        self.W2 -= lr * (D2.T @ H)
        self.b2 -= lr * D2.sum(axis=0)
        self.W1 -= lr * (D1.T @ X)
        self.b1 -= lr * D1.sum(axis=0)

data_train = torchvision.datasets.MNIST('/home/hamzah/Documents/projects/NN_scratch', train=True)
X_train = data_train.data.numpy() / 255.0
y_train = data_train.targets.numpy()
img_size = X_train[0].shape[0] * X_train[0].shape[1]
num_classes = np.unique(y_train).shape[0]
model = minibatch_NN(n_input=img_size, n_hidden = 400, n_output=num_classes)
# one-time prep: flatten everything and use float32 (about 2x faster than float64)
X_train = X_train.reshape(len(X_train), -1).astype(np.float32)
x = X_train[0].reshape(1, -1)
P = model.forward(x)[2][0]
print(P)
print(np.argmax(P), y_train[0])

# training loop
batch_size = 128
lr = 0.1
n = len(X_train)
loss_arr = []
for epoch in range(20):
    perm = np.random.permutation(n)            # reshuffle each epoch
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        model.step(X_train[idx], y_train[idx], lr)
    print(epoch, model.loss(X_train[:5000], y_train[:5000]))
    loss_arr.append(model.loss(X_train[:5000], y_train[:5000]))

x = X_train[0].reshape(1, -1)
P = model.forward(x)[2][0]
print(P)
print(np.argmax(P), y_train[0])