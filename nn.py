import numpy as np
# this kind of sucks, because it uses SGD with batch size = 1, so it takes forever to train
class NN():
  def __init__(self, n_input: int, n_hidden: int, n_output: int):
    # kaiming initialization of weights since we're using ReLU
    self.W1 = 0.5*np.random.randn(n_hidden, n_input) * np.sqrt(2/n_input)
    self.b1 = np.zeros(n_hidden)
    self.W2 = 0.5*np.random.randn(n_output, n_hidden) * np.sqrt(2/n_hidden)
    self.b2 = np.zeros(n_output) 
  
  def activation(self, x: np.ndarray): # relu activation
    return np.maximum(0, x)
  
  def Dactivation(self, x: np.ndarray):
    return x > 0
  
  def softmax(self, x: np.ndarray):
    z = x - np.max(x)
    e = np.exp(z)
    return e/e.sum()
  
  def forward(self, x: np.ndarray):
    L1 = self.activation(self.W1 @ x + self.b1)
    L2 = self.softmax(self.W2 @ L1 + self.b2)
    return L2 # belief vector
  
  def backward(self, x: np.ndarray, label: np.ndarray):
    prediction = self.forward(x)
    z1 = self.W1 @ x + self.b1
    h = self.activation(z1)
    delta_2 = prediction - label
    delta_1 = (self.W2.T @ delta_2) * self.Dactivation(z1)
    dW2 = np.outer(delta_2, h)
    db2 = delta_2

    dW1 = np.outer(delta_1, x)
    db1 = delta_1

    return dW1, db1, dW2, db2

  def loss(self, x: np.ndarray, label: np.ndarray): # crossentropy loss
    p = self.forward(x)
    return -np.sum(label * np.log(p + 1e-12))

  def step(self, x: np.ndarray, label: np.ndarray, alpha=1e-6):
    dW1, db1, dW2, db2 = self.backward(x, label)
    self.W1 -= alpha * dW1
    self.b1 -= alpha * db1
    self.W2 -= alpha * dW2
    self.b2 -= alpha * db2