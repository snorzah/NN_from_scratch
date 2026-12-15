import numpy as np
import matplotlib.pyplot as plt
import torchvision
from nn import NN

if __name__ == "__main__":
    data_train = torchvision.datasets.MNIST('/home/hamzah/Documents/projects/NN_scratch', train=True)
    # data_test = torchvision.datasets.MNIST('/content/sample_data', train=False)

    X_train = data_train.data.numpy() / 255.0
    y_train = data_train.targets.numpy()
    img_size = X_train[0].shape[0] * X_train[0].shape[1]
    num_classes = np.unique(y_train).shape[0]
    model = NN(n_input=img_size, n_hidden = 400, n_output=num_classes)
    print(model.forward(X_train[0].flatten())) # initial guess

    # train the model
    loss_arr = []
    n_epochs = 20
    for _ in range(n_epochs):
        for i, example in enumerate(X_train):
            example = example.flatten()
            label = np.eye(num_classes)[y_train[i]]

            model.step(example, label, alpha=0.01)
            if (i % 5000 == 0):
                loss = model.loss(example, label)
                loss_arr.append(loss)
                print(loss)

    loss_arr_size = len(loss_arr)
    loss_arr = np.array(loss_arr)
    print(loss_arr)

    plt.plot(np.arange(0, loss_arr_size), loss_arr)