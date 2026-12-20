# Welcome to my "Neural Network from Scratch" repo!
**My goal for this repo was to learn how a basic Multi-Layer Perceptron (MLP) works from first principles.** Many deep learning (DL) libraries, namely PyTorch and TensorFlow, abstract away much of the math involved in deep learning, and while this does streamline development for professionals already experienced in DL, it can make DL feel a little "magical" to beginners. \n\n
I trained both neural networks to classify numbers from the MNIST dataset.

I compared my from-scratch neural network (written in numpy) with a similar neural network written in PyTorch. Both networks had very similar accuracies and loss values during evaluation. Additionally, both networks took roughly 40-45 seconds to train on local hardware. With that being said, a major advantage of PyTorch is its ability to use the GPU to accelerate training, which NumPy lacks.

In the end, I gained a lot of intuition for how neural networks both predict and learn. Additionally, I gained an appreciation for DL frameworks such as PyTorch because of how quickly they allow developers to create, train, evaluate, and deploy models.

To see all results, navigate to `src/nn_scratch`. `minibatch_nn.ipynb` is the jupyter notebook for the numpy neural network and, trivially, `pytorch_nn.ipynb` is the jupyter notebook for the pytorch neural network.