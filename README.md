News Topic Classification using a Feedforward Neural Network 
This repository contains an end-to-end implementation of a topic classification system built from scratch using NumPy, without relying on deep learning frameworks such as PyTorch or TensorFlow.

The project focuses on classifying news articles from the AG News dataset into three categories: Politics, Sports, and Economy.
It includes:

A full text processing pipeline (tokenisation, stop-word removal, vocabulary construction)

Conversion of documents into index-based representations

A custom Feedforward Neural Network with:

One-hot index lookup + learnable embedding matrix

Mean-pooled document representation

ReLU hidden layer

Output softmax layer

Manual backpropagation using stochastic gradient descent

Dropout regularisation

Hyperparameter tuning for embedding size, dropout, and learning rate

Training/validation learning curves

Support for GloVe pre-trained word embeddings with frozen weights

Extension to multi-layer feedforward architectures

The project is structured as a Jupyter Notebook following the requirements of the COM6513 assignment specification. It is designed to be readable, reproducible, and suitable for both academic and real-world machine learning workflows.
