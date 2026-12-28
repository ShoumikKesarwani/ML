import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
# %matplotlib inline  # Only needed in Jupyter/Colab

# Convert MNIST Image Files into a Tensor of 4-Dimensions (# of images, Height, Width, Color Channels)
transform = transforms.ToTensor()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "cnn_data")

# Train Data
train_data = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)

# Test Data
test_data = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)

print(train_data)
print(test_data)

# Create a small batch size for images (10)
train_loader = DataLoader(train_data, batch_size=10, shuffle=True)
test_loader = DataLoader(test_data, batch_size=10, shuffle=False)

# Define our CNN Model (describe convolutional layers and what they're doing - 2 convolutional layers)
conv1 = nn.Conv2d(1, 6, 3, 1) #(input, output, kernel size, filter size)
conv2 = nn.Conv2d(6, 16, 3, 1)

# Grab 1 MNIST record/image
for i, (X_train, y_train) in enumerate(train_data):
    break

print(X_train.shape)  # [1, 28, 28]

# Convert to 4D view: (batch, channel, height, width)
x = X_train.view(1, 1, 28, 28)

# Perform our first convolution
x = F.relu(conv1(x))  # Rectified Linear Unit for activation function
print(x.shape)  # [1, 6, 26, 26] (no padding drops 2 pixels)

# Pass through the pooling layer
x = F.max_pool2d(x, 2, 2)  # kernel of 2 and stride of 2
print(x.shape)  # [1, 6, 13, 13]

# Do our second convolutional layer
x = F.relu(conv2(x))
print(x.shape)  # [1, 16, 11, 11]

# Pooling layer
x = F.max_pool2d(x, 2, 2)
print(x.shape)  # [1, 16, 5, 5] (11/2 = 5.5, rounded down to 5) 

# Model Class
class ConvolutionalNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 3, 1)
        self.conv2 = nn.Conv2d(6, 16, 3, 1)
        # Fully Connected Layers
        self.fc1 = nn.Linear(5 * 5 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, X):
        X = F.relu(self.conv1(X))
        X = F.max_pool2d(X, 2, 2)  # 2x2 kernel and stride 2
        # Second Pass
        X = F.relu(self.conv2(X))
        X = F.max_pool2d(X, 2, 2)  # 2x2 kernel and stride 2

        # Re-View to flatten it out
        X = X.view(-1, 16 * 5 * 5)  # negative one so we can vary the batch size

        # Fully Connected Layers
        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        X = self.fc3(X)
        return F.log_softmax(X, dim=1)

# Create an Instance of our Model
torch.manual_seed(41)
model = ConvolutionalNetwork()
print(model)

# Loss Function Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)