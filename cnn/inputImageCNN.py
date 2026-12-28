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

# 1. Graph the loss at each epoch
# (If you already used .item() in your training loop, this line is safe to keep or skip)
train_losses = [tl.item() if torch.is_tensor(tl) else tl for tl in train_losses]
test_losses = [tl.item() if torch.is_tensor(tl) else tl for tl in test_losses]

plt.plot(train_losses, label="Training Loss")
plt.plot(test_losses, label="Validation Loss")
plt.title("Loss at Epoch")
plt.legend()
plt.show()

# 2. Graph the accuracy at the end of each epoch
plt.plot([t / 600 for t in train_correct], label="Training Accuracy")
plt.plot([t / 100 for t in test_correct], label="Validation Accuracy")
plt.title("Accuracy at the end of each Epoch")
plt.legend()
plt.show()

# 3. Check how correct the model is on all 10,000 test images
test_load_everything = DataLoader(test_data, batch_size=10000, shuffle=False)

with torch.no_grad():
    correct = 0
    for X_test, y_test in test_load_everything:
        y_val = model(X_test)
        predicted = torch.max(y_val, 1)[1]
        correct += (predicted == y_test).sum()

# Print total correct and percentage
print(f'Correct: {correct.item()} / {len(test_data)}')
print(f'Accuracy: {correct.item() / len(test_data) * 100:.2f}%')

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

import time
start_time = time.time()

# Create Variables To Track Things
epochs = 5
train_losses = []
test_losses = []
train_correct = []
test_correct = []

# For Loop of Epochs
for i in range(epochs):
    trn_corr = 0
    tst_corr = 0

    # Train
    for b, (X_train, y_train) in enumerate(train_loader):
        b += 1  # start our batches at 1
        y_pred = model(X_train)  # get predicted values from the training set (2D, not flattened)
        loss = criterion(y_pred, y_train)  # how off are we? Compare predictions to correct answers

        predicted = torch.max(y_pred.data, 1)[1]  # add up the number of correct predictions
        batch_corr = (predicted == y_train).sum()  # how many we got correct from this batch
        trn_corr += batch_corr  # keep track as we go along in training

        # Update our parameters
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Print out some results
        if b % 600 == 0:
            print(f'Epoch: {i}  Batch: {b}  Loss: {loss.item()}')

    train_losses.append(loss.item())
    train_correct.append(trn_corr.item())

    # Test
    with torch.no_grad():  # no gradient so we don't update weights/biases with test data
        for b, (X_test, y_test) in enumerate(test_loader):
            y_val = model(X_test)
            predicted = torch.max(y_val.data, 1)[1]  # adding up correct predictions
            tst_corr += (predicted == y_test).sum()  # T=1, F=0 and sum away

    loss = criterion(y_val, y_test)
    test_losses.append(loss.item())
    test_correct.append(tst_corr.item())

current_time = time.time()
total = current_time - start_time
print(f'Training Took: {total/60} minutes!')

# 1. Graph the loss at each epoch
# (If you already used .item() in your training loop, this line is safe to keep or skip)
train_losses = [tl.item() if torch.is_tensor(tl) else tl for tl in train_losses]
test_losses = [tl.item() if torch.is_tensor(tl) else tl for tl in test_losses]

plt.plot(train_losses, label="Training Loss")
plt.plot(test_losses, label="Validation Loss")
plt.title("Loss at Epoch")
plt.legend()
plt.show()

# 2. Graph the accuracy at the end of each epoch
plt.plot([t / 600 for t in train_correct], label="Training Accuracy")
plt.plot([t / 100 for t in test_correct], label="Validation Accuracy")
plt.title("Accuracy at the end of each Epoch")
plt.legend()
plt.show()

# 3. Check how correct the model is on all 10,000 test images
test_load_everything = DataLoader(test_data, batch_size=10000, shuffle=False)

with torch.no_grad():
    correct = 0
    for X_test, y_test in test_load_everything:
        y_val = model(X_test)
        predicted = torch.max(y_val, 1)[1]
        correct += (predicted == y_test).sum()

# Print total correct and percentage
print(f'Correct: {correct.item()} / {len(test_data)}')
print(f'Accuracy: {correct.item() / len(test_data) * 100:.2f}%')

# 1. Grab an image from test_data (index 4143 is a '9', 1978 is a '4')
img_index = 4143

# Grab just the image tensor without the label
image = test_data[img_index][0]

# Reshape to 28x28 and display the image
plt.imshow(image.reshape(28, 28))
plt.title(f"True Label: {test_data[img_index][1]}")
plt.show()

# 2. Pass the image through the model
model.eval()
with torch.no_grad():
    # view(1, 1, 28, 28) -> batch size 1, 1 color channel, 28x28 image
    new_prediction = model(image.view(1, 1, 28, 28))

# 3. Check the prediction probabilities and get the highest one
print("Raw log-probabilities:", new_prediction)
print("Predicted Digit:", new_prediction.argmax().item())