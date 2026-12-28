# Save the trained model's weights (state_dict)
torch.save(model.state_dict(), "mnist_cnn.pt")
print("Model saved to mnist_cnn.pt")

#load
model = ConvolutionalNetwork()
model.load_state_dict(torch.load("mnist_cnn.pt", weights_only=True))
model.eval()