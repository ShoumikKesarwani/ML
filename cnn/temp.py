import os

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsoco_data", "data")

print("Path to dataset files:", path)
print("Exists:", os.path.isdir(path))
if os.path.isdir(path):
    print("Contents:", os.listdir(path))