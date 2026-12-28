import os
import urllib.request
import numpy as np

base = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"

def load(name, n):
    path = f"{name}.npy"
    if not os.path.exists(path):
        print("Downloading", name)
        urllib.request.urlretrieve(base + path, path)
    return np.load(path)[:n].astype(np.float32) / 255

# six real classes, plus "other" so the net can say "none of these"
data = [load(n, 5000) for n in ["star", "snowman", "candle", "sock", "circle", "snowflake"]]
other = np.concatenate([load(n, 1250) for n in ["cat", "square", "house", "fish"]])
data.append(np.random.default_rng(1).permutation(other))   # mix them up

X = np.concatenate([d[:4000] for d in data])
y = np.repeat(np.arange(7), 4000)
X_test = np.concatenate([d[4000:] for d in data])
y_test = np.repeat(np.arange(7), 1000)

rng = np.random.default_rng(0)
W1 = rng.normal(0, 0.05, (784, 128)); b1 = np.zeros(128)  # pixels -> 128 helpers
W2 = rng.normal(0, 0.05, (128, 7));   b2 = np.zeros(7)   # helpers -> 7 classes
lr = 0.1
print("helpers:", W1.shape[1])

for epoch in range(20):
    order = rng.permutation(len(X))
    for start in range(0, len(X), 100):
        idx = order[start:start + 100]
        x = X[idx]

        h = np.maximum(0, x @ W1 + b1)
        s = h @ W2 + b2
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)

        err = (p - np.eye(7)[y[idx]]) / len(idx)
        err_h = (err @ W2.T) * (h > 0)          # backpropagation

        W2 -= lr * h.T @ err;   b2 -= lr * err.sum(axis=0)
        W1 -= lr * x.T @ err_h; b1 -= lr * err_h.sum(axis=0)

    h_test = np.maximum(0, X_test @ W1 + b1)
    acc = ((h_test @ W2 + b2).argmax(axis=1) == y_test).mean()
    print("epoch", epoch + 1, "accuracy", round(acc, 3))

np.savez("model.npz", W1=W1, b1=b1, W2=W2, b2=b2)
