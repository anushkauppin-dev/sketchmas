import json
import numpy as np

m = np.load("model.npz")
weights = {k: m[k].tolist() for k in ["W1", "b1", "W2", "b2"]}
with open("model.js", "w") as f:
    f.write("const MODEL = " + json.dumps(weights) + ";")
print("saved model.js, helpers:", len(weights["b1"]))
