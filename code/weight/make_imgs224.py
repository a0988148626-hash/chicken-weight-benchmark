"""Build imgs224.npy: all images resized to 224x224 RGB (uint8), same row order as labels.csv.
Usage (from the folder that contains data_hf/): python make_imgs224.py
Note: re-created for the leakage audit; the original resize call is not part of the archived scripts.
The audit compares 16x16 grayscale thumbnails and is insensitive to the exact resize method."""
import numpy as np, pandas as pd
from PIL import Image
df = pd.read_csv("data_hf/labels.csv")
A = np.zeros((len(df), 224, 224, 3), np.uint8)
for i, f in enumerate(df.image):
    A[i] = np.asarray(Image.open("data_hf/" + f).convert("RGB").resize((224, 224), Image.BILINEAR))
np.save("imgs224.npy", A); print(A.shape)
