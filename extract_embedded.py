import os
import pickle
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models

# -----------------------------
# Configuration
# -----------------------------
CSV_PATH = "styles.csv"
IMAGE_DIR = "images"
OUTPUT_FILE = "image_embeddings.pkl"

# Start with a manageable subset
MAX_ITEMS = 2000

# Optional: restrict to visually meaningful classes
SELECTED_ARTICLE_TYPES = ["Shirts", "Tshirts", "Sandals", "Heels", "Handbags"]

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# Load and filter metadata
# -----------------------------
df = pd.read_csv(CSV_PATH, on_bad_lines="skip")
df = df[["id", "articleType", "productDisplayName"]].dropna()
df["id"] = df["id"].astype(str)

df = df[df["articleType"].isin(SELECTED_ARTICLE_TYPES)].copy()

# Keep only rows whose image exists
df["image_path"] = df["id"].apply(lambda x: os.path.join(IMAGE_DIR, f"{x}.jpg"))
df = df[df["image_path"].apply(os.path.exists)].copy()

# Limit dataset size for first version
df = df.head(MAX_ITEMS).reset_index(drop=True)

print("Total images to embed:", len(df))

# -----------------------------
# Image transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# Pretrained feature extractor
# -----------------------------
base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Remove final classification layer
feature_extractor = nn.Sequential(*list(base_model.children())[:-1])
feature_extractor = feature_extractor.to(device)
feature_extractor.eval()

# -----------------------------
# Extract embeddings
# -----------------------------
embeddings = []
product_ids = []
product_names = []
article_types = []

with torch.no_grad():
    for i, row in df.iterrows():
        image_path = row["image_path"]

        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)

            features = feature_extractor(image_tensor)
            features = features.view(-1).cpu().numpy()  # flatten 512-d vector

            embeddings.append(features)
            product_ids.append(row["id"])
            product_names.append(row["productDisplayName"])
            article_types.append(row["articleType"])

            if i % 100 == 0:
                print(f"Processed {i}/{len(df)}")

        except Exception as e:
            print(f"Skipping {image_path}: {e}")

# -----------------------------
# Save to file
# -----------------------------
data = {
    "product_ids": product_ids,
    "product_names": product_names,
    "article_types": article_types,
    "embeddings": embeddings
}

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(data, f)

print(f"Saved embeddings to {OUTPUT_FILE}")
print("Total saved embeddings:", len(product_ids))