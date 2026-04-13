import os
import pickle
import numpy as np
import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Fashion Recommendation System", layout="wide")

# -----------------------------
# Custom styling
# -----------------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #050816 0%, #0b1023 45%, #111827 100%);
        color: #f8fafc;
    }

    h1, h2, h3 {
        color: #f8fafc !important;
        letter-spacing: 0.3px;
    }

    .subtext {
        color: #cbd5e1;
        font-size: 1.05rem;
        margin-bottom: 1rem;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 18px;
        padding: 20px;
        margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        backdrop-filter: blur(6px);
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
        color: #f8fafc;
    }

    .small-label {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-bottom: 0.2rem;
    }

    .score-pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        background: rgba(59, 130, 246, 0.18);
        color: #dbeafe;
        font-weight: 600;
        font-size: 0.9rem;
        border: 1px solid rgba(96, 165, 250, 0.22);
    }

    .hero {
        padding: 8px 0 10px 0;
    }

    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
        color: #f8fafc;
    }

    .hero-desc {
        color: #cbd5e1;
        font-size: 1.08rem;
        max-width: 900px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Hero
# -----------------------------
st.markdown("""
<div class="hero">
    <div class="hero-title">Fashion Recommendation System</div>
    <div class="hero-desc">
        Explore similar fashion products using <b>metadata-based</b> or <b>image-based</b> recommendations.
        In image mode, you can even upload a product image and retrieve visually similar catalog items.
    </div>
</div>
""", unsafe_allow_html=True)

IMAGE_FOLDER = "images"
EMBEDDING_FILE = "image_embeddings.pkl"

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load metadata resources
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("styles.csv", on_bad_lines="skip")

    columns_to_keep = [
        "id",
        "gender",
        "masterCategory",
        "subCategory",
        "articleType",
        "baseColour",
        "season",
        "usage",
        "productDisplayName"
    ]

    df = df[columns_to_keep].dropna()
    df["id"] = df["id"].astype(str)

    df["features"] = (
        df["gender"] + " " +
        df["masterCategory"] + " " +
        df["subCategory"] + " " +
        df["articleType"] + " " +
        df["baseColour"] + " " +
        df["season"] + " " +
        df["usage"] + " " +
        df["productDisplayName"]
    )

    df = df.reset_index(drop=True)

    vectorizer = CountVectorizer()
    feature_matrix = vectorizer.fit_transform(df["features"])
    id_to_index = pd.Series(df.index, index=df["id"]).drop_duplicates()

    return df, feature_matrix, id_to_index

# -----------------------------
# Load image embeddings
# -----------------------------
@st.cache_data
def load_image_embeddings():
    with open(EMBEDDING_FILE, "rb") as f:
        data = pickle.load(f)

    product_ids = data["product_ids"]
    product_names = data["product_names"]
    article_types = data["article_types"]
    embeddings = np.array(data["embeddings"])

    id_to_index = {pid: i for i, pid in enumerate(product_ids)}

    return product_ids, product_names, article_types, embeddings, id_to_index

# -----------------------------
# Load feature extractor
# -----------------------------
@st.cache_resource
def load_feature_extractor():
    base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    feature_extractor = nn.Sequential(*list(base_model.children())[:-1])
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    return feature_extractor

df, feature_matrix, id_to_index = load_data()
img_product_ids, img_product_names, img_article_types, img_embeddings, img_id_to_index = load_image_embeddings()
feature_extractor = load_feature_extractor()

# -----------------------------
# Image transform
# -----------------------------
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# Helpers
# -----------------------------
def get_image_path(product_id: str):
    image_path = os.path.join(IMAGE_FOLDER, f"{product_id}.jpg")
    return image_path if os.path.exists(image_path) else None

def metadata_recommend(product_id, top_n=5, same_category_only=False):
    product_id = str(product_id)

    if product_id not in id_to_index:
        return None, None

    idx = id_to_index[product_id]
    selected_product = df.loc[idx]

    sim_scores = cosine_similarity(feature_matrix[idx], feature_matrix).flatten()
    sorted_indices = sim_scores.argsort()[::-1]

    recommendations = []
    selected_article_type = selected_product["articleType"]

    for item_idx in sorted_indices:
        if item_idx == idx:
            continue

        row = df.iloc[item_idx]

        if same_category_only and row["articleType"] != selected_article_type:
            continue

        recommendations.append({
            "id": row["id"],
            "name": row["productDisplayName"],
            "type": row["articleType"],
            "color": row["baseColour"],
            "score": sim_scores[item_idx]
        })

        if len(recommendations) == top_n:
            break

    return selected_product, recommendations

def image_recommend_by_catalog_id(product_id, top_n=5):
    product_id = str(product_id)

    if product_id not in img_id_to_index:
        return None, None

    idx = img_id_to_index[product_id]
    sim_scores = cosine_similarity([img_embeddings[idx]], img_embeddings).flatten()
    similar_indices = sim_scores.argsort()[::-1]

    selected_product_df = df[df["id"] == product_id]
    if len(selected_product_df) == 0:
        return None, None

    selected_product = selected_product_df.iloc[0]

    recommendations = []
    for item_idx in similar_indices:
        if item_idx == idx:
            continue

        rec_id = img_product_ids[item_idx]
        rec_df = df[df["id"] == rec_id]
        if len(rec_df) == 0:
            continue

        row = rec_df.iloc[0]
        recommendations.append({
            "id": row["id"],
            "name": row["productDisplayName"],
            "type": row["articleType"],
            "color": row["baseColour"],
            "score": sim_scores[item_idx]
        })

        if len(recommendations) == top_n:
            break

    return selected_product, recommendations

def extract_uploaded_embedding(uploaded_image):
    image = Image.open(uploaded_image).convert("RGB")
    tensor = image_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = feature_extractor(tensor)
        features = features.view(-1).cpu().numpy()

    return image, features

def image_recommend_by_uploaded_image(uploaded_image, top_n=5):
    image, query_embedding = extract_uploaded_embedding(uploaded_image)

    sim_scores = cosine_similarity([query_embedding], img_embeddings).flatten()
    similar_indices = sim_scores.argsort()[::-1][:top_n]

    recommendations = []
    for item_idx in similar_indices:
        rec_id = img_product_ids[item_idx]
        rec_df = df[df["id"] == rec_id]
        if len(rec_df) == 0:
            continue

        row = rec_df.iloc[0]
        recommendations.append({
            "id": row["id"],
            "name": row["productDisplayName"],
            "type": row["articleType"],
            "color": row["baseColour"],
            "score": sim_scores[item_idx]
        })

    return image, recommendations

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("Controls")
top_n = st.sidebar.slider("Number of recommendations", min_value=3, max_value=10, value=5)

mode = st.sidebar.radio(
    "Recommendation mode",
    ["Metadata-based", "Image-based"],
    index=0
)

same_category_only = False
if mode == "Metadata-based":
    same_category_only = st.sidebar.checkbox("Recommend only same article type", value=True)

# -----------------------------
# Main input area
# -----------------------------
if mode == "Metadata-based":
    st.markdown('<div class="section-title">Choose a product</div>', unsafe_allow_html=True)

    sample_df = df.sample(min(500, len(df)), random_state=42).copy()
    sample_df["label"] = sample_df["id"] + " - " + sample_df["productDisplayName"]

    selected_label = st.selectbox("Select from sample products", options=sample_df["label"].tolist())
    selected_id_from_dropdown = selected_label.split(" - ")[0]
    manual_product_id = st.text_input("Or enter Product ID manually", value=selected_id_from_dropdown)

    if st.button("Recommend"):
        selected_product, recommendations = metadata_recommend(
            manual_product_id,
            top_n=top_n,
            same_category_only=same_category_only
        )

        if selected_product is None:
            st.error("Product ID not found.")
        else:
            st.markdown('<div class="section-title">Selected Product</div>', unsafe_allow_html=True)
            col1, col2 = st.columns([1, 2])

            with col1:
                selected_image_path = get_image_path(selected_product["id"])
                if selected_image_path:
                    st.image(selected_image_path, caption="Selected Product", width=260)
                else:
                    st.warning("Image not found.")

            with col2:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.write(f"**ID:** {selected_product['id']}")
                st.write(f"**Name:** {selected_product['productDisplayName']}")
                st.write(f"**Type:** {selected_product['articleType']}")
                st.write(f"**Color:** {selected_product['baseColour']}")
                st.write(f"**Gender:** {selected_product['gender']}")
                st.write(f"**Season:** {selected_product['season']}")
                st.write(f"**Usage:** {selected_product['usage']}")
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-title">Recommended Products</div>', unsafe_allow_html=True)

            for i, item in enumerate(recommendations, start=1):
                c1, c2 = st.columns([1, 2])

                with c1:
                    rec_image_path = get_image_path(item["id"])
                    if rec_image_path:
                        st.image(rec_image_path, width=220)

                with c2:
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.markdown(f"### Recommendation {i}")
                    st.write(f"**ID:** {item['id']}")
                    st.write(f"**Name:** {item['name']}")
                    st.write(f"**Type:** {item['type']}")
                    st.write(f"**Color:** {item['color']}")
                    st.markdown(f'<div class="score-pill">Similarity Score: {item["score"]:.4f}</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown('<div class="section-title">Image-based Recommendation</div>', unsafe_allow_html=True)

    query_mode = st.radio(
        "Choose query type",
        ["Use catalog product ID", "Upload an image"],
        horizontal=True
    )

    if query_mode == "Use catalog product ID":
        sample_df = df[df["id"].isin(img_product_ids)].sample(
            min(500, len(df[df["id"].isin(img_product_ids)])),
            random_state=42
        ).copy()

        sample_df["label"] = sample_df["id"] + " - " + sample_df["productDisplayName"]

        selected_label = st.selectbox("Select from sample products", options=sample_df["label"].tolist())
        selected_id_from_dropdown = selected_label.split(" - ")[0]
        manual_product_id = st.text_input("Or enter Product ID manually", value=selected_id_from_dropdown)

        if st.button("Find Visual Matches"):
            selected_product, recommendations = image_recommend_by_catalog_id(
                manual_product_id,
                top_n=top_n
            )

            if selected_product is None:
                st.error("Product ID not found in image embedding set.")
            else:
                st.markdown('<div class="section-title">Selected Product</div>', unsafe_allow_html=True)
                col1, col2 = st.columns([1, 2])

                with col1:
                    selected_image_path = get_image_path(selected_product["id"])
                    if selected_image_path:
                        st.image(selected_image_path, caption="Selected Product", width=260)

                with col2:
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.write(f"**ID:** {selected_product['id']}")
                    st.write(f"**Name:** {selected_product['productDisplayName']}")
                    st.write(f"**Type:** {selected_product['articleType']}")
                    st.write(f"**Color:** {selected_product['baseColour']}")
                    st.write(f"**Gender:** {selected_product['gender']}")
                    st.write(f"**Season:** {selected_product['season']}")
                    st.write(f"**Usage:** {selected_product['usage']}")
                    st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="section-title">Visually Similar Products</div>', unsafe_allow_html=True)

                for i, item in enumerate(recommendations, start=1):
                    c1, c2 = st.columns([1, 2])

                    with c1:
                        rec_image_path = get_image_path(item["id"])
                        if rec_image_path:
                            st.image(rec_image_path, width=220)

                    with c2:
                        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                        st.markdown(f"### Recommendation {i}")
                        st.write(f"**ID:** {item['id']}")
                        st.write(f"**Name:** {item['name']}")
                        st.write(f"**Type:** {item['type']}")
                        st.write(f"**Color:** {item['color']}")
                        st.markdown(f'<div class="score-pill">Similarity Score: {item["score"]:.4f}</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)

    else:
        uploaded_file = st.file_uploader("Upload a fashion product image", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None and st.button("Find Similar Products"):
            query_image, recommendations = image_recommend_by_uploaded_image(uploaded_file, top_n=top_n)

            st.markdown('<div class="section-title">Uploaded Query Image</div>', unsafe_allow_html=True)
            st.image(query_image, caption="Uploaded Image", width=280)

            st.markdown('<div class="section-title">Visually Similar Products</div>', unsafe_allow_html=True)

            for i, item in enumerate(recommendations, start=1):
                c1, c2 = st.columns([1, 2])

                with c1:
                    rec_image_path = get_image_path(item["id"])
                    if rec_image_path:
                        st.image(rec_image_path, width=220)

                with c2:
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.markdown(f"### Recommendation {i}")
                    st.write(f"**ID:** {item['id']}")
                    st.write(f"**Name:** {item['name']}")
                    st.write(f"**Type:** {item['type']}")
                    st.write(f"**Color:** {item['color']}")
                    st.markdown(f'<div class="score-pill">Similarity Score: {item["score"]:.4f}</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)