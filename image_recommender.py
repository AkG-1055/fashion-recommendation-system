import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load embeddings
with open("image_embeddings.pkl", "rb") as f:
    data = pickle.load(f)

product_ids = data["product_ids"]
product_names = data["product_names"]
article_types = data["article_types"]
embeddings = np.array(data["embeddings"])

# Map product ID to index
id_to_index = {pid: i for i, pid in enumerate(product_ids)}

def recommend_by_image(product_id, top_n=5):
    product_id = str(product_id)

    if product_id not in id_to_index:
        print("Product ID not found in embedding set.")
        return

    idx = id_to_index[product_id]

    # Compute similarity of selected image with all others
    sim_scores = cosine_similarity([embeddings[idx]], embeddings).flatten()

    # Sort descending
    similar_indices = sim_scores.argsort()[::-1][1:top_n+1]

    print("\nSelected Product:")
    print(f"ID: {product_ids[idx]}")
    print(f"Name: {product_names[idx]}")
    print(f"Type: {article_types[idx]}")

    print("\nImage-based Recommendations:")
    for rank, item_idx in enumerate(similar_indices, start=1):
        print(f"\nRecommendation {rank}")
        print(f"ID: {product_ids[item_idx]}")
        print(f"Name: {product_names[item_idx]}")
        print(f"Type: {article_types[item_idx]}")
        print(f"Similarity Score: {sim_scores[item_idx]:.4f}")

# Example test
if __name__ == "__main__":
    sample_id = product_ids[0]
    recommend_by_image(sample_id)