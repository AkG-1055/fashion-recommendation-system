import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("styles.csv", on_bad_lines="skip")

# Keep useful columns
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

# Convert id to string
df["id"] = df["id"].astype(str)

# Combine metadata into one feature string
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

# Reset index
df = df.reset_index(drop=True)

# Vectorize
vectorizer = CountVectorizer()
feature_matrix = vectorizer.fit_transform(df["features"])

# Map product ID to row index
id_to_index = pd.Series(df.index, index=df["id"]).drop_duplicates()

def recommend(product_id, top_n=5):
    product_id = str(product_id)

    if product_id not in id_to_index:
        print("Product ID not found.")
        return

    idx = id_to_index[product_id]

    # Compute similarity of only this item with all items
    sim_scores = cosine_similarity(feature_matrix[idx], feature_matrix).flatten()

    # Get indices sorted by similarity
    similar_indices = sim_scores.argsort()[::-1][1:top_n+1]

    print("\nSelected Product:")
    row = df.loc[idx]
    print(f"ID: {row['id']}")
    print(f"Name: {row['productDisplayName']}")
    print(f"Type: {row['articleType']}")
    print(f"Color: {row['baseColour']}")

    print("\nRecommended Products:")
    for i, item_idx in enumerate(similar_indices, start=1):
        row = df.iloc[item_idx]
        print(f"\nRecommendation {i}")
        print(f"ID: {row['id']}")
        print(f"Name: {row['productDisplayName']}")
        print(f"Type: {row['articleType']}")
        print(f"Color: {row['baseColour']}")
        print(f"Similarity Score: {sim_scores[item_idx]:.4f}")

if __name__ == "__main__":
    sample_id = df.iloc[0]["id"]
    recommend(sample_id)