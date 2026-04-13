# Fashion Recommendation System

A fashion recommendation system with metadata-based and image-based retrieval, built with Streamlit.

## Features
- Metadata-based recommendation using cosine similarity
- Image-based recommendation using ResNet18 embeddings
- Upload-image visual similarity search
- Streamlit interface with product previews

## Tech Stack
- Python
- Pandas
- scikit-learn
- PyTorch
- Torchvision
- Streamlit

## Notes
Large dataset files, image folders, and generated embedding artifacts are excluded from this repository due to size.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
