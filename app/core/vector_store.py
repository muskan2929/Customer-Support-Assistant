"""Builds and manages a ChromaDB vector database from the FAQ dataset."""

import chromadb
from chromadb.utils import embedding_functions
from app.core.load_data import load_faq_data

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "faq_collection"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def get_embedding_function():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL_NAME
    )


def build_vector_store(csv_path: str = "data/faq.csv"):
    faq_df = load_faq_data(csv_path)
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    existing_collections = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing_collections:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
    )

    documents = faq_df["question"].tolist()
    metadatas = [
        {"answer": row["answer"], "category": row["category"]}
        for _, row in faq_df.iterrows()
    ]
    ids = [f"faq_{i}" for i in range(len(faq_df))]

    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"✅ Vector store built with {collection.count()} entries")
    return collection


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
    )


if __name__ == "__main__":
    build_vector_store()
