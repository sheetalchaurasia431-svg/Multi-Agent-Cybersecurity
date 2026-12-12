import ollama
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Locate the cybersecurity knowledge document
BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
DB_DIR = BASE_DIR / "chroma_db"

# Load a local embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Configure text splitting
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Initialize the local vector database
client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(
    name="cybersecurity_knowledge"
)


def index_knowledge():
    documents = []
    metadata = []
    ids = []

    for file_path in KNOWLEDGE_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        chunks = splitter.split_text(text)

        for number, chunk in enumerate(chunks):
            documents.append(chunk)
            metadata.append({"source": file_path.name})
            ids.append(f"{file_path.stem}_{number}")

    if not documents:
        print("No .txt knowledge documents found.")
        return

    embeddings = model.encode(documents).tolist()

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadata,
        embeddings=embeddings
    )

    print(f"Indexed {len(documents)} knowledge chunks.")


def search_knowledge(question, top_k=3):
    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(top_k, collection.count())
    )

    matches = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        matches.append({
            "text": document,
            "source": metadata["source"],
            "distance": round(distance, 4)
        })

    return matches



def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(
        item["text"] for item in retrieved_chunks
    )

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a cybersecurity investigation assistant. "
                    "Answer using the supplied knowledge only. "
                    "If the context does not contain the answer, say so. "
                    "Do not claim suspicious activity proves an attack."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Retrieved knowledge:\n{context}"
                ),
            },
        ],
    )

    return response["message"]["content"]


if __name__ == "__main__":
    index_knowledge()

    question = "What should I investigate after repeated failed logins?"
    results = search_knowledge(question)

    print("\nAI-Generated Answer:")
    answer = generate_answer(question, results)
    print(answer)
