import requests
import numpy as np
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3.5:4b"
DOCS_DIR = "docs"
TOP_K = 3


def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    r.raise_for_status()
    return np.array(r.json()["embeddings"])


def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    })
    r.raise_for_status()
    return r.json()["message"]["content"]


# 1. Load and chunk: one chunk per paragraph, each tagged with its file and section heading
chunks = []  # list of dicts: {"text", "source", "section"}
for file in sorted(Path(DOCS_DIR).glob("*.md")):
    if file.name == "README.md":
        continue  # dataset description, not knowledge
    section = ""
    for para in file.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#") and "\n" not in para:
            section = para.lstrip("# ")  # remember the heading, don't index it alone
            continue
        chunks.append({"text": para, "source": file.name, "section": section})

# 2. Embed every chunk once. The heading is added so the vector knows the topic.
#    nomic-embed-text expects these task prefixes.
doc_inputs = [f"search_document: {c['section']}\n{c['text']}" for c in chunks]
chunk_vectors = embed(doc_inputs)
chunk_vectors = chunk_vectors / np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
print(f"Indexed {len(chunks)} chunks from {DOCS_DIR}/\n")


# 3. Retrieve: cosine similarity, then take the k highest scores
def retrieve(question, k=TOP_K):
    q = embed([f"search_query: {question}"])[0]
    q = q / np.linalg.norm(q)
    scores = chunk_vectors @ q
    top = np.argsort(scores)[::-1][:k]  # sort, reverse to highest first, take k
    return [(chunks[i], float(scores[i])) for i in top]


# 4. Generate: answer only from the retrieved context, citing sources
while True:
    question = input("Ask (or 'q' to quit): ").strip()
    if question.lower() in {"q", "quit", "exit"}:
        break
    if not question:
        continue

    results = retrieve(question)
    context = "\n\n".join(
        f"[{i + 1}] ({c['source']} - {c['section']})\n{c['text']}"
        for i, (c, _) in enumerate(results)
    )
    prompt = f"""You are a helpful assistant for the café's staff.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".
Cite the sources you used like [1] or [2].

Context:
{context}

Question: {question}
Answer:"""

    print("\n" + ask_llm(prompt) + "\n")
    print("Sources:")
    for i, (c, score) in enumerate(results):
        print(f"  [{i + 1}] {c['source']} - {c['section']}  (score {score:.2f})")
    print()