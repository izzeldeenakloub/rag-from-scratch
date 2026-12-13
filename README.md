# RAG from Scratch

A small Retrieval-Augmented Generation (RAG) app built from scratch in Python, without LangChain.
It answers questions about a document collection, using only those documents, and shows which sources it used.

Everything runs locally with [Ollama](https://ollama.com), so no data leaves the machine.

## How it works

1. **Load and chunk:** each Markdown file in `docs/` is split into paragraphs. Each chunk keeps its file name and section heading.
2. **Embed:** each chunk is turned into a vector with `nomic-embed-text`.
3. **Retrieve:** the question is embedded the same way, and the top 3 chunks are picked by cosine similarity.
4. **Generate:** the chunks go into a prompt for a local LLM (`qwen3.5:4b`), which is told to answer only from that context, cite sources, and say "I don't know" if the answer isn't there.

## Run it

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
uv run rag.py
```

Type a question, or `q` to quit.

## Example questions

- How much is a cappuccino?
- How far in advance must a shift swap be requested?
- Does the employee discount apply to packaged coffee?
- What is the café's parking policy? (not in the documents, so it should say "I don't know")

## Data

`docs/` holds a fictional Amman café knowledge base (policies, menu, scheduling, FAQ) made for testing RAG. See `docs/README.md`.

## Possible improvements

- Chunk overlap and comparing chunk sizes
- Saving embeddings in a vector database such as Chroma instead of re-embedding on every run
- Hybrid search (keywords + vectors) and reranking
- A small evaluation set of question/answer pairs to measure retrieval quality