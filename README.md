# Hybrid Rag

## Approach
Word and character TF-IDF retrieval, reciprocal rank fusion and overlap reranking. The synthetic university FAQ collection contains five text files and is not official university policy. Each sentence is a chunk with a stable source ID. Indexes are built in memory per run. Retrieved chunks become context for answer generation.

## Setup
Python 3.10+ is recommended. From this repository folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run
For actual LLM-based RAG, install Ollama from https://ollama.com, start its local service, and download the model:

```bash
ollama pull llama3.2
python rag.py "What is the application deadline?" --backend ollama
```

The default offline extractive baseline does not use an LLM and is provided to test retrieval without downloading a model:

```bash
python rag.py "What is the application deadline?" --top-k 1
python test_rag.py
```

Output includes the question, retrieved text, source IDs, scores and answer. See `demo_output.json` for an actual offline run. The Ollama backend requires a running local server and is not tested in this environment. Scores are ranking signals, not probabilities. The hybrid system combines two sparse retrieval methods, not dense semantic embeddings. Retrieval may return irrelevant evidence; the offline baseline does not perform semantic entailment checks.

## Workflow
Text files → sentence chunks → index → retrieve → evidence context → answer with citations.
