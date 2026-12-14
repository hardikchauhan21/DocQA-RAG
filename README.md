# DocQA-RAG

Ask questions about your own PDFs and get short answers that cite the page they came from. Everything runs locally: no document leaves your laptop.

```
PDFs ─► extract text ─► chunk (180 words, 40 overlap) ─► embed (MiniLM, 384-d) ─► FAISS index
                                                                                     │
question ─► BM25 top-20 + vector top-20 ─► reciprocal rank fusion ─► cross-encoder rerank ─► top-4 ◄─┘
                                                       │
                     prompt: rules + numbered chunks + question
                                                       │
                         Llama 3.2 3B via Ollama (temperature 0.1)
                                                       │
                FastAPI POST /ask ─► {answer, citations[source, page], latency}
```

## Run it (about 15 minutes the first time)

```bash
pip install -r requirements.txt
# Install Ollama from https://ollama.com, then:
ollama pull llama3.2:3b

python -m rag.ingest              # builds index/ from the files in data/
python eval.py                    # retrieval: BM25 vs vector vs hybrid vs rerank (hit@4, MRR)
python eval.py --answers          # + answer accuracy, citation rate, refusal of out-of-scope questions
pytest -q                         # 7 offline tests (no internet or Ollama needed)
uvicorn app:app --port 8000       # open http://localhost:8000/docs and try /ask
```

`data/` holds the FL-DermaBench report. Drop in any other PDFs or .txt files and re-run ingest.

## Files

| File | What it does |
| --- | --- |
| `rag/config.py` | Every setting: chunk size, overlap, top-k, model names, temperature |
| `rag/ingest.py` | Reads PDFs page by page, chunks with overlap, embeds, saves the FAISS index |
| `rag/embeddings.py` | Sentence-transformers model, normalised vectors (dot product = cosine) |
| `rag/retrieve.py` | BM25, vector, hybrid (RRF) and cross-encoder reranked retrieval |
| `rag/generate.py` | Grounded prompt with a prompt-injection guard, Ollama call, timeout and error handling |
| `app.py` | FastAPI: Pydantic-validated `/ask`, `/health`, 503 if the LLM is down |
| `eval.py` | hit@k and MRR per retriever; answer accuracy, citation rate and refusal rate end to end |
| `eval/questions.json` | 20 answerable questions (answer page + expected fact), 5 out-of-scope |
| `tests/test_rag.py` | Chunk overlap, every retrieval mode, the API's success, refusal, validation and LLM-down paths |

## Design choices (be ready to explain each)

- **180-word chunks, 40 overlap:** small enough to be specific, big enough to keep a full method paragraph; overlap keeps a sentence split across two chunks findable.
- **all-MiniLM-L6-v2:** small, fast, good general-purpose embeddings; runs on CPU.
- **FAISS IndexFlatIP:** exact search; fine for thousands of chunks. For millions, use an approximate index (IVF, HNSW) or a vector database such as Qdrant.
- **Hybrid search:** BM25 catches exact terms like "mu = 0.1" or "seed 42" that embeddings blur; vectors catch paraphrases. RRF merges the two rankings without tuning score scales.
- **Cross-encoder reranker:** a bi-encoder compares two separate vectors; a cross-encoder reads the question and chunk together, so it ranks more precisely. It is too slow for the whole index, so it re-scores only the top 20.
- **Prompt-injection guard:** the prompt tells the model that passages are data, not instructions.
- **Temperature 0.1 + "answer only from context" + citations + an exact refusal phrase:** reduces hallucination and makes refusals easy to detect.
- **Local LLM:** private documents never go to an external API.

## Remaining limits

- PDF tables and figures lose their layout when extracted as text.
- Answer accuracy is checked by matching the expected fact; a human or LLM-judge faithfulness review would be stricter.
- A 3B local model is fast and private but weaker at multi-step reasoning than large hosted models.
