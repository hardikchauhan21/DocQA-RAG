"""All tunable settings in one place."""
DATA_DIR = "data"            # PDFs and .txt files to index
INDEX_DIR = "index"          # where the FAISS index and chunks are saved

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim, small and fast
CHUNK_WORDS = 180            # about 240 tokens
CHUNK_OVERLAP = 40           # words shared by neighbouring chunks
TOP_K = 4                    # chunks given to the LLM
CANDIDATES = 20              # candidates each retriever returns before fusion
RRF_K = 60                   # constant in reciprocal rank fusion
RERANK = True                # re-score hybrid candidates with a cross-encoder
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2:3b"    # small local model, runs on a laptop
TEMPERATURE = 0.1            # low: factual, repeatable answers
LLM_TIMEOUT_S = 120
