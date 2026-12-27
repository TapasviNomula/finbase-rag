# FinBase Customer Support Assistant (RAG)

Answers questions from six FinBase policy PDFs, with citations. It says so when the
documents do not contain the answer.

**Live app:** https://finbase-rag-5ypwqecytvvcnqinjyfxxy.streamlit.app

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (at start-up)"]
        A["6 FinBase PDFs"] --> B["pdfplumber extraction and cleaning"]
        B --> C["Section and FAQ chunks, deduplicated"]
        C --> D["BM25 index"]
        C --> E["bge-small embeddings in FAISS"]
    end
    subgraph Query["Each question"]
        Q["User question"] --> R["Follow-up rewrite (Gemini)"]
        R --> S["Hybrid search with RRF"]
        S --> T{"Relevant enough?"}
        T -- No --> N["Not found message"]
        T -- Yes --> G["Gemini answers from context only"]
        G --> V{"Cited a source?"}
        V -- No --> N
        V -- Yes --> U["Answer and sources in Streamlit"]
    end
    D --> S
    E --> S
```

## Setup

    python -m venv venv
    venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env             # Windows: copy .env.example .env
    streamlit run app.py

The first run downloads the embedding model.

| Variable | Meaning |
|---|---|
| `GEMINI_API_KEY` | Key from Google AI Studio |
| `GEMINI_MODEL` | Model ID |
| `MIN_SIMILARITY` | Below this cosine similarity the assistant abstains |

## Design choices

| Part | Choice | Why |
|---|---|---|
| Extraction | pdfplumber | Table rows are stored as `Header: value` |
| Cleaning | Rupee glyph repair | The PDFs' rupee sign otherwise extracts as `n` |
| Chunking | By section and FAQ; long sections split with 2-line overlap | Keeps a policy and its conditions together |
| Dedup | Identical question and answer merged | Repeated FAQs would fill the top results |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed | Small, free, runs on CPU without PyTorch |
| Vector store | FAISS flat index, built at start-up | Small corpus, no database server needed |
| Retrieval | BM25 + vector, Reciprocal Rank Fusion | Keywords for codes and figures, vectors for paraphrases |
| Citations | Built from chunk metadata | The model cannot invent a source |
| Model fallback | Tries other Gemini models on 404, 429, 500 or 503 | Keeps answering when one model is busy |
| Safeguards | Similarity threshold, strict prompt, uncited answers rejected | Reduces unsupported claims |

## Evaluation

`eval/questions.json`: 22 answerable and 4 unanswerable questions.

    python evaluate.py --mode bm25
    python evaluate.py --mode vector
    python evaluate.py               # hybrid
    python evaluate.py --llm         # answers and abstention
    python -m pytest

| Configuration | Hit@5 | MRR | Precision@5 |
|---|---|---|---|
| BM25 only | 0.95 | 0.95 | 0.52 |
| Vector only | 1.00 | 0.95 | 0.46 |
| Hybrid (used by the app) | 0.95 | 0.92 | 0.48 |

The three modes differ by at most one question in Hit@5, which is too little to rank
them on 22 questions. Vector search had the best Hit@5 and BM25 the best Precision@5.
Hybrid is kept for exact codes and figures, which this set barely tests.

Answer evaluation (hybrid, `python evaluate.py --llm`):

| Metric | Result |
|---|---|
| Keyword correctness | 0.95 |
| Source accuracy (cited the expected document) | 0.95 |
| Abstention on unanswerable questions | 4/4 |

The unanswerable questions scored 0.59 to 0.79 cosine similarity, above the 0.5
threshold. Abstention therefore came from the model following the grounding prompt,
not from the threshold.

Unit tests (`python -m pytest`): 6 of 6 passed.

A hit is a chunk from the expected document containing the expected figure. This is a
keyword check, so review answers by hand as well. Recall@K is not reported because
all relevant chunks were not labelled.

## Known limitations

- Some FAQ answers in the source PDFs name a different section number than the policy
  text (for example, foreclosure is in Section 6.2 but an FAQ says 4.2).
- Conversation history is per browser session only.
- Embeddings are rebuilt on every restart, so start-up is slow.
- The evaluation set is small and written by hand.
- No REST API; the Streamlit app calls the pipeline directly.

## Deployment (Streamlit Community Cloud)

Push to GitHub, create an app at share.streamlit.io with `app.py`, and add
`GEMINI_API_KEY = "..."` under Secrets.
