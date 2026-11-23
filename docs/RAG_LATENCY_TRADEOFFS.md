# RAG latency tradeoffs — restore later

**Status:** Live from **1.2.3–1.2.5**. Speed came from using **less context** and **no local LLM**, not from a weaker embedding model.  
**Do not** “fix quality” by putting `qwen2.5:1.5b` back on the same Ollama daemon as embeddings.

Measurements and embed-thread diagnosis: [`LATENCY_PROPOSAL.md`](LATENCY_PROPOSAL.md).

---

## What we cut (and why)

| Cut | Defaults now | Why it was faster | Risk |
|-----|----------------|-------------------|------|
| Prompt chunks | `TOP_K_RESULTS=3`, `GENERATE_MAX_CHUNKS=3`, `GENERATE_MAX_CHUNK_CHARS=400` | Smaller Sarvam prompt | Long FAQ/legal answers miss details |
| Retrieve width | `RERANK_CANDIDATES=12`, `RERANK_CANDIDATES_POLICY=16`, hybrid k **12** | MiniLM reranks fewer docs | Gold chunk can miss on odd phrasing |
| Chat history | 3 turns × 280 chars; no welcome; no source footers | Less hidden reasoning | Weak follow-ups (“what about that?”) |
| Local fallback | `LOCAL_LLM_FALLBACK=false` | No 35s generate, no embed eviction | Widget toast on Sarvam miss |

Kept: **Qwen3-embedding 0.6B** (105 chunks). `keep_alive=-1` uses ~1.7GB RAM on this host. That is a memory cost, not an accuracy cut.

`num_thread=8` was removed because it oversubscribed **4 vCPUs** (~9s warm embed). Restoring that is a regression, not a quality improvement.

---

## Future work (priority)

1. **Sarvam visible text on policy asks** — refunds can still spend 2048 tokens on hidden reasoning (`content` empty → compact retry or 502). Fix in `vedicmarriage_ai` `ChatSarvam` / a working `max_tokens` on the *full* RAG prompt. Do not dump `reasoning_content` to members.
2. **Widen retrieve only with qrels** — bump FAQ `fetch_k` / `TOP_K` / chunk chars after `data/benchmark_results/` (registration `registration-Q1`, refund/terms). Do not raise all knobs at once.
3. **History from the product BFF** — last 3 turns should come from the widget/Mongo thread, not process RAM. Same caps until eval says otherwise.
4. **Dedicated Ollama for embeddings** — if a local chat model is needed again, it must not share the embed daemon.
5. **Optional FAQ cache / stream** — exact-question TTL or SSE for perceived latency; not a substitute for (1).

Guardrail: registration still answers FREE + signup URL; contacting members still describes Interest (not phone numbers).

---

## Knobs

`app/core/config.py`: `TOP_K_RESULTS`, `RERANK_CANDIDATES`, `RERANK_CANDIDATES_POLICY`, `HYBRID_DENSE_K`, `HYBRID_SPARSE_K`, `GENERATE_MAX_CHUNKS`, `GENERATE_MAX_CHUNK_CHARS`, `CHAT_HISTORY_MAX_TURNS`, `CHAT_HISTORY_MAX_CHARS`, `LOCAL_LLM_FALLBACK`, `OLLAMA_EMBED_KEEP_ALIVE`.
