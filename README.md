# Caching for Agentic AI Systems with Llama 3

A tutorial-style Google Colab project demonstrating three practical caching strategies for AI agents using **Llama 3**:

1. **Query-Response Cache**
2. **Semantic Cache**
3. **Prefix Cache**

The goal is to show how caching can reduce repeated computation, latency, and LLM inference cost in agentic AI systems.

---

## Overview

LLM-powered agents often repeat work.

A user may ask the exact same question twice, ask a paraphrased version of a previous question, or repeatedly query the same long shared context. Without caching, the system may call the model and process the same information again every time.

This notebook introduces three different caching strategies, each through a small and plausible AI-agent scenario.

Each section includes:

- an explanation of the caching strategy,
- a simple agent use case,
- one flowchart showing the cache operation,
- Python implementation,
- and a small demonstration of cache hits and misses.

---

## Caching Strategies

### 1. Query-Response Cache

**Scenario:** Customer support FAQ agent

The system stores the response generated for an exact normalized query.

If the same query appears again, the cached response is returned instead of calling Llama 3.

**Best suited for:**

- repeated FAQ questions,
- stable answers,
- deterministic workflows,
- exact-match reuse.

**Main limitation:**

Paraphrased questions usually produce cache misses.

---

### 2. Semantic Cache

**Scenario:** HR policy assistant

Instead of matching queries only by text, the system converts queries into embedding vectors and compares their semantic similarity.

For example:

> Can I work from home on Fridays?

and

> Is remote work allowed on Fridays?

may be different strings but represent essentially the same intent.

If the similarity score exceeds a chosen threshold, the previous cached answer can be reused.

**Best suited for:**

- repeated intents expressed with different wording,
- support assistants,
- policy assistants,
- knowledge-based agents.

**Main limitation:**

Poorly chosen similarity thresholds can create false cache hits.

---

### 3. Prefix Cache

**Scenario:** Document analysis agent

Many agent workflows repeatedly send the same long instructions or shared context to the model while changing only the final user question.

A prefix cache stores the model state associated with that shared prompt prefix. In this notebook, we demonstrate this using the transformer's **KV cache (`past_key_values`)**.

The shared prefix is processed once, and later questions reuse that cached state.

**Best suited for:**

- long shared system prompts,
- repeated document analysis,
- multi-turn agent workflows,
- repeated queries over the same context.

**Main limitation:**

The cached prefix is only reusable while the shared prefix remains unchanged.

---

## Project Structure

```text
.
├── Caching_for_Agentic_AI_Systems_Llama3_Colab.ipynb
└── README.md
```

---

## Model and Libraries

The notebook uses:

- **Meta Llama 3 8B Instruct**
- Hugging Face `transformers`
- `accelerate`
- `bitsandbytes`
- `sentence-transformers`
- `scikit-learn`
- `matplotlib`
- PyTorch

Llama 3 is loaded in **4-bit quantized mode** so the notebook can run on a suitable Google Colab GPU such as a T4.

---

## Running the Notebook in Google Colab

### 1. Open the notebook in Colab

Upload the `.ipynb` file to Google Drive or open it directly with Google Colab.

### 2. Enable a GPU

In Colab:

```text
Runtime → Change runtime type → T4 GPU
```

A stronger GPU can also be used if available.

### 3. Get access to Llama 3

Request access to the Llama 3 model on Hugging Face if you do not already have it.

The notebook uses:

```text
meta-llama/Meta-Llama-3-8B-Instruct
```

### 4. Add your Hugging Face token

In Google Colab, open **Secrets** and create:

```text
Name: HF_TOKEN
Value: <your Hugging Face token>
```

The notebook retrieves the token securely through Colab Secrets.

### 5. Run the notebook

Run the cells from top to bottom.

The notebook installs the required packages, loads Llama 3, and walks through all three caching demonstrations.

---

## What the Notebook Demonstrates

| Cache Type | Cache Key / State | Reuses | Primary Benefit |
|---|---|---|---|
| Query-Response Cache | Normalized query | Exact previous response | Avoid repeated identical LLM calls |
| Semantic Cache | Query embedding | Response to a semantically similar query | Reuse across paraphrases |
| Prefix Cache | Shared transformer KV state | Repeated shared prompt prefix | Avoid repeated prompt-prefill computation |

---

## Why Caching Matters for Agentic AI

Caching becomes especially valuable in agentic systems because agents often perform repeated operations such as:

- answering similar user questions,
- revisiting the same knowledge source,
- sending long system instructions on every turn,
- repeatedly calling the same model,
- and executing iterative reasoning or tool-use loops.

Well-designed caching can improve:

- **latency**,
- **inference cost**,
- **token efficiency**,
- **throughput**,
- and overall user experience.

The important part is choosing the right cache for the right kind of repeated work.

---

## Important Production Considerations

The implementations in this notebook are intentionally lightweight for teaching purposes.

Production systems may additionally require:

- TTLs (time-to-live),
- cache invalidation,
- persistent stores such as Redis,
- metadata filtering,
- versioned cache keys,
- tenant or user isolation,
- stale-data protection,
- monitoring of hit rates,
- and careful semantic similarity threshold tuning.

Caching should never blindly reuse an answer when the underlying knowledge, user permissions, system instructions, or business state may have changed.

---

## Possible Extensions

Good next experiments include:

- adding TTL to the query-response cache,
- adding metadata constraints to the semantic cache,
- benchmarking latency and token savings,
- measuring cache-hit rates,
- using Redis or another persistent cache,
- adding cache invalidation when source knowledge changes,
- and combining all three strategies into a multi-layer caching architecture.

---

## Educational Purpose

This project is designed as a practical introduction to caching for developers learning how to build more efficient LLM and agentic AI systems.

The examples deliberately favor clarity over production complexity so that the behavior of each cache remains easy to inspect and understand.

---

## Author

**Aimal Rehman**

