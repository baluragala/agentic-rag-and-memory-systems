# Agentic RAG & Memory Systems: 3-hour hands-on session

Four Google Colab notebooks, a slide deck, and an instructor guide. Every notebook runs with
**either OpenAI or Gemini**: pick one in the first cell, with no other changes.

Built to the learner agenda *C9-W2-S1 · Agentic RAG and Memory Systems* (180 min), covering all 9 agenda items,
7 learning objectives and 5 conclusions.

| # | Notebook | Agenda items | Time |
|---|---|---|---|
| 01 | [`01_agentic_rag.ipynb`](notebooks/01_agentic_rag.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/01_agentic_rag.ipynb) | Introduce agentic RAG (10) · Reasoning-driven retrieval (30) · Query reformulation & multi-hop (30) · Evidence selection (20) | 90 min |
| 02 | [`02_agent_memory.ipynb`](notebooks/02_agent_memory.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/02_agent_memory.ipynb) | Memory systems: short- vs long-term, episodic/semantic/procedural (25) · Vector & tool memory (25) | 50 min |
| 03 | [`03_memory_selection_full_agent.ipynb`](notebooks/03_memory_selection_full_agent.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/03_memory_selection_full_agent.ipynb) | Memory selection & integration: build the full agent (planning + retrieval + memory) (20) | 20 min |
| 04 | [`04_mcp.ipynb`](notebooks/04_mcp.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/04_mcp.ipynb) | MCP overview (15): instructor demo in class, take-home lab for learners | 15 min |
| — | slides | Wrap-up: conclusions, readings, Q&A (5) | 5 min |

- **Slides:** ▶️ **[present online](https://baluragala.github.io/agentic-rag-and-memory-systems/slides/)** (or open [`slides/index.html`](slides/index.html) locally). Press `F` for fullscreen, `S` for speaker notes, `O` for overview.
- **Instructor guide:** [`teaching/instructor_guide.md`](teaching/instructor_guide.md) covers run of show, expected outputs, troubleshooting and discussion prompts.
- **Executed reference copies:** `reference_runs/openai/` and `reference_runs/gemini/` hold real outputs, for offline walkthroughs.

## Learner setup (Colab)
1. Click a notebook's **Open in Colab** badge above.
2. 🔑 **Secrets** (left sidebar) → add `OPENAI_API_KEY` **or** `GEMINI_API_KEY` → toggle *Notebook access*.
3. Cell 1️⃣ → choose `openai` or `gemini` → *Runtime → Run all*.

Each notebook is **self-contained**: the shared runtime (LLM wrapper, numpy vector store, the Nimbus Labs
corpus and ticket table) is inlined into a collapsed setup cell. You don't need to clone anything or
upload data files.

| Provider | Chat model | Embeddings | How |
|---|---|---|---|
| OpenAI | `gpt-5.4-mini` | `text-embedding-3-small` | `openai` SDK |
| Gemini | `gemini-3.5-flash` | `gemini-embedding-001` | same `openai` SDK via Gemini's OpenAI-compatible endpoint |

You can override the model per notebook: `LLM("gemini", chat_model="gemini-3.5-flash-lite")`.
MCP uses the Python SDK **2.x** (`from mcp.server.mcpserver import MCPServer`, pinned `mcp>=2,<3`).

## Results from the reference runs
Every notebook was executed top to bottom against both providers (`reference_runs/`). Model outputs vary
from run to run. These are the numbers from the committed runs:

| Notebook 01 scoreboard (6 questions) | OpenAI accuracy · LLM calls | Gemini accuracy · LLM calls |
|---|---|---|
| Static RAG (k=3) | 4/6 · 6 | 2/6 · 6 |
| Reason–retrieve loop | 6/6 · 30 | 6/6 · 39 |
| Tool-calling agent | 6/6 · 17 | 6/6 · 23 |

| Notebook 03 routing | OpenAI | Gemini |
|---|---|---|
| Keyword rules, on the paraphrased set | 1/6 | 1/6 |
| LLM router, on the paraphrased set | 5/6 | 6/6 |
| Context tokens: consult-everything vs LLM router | 3,939 vs 1,036 | 3,945 vs 973 |

## Repository layout
```
src/runtime.py              shared runtime (inlined into every notebook)
src/nb0X_*.py               notebook sources (cells delimited by `#%% md` / `#%% code` / `#%% setup`)
scripts/build_notebooks.py  src → notebooks/*.ipynb
scripts/run_notebooks.py    execute notebooks against a real provider → reference_runs/<provider>/
notebooks/                  the Colab notebooks (generated — edit src/, then rebuild)
slides/index.html           reveal.js deck with speaker notes
teaching/instructor_guide.md
```

## Maintainers
```bash
pip install openai numpy "mcp>=2,<3" nbclient nbformat ipykernel
python scripts/build_notebooks.py                       # rebuild after editing src/
OPENAI_API_KEY=... python scripts/run_notebooks.py --provider openai
GEMINI_API_KEY=... python scripts/run_notebooks.py --provider gemini
```
