# Agentic RAG & Memory Systems: 3-hour hands-on session

Four Google Colab notebooks, a slide deck, and an instructor guide. Every notebook runs with
**either OpenAI or Gemini**: pick one in the first cell, with no other changes.

| # | Notebook | Course segment | Time |
|---|---|---|---|
| 01 | [`01_agentic_rag.ipynb`](notebooks/01_agentic_rag.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/01_agentic_rag.ipynb) | Agentic RAG: static → agentic, reason–retrieve loop, query reformulation & multi-hop, evidence selection | ~65 min |
| 02 | [`02_agent_memory.ipynb`](notebooks/02_agent_memory.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/02_agent_memory.ipynb) | Types of agent memory: short/long-term, episodic/semantic/procedural, vector & tool memory | ~50 min |
| 03 | [`03_mcp.ipynb`](notebooks/03_mcp.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/03_mcp.ipynb) | Model Context Protocol: build an MCP memory server, demo with an LLM agent | ~48 min |
| 04 | [`04_memory_selection.ipynb`](notebooks/04_memory_selection.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/agentic-rag-and-memory-systems/blob/main/notebooks/04_memory_selection.ipynb) | Memory selection (routing), write policy, capstone copilot | ~15 min + capstone |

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
| Static RAG (k=3) | 4/6 · 6 | 4/6 · 6 |
| Reason–retrieve loop | 6/6 · 32 | 6/6 · 39 |
| Tool-calling agent | 6/6 · 18 | 6/6 · 24 |

| Notebook 04 routing | OpenAI | Gemini |
|---|---|---|
| Keyword rules, on the paraphrased set | 1/6 | 1/6 |
| LLM router, on the paraphrased set | 5/6 | 6/6 |
| Context tokens: consult-everything vs LLM router | 3,939 vs 1,177 | 3,945 vs 973 |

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
