# TITLE: 01 · Agentic RAG — from static retrieval to a reason–retrieve loop
# PACKAGES: "openai>=1.40" numpy
#%% md
# 01 · Agentic RAG: from static retrieval to a reason–retrieve loop

**Session block 1 of 4 · ~90 min** (agenda: *Introduce agentic RAG* 10 · *Reasoning-driven retrieval* 30 · *Query reformulation & multi-hop* 30 · *Evidence selection* 20)

| Part | Topic | Agenda item | Time |
|---|---|---|---|
| 0–1 | Setup, then **static vs agentic** retrieval: where static RAG breaks | Introduce agentic RAG (conceptual) | 10 min |
| 2 | Build the **reason → retrieve loop** | Reasoning-driven retrieval (demo + guided coding) | 30 min |
| 3 | **Query reformulation**: rewrite, multi-query, HyDE, decomposition | Query reformulation & multi-hop (guided coding) | 15 min |
| 4 | **Multi-hop** retrieval with a tool-calling agent | Query reformulation & multi-hop (guided coding) | 15 min |
| 5 | **Evidence selection**: filter and rank | Evidence selection (guided analysis + practice) | 15 min |
| 6 | Scoreboard: static vs agentic | Evidence selection | 5 min |

**The scenario.** *Nimbus Labs* is a fictional SaaS company. Its internal handbook (24 short documents) covers people, teams, services, incidents, customers and policies. The facts you need are **spread across documents**, so a question like *"Who manages the team that owns the service that caused INC-2291?"* takes three lookups in a row.

> **Takeaway:** static RAG retrieves **once, before** thinking. Agentic RAG retrieves **while** thinking. Each new query depends on what the last one found.

#%% md
## Part 0 · Setup

Run the three cells below. In cell 1️⃣, choose `openai` or `gemini`. Everything after that is the same code for both providers.

#%% setup
#%% md
Let's look at the corpus and build a vector index over it. We embed each document once, and every later search is a dot product.

#%% code
for d in KB_DOCS[:5]:
    print(f"{d['id']:<24} {d['text'][:80]}…")
print(f"… {len(KB_DOCS)} documents in total")

kb = build_kb_index(llm)
print(f"\nindexed {len(kb)} docs with {llm.embed_model}")

#%% md
## Part 1 · Static RAG and where it breaks

The classic pipeline runs once: **embed question → top-k → stuff into prompt → answer**. Nothing changes after the first retrieval.

#%% code
ANSWER_SYSTEM = ("You answer questions about Nimbus Labs using ONLY the provided context. "
                 "If the context is insufficient, say exactly what is missing. Be concise and cite doc ids in [brackets].")

def static_rag(question: str, k: int = 3, verbose: bool = True):
    hits = kb.search(question, k=k)
    context = "\n\n".join(f"[{h.id}] {h.text}" for h in hits)
    answer = llm.ask(f"Context:\n{context}\n\nQuestion: {question}", system=ANSWER_SYSTEM)
    if verbose:
        print("retrieved:"); print_hits(hits)
        print("\nanswer:", answer)
    return answer, [h.id for h in hits]

# A 1-hop question: works fine
_ = static_rag(EVAL_QUESTIONS[0]["q"])

#%% code
# A 3-hop question: watch what gets retrieved
q3 = EVAL_QUESTIONS[2]
print("Q:", q3["q"]); print("gold docs:", q3["gold"], "\n")
_ = static_rag(q3["q"])

#%% md
### Why it failed: diagnose retrieval separately from generation

The question is about **INC-2291**, so retrieval finds the incident. But the incident says *"root cause: ledger-sync"*, and nothing in the question mentions **ledger-sync** or **Payments Platform**. The doc we need next can only be found **after we've read the first one.**

Let's measure **gold recall**: the share of necessary documents that static retrieval surfaced, for all 6 eval questions.

#%% code
print(f"{'hops':<5} {'recall@3':<9} question")
for item in EVAL_QUESTIONS:
    ids = [h.id for h in kb.search(item["q"], k=3)]
    print(f"{item['hops']:<5} {gold_recall(ids, item['gold']):<9.2f} {item['q'][:80]}")

#%% md
> 💬 **Discuss:** would raising `k` from 3 to 10 fix this? Try it. Recall goes up, but you also pull in **distractors** (Priya *Rao* vs Priya *Raman*, the superseded deploy policy), and the prompt grows. We come back to this in Part 5.

#%% md
## Part 2 · The reason–retrieve loop (by hand)

We make retrieval part of the reasoning loop:

```
┌──────────────► THINK: what do I still need to know?
│                   │
│             RETRIEVE: search with a query written from what I know so far
│                   │
│                READ: pull out the useful fact and add it to my notes
│                   │
└──── not enough ◄──┴──► enough → ANSWER
```

Each step is one small JSON call, so the whole loop is easy to inspect. A **step budget** prevents runaway loops.

#%% code
THINK_PROMPT = """You are researching a question using the Nimbus Labs handbook.
Question: {question}

Notes so far (facts you have already found):
{notes}

Decide the next step. Reply with JSON only:
- If the notes are enough to answer: {{"action": "answer", "thought": "..."}}
- Otherwise: {{"action": "search", "thought": "what is missing", "query": "a short, specific search query about ONE entity, using names/ids from the notes"}}"""

READ_PROMPT = """Question: {question}
Current sub-goal: {query}

Passages:
{passages}

Extract the facts from the passages that help with the sub-goal (names, ids, numbers, policies), with their doc ids.
If a passage is marked SUPERSEDED, ignore it. Reply with 1-3 short bullet lines, or "nothing relevant"."""

def reason_retrieve_loop(question: str, max_steps: int = 5, k: int = 2, verbose: bool = True):
    notes, queries, seen = [], [], []
    for step in range(1, max_steps + 1):
        decision = llm.ask(THINK_PROMPT.format(question=question, notes="\n".join(notes) or "(none yet)"),
                           json_mode=True)
        if verbose:
            print(f"\n🧠 step {step} THINK: {decision.get('thought', '')}")
        if decision.get("action") == "answer" or not decision.get("query"):
            break
        query = decision["query"]
        queries.append(query)
        hits = kb.search(query, k=k)
        seen += [h.id for h in hits]
        passages = "\n".join(f"[{h.id}] {h.text}" for h in hits)
        fact = llm.ask(READ_PROMPT.format(question=question, query=query, passages=passages))
        notes.append(fact)
        if verbose:
            print(f"🔎 RETRIEVE '{query}' → {[h.id for h in hits]}")
            print(f"📝 READ: {fact}")
    answer = llm.ask(f"Notes:\n{chr(10).join(notes)}\n\nQuestion: {question}\nAnswer concisely, citing doc ids.",
                     system=ANSWER_SYSTEM)
    if verbose:
        print("\n✅ ANSWER:", answer)
    return answer, list(dict.fromkeys(seen)), queries

answer, seen, queries = reason_retrieve_loop(q3["q"])
print("\ngold recall:", gold_recall(seen, q3["gold"]), "| correct:", is_correct(answer, q3["expect"]))

#%% md
> ℹ️ Gold recall can be below 1.0 even when the answer is right. There is often **more than one valid evidence path** (e.g. `svc-ledger-sync` → `people-daniel-okafor` instead of the team page). Judge the **answer** and the **path** separately.

Notice how **the queries change**. The second query names something (`ledger-sync`) that wasn't in the question at all. The agent learned it from the first retrieval. This is what *"queries evolve with intermediate understanding"* means in practice.

> 🧪 **Try it:** run `reason_retrieve_loop(EVAL_QUESTIONS[5]["q"])` (incident → customer → credit policy). Then set `max_steps=1` and see what happens when the budget is too small.

#%% code
# 🧪 your turn
_ = reason_retrieve_loop(EVAL_QUESTIONS[5]["q"])

#%% md
## Part 3 · Query reformulation

The user's wording is rarely the best search query. Four common reformulation strategies:

| Strategy | Idea | Good for |
|---|---|---|
| **Rewrite** | Turn a chatty question into a crisp keyword-style query | Vague or conversational input |
| **Multi-query** | Generate N paraphrases, retrieve for each, merge the results | Vocabulary mismatch |
| **HyDE** | Write a *hypothetical answer* and embed that instead of the question | Short questions; matches the style of the documents |
| **Decomposition** | Split into sub-questions (one per hop) | Multi-hop questions |

We'll compare all four on **gold recall**. That measures retrieval only, with no answer generation.

#%% code
def q_rewrite(q):
    return [llm.ask(f"Rewrite as one short search query for an internal company wiki. Query only.\n\n{q}")]

def q_multi(q, n=3):
    out = llm.ask(f'Give {n} different search queries (different wording/angles) for: {q}\n'
                  f'Reply as JSON: {{"queries": [...]}}', json_mode=True)
    return out.get("queries", [q])[:n]

def q_hyde(q):
    fake = llm.ask(f"Write a 2-sentence passage from a company handbook that would answer: {q}\n"
                   "Invent plausible names if needed.")
    return [fake]

def q_decompose(q):
    out = llm.ask(f'Break this question into the sequence of simple lookup questions needed to answer it. '
                  f'Reply as JSON: {{"steps": [...]}}\n\nQuestion: {q}', json_mode=True)
    return out.get("steps", [q])

def retrieve_with(strategy, q, k=3):
    queries = strategy(q) if strategy else [q]
    ids = []
    for sub in queries:
        ids += [h.id for h in kb.search(sub, k=k)]
    return list(dict.fromkeys(ids)), queries

strategies = {"original": None, "rewrite": q_rewrite, "multi-query": q_multi, "HyDE": q_hyde, "decompose": q_decompose}
demo_q = EVAL_QUESTIONS[3]["q"]
for name, fn in strategies.items():
    ids, qs = retrieve_with(fn, demo_q)
    print(f"\n{name:<12} recall={gold_recall(ids, EVAL_QUESTIONS[3]['gold']):.2f}  ({len(ids)} docs)")
    for s in qs:
        print("     ↳", s[:110])

#%% code
# Average recall over all 6 questions (≈ 20 small LLM calls)
import statistics as st
rows = []
for name, fn in strategies.items():
    recs, sizes = [], []
    for item in EVAL_QUESTIONS:
        ids, _ = retrieve_with(fn, item["q"])
        recs.append(gold_recall(ids, item["gold"])); sizes.append(len(ids))
    rows.append((name, st.mean(recs), st.mean(sizes)))
print(f"{'strategy':<12} {'avg recall':<11} avg docs pulled")
for name, r, s in rows:
    print(f"{name:<12} {r:<11.2f} {s:.1f}")

#%% md
**Reading the table:** decomposition usually wins on recall for multi-hop questions, but it **also pulls in more documents**. Static decomposition has a blind spot too: it plans all sub-questions *up front*, before it knows the bridge entity (e.g. *"which team owns **the service**"*, without knowing which service). The reason–retrieve loop fixes this because it **reformulates after every read**.

## Part 4 · Multi-hop with a tool-calling agent

Production agents usually let the model call a `search_kb` **tool** instead of using hand-written THINK/READ prompts. It's the same loop, but the model's native function calling drives it. This works the same with OpenAI and Gemini.

#%% code
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_kb",
        "description": ("Search the Nimbus Labs handbook. Use a short query about ONE entity "
                        "(a person, team, service, incident, customer or policy). Returns passages with doc ids."),
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "the search query"}},
                       "required": ["query"]},
    },
}

AGENT_SYSTEM = """You are a research agent for Nimbus Labs.
- Break multi-part questions into hops. Search for ONE thing at a time.
- After each result, reformulate: use names/ids you just learned in the next query.
- Ignore documents marked SUPERSEDED.
- When you have enough evidence, answer concisely and cite doc ids in [brackets]."""

def agentic_rag(question: str, max_steps: int = 6, k: int = 2, verbose: bool = True):
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": question}]
    seen, n_search = [], 0
    for step in range(max_steps):
        msg = llm.chat(messages, tools=[SEARCH_TOOL])
        messages.append(assistant_to_dict(msg))
        if not msg.tool_calls:                       # model decided it knows enough
            if verbose: print("✅", msg.content)
            return msg.content, list(dict.fromkeys(seen)), n_search
        for tc in msg.tool_calls:                    # may be several in parallel
            query = json.loads(tc.function.arguments or "{}").get("query", question)
            hits = kb.search(query, k=k); n_search += 1
            seen += [h.id for h in hits]
            if verbose: print(f"🔎 search_kb({query!r}) → {[h.id for h in hits]}")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": "\n".join(f"[{h.id}] {h.text}" for h in hits)})
    messages.append({"role": "user", "content": "Step budget reached. Answer now with the evidence you have."})
    final = llm.chat(messages).content
    if verbose: print("⚠️ budget hit →", final)
    return final, list(dict.fromkeys(seen)), n_search

answer, seen, n = agentic_rag(EVAL_QUESTIONS[4]["q"])
print("\nsearches:", n, "| gold recall:", round(gold_recall(seen, EVAL_QUESTIONS[4]["gold"]), 2),
      "| correct:", is_correct(answer, EVAL_QUESTIONS[4]["expect"]))

#%% md
> 💬 **Discuss:** in that trace, did the agent find `policy-deploy-v1` (SUPERSEDED, which says *yes, an EM can approve*)? If static RAG had put v1 into the prompt, would the answer flip? That's the **evidence selection** problem.

## Part 5 · Evidence selection: what you keep matters as much as what you fetch

Retrieval brings in candidates. **Selection** decides what the model actually sees:
1. **Filter**: drop irrelevant or superseded passages
2. **Rank**: put the most useful first (models pay more attention to the start and end of the context)
3. **Budget**: cap the total tokens

We'll use the LLM as a **relevance grader** (score 0–2 per passage, in one call).

#%% code
GRADE_PROMPT = """Question: {question}

For each passage, score relevance to answering the question:
2 = directly needed, 1 = useful background, 0 = irrelevant, outdated or SUPERSEDED.
Passages:
{passages}

Reply JSON: {{"scores": {{"<doc id>": <0|1|2>, ...}}}}"""

def select_evidence(question, hits, min_score=1, max_tokens=400, verbose=True):
    passages = "\n".join(f"[{h.id}] {h.text}" for h in hits)
    scores = llm.ask(GRADE_PROMPT.format(question=question, passages=passages), json_mode=True).get("scores", {})
    ranked = sorted(hits, key=lambda h: (-int(scores.get(h.id, 0)), -h.score))
    kept, used = [], 0
    for h in ranked:
        s = int(scores.get(h.id, 0))
        t = est_tokens(h.text)
        keep = s >= min_score and used + t <= max_tokens
        if keep:
            kept.append(h); used += t
        if verbose:
            print(f"  {'KEEP' if keep else 'drop'}  score={s}  sim={h.score:.2f}  {h.id}")
    return kept

question = "Can an Engineering Manager approve a Friday production deploy on their own?"
candidates = kb.search(question, k=8)                         # wide net: high recall, lots of noise
print(f"retrieved {len(candidates)} candidates, ~{sum(est_tokens(h.text) for h in candidates)} tokens")
kept = select_evidence(question, candidates)
print(f"\nkept {len(kept)}, ~{sum(est_tokens(h.text) for h in kept)} tokens")

#%% code
def answer_from(hits, question):
    ctx = "\n\n".join(f"[{h.id}] {h.text}" for h in hits)
    return llm.ask(f"Context:\n{ctx}\n\nQuestion: {question}", system=ANSWER_SYSTEM)

# Worst case for an unfiltered pipeline: only the superseded doc is retrieved
v1_only = [h for h in candidates if h.id == "policy-deploy-v1"]
show("answer from SUPERSEDED doc only (bad retrieval)", answer_from(v1_only, question))
show("answer from selected evidence", answer_from(kept, question))

#%% md
Look at the `sim` column: the **highest-similarity passage was the superseded policy**. It matches the question's wording almost perfectly, but it is out of date. Similarity tells you a passage is *about* the topic, not that it's *correct* or *current*. The grader caught it. A plain top-1 retriever would have handed it straight to the model.

**Recall** (did we find it?) and **precision** (is everything we show the model worth showing?) are separate dials. Agentic RAG pushes recall up through extra hops. Evidence selection keeps precision from falling as the context grows.

> 🧪 **Try it:** set `min_score=2` and `max_tokens=120`. When does aggressive filtering start dropping evidence you actually need?

## Part 6 · Scoreboard

All 6 questions, three systems. We track **accuracy** and **cost** (LLM calls and tokens). Agentic RAG is not free.

#%% code
def run_suite(name, fn):
    before = dict(llm.usage); correct = 0; recalls = []
    for item in EVAL_QUESTIONS:
        out = fn(item["q"])
        answer, ids = out[0], out[1]
        correct += is_correct(answer, item["expect"]); recalls.append(gold_recall(ids, item["gold"]))
    d = usage_delta(llm, before)
    return {"system": name, "accuracy": f"{correct}/{len(EVAL_QUESTIONS)}", "avg_recall": round(st.mean(recalls), 2),
            "llm_calls": d["calls"], "tokens": d["prompt_tokens"] + d["completion_tokens"]}

results = [
    run_suite("static RAG (k=3)", lambda q: static_rag(q, verbose=False)),
    run_suite("reason-retrieve loop", lambda q: reason_retrieve_loop(q, verbose=False)),
    run_suite("tool-calling agent", lambda q: agentic_rag(q, verbose=False)),
]
print(f"{'system':<22} {'acc':<6} {'recall':<7} {'calls':<6} tokens")
for r in results:
    print(f"{r['system']:<22} {r['accuracy']:<6} {r['avg_recall']:<7} {r['llm_calls']:<6} {r['tokens']}")

#%% md
### Wrap-up

| Static RAG | Agentic RAG |
|---|---|
| Retrieval is a **pre-processing step** | Retrieval is an **action inside the reasoning loop** |
| Query = user's words | Query **evolves** with each new fact |
| One shot, top-k | Multi-hop, stops when it has enough |
| Cheap, predictable | More calls; needs **budgets** and **evidence selection** |

**When to use which:** start with static RAG. Switch to agentic RAG when questions need you to *follow references*, compare facts across documents, or when the user's wording rarely matches the documents.

### 🏋️ Exercises (pick one)
1. **Self-check before answering.** Add a final "verify" step to `reason_retrieve_loop`: ask the LLM whether every claim in the answer is backed by the notes. If not, take one more step.
2. **Adaptive k.** Let the agent pass `k` to `search_kb` (add it to the tool schema). Does it ask for more results on comparison questions?
3. **Router first.** Before searching, classify the question as `1-hop` or `multi-hop` with one cheap LLM call. Use static RAG for 1-hop and the agent otherwise. Re-run the scoreboard and compare cost.

#%% code
# 🏋️ exercise sandbox
