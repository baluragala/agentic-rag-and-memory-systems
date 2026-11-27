# TITLE: 03 · Memory selection & integration — build the full agent (planning + retrieval + memory)
# PACKAGES: "openai>=1.40" numpy
#%% md
# 03 · Memory selection & integration: build the full agent

**Session block 3 of 4 · ~20 min** (agenda: *Memory selection & integration · build full agent*, guided model building)

| Part | Topic | Time |
|---|---|---|
| 0 | Setup and the six memory sources | 2 min |
| 1 | **Memory selection**: three routing strategies, measured | 6 min |
| 2 | The write side: what is worth remembering? | 2 min |
| 3 | **Build the full agent**: plan → select memory → retrieve → answer → remember | 10 min |

By now our agent has **six** places it could look. Querying all of them on every turn is slow, expensive, and **adds noise** to the context (remember evidence selection in Notebook 01). Memory selection is a **routing problem**: given the query and the conversation so far, pick the source(s) to read.

```
                    ┌──► short_term     "what did you just say?"
                    ├──► semantic       "which office am I in?"
 query ──► ROUTER ──┼──► episodic       "what fixed this last time?"
                    ├──► knowledge_base "what's the deploy policy?"
                    ├──► tickets_sql    "how many SEV-2s since October?"
                    └──► none           "what does idempotent mean?"
```

#%% setup
#%% md
### The memory sources (pre-filled with the state from Notebooks 01–02)

#%% code
kb = build_kb_index(llm)
db = make_ticket_db()

SHORT_TERM = [  # the current conversation
    {"role": "user", "content": "Can you list the three services Payments Platform owns?"},
    {"role": "assistant", "content": "ledger-sync, payout-api and fx-rates."},
]
SEMANTIC = {"user.name": "Kavya", "user.team": "Payments Platform", "user.office": "Pune",
            "user.role": "SRE", "user.on_call": "yes, this week", "user.preference": "short answers"}
EPISODES = [
    {"when": "2026-11-03", "task": "ledger-sync slow / timeouts",
     "lesson": "Check pg-ledger connection pool first; raising it from 20 to 60 fixed it."},
    {"when": "2026-09-03", "task": "search results empty for Initech",
     "lesson": "Check the atlas-indexer index version; roll back a bad index."},
    {"when": "2026-11-02", "task": "FX rates stale",
     "lesson": "Restarting fx-rates does nothing; re-subscribe to the upstream heartbeat feed."},
]
ep_store = VectorStore(llm)
ep_store.add([f"{e['task']}. {e['lesson']}" for e in EPISODES], ids=[e["when"] for e in EPISODES], metas=EPISODES)

SOURCES = {
    "short_term": "the current conversation — references like 'that', 'the second one', 'what you just said'",
    "semantic": "durable facts about the USER: name, team, office, role, on-call status, preferences",
    "episodic": "past incidents/tasks the agent handled and the lessons learned ('last time', 'before', 'again')",
    "knowledge_base": "the company handbook: people, teams, services, incidents, customers, policies",
    "tickets_sql": "the tickets table: counts, filters, averages over tickets by service/severity/month/owner",
    "none": "general knowledge or chit-chat that needs no company memory",
}

#%% code
# Fetchers: how each source turns a query into context text
def fetch_short_term(q):  return "\n".join(f"{m['role']}: {m['content']}" for m in SHORT_TERM[-6:])
def fetch_semantic(q):    return "\n".join(f"{k}: {v}" for k, v in SEMANTIC.items())
def fetch_episodic(q):    return "\n".join(f"{h.meta['when']} {h.meta['task']}: {h.meta['lesson']}" for h in ep_store.search(q, k=2))
def fetch_kb(q):          return "\n".join(f"[{h.id}] {h.text}" for h in kb.search(q, k=3))
def fetch_tickets(q):
    sql = llm.ask("Write ONE SQLite SELECT for table tickets(id, service, severity ['SEV-1','SEV-2','SEV-3'], "
                  f"opened 'YYYY-MM-DD', hours_to_resolve, owner) answering: {q}\nSQL only, no fences.")
    sql = sql.strip().strip("`").removeprefix("sql").strip()
    try:
        return f"SQL: {sql}\nrows: {db.execute(sql).fetchmany(20)}" if sql.lower().startswith("select") else "(no query)"
    except Exception as e:
        return f"SQL error: {e}"

FETCH = {"short_term": fetch_short_term, "semantic": fetch_semantic, "episodic": fetch_episodic,
         "knowledge_base": fetch_kb, "tickets_sql": fetch_tickets, "none": lambda q: ""}

#%% md
## Part 1 · Three routing strategies

A labelled test set: for each query, the set of sources a careful human would consult.

#%% code
ROUTING_SET = [
    ("Which office am I based in?",                                   {"semantic"}),
    ("What's the Friday production deploy policy?",                   {"knowledge_base"}),
    ("How many SEV-2 tickets did fx-rates have in November 2026?",   {"tickets_sql"}),
    ("ledger-sync is slow again — what fixed it last time?",          {"episodic"}),
    ("Of the services you just listed, which one caused INC-2291?",  {"short_term", "knowledge_base"}),
    ("What does 'idempotency key' mean in general?",                  {"none"}),
    ("Who manages my team?",                                          {"semantic", "knowledge_base"}),
    ("Which owner has the highest average hours_to_resolve?",         {"tickets_sql"}),
    ("Am I on call this week?",                                       {"semantic"}),
    ("Search is returning empty results for a customer. Seen this before?", {"episodic"}),
    ("What SLA credit does a Gold customer get?",                     {"knowledge_base"}),
    ("Thanks, that's all for now!",                                   {"none"}),
]

# Strategy A — consult everything (the baseline)
def route_all(q): return set(SOURCES) - {"none"}

# Strategy B — hand-written keyword rules
def route_rules(q):
    ql, out = q.lower(), set()
    if re.search(r"\b(i|me|my|am i)\b", ql): out.add("semantic")
    if re.search(r"how many|count|average|highest|tickets", ql): out.add("tickets_sql")
    if re.search(r"last time|again|before|seen this", ql): out.add("episodic")
    if re.search(r"just|you listed|that one|the second", ql): out.add("short_term")
    if re.search(r"policy|sla|who manages|inc-\d+|team|deploy", ql): out.add("knowledge_base")
    return out or {"none"}

# Strategy C — LLM router: reason about the query against source descriptions
ROUTER_PROMPT = """You route a user query to the memory sources an assistant should read before answering.
Sources:
{sources}

Recent conversation:
{recent}

Query: {query}

Pick the MINIMAL set of sources needed (one is typical, two if the query clearly needs both; 'none' alone if no company memory is needed).
Reply JSON: {{"sources": [...], "why": "<10 words"}}"""

def route_llm(q, verbose=False):
    out = llm.ask(ROUTER_PROMPT.format(sources="\n".join(f"- {k}: {v}" for k, v in SOURCES.items()),
                                       recent=fetch_short_term(q), query=q), json_mode=True)
    picked = {s for s in out.get("sources", []) if s in SOURCES} or {"none"}
    if verbose: print(f"   {sorted(picked)} — {out.get('why', '')}")
    return picked

#%% code
def evaluate(router, name):
    exact, recall, ctx_tokens = 0, [], 0
    before = dict(llm.usage)
    for q, gold in ROUTING_SET:
        picked = router(q)
        exact += picked == gold
        recall.append(len(picked & gold) / len(gold))
        ctx_tokens += sum(est_tokens(FETCH[s](q)) for s in picked if s != "tickets_sql") + 60 * ("tickets_sql" in picked)
    d = usage_delta(llm, before)
    return {"router": name, "exact": f"{exact}/{len(ROUTING_SET)}", "recall": round(sum(recall) / len(recall), 2),
            "ctx_tokens": ctx_tokens, "router_llm_calls": d["calls"]}

rows = [evaluate(route_all, "consult everything"), evaluate(route_rules, "keyword rules"), evaluate(route_llm, "LLM router")]
print(f"{'router':<20} {'exact':<7} {'recall':<7} {'context tokens':<15} router LLM calls")
for r in rows:
    print(f"{r['router']:<20} {r['exact']:<7} {r['recall']:<7} {r['ctx_tokens']:<15} {r['router_llm_calls']}")

#%% code
# Where does each router disagree with the labels?
print(f"{'query':<62} {'gold':<30} rules / llm")
for q, gold in ROUTING_SET:
    r, l = route_rules(q), route_llm(q)
    flag = "" if (r == gold and l == gold) else "  ⚠️"
    print(f"{q[:60]:<62} {','.join(sorted(gold)):<30} {','.join(sorted(r))} / {','.join(sorted(l))}{flag}")

#%% md
Suspiciously good keyword rules? They were **written while looking at this test set**. That's overfitting. Let's try queries that mean the same things but are **worded differently**:

#%% code
PARAPHRASE_SET = [
    ("Remind me where my home office is.",                              {"semantic"}),
    ("Has this ledger-sync slowness happened previously? How was it solved?", {"episodic"}),
    ("What's the total number of fx-rates incidents logged as SEV-2?",  {"tickets_sql"}),
    ("Who is allowed to approve weekend releases?",                     {"knowledge_base"}),
    ("Explain exponential backoff to me like I'm new.",                 {"none"}),
    ("Is Globex on a premium plan?",                                    {"knowledge_base"}),
]
for name, router in [("keyword rules", route_rules), ("LLM router", route_llm)]:
    ok = sum(router(q) == gold for q, gold in PARAPHRASE_SET)
    print(f"{name:<14} exact on paraphrases: {ok}/{len(PARAPHRASE_SET)}")
    for q, gold in PARAPHRASE_SET:
        got = router(q)
        if got != gold:
            print(f"     ✗ {q[:58]:<60} got {sorted(got)}, want {sorted(gold)}")

#%% md
**Reading the results**
* *Consult everything* has perfect recall on every query that needs memory (its recall is below 1.0 only because it never answers `none`), but it **loads far more context** on every turn, and most of it is noise.
* *Keyword rules* are free and fast, and perfect on the queries they were written for. They **collapse on paraphrases** ("previously", "total number", "weekend releases"), and "**me**" in a general question wrongly triggers `semantic`.
* The *LLM router* costs one small call per turn, and handles paraphrase and multi-source queries.

In production you often see a **cascade**: cheap rules for obvious cases, the LLM router for everything else, and a fallback to broader retrieval when the answer comes back with low confidence.

## Part 2 · The write side: what is worth remembering?

Routing is the *read* policy. Agents also need a *write* policy. Storing everything floods memory and makes future routing harder.

#%% code
WRITE_PROMPT = """Decide what (if anything) from this user message should go into long-term memory.
- "semantic": a durable fact about the user or world (identity, role, preference, ownership)
- "episodic": a finished task with an outcome and a reusable lesson
- "none": small talk, one-off questions, or things already in the handbook
Message: {msg}
Reply JSON: {{"store": "semantic|episodic|none", "item": "<the fact or lesson, or empty>"}}"""

for msg in ["I've switched to the Berlin office from next week.",
            "What's the weather like?",
            "Resolved: payout-api 502s were a bad TLS cert; rotating it fixed everything.",
            "What does ledger-sync do?",
            "Please always give me the SQL you ran when you answer ticket questions."]:
    d = llm.ask(WRITE_PROMPT.format(msg=msg), json_mode=True)
    print(f"{d.get('store', '?'):<9} ← {msg[:60]:<62} {d.get('item', '')[:60]}")

#%% md
> 💬 The last message is a **preference about behaviour**. Is it semantic, or should it become a **procedural** rule (Notebook 02)? Extend the prompt with a `procedural` option.

## Part 3 · Build the full agent: planning + retrieval + memory selection

The router in Part 1 picks sources for **one** lookup. Real requests often need **several steps in order**. For example, *"what fixed it last time, and how many tickets since then?"* needs an episode first and a ticket count second. So the full agent **plans first**:

```
                 ┌──────────── memory informs the plan ────────────┐
                 │  pinned profile · procedural rules · episodes   │
                 ▼                                                 │
user msg ─► PLAN (1–4 steps, each = goal + ONE memory source)      │
               │                                                   │
               ▼   for each step:                                  │
           SELECT memory ─► RETRIEVE (agentic multi-hop KB / SQL / episodes / …) ─► NOTE the result
               │                (later steps see earlier notes: reformulation across sources)
               ▼
           ANSWER from notes ─► WRITE policy (Part 2) ─────────────┘
```

* **Planning** decides the order of work (the planning-agent pattern from earlier sessions).
* **Memory selection** happens *per step*: the planner is a multi-step router.
* **Retrieval** for the handbook is Notebook 01's agentic multi-hop search.
* **Memory integrates with planning in both directions.** Episodic lessons shape the plan, and the outcome is written back as new memory.

**Design choice: pin small memories, route big ones.** The user profile is a handful of lines and matters on almost every turn, so it is **always loaded**, like procedural rules. Planning and routing are for the large or expensive stores: the handbook, tickets and episodes.

#%% code
SEARCH_TOOL = {"type": "function", "function": {
    "name": "search_kb", "description": "Search the Nimbus Labs handbook for ONE entity. Returns passages with ids.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}

def agentic_kb(question, max_steps=5):
    """Compact version of Notebook 01's tool-calling agent: multi-hop search, returns the collected evidence."""
    msgs = [{"role": "system", "content": "Research the question by searching one entity at a time, using names "
                                          "you learn to reformulate. Ignore SUPERSEDED docs. Stop when you have enough."},
            {"role": "user", "content": question}]
    evidence = {}
    for _ in range(max_steps):
        msg = llm.chat(msgs, tools=[SEARCH_TOOL]); msgs.append(assistant_to_dict(msg))
        if not msg.tool_calls: break
        for tc in msg.tool_calls:
            hits = kb.search(json.loads(tc.function.arguments or "{}").get("query", question), k=2)
            evidence.update({h.id: h.text for h in hits})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": "\n".join(f"[{h.id}] {h.text}" for h in hits)})
    return "\n".join(f"[{k}] {v}" for k, v in evidence.items())

# Each memory source becomes an executor the plan can call
EXECUTORS = dict(FETCH, knowledge_base=agentic_kb)
PLANNABLE = {k: v for k, v in SOURCES.items() if k != "none"}

PLAN_PROMPT = """You plan how the Nimbus Labs copilot will answer the user's request.
Each step reads exactly ONE memory source:
{sources}

Pinned user profile (already known, do NOT plan steps to look it up): {profile}
Lessons from similar past episodes (may suggest what to check): {lessons}
Recent conversation:
{recent}

Request: {request}

Write the SHORTEST plan (0-4 steps) that gathers what is needed, in order. Later steps can use earlier results.
Each step's goal is about ONE thing. Don't re-fetch what the lessons above already tell you; policies, people and teams live in knowledge_base.
Return zero steps for small talk, or if the request only reports news/results (it will be stored by the write policy).
Reply JSON: {{"steps": [{{"goal": "<what to find out>", "source": "<one source name>"}}]}}"""

def make_plan(request: str):
    lessons = [h.meta["lesson"] for h in ep_store.search(request, k=3) if h.score > 0.3]
    out = llm.ask(PLAN_PROMPT.format(sources="\n".join(f"- {k}: {v}" for k, v in PLANNABLE.items()),
                                     profile=fetch_semantic(request), lessons=lessons or "(none)",
                                     recent=fetch_short_term(request), request=request), json_mode=True)
    return [s for s in out.get("steps", []) if s.get("source") in EXECUTORS][:4], lessons

class NimbusAgent:
    def __init__(self):
        self.history = list(SHORT_TERM)

    def run(self, user_msg: str) -> str:
        # 1. PLAN (memory-informed)
        plan, lessons = make_plan(user_msg)
        if lessons:
            print(f"   🧠 lessons recalled while planning: {lessons}")
        print(f"   📋 plan: " + (" → ".join(f"[{s['source']}] {s['goal']}" for s in plan) or "(no lookups needed)"))
        # 2. EXECUTE: select memory per step, retrieve, keep a short note
        notes = [f"lessons from past episodes: {lessons}"] if lessons else []
        for i, step in enumerate(plan, 1):
            query = step["goal"] + (f"\nKnown so far: {' | '.join(notes)}" if notes else "")
            raw = EXECUTORS[step["source"]](query)
            note = llm.ask(f"Step goal: {step['goal']}\nRaw result from {step['source']}:\n{raw[:3000]}\n\n"
                           "State only what answers the goal, in 1-2 sentences with doc/ticket ids if present. "
                           "Say 'not found' if it isn't there.")
            notes.append(f"step {len(notes) + 1} ({step['source']}): {note}")
            print(f"   ✔ step {i} [{step['source']}] {note[:140]}")
        # 3. ANSWER from the notes, with pinned memory
        system = ("You are the Nimbus Labs copilot. Answer every part of the request from the step notes; "
                  "say if something is unknown.\n"
                  f"Pinned user profile: {fetch_semantic(user_msg)}\n\nStep notes:\n" + ("\n".join(notes) or "(none)"))
        self.history.append({"role": "user", "content": user_msg})
        reply = llm.chat([{"role": "system", "content": system}] + self.history[-8:]).content
        self.history.append({"role": "assistant", "content": reply})
        SHORT_TERM[:] = self.history                          # keep short-term memory in sync
        # 4. WRITE policy: close the loop so the next plan can use it
        w = llm.ask(WRITE_PROMPT.format(msg=user_msg), json_mode=True)
        if w.get("store") == "semantic":
            SEMANTIC[f"note.{len(SEMANTIC)}"] = w["item"]; print(f"   💾 semantic ← {w['item']}")
        elif w.get("store") == "episodic":
            ep = {"when": time.strftime("%Y-%m-%d"), "task": user_msg[:60], "lesson": w["item"]}
            EPISODES.append(ep); ep_store.add([f"{ep['task']}. {ep['lesson']}"], ids=[f"ep{len(EPISODES)}"], metas=[ep])
            print(f"   💾 episodic ← {w['item']}")
        return reply

agent = NimbusAgent()
for turn in [
    "Who manages the team that owns the service that caused INC-2291 — and is that my team?",
    "ledger-sync is slow again. What fixed it last time, and how many SEV-2 tickets has it had since October 2026?",
    "Resolved: this time it was a missing index on pg-ledger; adding it fixed reconciliation latency.",
    "ledger-sync is slow AGAIN. Given everything we've learned, what should I check, and who could approve a Friday deploy of a fix?",
]:
    print(f"\n🧑 {turn}")
    print(f"🤖 {agent.run(turn)}")

#%% md
Read the trace for each turn. Models plan differently, so look for these patterns rather than exact steps:
* **Turn 1**: `knowledge_base` steps chain the 3 hops (incident → service → team → manager). "Is that my team?" comes from the **pinned profile**, with no lookup.
* **Turn 2**: the answer needs a past lesson *and* a count. The lesson comes either from 🧠 **recall at planning time** (so the planner skips an episodic step) or from an explicit `episodic` step. The count always comes from `tickets_sql`, because vector memory can't count.
* **Turn 3**: no lookups. The **write policy** stores a new episode (💾).
* **Turn 4**: the 🧠 recall now includes the lesson **written in turn 3**, so memory feeds back into planning. The plan only needs to fetch the deploy policy.

### Wrap-up of the whole session

| Idea | One line |
|---|---|
| **Agentic RAG** | Retrieval is an *action inside the reasoning loop*. Queries evolve as facts arrive. |
| **Query reformulation** | Rewrite, multi-query, HyDE, decompose; iterative reformulation handles bridge entities. |
| **Evidence selection** | What you *keep* matters as much as what you *fetch*. Filter, rank, budget. |
| **Short-term memory** | The context window is working memory; compact it with windows and summaries. |
| **Long-term memory** | Semantic = facts, episodic = experiences, procedural = how to behave. |
| **Vector vs tool memory** | Fuzzy-by-meaning vs exact-by-structure; match it to the data. |
| **Memory selection** | Routing is a decision: read the *minimal sufficient* memory, write only what's worth keeping. |
| **Full agent** | Plan → select memory per step → retrieve → answer → write back. |
| **MCP** (next notebook) | One protocol so any agent can use any memory or tool server. |

### 🏋️ Capstone extensions
1. **Replan on failure.** If a step's note says "not found", ask the planner for a revised plan with that note as input (max one replan).
2. **Measure it.** Write 5 multi-turn test conversations with expected facts in the answers. Score `NimbusAgent` against a version that skips planning and consults everything.
3. **Swap in MCP.** After Notebook 04, replace `EXECUTORS["semantic"]` and `EXECUTORS["episodic"]` with calls to the MCP memory server. The planner doesn't change.

#%% code
# 🏋️ capstone sandbox
