# TITLE: 02 · Types of agent memory — short-term, episodic, semantic, procedural, vector & tool
# PACKAGES: "openai>=1.40" numpy
#%% md
# 02 · Types of agent memory

**Session block 2 of 4 · ~50 min** (agenda: *Memory systems* 25 · *Vector & tool memory* 25)

| Part | Topic | Agenda item | Time |
|---|---|---|---|
| 0–1 | Setup, then **short-term memory**: the context window as working memory | Memory systems (demonstration) | 12 min |
| 2 | **Long-term memory**: semantic, episodic, procedural | Memory systems (demonstration) | 13 min |
| 3 | **Vector memory vs tool memory**: implement both | Vector & tool memory (guided coding) | 18 min |
| 4 | Persist it: an agent that remembers you across sessions | Vector & tool memory (guided coding) | 7 min |

Without memory, every call to an LLM starts from zero. The model only knows what's in the prompt *right now*. Memory is what we choose to put back into that prompt, and where it comes from.

```
                         ┌───────────── the prompt (context window) ─────────────┐
 SHORT-TERM  ───────────►│ recent turns · running summary · scratchpad            │
                         │                                                       │
 LONG-TERM   semantic ──►│ facts: "Arjun is on Payments, based in Pune"           │
             episodic ──►│ past episodes: "last time ledger-sync timed out, …"    │
             procedural ►│ rules/how-to: "status-page updates never name customers"│
                         └───────────────────────────────────────────────────────┘
 ACCESS PATH:  vector search (fuzzy, by meaning)  ·  tools/SQL (exact, by structure)
```

#%% setup
#%% md
## Part 1 · Short-term memory

### 1a. A stateless model forgets everything between calls

#%% code
print(llm.ask("Hi! I'm Arjun, I'm on the Payments team and I like answers as bullet points."))
print("---")
print(llm.ask("What's my name and which team am I on?"))   # a brand-new call: it has no idea

#%% md
### 1b. Conversation buffer, with a token budget

The simplest short-term memory: re-send the conversation every turn. But context windows (and budgets) are finite, so long chats need a **compaction policy**:

* **Window**: keep the last *N* tokens and drop the oldest. Simple, but early facts get lost.
* **Summary + window**: when turns are evicted, fold them into a running summary that stays in the prompt.

#%% code
class ShortTermMemory:
    def __init__(self, max_tokens: int = 250, strategy: str = "window"):
        self.max_tokens, self.strategy = max_tokens, strategy
        self.turns: list[dict] = []
        self.summary = ""

    def add(self, role: str, content: str):
        self.turns.append({"role": role, "content": content})
        self._compact()

    def _tokens(self):
        return sum(est_tokens(t["content"]) for t in self.turns) + est_tokens(self.summary)

    def _compact(self):
        evicted = []
        while self._tokens() > self.max_tokens and len(self.turns) > 2:
            evicted.append(self.turns.pop(0))
        if evicted and self.strategy == "summary":
            transcript = "\n".join(f"{t['role']}: {t['content']}" for t in evicted)
            self.summary = llm.ask(
                f"Current summary:\n{self.summary or '(empty)'}\n\nNew lines:\n{transcript}\n\n"
                "Update the summary in <=60 words. KEEP durable facts about the user (name, team, location, "
                "preferences) and open tasks. Drop chit-chat.")

    def messages(self, system: str) -> list[dict]:
        sys_msg = system + (f"\n\nSummary of earlier conversation: {self.summary}" if self.summary else "")
        return [{"role": "system", "content": sys_msg}] + self.turns

# A scripted chat: the important facts come FIRST, then a lot of filler.
SCRIPT = [
    ("user", "Hi, I'm Arjun. I'm on the Payments Platform team, based in Pune. Please keep answers to bullet points."),
    ("assistant", "Nice to meet you, Arjun! Noted: Payments Platform, Pune, bullet points."),
    ("user", "Can you remind me what ledger-sync does at a high level? I keep forgetting the details of the reconciliation flow."),
    ("assistant", "- ledger-sync reconciles merchant balances every five minutes\n- reads pg-ledger, uses cache-pay for idempotency"),
    ("user", "Thanks. Also what time does the Pune badge desk open? I have a visitor tomorrow morning around 9."),
    ("assistant", "- The Pune badge desk opens at 8:30, so a 9:00 visitor is fine."),
    ("user", "Great. Unrelated: any tips for writing a good incident postmortem? Our last one was a bit messy honestly."),
    ("assistant", "- Timeline first\n- Root cause, not blame\n- Clear owners for follow-ups\n- Keep it under two pages"),
]

for strategy in ["window", "summary"]:
    stm = ShortTermMemory(max_tokens=120, strategy=strategy)
    for role, content in SCRIPT:
        stm.add(role, content)
    stm.add("user", "Quick check: what's my name, my team, and how do I like answers formatted?")
    reply = llm.chat(stm.messages("You are a helpful Nimbus Labs assistant.")).content
    show(f"strategy={strategy}  (kept {len(stm.turns)} turns, summary={'yes' if stm.summary else 'no'})", reply)

#%% md
The **window** strategy dropped turn 1, so the agent no longer knows who you are. The **summary** strategy kept it at the cost of one extra LLM call per compaction. Production systems often combine both: a summary, plus the last few turns kept verbatim, plus the long-term memory we build next.

> 🧪 **Try it:** set `max_tokens=60`. How small can the budget get before even the summary loses the preference?

## Part 2 · Long-term memory: semantic, episodic, procedural

These terms come from human memory research:

| Type | Human analogy | Agent example | Typical store |
|---|---|---|---|
| **Semantic** | *knowing that*: "Paris is in France" | user profile, entity facts | key–value / graph / table |
| **Episodic** | *remembering when*: "last Tuesday I…" | past tasks + outcome + lesson | vector store with timestamps |
| **Procedural** | *knowing how*: riding a bike | rules, preferences for *how* to act, refined prompts | instructions in the system prompt |

### 2a. Semantic memory: facts that can be updated

#%% code
class SemanticMemory:
    """(subject, attribute) -> value. New facts overwrite old ones and we keep a history."""
    def __init__(self):
        self.facts: dict[tuple, dict] = {}
        self.history: list[dict] = []

    def extract_and_store(self, text: str, source: str = "chat"):
        known = sorted({f"{s}.{a}" for s, a in self.facts}) or ["(none yet)"]
        out = llm.ask(
            "Extract durable facts worth remembering long-term from the text the USER said (identity, role, team, "
            "location, preferences, ownership). Ignore small talk and one-off requests.\n"
            f"Existing memory keys (subject.attribute): {known}\n"
            "REUSE an existing key when the new fact updates it (refer to the user by their name if known), "
            "so updates overwrite instead of duplicating.\n"
            'Reply JSON: {"facts": [{"subject": "...", "attribute": "snake_case", "value": "..."}]}\n\n'
            f"Text: {text}", json_mode=True)
        for f in out.get("facts", []):
            key = (f["subject"].strip().lower(), f["attribute"].strip().lower())
            old = self.facts.get(key)
            if old and old["value"] != f["value"]:
                self.history.append({"key": key, "old": old["value"], "new": f["value"]})
            self.facts[key] = {"value": f["value"], "source": source, "at": time.strftime("%H:%M:%S")}
        return out.get("facts", [])

    def as_context(self) -> str:
        return "\n".join(f"- {s} · {a}: {v['value']}" for (s, a), v in self.facts.items()) or "(none)"

semantic = SemanticMemory()
print(semantic.extract_and_store("I'm Arjun from Payments Platform, working out of Pune. I prefer bullet points."))
print(semantic.extract_and_store("By the way, what's the weather like?"))          # nothing durable
print(semantic.extract_and_store("Update: I've moved to the Berlin office this month."))
show("semantic memory", semantic.as_context())
show("conflicts resolved (latest wins, history kept)", semantic.history)

#%% md
Notice the **existing keys** in the extraction prompt. Without them the model might file the update as `user.office` next to `arjun.location`, giving two contradictory facts and no conflict detected. Keeping keys consistent is half of semantic memory.

> 💬 **Discuss:** "latest wins" is one **conflict policy**. When would you want *ask the user*, *keep both with timestamps*, or *trust the more authoritative source* instead?

### 2b. Episodic memory: what happened last time

An *episode* records a past task, what we did, the outcome, and the lesson. We store episodes in a vector store, so a new task can recall similar past ones.

#%% code
class EpisodicMemory:
    def __init__(self):
        self.store = VectorStore(llm)
        self.episodes: list[dict] = []

    def record(self, task: str, transcript: str, when: str):
        ep = llm.ask(f"Summarise this agent episode for future reuse.\nTask: {task}\nTranscript: {transcript}\n"
                     'Reply JSON: {"summary": "...", "outcome": "success|failure|partial", "lesson": "one reusable lesson"}',
                     json_mode=True)
        ep.update(task=task, when=when)
        self.episodes.append(ep)
        self.store.add([f"{task}. {ep['summary']} Lesson: {ep['lesson']}"], ids=[f"ep-{len(self.episodes)}"],
                       metas=[ep])
        return ep

    def recall(self, task: str, k: int = 2, min_score: float = 0.3):
        return [h.meta for h in self.store.search(task, k=k) if h.score >= min_score]

episodic = EpisodicMemory()
episodic.record("ledger-sync timeouts in APAC",
                "Saw p99 latency 8s on ledger-sync. Checked pg-ledger CPU: fine. Found connection pool exhausted "
                "(max 20). Raised pool to 60, latency recovered in 5 min.", when="2026-11-03")
episodic.record("search results empty for Initech",
                "atlas-query returned 0 results. vec-prod was healthy. Root cause: atlas-indexer pushed an empty "
                "index. Rolled back index version, results returned.", when="2026-09-03")
episodic.record("FX rates stale on dashboard",
                "fx-rates stale 25 min. Tried restarting fx-rates: no effect. Real cause: upstream heartbeat "
                "missed; re-subscribed to provider feed.", when="2026-11-02")
for e in episodic.episodes:
    print(f"{e['when']}  [{e['outcome']}] {e['task']} → lesson: {e['lesson']}")

#%% code
new_task = "ledger-sync is slow again, reconciliation jobs are taking forever"
recalled = episodic.recall(new_task)
show("recalled episodes", [{k: e[k] for k in ("when", "task", "lesson")} for e in recalled])

answer = llm.ask(f"Past similar episodes:\n{json.dumps(recalled, indent=1)}\n\nNew task: {new_task}\n"
                 "Suggest the first 3 things to check, using past lessons where relevant.")
show("agent with episodic recall", answer)

#%% md
### 2c. Procedural memory: learning *how* to act from feedback

Procedural memory changes **behaviour**, not knowledge. The simplest version is a list of rules that the agent writes itself from feedback, injected into every system prompt. (This is how many coding agents' "memory files" work.)

#%% code
class ProceduralMemory:
    def __init__(self, base: str):
        self.base, self.rules = base, []

    def learn_from_feedback(self, task: str, output: str, feedback: str):
        rule = llm.ask(f"Task: {task}\nAgent output: {output}\nUser feedback: {feedback}\n\n"
                       "Write ONE general, reusable instruction (imperative, <=25 words) so the agent "
                       "does better on similar tasks in future. Instruction only.")
        self.rules.append(rule)
        return rule

    def system_prompt(self) -> str:
        if not self.rules:
            return self.base
        return self.base + "\n\nLearned rules (always follow):\n" + "\n".join(f"- {r}" for r in self.rules)

procedural = ProceduralMemory("You are the Nimbus Labs incident communications assistant.")
inc = next(d for d in KB_DOCS if d["id"] == "inc-2310")["text"]
task = f"Write a public status-page update for this incident:\n{inc}"

v1 = llm.chat([{"role": "system", "content": procedural.system_prompt()}, {"role": "user", "content": task}]).content
show("v1 (no rules)", v1)

rule = procedural.learn_from_feedback(task, v1, "Never name customers on the public status page, and always "
                                                "start with the severity and incident id. Max 3 sentences.")
show("learned rule", rule)

#%% code
# A *different* incident — does the rule generalise?
inc2 = next(d for d in KB_DOCS if d["id"] == "inc-2291")["text"]
v2 = llm.chat([{"role": "system", "content": procedural.system_prompt()},
               {"role": "user", "content": f"Write a public status-page update for this incident:\n{inc2}"}]).content
show("v2 (with learned rule, new incident)", v2)
print("mentions customer name?", "globex" in v2.lower())

#%% md
## Part 3 · Vector memory vs tool memory

*Where* memory lives determines *how* you can get to it:

* **Vector memory**: fuzzy lookup by meaning. Great for "something like this". Bad at exact filters, counts and aggregates.
* **Tool memory**: a database or API the agent queries through a tool (SQL, REST, a calculator over logs). Exact and structured, but you have to know what you're asking for.

Nimbus Labs has a `tickets` table with 60 rows. Let's ask an **aggregate** question both ways. payout-api has more tickets than the vector store will return (k=8).

#%% code
db = make_ticket_db()
print(db.execute("SELECT * FROM tickets LIMIT 5").fetchall())
QUESTION = "How many payout-api tickets are there, and what is their average hours_to_resolve?"
truth = db.execute("SELECT COUNT(*), ROUND(AVG(hours_to_resolve), 2) FROM tickets "
                   "WHERE service='payout-api'").fetchone()
print("\nground truth:", truth)

#%% code
# ❌ Vector memory: embed each row as a sentence, retrieve top-k, let the LLM count
ticket_vs = VectorStore(llm)
ticket_vs.add([f"Ticket {t[0]}: {t[2]} on {t[1]}, opened {t[3]}, resolved in {t[4]}h by {t[5]}" for t in TICKETS],
              ids=[t[0] for t in TICKETS])
hits = ticket_vs.search(QUESTION, k=8)
vec_answer = llm.ask("Rows:\n" + "\n".join(h.text for h in hits) + f"\n\n{QUESTION} Answer with a number and a short reason.")
show("vector-memory answer", vec_answer)

#%% code
# ✅ Tool memory: give the agent a read-only SQL tool
SQL_TOOL = {"type": "function", "function": {
    "name": "run_sql",
    "description": "Run a read-only SQLite SELECT on table tickets(id TEXT, service TEXT, severity TEXT "
                   "['SEV-1','SEV-2','SEV-3'], opened TEXT 'YYYY-MM-DD', hours_to_resolve REAL, owner TEXT).",
    "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}}

def run_sql(sql: str) -> str:
    if not sql.strip().lower().startswith("select"):
        return "ERROR: only SELECT is allowed"          # guardrail: memory tools should be least-privilege
    try:
        rows = db.execute(sql).fetchmany(50)
        return json.dumps(rows)
    except Exception as e:
        return f"ERROR: {e}"

def tool_agent(question: str, tools: list, handlers: dict, max_steps: int = 5, verbose: bool = True):
    messages = [{"role": "system", "content": "Use tools to get exact data. Answer concisely."},
                {"role": "user", "content": question}]
    for _ in range(max_steps):
        msg = llm.chat(messages, tools=tools)
        messages.append(assistant_to_dict(msg))
        if not msg.tool_calls:
            return msg.content
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result = handlers[tc.function.name](**args)
            if verbose: print(f"🛠  {tc.function.name}({args}) → {result[:120]}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    return "(step budget reached)"

show("tool-memory answer", tool_agent(QUESTION, [SQL_TOOL], {"run_sql": run_sql}))

#%% code
# And the reverse: a "why" question that only lives in unstructured text
why_q = "Why were merchant balances double-counted in October?"
show("SQL agent", tool_agent(why_q, [SQL_TOOL], {"run_sql": run_sql}))
kb = build_kb_index(llm)
show("vector memory over the handbook", llm.ask("Context:\n" + "\n".join(h.text for h in kb.search(why_q, k=2))
                                                + f"\n\nQuestion: {why_q}"))

#%% md
| | Vector memory | Tool memory |
|---|---|---|
| Lookup | by similarity | by exact query / API call |
| Good at | "find things like X", unstructured text | counts, filters, joins, live data |
| Fails at | aggregates, exact constraints | fuzzy intent, unknown wording |
| Write path | embed and append | INSERT / API call |

**Rule of thumb:** match the access mechanism to the *shape of the data* and the *shape of the question*. Real agents use both, and deciding between them is Notebook 04.

## Part 4 · Putting it together: memory that survives a restart

A small agent that, on every turn:
1. **reads** procedural rules, semantic facts and similar episodes into the system prompt
2. keeps the recent conversation in **short-term memory**
3. **writes** new durable facts back to semantic memory

…and saves to disk, so a *new* agent object (think: tomorrow's session) can pick up where it left off.

#%% code
import pickle

class MemoryAgent:
    def __init__(self, semantic, episodic, procedural):
        self.semantic, self.episodic, self.procedural = semantic, episodic, procedural
        self.stm = ShortTermMemory(max_tokens=400, strategy="summary")

    def chat(self, user_msg: str) -> str:
        eps = self.episodic.recall(user_msg, k=1)
        system = (self.procedural.system_prompt()
                  + f"\n\nWhat you know about the user and world:\n{self.semantic.as_context()}"
                  + (f"\n\nRelevant past episode: {eps[0]['task']} — lesson: {eps[0]['lesson']}" if eps else ""))
        self.stm.add("user", user_msg)
        reply = llm.chat(self.stm.messages(system)).content
        self.stm.add("assistant", reply)
        self.semantic.extract_and_store(user_msg)            # write path
        return reply

    def save(self, path="agent_memory.pkl"):
        # vectors are kept; the LLM client is not pickled
        state = {"facts": self.semantic.facts, "rules": self.procedural.rules,
                 "episodes": self.episodic.episodes, "ep_matrix": self.episodic.store.matrix,
                 "ep_ids": self.episodic.store.ids, "ep_texts": self.episodic.store.texts}
        pickle.dump(state, open(path, "wb"))

    @classmethod
    def load(cls, path="agent_memory.pkl"):
        s = pickle.load(open(path, "rb"))
        sem = SemanticMemory(); sem.facts = s["facts"]
        epi = EpisodicMemory(); epi.episodes = s["episodes"]
        epi.store.matrix, epi.store.ids, epi.store.texts = s["ep_matrix"], s["ep_ids"], s["ep_texts"]
        epi.store.metas = s["episodes"]
        pro = ProceduralMemory("You are the Nimbus Labs assistant."); pro.rules = s["rules"]
        return cls(sem, epi, pro)

# ---- Session 1 ----
agent = MemoryAgent(SemanticMemory(), episodic, ProceduralMemory("You are the Nimbus Labs assistant."))
print("S1:", agent.chat("Hey, I'm Kavya, SRE on Payments Platform in Pune. I'm on call this week."))
agent.save()

# ---- Session 2: brand-new object, empty short-term memory ----
agent2 = MemoryAgent.load()
print("\nS2:", agent2.chat("Morning! ledger-sync reconciliation looks slow. Remind me who I am and what I should check first?"))

#%% md
### Wrap-up
* **Short-term memory** = what's in the context window now. Manage it with budgets, windows and summaries.
* **Long-term memory** = what you choose to put back in:
  **semantic** (facts, upserted), **episodic** (experiences, recalled by similarity), **procedural** (rules that change behaviour).
* **Vector vs tool** is about **access semantics**: fuzzy versus exact.
* Every memory has a **write policy** (what is worth storing?) and a **read policy** (what is worth recalling *now*?). Notebook 03 is about the read side, and about wiring memory into a planning agent.

### 🏋️ Exercises
1. **Forgetting.** Add a `ttl_days` to episodes and skip expired ones in `recall`. Why might an agent *want* to forget?
2. **Write gating.** Only store a semantic fact if the LLM rates its long-term usefulness ≥ 4/5. How many fewer writes do you get?
3. **Hybrid lookup.** Build a `search_tickets` tool that takes optional exact filters (service, severity, month) *and* a fuzzy text query.

#%% code
# 🏋️ exercise sandbox
