# =====================================================================
#  Nimbus Labs lab runtime — shared by all four notebooks
#  (inlined into each notebook by scripts/build_notebooks.py)
#
#  1. LLM      — one wrapper, two providers (OpenAI or Gemini)
#  2. VectorStore — a 40-line numpy vector index (no external DB)
#  3. KB_DOCS  — the Nimbus Labs internal handbook (our RAG corpus)
#  4. TICKETS  — a small SQLite ticket table (structured "tool memory")
#  5. helpers  — pretty printing, scoring
# =====================================================================
from __future__ import annotations

import json, os, re, sqlite3, textwrap, time, random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from openai import OpenAI
import logging
logging.getLogger("httpx").setLevel(logging.WARNING)   # keep notebook output readable

# ---------------------------------------------------------------------
# 1. LLM — OpenAI or Gemini behind one interface
# ---------------------------------------------------------------------
# Gemini exposes an OpenAI-compatible endpoint, so ONE client library
# (`openai`) talks to both. Only the base_url, key and model names change.
PROVIDERS = {
    "openai": {
        "key_env": "OPENAI_API_KEY",
        "base_url": None,
        "chat_model": "gpt-5.4-mini",
        "embed_model": "text-embedding-3-small",
    },
    "gemini": {
        "key_env": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "chat_model": "gemini-3.5-flash",
        "embed_model": "gemini-embedding-001",
    },
}


def _get_key(name: str) -> str:
    """Colab Secrets -> environment variable -> interactive prompt."""
    try:  # Colab: left sidebar -> 🔑 Secrets -> add OPENAI_API_KEY / GEMINI_API_KEY
        from google.colab import userdata  # type: ignore
        key = userdata.get(name)
        if key:
            return key
    except Exception:
        pass
    if os.environ.get(name):
        return os.environ[name]
    from getpass import getpass
    return getpass(f"Paste your {name}: ")


class LLM:
    """Tiny provider-agnostic wrapper. Tracks calls and tokens so we can
    compare strategies on cost, not just on answers."""

    def __init__(self, provider: str = "openai", chat_model: str | None = None,
                 embed_model: str | None = None):
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {list(PROVIDERS)}")
        cfg = PROVIDERS[provider]
        self.provider = provider
        self.chat_model = chat_model or cfg["chat_model"]
        self.embed_model = embed_model or cfg["embed_model"]
        self.client = OpenAI(api_key=_get_key(cfg["key_env"]), base_url=cfg["base_url"],
                             timeout=90, max_retries=1)   # fail fast on a hung request; _retry handles it
        self.reset_usage()

    # -- bookkeeping ---------------------------------------------------
    def reset_usage(self):
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "embed_calls": 0}

    def _retry(self, fn, *a, **kw):
        for attempt in range(6):
            try:
                return fn(*a, **kw)
            except Exception as e:  # rate limits / transient 5xx
                msg = str(e).lower()
                transient = any(s in msg for s in ("429", "rate", "quota", "overloaded",
                                                   "503", "500", "502", "unavailable", "timeout",
                                                   "timed out", "connection"))
                if not transient or attempt == 5:
                    raise
                wait = min(60, 2 ** attempt * 2) + random.random()
                print(f"   ⏳ transient error ({type(e).__name__}); retrying in {wait:.0f}s")
                time.sleep(wait)

    # -- chat ----------------------------------------------------------
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False, temperature: float = 0):
        """Returns the raw assistant message (has .content and .tool_calls)."""
        kw: dict[str, Any] = {"model": self.chat_model, "messages": messages,
                              "temperature": temperature}
        if tools:
            kw["tools"] = tools
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        resp = self._retry(self.client.chat.completions.create, **kw)
        self.usage["calls"] += 1
        if resp.usage:
            self.usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
            self.usage["completion_tokens"] += resp.usage.completion_tokens or 0
        return resp.choices[0].message

    def ask(self, prompt: str, system: str | None = None, json_mode: bool = False):
        """One-shot convenience: str in -> str (or dict if json_mode) out."""
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        out = self.chat(msgs, json_mode=json_mode).content or ""
        return parse_json(out) if json_mode else out.strip()

    # -- embeddings ----------------------------------------------------
    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), 96):  # stay under per-request batch limits
            batch = texts[i:i + 96]
            resp = self._retry(self.client.embeddings.create, model=self.embed_model, input=batch)
            self.usage["embed_calls"] += 1
            vecs.extend(d.embedding for d in resp.data)
        arr = np.array(vecs, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)  # unit length -> dot = cosine

    def __repr__(self):
        return f"LLM(provider={self.provider!r}, chat={self.chat_model!r}, embed={self.embed_model!r})"


def parse_json(text: str):
    """Models occasionally wrap JSON in ```json fences — strip them."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", text, re.S)
        return json.loads(m.group(0)) if m else {}


def assistant_to_dict(msg) -> dict:
    """Convert an assistant message object to a dict we can append to history.
    (exclude_none keeps provider-specific fields such as Gemini thought
    signatures, which must be echoed back on the next tool-calling turn.)"""
    return msg.model_dump(exclude_none=True)


# ---------------------------------------------------------------------
# 2. VectorStore — brute-force cosine search with numpy
# ---------------------------------------------------------------------
@dataclass
class Hit:
    id: str
    text: str
    score: float
    meta: dict = field(default_factory=dict)

    def __repr__(self):
        return f"Hit({self.id}, score={self.score:.3f}, {self.text[:60]!r}…)"


class VectorStore:
    """Good enough for thousands of items. Swap for Chroma/FAISS/pgvector in prod —
    the interface (add / search) stays the same."""

    def __init__(self, llm: LLM):
        self.llm = llm
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.metas: list[dict] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, texts: list[str], ids: list[str] | None = None, metas: list[dict] | None = None):
        if not texts:
            return
        ids = ids or [f"item-{len(self.ids) + i}" for i in range(len(texts))]
        metas = metas or [{} for _ in texts]
        vecs = self.llm.embed(texts)
        self.matrix = vecs if self.matrix.size == 0 else np.vstack([self.matrix, vecs])
        self.ids += ids; self.texts += texts; self.metas += metas

    def search(self, query: str, k: int = 3, where: dict | None = None) -> list[Hit]:
        if not self.ids:
            return []
        q = self.llm.embed([query])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)
        hits = []
        for i in order:
            if where and any(self.metas[i].get(k_) != v for k_, v in where.items()):
                continue
            hits.append(Hit(self.ids[i], self.texts[i], float(scores[i]), self.metas[i]))
            if len(hits) == k:
                break
        return hits

    def __len__(self):
        return len(self.ids)


# ---------------------------------------------------------------------
# 3. KB_DOCS — Nimbus Labs internal handbook (fictional company)
# ---------------------------------------------------------------------
# Facts are deliberately spread across documents so that many questions
# need 2-3 "hops". A few near-duplicates and a superseded policy are
# planted as distractors.
KB_DOCS = [
    # ---- people -------------------------------------------------------
    {"id": "people-priya-raman", "title": "Profile: Priya Raman",
     "text": "Priya Raman is a Staff Site Reliability Engineer on the Payments Platform team. "
             "She works from the Pune office and is the primary on-call for payment services in the APAC rotation."},
    {"id": "people-priya-rao", "title": "Profile: Priya Rao",
     "text": "Priya Rao is a Product Designer on the Atlas Search team. She works from the Berlin office "
             "and leads design for the search results page."},
    {"id": "people-daniel-okafor", "title": "Profile: Daniel Okafor",
     "text": "Daniel Okafor is the Engineering Manager of the Payments Platform team. He works from the "
             "Lagos office and has been at Nimbus Labs since 2019."},
    {"id": "people-meera-iyer", "title": "Profile: Meera Iyer",
     "text": "Meera Iyer is an Engineering Manager and the lead of the Atlas Search team. She works from the "
             "Bengaluru office."},
    {"id": "people-tom-becker", "title": "Profile: Tom Becker",
     "text": "Tom Becker is the Director of Engineering for Core Infrastructure. He works from the Berlin office "
             "and is the escalation point for all Core Infrastructure teams."},
    {"id": "people-lena-park", "title": "Profile: Lena Park",
     "text": "Lena Park is a Senior Backend Engineer on the Atlas Search team, based in the Seoul office. "
             "She maintains the query-understanding service."},
    # ---- teams --------------------------------------------------------
    {"id": "team-payments-platform", "title": "Team: Payments Platform",
     "text": "The Payments Platform team owns the services ledger-sync, payout-api and fx-rates. "
             "The team is managed by Daniel Okafor and sits in the Core Infrastructure org."},
    {"id": "team-atlas-search", "title": "Team: Atlas Search",
     "text": "The Atlas Search team owns the services atlas-query, atlas-indexer and query-understanding. "
             "The team is led by Meera Iyer and sits in the Product Engineering org."},
    # ---- services / infra ---------------------------------------------
    {"id": "svc-ledger-sync", "title": "Service: ledger-sync",
     "text": "ledger-sync reconciles merchant balances every five minutes. It reads from the Postgres cluster "
             "pg-ledger and uses the Redis cache 'cache-pay' for idempotency keys."},
    {"id": "svc-atlas-query", "title": "Service: atlas-query",
     "text": "atlas-query serves search requests for the customer dashboard. It stores embeddings in the "
             "Qdrant vector database cluster 'vec-prod' and falls back to keyword search when vec-prod is degraded."},
    {"id": "infra-costs-2026", "title": "Infrastructure costs (monthly, 2026)",
     "text": "Monthly infrastructure cost by resource: Qdrant cluster vec-prod costs $4,200 per month. "
             "Redis cache cache-pay costs $1,850 per month. Postgres cluster pg-ledger costs $3,100 per month. "
             "Redis cache cache-search costs $900 per month."},
    # ---- incidents ----------------------------------------------------
    {"id": "inc-2275", "title": "Incident INC-2275 (SEV-1)",
     "text": "INC-2275, SEV-1, opened 3 September 2026. Search results were empty for 40 minutes after a bad "
             "index rollout in atlas-indexer. Affected customer: Initech. The fix was led by Lena Park."},
    {"id": "inc-2291", "title": "Incident INC-2291 (SEV-1)",
     "text": "INC-2291, SEV-1, opened 14 October 2026. Merchant balances were double-counted for 2 hours. "
             "Root cause: a race condition in ledger-sync during a Redis failover. Affected customer: Globex. "
             "The fix was led by Priya Raman."},
    {"id": "inc-2310", "title": "Incident INC-2310 (SEV-2)",
     "text": "INC-2310, SEV-2, opened 2 November 2026. FX rates were stale for 25 minutes because the fx-rates "
             "service missed an upstream heartbeat. Affected customer: Umbrella Corp. The fix was led by Priya Raman."},
    # ---- customers ----------------------------------------------------
    {"id": "cust-globex", "title": "Customer: Globex",
     "text": "Globex is an Enterprise Platinum customer since 2021. Platinum customers get a named technical "
             "account manager and a 99.99% uptime SLA."},
    {"id": "cust-initech", "title": "Customer: Initech",
     "text": "Initech is an Enterprise Gold customer since 2023. Gold customers get a 99.9% uptime SLA."},
    {"id": "cust-umbrella", "title": "Customer: Umbrella Corp",
     "text": "Umbrella Corp is a Growth tier customer since 2025. Growth customers receive business-hours support."},
    # ---- policies -----------------------------------------------------
    {"id": "policy-deploy-v2", "title": "Production deploy policy (v2, current)",
     "text": "Current policy, effective 1 July 2026. Production deploys on Fridays require approval from a "
             "Director or above. Monday to Thursday deploys need one peer review. This version supersedes v1."},
    {"id": "policy-deploy-v1", "title": "Production deploy policy (v1, SUPERSEDED)",
     "text": "SUPERSEDED on 1 July 2026 — do not use. Under v1, any Engineering Manager could approve a Friday "
             "production deploy on their own."},
    {"id": "policy-oncall", "title": "On-call and escalation policy",
     "text": "SEV-1 incidents must be acknowledged within 15 minutes and escalated to the owning team's "
             "Director within 30 minutes. SEV-2 incidents must be acknowledged within 1 hour."},
    {"id": "policy-sla-credits", "title": "SLA credit policy",
     "text": "If a monthly uptime SLA is breached, Platinum customers receive a 25% service credit, Gold "
             "customers a 10% credit, and Growth customers no credit."},
    # ---- offices (distractor-rich) -------------------------------------
    {"id": "office-pune", "title": "Office: Pune",
     "text": "The Pune office is in Baner and hosts SRE and Payments engineers. Its on-site badge desk opens at 8:30."},
    {"id": "office-berlin", "title": "Office: Berlin",
     "text": "The Berlin office is in Kreuzberg and hosts Design and Core Infrastructure leadership."},
    {"id": "office-lagos", "title": "Office: Lagos",
     "text": "The Lagos office opened in 2019 in Victoria Island and hosts Payments engineering."},
]

# Evaluation questions: answer must contain ALL of `expect` (case-insensitive).
# `gold` = the documents a perfect retriever would surface.
EVAL_QUESTIONS = [
    {"q": "What is the acknowledgement deadline for SEV-1 incidents?",
     "expect": ["15 minutes"], "hops": 1, "gold": ["policy-oncall"]},
    {"q": "Which office does the engineer who led the fix for INC-2291 work from?",
     "expect": ["Pune"], "hops": 2, "gold": ["inc-2291", "people-priya-raman"]},
    {"q": "Who manages the team that owns the service that caused INC-2291?",
     "expect": ["Daniel Okafor"], "hops": 3, "gold": ["inc-2291", "team-payments-platform"]},
    {"q": "Which costs more per month: the vector database used by atlas-query or the Redis cache used by ledger-sync? Give both amounts.",
     "expect": ["4,200", "1,850"], "hops": 3, "gold": ["svc-atlas-query", "svc-ledger-sync", "infra-costs-2026"]},
    {"q": "Can the lead of the Atlas Search team approve a Friday production deploy on her own?",
     "expect": ["no", "director"], "hops": 3, "gold": ["team-atlas-search", "people-meera-iyer", "policy-deploy-v2"]},
    {"q": "What SLA credit percentage would the customer affected by INC-2291 receive if their SLA were breached?",
     "expect": ["25%"], "hops": 3, "gold": ["inc-2291", "cust-globex", "policy-sla-credits"]},
]


# ---------------------------------------------------------------------
# 4. TICKETS — a structured table for "tool memory" (SQL)
# ---------------------------------------------------------------------
def _make_tickets(n: int = 60, seed: int = 7):
    rng = random.Random(seed)
    services = ["ledger-sync", "payout-api", "fx-rates", "atlas-query", "atlas-indexer", "query-understanding"]
    owners = {"ledger-sync": "Priya Raman", "payout-api": "Daniel Okafor", "fx-rates": "Priya Raman",
              "atlas-query": "Lena Park", "atlas-indexer": "Lena Park", "query-understanding": "Meera Iyer"}
    rows = []
    for i in range(n):
        svc = rng.choice(services)
        month = rng.choice([9, 10, 11])
        day = rng.randint(1, 28)
        sev = rng.choices(["SEV-1", "SEV-2", "SEV-3"], weights=[1, 3, 6])[0]
        hours = round(rng.uniform(0.3, 9.0), 1)
        rows.append((f"TCK-{1000 + i}", svc, sev, f"2026-{month:02d}-{day:02d}", hours, owners[svc]))
    return rows


TICKETS = _make_tickets()


def make_ticket_db(path: str = ":memory:") -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False)
    con.execute("DROP TABLE IF EXISTS tickets")
    con.execute("CREATE TABLE tickets (id TEXT PRIMARY KEY, service TEXT, severity TEXT, "
                "opened TEXT, hours_to_resolve REAL, owner TEXT)")
    con.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?)", TICKETS)
    con.commit()
    return con


# ---------------------------------------------------------------------
# 5. helpers
# ---------------------------------------------------------------------
def kb_text(doc: dict) -> str:
    return f"[{doc['id']}] {doc['title']}\n{doc['text']}"


def build_kb_index(llm: LLM) -> VectorStore:
    vs = VectorStore(llm)
    vs.add([f"{d['title']}. {d['text']}" for d in KB_DOCS], ids=[d["id"] for d in KB_DOCS],
           metas=[{"title": d["title"]} for d in KB_DOCS])
    return vs


def is_correct(answer: str, expect: list[str]) -> bool:
    a = (answer or "").lower().replace(" ", " ")
    return all(e.lower() in a for e in expect)


def gold_recall(retrieved_ids, gold: list[str]) -> float:
    """Fraction of the gold documents that were actually retrieved."""
    got = set(retrieved_ids)
    return sum(g in got for g in gold) / len(gold)


def print_hits(hits: list[Hit]):
    for h in hits:
        print(f"   {h.score:.3f}  {h.id:<24} {h.text[:70]}…")


def show(title: str, body: Any = "", width: int = 100):
    print(f"\n── {title} " + "─" * max(0, width - len(title) - 4))
    if body != "":
        text = body if isinstance(body, str) else json.dumps(body, indent=2, default=str)
        print(textwrap.indent(text, "  "))


def usage_delta(llm: LLM, before: dict) -> dict:
    return {k: llm.usage[k] - before.get(k, 0) for k in llm.usage}


def est_tokens(text: str) -> int:
    """~4 characters per token — fine for budgeting demos."""
    return max(1, len(text) // 4)
