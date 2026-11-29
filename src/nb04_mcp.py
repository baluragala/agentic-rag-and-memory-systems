# TITLE: 04 · MCP overview — memory and tools as standard, pluggable servers
# PACKAGES: "openai>=1.40" numpy "mcp>=2,<3"
#%% md
# 04 · Model Context Protocol (MCP): overview + demo

**Session block 4 of 4 · ~15 min** (agenda: *MCP overview*, conceptual). In class, the **instructor runs this notebook as a demo** while explaining the concepts. Learners repeat it hands-on as a **take-home lab** (~45 min).

| Part | Topic | In class (15 min) | Take-home |
|---|---|---|---|
| 1 | Why MCP: the N×M integration problem; hosts, clients, servers; tools, resources, prompts | ✅ 5 min (slides) | read |
| 2 | Tour of an MCP memory server | ✅ 3 min (scroll through) | write it yourself |
| 3 | Connect: in-process, then over stdio like a real host | ✅ 2 min (run) | ✅ |
| 4 | **Demo:** an OpenAI/Gemini agent using MCP memory across sessions | ✅ 5 min (run) | ✅ + switch providers |
| 5 | The same server in Claude Desktop / Cursor / VS Code; further reading | mention | ✅ |

In Notebook 02, memory was Python objects in *this* notebook. Only this agent could use them, and the integration was hand-written. MCP turns memory (and any tool) into a **server** that *any* MCP-capable agent can discover and use over a standard protocol.

#%% setup
#%% md
## Part 1 · Why MCP?

```
   WITHOUT MCP: every app × every tool = custom glue        WITH MCP: one protocol
   ┌────────┐   ┌────────┐   ┌────────┐                ┌────────┐ ┌────────┐ ┌────────┐
   │ChatApp │   │ IDE    │   │ Agent  │                │ChatApp │ │ IDE    │ │ Agent  │  ← hosts
   └─┬──┬──┬┘   └─┬──┬──┬┘   └─┬──┬──┬┘                └───┬────┘ └───┬────┘ └───┬────┘    (each has an MCP client)
     │  │  └──────┼──┼──┼──────┼──┼──┐                     └──────── MCP ─────────┘
     │  └─────────┼──┼──┼──────┼─┐│  │                     ┌──────────┼───────────┐
   ┌─┴──┐  ┌──────┴┐ ┌┴──┴─┐  ┌─┴─┴┴┐ │                 ┌───┴───┐  ┌───┴───┐   ┌───┴────┐
   │ DB │  │GitHub │ │Slack│  │Memory│ …               │  DB   │  │GitHub │   │ Memory │ ← servers
   └────┘  └───────┘ └─────┘  └──────┘                 └───────┘  └───────┘   └────────┘
            N × M integrations                                  N + M
```

**Roles**
* **Host**: the app the user talks to (Claude Desktop, an IDE, *your agent*)
* **Client**: lives inside the host, keeps one connection per server
* **Server**: exposes capabilities

**What a server exposes**
| Primitive | Who controls it | Example |
|---|---|---|
| **Tools** | the *model* decides to call them | `remember_fact`, `query_tickets` |
| **Resources** | the *app* reads and attaches them as context | `memory://facts` |
| **Prompts** | the *user* picks a template | `/incident_update INC-2291` |

**Transport:** JSON-RPC 2.0 over **stdio** (local subprocess) or **Streamable HTTP** (remote). A tool call on the wire looks like this:
```json
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"recall_facts","arguments":{"subject":"kavya"}}}
```

## Part 2 · Build an MCP memory server

The server stores **semantic facts** and **episodes** in SQLite and exposes the **tickets** table through a read-only SQL tool. That's three memory types from Notebook 02 behind one standard interface.

First, give the server its ticket data:

#%% code
import json, os, sys
json.dump(TICKETS, open("tickets.json", "w"))
os.environ["NIMBUS_MEMORY_DB"] = os.path.abspath("nimbus_memory.db")
if os.path.exists(os.environ["NIMBUS_MEMORY_DB"]):
    os.remove(os.environ["NIMBUS_MEMORY_DB"])        # start the lab with an empty memory
print("ticket rows:", len(TICKETS), "| memory db:", os.path.basename(os.environ["NIMBUS_MEMORY_DB"]))

#%% code
%%writefile nimbus_memory_server.py
"""Nimbus Labs memory server — long-term agent memory exposed over MCP."""
import json, os, re, sqlite3, time
from mcp.server.mcpserver import MCPServer

DB_PATH = os.environ.get("NIMBUS_MEMORY_DB", "nimbus_memory.db")
TICKETS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tickets.json")

mcp = MCPServer(
    "nimbus-memory",
    instructions="Long-term memory for Nimbus Labs agents: user facts (semantic), "
                 "past episodes (episodic) and the tickets table (structured).",
)


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS facts (subject TEXT, attribute TEXT, value TEXT, "
                "updated TEXT, PRIMARY KEY (subject, attribute))")
    con.execute("CREATE TABLE IF NOT EXISTS episodes (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "task TEXT, outcome TEXT, lesson TEXT, at TEXT)")
    if not con.execute("SELECT name FROM sqlite_master WHERE name='tickets'").fetchone():
        con.execute("CREATE TABLE tickets (id TEXT PRIMARY KEY, service TEXT, severity TEXT, "
                    "opened TEXT, hours_to_resolve REAL, owner TEXT)")
        con.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?)", json.load(open(TICKETS_JSON)))
    con.commit()
    return con


# ---------------- tools: the MODEL decides when to call these ----------------
@mcp.tool()
def remember_fact(subject: str, attribute: str, value: str) -> str:
    """Store or update a durable fact, e.g. subject='kavya', attribute='team', value='Payments Platform'.
    The latest value for a (subject, attribute) pair wins."""
    with db() as con:
        con.execute("INSERT OR REPLACE INTO facts VALUES (?,?,?,?)",
                    (subject.strip().lower(), attribute.strip().lower(), value, time.strftime("%Y-%m-%d %H:%M")))
    return f"stored: {subject}.{attribute} = {value}"


@mcp.tool()
def recall_facts(subject: str = "") -> list[dict]:
    """Return stored facts. Pass a subject (e.g. a user's first name) to filter, or '' for all facts."""
    with db() as con:
        q, args = "SELECT subject, attribute, value, updated FROM facts", ()
        if subject:
            q, args = q + " WHERE subject = ?", (subject.strip().lower(),)
        return [dict(zip(["subject", "attribute", "value", "updated"], r)) for r in con.execute(q, args)]


@mcp.tool()
def log_episode(task: str, outcome: str, lesson: str) -> str:
    """Record a finished task as an episode: what the task was, the outcome, and one reusable lesson."""
    with db() as con:
        con.execute("INSERT INTO episodes (task, outcome, lesson, at) VALUES (?,?,?,?)",
                    (task, outcome, lesson, time.strftime("%Y-%m-%d %H:%M")))
    return "episode logged"


@mcp.tool()
def search_episodes(query: str, limit: int = 3) -> list[dict]:
    """Find past episodes relevant to a task (keyword overlap on task + lesson)."""
    words = set(re.findall(r"[a-z0-9-]{3,}", query.lower()))
    with db() as con:
        rows = con.execute("SELECT task, outcome, lesson, at FROM episodes").fetchall()
    scored = sorted(((len(words & set(re.findall(r"[a-z0-9-]{3,}", (r[0] + " " + r[2]).lower()))), r)
                     for r in rows), reverse=True)
    return [dict(zip(["task", "outcome", "lesson", "at"], r)) for s, r in scored[:limit] if s > 0]


@mcp.tool()
def query_tickets(sql: str) -> str:
    """Run a READ-ONLY SQLite SELECT on table tickets(id, service, severity ['SEV-1','SEV-2','SEV-3'],
    opened 'YYYY-MM-DD', hours_to_resolve REAL, owner). Returns JSON rows (max 50)."""
    db().close()  # ensure the table exists
    if not sql.strip().lower().startswith("select"):
        return "ERROR: only SELECT statements are allowed"
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)   # least privilege
    try:
        return json.dumps(con.execute(sql).fetchmany(50))
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        con.close()


# ---------------- resources: the APP reads these as context ----------------
@mcp.resource("memory://facts")
def all_facts() -> str:
    """Every stored fact as JSON — a host can attach this to the prompt up front."""
    return json.dumps(recall_facts(""), indent=1)


# ---------------- prompts: the USER picks these templates ----------------
@mcp.prompt()
def incident_update(incident_id: str) -> str:
    """Draft a public status-page update for an incident."""
    return (f"Draft a public status-page update for {incident_id}. First call recall_facts and "
            f"search_episodes for context. Start with severity and incident id; never name customers.")


if __name__ == "__main__":
    mcp.run()          # stdio transport by default; mcp.run("streamable-http") to serve over HTTP

#%% md
That's the whole server. Things to notice:
* **Docstrings and type hints become the schema** the model sees. Write them for the model.
* `query_tickets` opens the DB **read-only**. A memory server is an attack surface, so expose only what the agent needs.
* None of this code mentions OpenAI or Gemini. The server is **model-agnostic**.

## Part 3 · Connect to the server

### 3a. In-process (quickest way to test a server)

#%% code
import importlib
from mcp import Client, StdioServerParameters
import nimbus_memory_server as srv
importlib.reload(srv)

async with Client(srv.mcp) as client:
    tools = (await client.list_tools()).tools
    print("TOOLS")
    for t in tools:
        print(f"  • {t.name}{list(t.input_schema.get('properties', {}))}: {t.description.splitlines()[0]}")
    print("RESOURCES", [str(r.uri) for r in (await client.list_resources()).resources])
    print("PROMPTS  ", [p.name for p in (await client.list_prompts()).prompts])

    print("\ncall remember_fact →", (await client.call_tool("remember_fact",
          {"subject": "demo", "attribute": "favourite_service", "value": "ledger-sync"})).content[0].text)
    r = await client.call_tool("recall_facts", {"subject": "demo"})
    print("call recall_facts  →", r.structured_content)
    res = await client.read_resource("memory://facts")
    print("read memory://facts →", res.contents[0].text[:120])

#%% md
### 3b. Over stdio, the way Claude Desktop, Cursor or VS Code would run it

The host launches the server as a **subprocess** and exchanges JSON-RPC over stdin/stdout. Nothing is shared in memory: the only link is the protocol.

#%% code
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(command=sys.executable, args=["nimbus_memory_server.py"],
                               env={"NIMBUS_MEMORY_DB": os.environ["NIMBUS_MEMORY_DB"]})

def stdio_server():
    """A fresh stdio transport for SERVER. The server's stderr goes to a log file: in Colab and Jupyter,
    sys.stderr is not a real file (no fileno), so the SDK's default can't hand it to the subprocess."""
    return stdio_client(SERVER, errlog=open("mcp_server.log", "a"))

async with Client(stdio_server()) as client:
    r = await client.call_tool("query_tickets", {"sql": "SELECT service, COUNT(*) FROM tickets GROUP BY service"})
    print("tickets per service:", r.content[0].text)
    r = await client.call_tool("query_tickets", {"sql": "DROP TABLE tickets"})
    print("attempted DROP      :", r.content[0].text)
    p = await client.get_prompt("incident_update", {"incident_id": "INC-2291"})
    print("prompt template     :", p.messages[0].content.text)

#%% md
## Part 4 · Demo: an LLM agent using MCP memory

Now we connect the **model** to the server. The bridge is small:
1. `list_tools()` → convert each MCP tool's JSON schema into the function-calling format (OpenAI and Gemini share it)
2. when the model calls a tool → `client.call_tool(...)` → send the result back

The agent code never hard-codes any tool. Whatever the server exposes, the model sees.

#%% code
def _clean_schema(schema):
    """Drop JSON-schema keys some providers reject (e.g. 'title')."""
    if isinstance(schema, dict):
        return {k: _clean_schema(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_clean_schema(s) for s in schema]
    return schema

def mcp_tools_to_llm(tools) -> list[dict]:
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description or "",
                          "parameters": _clean_schema(t.input_schema)}}
            for t in tools]

def result_text(result) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "text", None)) or "(empty)"

MCP_AGENT_SYSTEM = """You are the Nimbus Labs assistant with long-term memory via tools.
- At the start of a conversation, call recall_facts (no subject) to load what you know.
- When the user tells you durable facts about themselves (name, team, office, preferences, on-call status), store each with remember_fact.
- For past incidents/fixes use search_episodes; for ticket numbers/counts use query_tickets.
- When a task is resolved, log_episode with a reusable lesson.
- Follow the user's stored preferences."""

async def mcp_agent(client, history: list, user_msg: str, max_steps: int = 8) -> str:
    tools = mcp_tools_to_llm((await client.list_tools()).tools)
    if not history:
        history.append({"role": "system", "content": MCP_AGENT_SYSTEM})
    history.append({"role": "user", "content": user_msg})
    for _ in range(max_steps):
        msg = llm.chat(history, tools=tools)
        history.append(assistant_to_dict(msg))
        if not msg.tool_calls:
            return msg.content
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result = result_text(await client.call_tool(tc.function.name, args))
            print(f"   🔌 MCP {tc.function.name}({json.dumps(args)[:90]}) → {result[:90]}")
            history.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    return "(step budget reached)"

#%% code
# ── Session 1: a fresh server process, and an empty memory DB ────────────────
if os.path.exists(os.environ["NIMBUS_MEMORY_DB"]):
    os.remove(os.environ["NIMBUS_MEMORY_DB"])        # drop the 'demo' fact from Part 3
async with Client(stdio_server()) as client:
    h = []
    print("🧑", u := "Hi! I'm Kavya, an SRE on Payments Platform in Pune. I'm on call this week. Keep answers short please.")
    print("🤖", await mcp_agent(client, h, u), "\n")
    print("🧑", u := "Fixed it: ledger-sync was slow because the pg-ledger connection pool was exhausted; raising it to 60 fixed it. Please log that.")
    print("🤖", await mcp_agent(client, h, u))
# the server process exits here; only the SQLite file remains

#%% code
# ── Session 2: new process, new conversation, empty history ────────────────────
async with Client(stdio_server()) as client:
    h = []
    print("🧑", u := "Morning. Who am I, and what's my on-call status?")
    print("🤖", await mcp_agent(client, h, u), "\n")
    print("🧑", u := "ledger-sync looks slow again. Anything we learned last time? Also how many SEV-2 ledger-sync tickets have been opened since October 2026?")
    print("🤖", await mcp_agent(client, h, u))

#%% md
What just happened:
* Session 2 had **no chat history**, yet the agent knew Kavya. It **chose** to call `recall_facts`.
* It used **episodic** memory (`search_episodes`) for the fix and **tool memory** (`query_tickets`) for the count.
* The server is model-agnostic. Re-run this notebook with the other provider (cell 1️⃣) and the same server works unchanged.

> 🧪 **Try it:** switch `PROVIDER` to the other model, re-run cell 3️⃣, then re-run **Session 2 only**. A different model reads memory that the first model wrote.

## Part 5 · Plug the same server into other hosts

Any MCP host can launch this exact file. For example, in **Claude Desktop** (`claude_desktop_config.json`), **Cursor** (`.cursor/mcp.json`) or **VS Code** (`.vscode/mcp.json`, under `"servers"`):

```json
{
  "mcpServers": {
    "nimbus-memory": {
      "command": "python",
      "args": ["/absolute/path/to/nimbus_memory_server.py"],
      "env": {"NIMBUS_MEMORY_DB": "/absolute/path/to/nimbus_memory.db"}
    }
  }
}
```

To serve it **remotely** to many agents, change one line: `mcp.run("streamable-http")`, then connect with `Client("http://host:8000/mcp")`.

> ⚠️ **Security checklist for memory servers:** least-privilege tools (read-only SQL), validate inputs, never return secrets, authenticate HTTP servers, and remember that **anything stored in memory can later be injected into a prompt**. Treat stored memory as untrusted input.

### 📚 Additional reading
* [What is the Model Context Protocol (MCP)?](https://modelcontextprotocol.io/docs/getting-started/intro): official introduction
* [Model Context Protocol on GitHub](https://github.com/modelcontextprotocol): spec, SDKs, reference servers
* [MCP in LangChain](https://docs.langchain.com/oss/python/langchain/mcp): use MCP tools inside LangChain agents
* [Hugging Face MCP Server](https://huggingface.co/docs/hub/hf-mcp-server): a production MCP server you can connect to
* [Hugging Face MCP Course](https://huggingface.co/learn/mcp-course): a free, deeper course

### 🏋️ Take-home exercises
1. **`forget_fact(subject, attribute)`**: add the tool, restart, and ask the agent to forget your office. Did it call the tool without any agent code changes?
2. **Resource-first context.** Instead of letting the model call `recall_facts`, have the *host* read `memory://facts` and put it in the system prompt. Compare tool calls and latency.
3. **Semantic episode search.** Replace keyword overlap in `search_episodes` with embeddings. What new dependency does the server now have, and who pays for it?

#%% code
# 🏋️ exercise sandbox
