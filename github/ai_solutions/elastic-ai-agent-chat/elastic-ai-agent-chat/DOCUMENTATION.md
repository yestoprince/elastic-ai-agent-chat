# Elastic AI Agent — Technical Documentation

> Autonomous Cloud SRE & FinOps Advisor powered by LangGraph, Azure OpenAI, and Ollama.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Project Structure](#3-project-structure)
4. [Prerequisites](#4-prerequisites)
5. [Installation](#5-installation)
6. [Configuration](#6-configuration)
7. [Running the Application](#7-running-the-application)
8. [LLM Routing Strategy](#8-llm-routing-strategy)
9. [Tool Reference](#9-tool-reference)
10. [User Interface](#10-user-interface)
11. [Agent State](#11-agent-state)
12. [Conversation Persistence](#12-conversation-persistence)
13. [Token Usage & Cost Management](#13-token-usage--cost-management)
14. [Extending the Agent](#14-extending-the-agent)
15. [Troubleshooting](#15-troubleshooting)

---

## 1. Overview

The Elastic AI Agent is a Streamlit-based chat application that acts as a Tier-3 SRE and FinOps advisor for Elastic Cloud infrastructure. It connects directly to the Elastic Cloud API and your Elasticsearch clusters to fetch live data, analyse it, and return structured professional reports.

**Key capabilities:**

- Real-time cluster health scoring with actionable remediation steps
- Node-level resource analysis (JVM heap, CPU, disk watermarks)
- Shard allocation diagnostics and recovery monitoring
- Thread pool and ingest pipeline performance analysis
- ILM policy and SLM snapshot health checks
- SIEM security alert review
- Billing trend analysis with month-over-month comparison
- Cost breakdown by resource type (compute, storage, transfer, ML)
- Feature usage audit against licensed tier

---

## 2. Architecture

### LangGraph Agent Graph

```
User Input
    │
    ▼
┌─────────────┐
│ router_node │  ◄── Ollama llama3.1:8b (local, free)
└─────────────┘
    │
    ├── route = "local"  ──────────────────────────────► END
    │   (simple question, answered directly by Ollama)
    │
    └── route = "tools"
            │
            ▼
    ┌──────────────┐
    │ chatbot_node │  ◄── Azure OpenAI (cloud, tool-enabled)
    └──────────────┘
            │
            ├── no tool calls ──────────────────────────► END
            │
            └── tool calls
                    │
                    ▼
            ┌───────────────┐
            │  tools node   │  ◄── 23 Elastic Cloud API tools
            └───────────────┘
                    │
                    └── back to chatbot_node (loop until done)
```

### Technology Stack

| Layer | Technology |
|---|---|
| UI framework | Streamlit |
| Agent framework | LangGraph |
| Local LLM (router + simple Q&A) | Ollama — llama3.1:8b |
| Cloud LLM (tool calls + analysis) | Azure OpenAI |
| Elastic Cloud API client | `requests` (REST) |
| Elasticsearch client | `elasticsearch-py` |
| Conversation persistence | SQLite via `langgraph-checkpoint-sqlite` |
| Environment config | `python-dotenv` |

---

## 3. Project Structure

```
elastic-ai-agent-chat/
├── chatbot_app.py          # Main Streamlit application — UI, agent graph, routing
├── tools.py                # All 23 Elastic Cloud API tool functions
├── state.py                # LangGraph AgentState TypedDict definition
├── .streamlit/
│   └── config.toml         # Streamlit dark theme configuration
├── .env                    # Environment variables (not committed)
├── checkpoints.db          # SQLite conversation memory (auto-created)
└── DOCUMENTATION.md        # This file
```

### File Responsibilities

**`chatbot_app.py`**
- `QUICK_ACTIONS` dict — defines the 10 one-click analysis prompts
- `get_followup_suggestions()` — maps tool calls to contextual follow-up button labels
- `init_agent()` — initialises both LLMs, builds the LangGraph graph, compiles with SQLite checkpointer
- UI renderer — welcome card grid, message history, thinking status box, token badges, sidebar

**`tools.py`**
- All 23 tool functions exposed to the LangGraph `ToolNode`
- `_get_organization_ids()` — internal helper, not exposed as a tool
- All tools return plain Python dicts or JSON strings so the LLM can reason about them

**`state.py`**
- `AgentState` TypedDict — shared state passed between all graph nodes

---

## 4. Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10 + | Tested on 3.13 |
| Ollama | Latest | Must be running locally on port 11434 |
| llama3.1:8b model | — | `ollama pull llama3.1:8b` |
| Azure OpenAI | — | Deployment with GPT-4o or GPT-4 Turbo recommended |
| Elastic Cloud account | — | Platform API key with billing + deployment access |

---

## 5. Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd elastic-ai-agent-chat

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install streamlit \
            langgraph \
            langgraph-checkpoint-sqlite \
            langchain-openai \
            langchain-ollama \
            langchain-core \
            elasticsearch \
            python-dotenv \
            requests

# 4. Pull the local model
ollama pull llama3.1:8b

# 5. Copy and fill in your environment variables
cp .env.example .env   # or create .env from scratch — see §6
```

---

## 6. Configuration

Create a `.env` file in the project root with the following keys:

```env
# ── Azure OpenAI ──────────────────────────────────────────────
AZURE_OPENAI_API_KEY=<your-azure-openai-api-key>
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=<your-deployment-name>   # e.g. gpt-4o
AZURE_OPENAI_API_VERSION=2024-08-01-preview

# ── Elastic Cloud (cluster-level) ─────────────────────────────
CLOUD_ID=<your-cloud-id>
API_KEY=<cluster-api-key>                  # Used by elasticsearch-py client

# ── Elastic Cloud Platform API ────────────────────────────────
# Requires Organisation Admin or Billing Viewer role
ELASTIC_PLATFORM_API_KEY=<platform-api-key>
ORGANIZATION_ID=<your-org-id>              # Optional — auto-discovered if omitted

# ── LangSmith Tracing (optional) ──────────────────────────────
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=<your-langsmith-key>
LANGCHAIN_PROJECT=elastic-ai-agent
```

### API Key Permission Requirements

| Key | Required Permissions |
|---|---|
| `ELASTIC_PLATFORM_API_KEY` | Deployment Viewer, Billing Viewer, Organization Viewer |
| `API_KEY` (cluster) | `monitor`, `read_ilm`, `manage_slm`, `.alerts-*` read |

---

## 7. Running the Application

```bash
# Start Ollama (if not already running as a service)
ollama serve

# In a separate terminal, launch the Streamlit app
streamlit run chatbot_app.py

# The app will open at http://localhost:8501
```

To run on a custom port:

```bash
streamlit run chatbot_app.py --server.port 8080
```

---

## 8. LLM Routing Strategy

Every user message first passes through the **router node**, which uses the local Ollama model to classify intent.

### Routing Decision

| Question type | Routed to | Cost |
|---|---|---|
| Greetings, general Elasticsearch knowledge, how-to explanations | Ollama llama3.1:8b | Free |
| Anything requiring live Elastic Cloud data | Azure OpenAI + tools | Cloud tokens |

### How routing works

1. Ollama receives the message with a classification prompt
2. If the question can be answered from general knowledge, Ollama answers directly and the graph exits — **zero cloud tokens consumed**
3. If the question needs live data, Ollama returns the single token `NEEDS_TOOLS` and the graph hands off to Azure OpenAI
4. If Ollama is unreachable, the router falls back to Azure OpenAI silently

### Fallback behaviour

| Failure scenario | Result |
|---|---|
| Ollama not running | Falls back to Azure OpenAI for all queries |
| Azure OpenAI timeout | Surface error to user |
| Tool API call fails | Tool returns `{"error": "..."}` — LLM reports the failure gracefully |

---

## 9. Tool Reference

The agent has **23 tools** across four categories. All tools communicate via the Elastic Cloud proxy REST API (`https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/...`).

### 9.1 Deployment & Cluster Discovery

| Tool | Parameters | Description |
|---|---|---|
| `get_cloud_deployments` | — | Lists all Elastic Cloud deployments with name, ID, and health status |
| `get_deployment_health` | `deployment_id` | Full health report from the Elastic Cloud `/health_report` endpoint |
| `get_cluster_stats` | `deployment_id` | Cluster-wide aggregated stats: total docs, store size, shard counts, JVM heap |

### 9.2 End-to-End Health

| Tool | Parameters | Description |
|---|---|---|
| `run_full_health_check` | `deployment_id` | **Hero health tool.** Calls 5 APIs (cluster health, node JVM/CPU, disk allocation, pending tasks, ILM errors), computes a health score 0–100, returns a prioritised issue list with severity tags and `overall_status: healthy / degraded / critical` |
| `get_node_stats` | `deployment_id` | CPU percent, JVM heap percent, and 1m load average per node |
| `get_shard_status` | `deployment_id` | All non-STARTED shards (unassigned, relocating, initialising) |
| `get_disk_allocation` | `deployment_id` | Disk used, available, percent, and shard count per node |
| `get_pending_tasks` | `deployment_id` | Cluster-level pending task queue — non-empty queue indicates master pressure |
| `get_recovery_status` | `deployment_id` | Active shard recovery operations with stage, progress %, and ETA |
| `get_thread_pool_stats` | `deployment_id` | Queue depth and rejection counts for bulk, write, search, get, and analyze pools |
| `get_long_running_tasks` | `deployment_id`, `min_duration_seconds=30` | Tasks running longer than the threshold — surfaces stuck reindexing or runaway queries |

### 9.3 Data Management & Ingest

| Tool | Parameters | Description |
|---|---|---|
| `get_index_stats` | `deployment_id`, `top_n=10` | Top N user indices by disk size with doc count, health, and shard config |
| `get_ilm_status` | `deployment_id` | Indices with ILM step in ERROR state only |
| `get_snapshot_status` | `deployment_id` | SLM policy health: last success, last failure, snapshot counts |
| `get_ingest_pipeline_stats` | `deployment_id` | Per-pipeline document count, failure count, failure rate %, and avg processing time |

### 9.4 Security & Compliance

| Tool | Parameters | Description |
|---|---|---|
| `get_security_alerts` | `deployment_id`, `limit=5` | Most recent SIEM detection alerts from `.alerts-security.alerts-default` |
| `get_license_and_usage` | `deployment_id` | License tier, status, and expiry date |
| `audit_feature_usage` | `deployment_id` | ML job counts, ILM/SLM stats, vector search models, security config, and health API indicators |

### 9.5 Billing & FinOps

| Tool | Parameters | Description |
|---|---|---|
| `get_billing_details` | `dep_id`, `organization_id`, `start_date`, `end_date` | Summary billing per deployment with optional date range filter |
| `get_itemized_billing_details` | `organization_id`, `deployment_id`, `start_date`, `end_date` | Line-item billing for a specific deployment |
| `get_billing_trend` | `organization_id`, `months=3` | Month-over-month cost breakdown for the last N months with MoM % delta |
| `get_organization_cost_summary` | `organization_id` | Current month vs previous month: total spend, top 5 deployments, MoM change % |
| `get_cost_breakdown_by_type` | `organization_id`, `deployment_id`, `start_date`, `end_date` | Itemized costs grouped by resource type: compute, storage, data transfer, snapshots, ML |

---

## 10. User Interface

### Sidebar — SRE Control Plane

| Element | Purpose |
|---|---|
| Session ID | Unique conversation thread identifier (used as LangGraph `thread_id`) |
| Cloud Token Usage | Live counter of input / output tokens consumed by Azure OpenAI this session |
| Reset Conversation | Clears message history, generates new session ID, resets token counters |
| Quick Analysis buttons | 10 one-click expert prompts — each fires a pre-written question into the chat |
| Available Tools list | Reference of all 23 tools grouped by category |

### Main Chat Area

**Empty state (no messages)**
A 3-column card grid shows all Quick Analysis options with icons and a short description. Click "Run analysis →" on any card to start.

**Active conversation**
Standard chat interface. The user message and assistant response appear as cards. After each assistant response:

- A **thinking status box** shows what the agent did:
  - `🤔 Routing your question...`
  - `🏠 Ollama llama3.1:8b is thinking...` or `☁️ Escalating to Azure OpenAI...`
  - `🔧 Calling \`tool_name\`` for each tool invoked
  - `✍️ Writing response...`
  - `✅ Analysis complete` (collapses with green tick)

- The **full response** renders below the collapsed status box in structured markdown.

- A **source badge** shows which LLM handled the response and token counts:
  - `🏠 Ollama llama3.1:8b — no cloud tokens used · 312 tokens generated`
  - `☁️ Azure OpenAI · 4 tool(s) called · 1,842 in / 487 out tokens`

- **Follow-up suggestion buttons** appear only after a button-triggered analysis (not after typed messages). They are contextual — the suggestions change based on which tools were called.

**Chat input**
The `st.chat_input` bar is always visible and interactive regardless of what else is happening on the page.

### Response Format

The Azure OpenAI agent is instructed to format every response with these sections:

| Section | Content |
|---|---|
| **Status** | One-line summary with severity badge: 🟢 Healthy / 🟡 Warning / 🔴 Critical |
| **Findings** | Bullet list of specific observations with exact values from tool output |
| **Analysis** | Root-cause reasoning — the *why* behind the numbers |
| **Risk** | Impact level (Low / Medium / High / Critical) and what is at risk |
| **Recommended Actions** | Numbered, priority-ordered list with specific API calls or console steps |
| **Monitor** | Metrics to watch to confirm the fix worked |

P1 risks (data loss, cluster unavailability) are flagged at the top as:
> **🚨 P1 RISK — description**

---

## 11. Agent State

Defined in `state.py`:

```python
class AgentState(TypedDict):
    messages: Annotated[List, add_messages]  # Full conversation history
    available_deployments: List[dict]         # Populated after get_cloud_deployments
    selected_deployment_id: str               # Active deployment context
    choice: str                               # User selection (if applicable)
    cluster_health: str                       # Last known cluster status
    unassigned_shards: int                    # Last known unassigned shard count
    metrics: dict                             # Arbitrary metrics store
    route: str                                # "local" | "tools" — set by router_node
```

The `messages` field uses LangGraph's `add_messages` reducer, which appends new messages rather than replacing the list. All other fields use last-write-wins semantics.

---

## 12. Conversation Persistence

Conversation history is stored in `checkpoints.db` (SQLite) using `langgraph-checkpoint-sqlite`. Each conversation is keyed by `thread_id` (a UUID stored in `st.session_state`).

- The SQLite connection uses `check_same_thread=False` to support Streamlit's threaded execution model
- The `@st.cache_resource` decorator ensures the agent and database connection are initialised once per server process, not once per browser session
- Clicking **Reset Conversation** generates a new `thread_id` — the old thread's data remains in the database but is no longer referenced

To clear all persisted history:

```bash
rm checkpoints.db checkpoints.db-shm checkpoints.db-wal
```

---

## 13. Token Usage & Cost Management

### Per-response tracking

Token counts are extracted from the LangChain message metadata after each agent run:

| LLM | Source field | Fields used |
|---|---|---|
| Azure OpenAI | `AIMessage.usage_metadata` | `input_tokens`, `output_tokens` |
| Ollama | `AIMessage.response_metadata` | `prompt_eval_count`, `eval_count` |

### Session accumulation

Only cloud (Azure OpenAI) tokens are added to the session counter. Ollama tokens are shown per-response but not accumulated, since they carry no monetary cost.

### Cost optimisation by design

The dual-LLM routing strategy means:
- General questions, greetings, and Elasticsearch knowledge questions cost **zero cloud tokens**
- Only queries that genuinely need live Elastic Cloud data consume Azure OpenAI tokens
- A typical SRE session mixing general and data questions can reduce cloud token usage by 40–60% compared to routing everything to OpenAI

---

## 14. Extending the Agent

### Adding a new tool

1. Define the function in `tools.py`. Follow the existing pattern:
   - Use `os.getenv("ELASTIC_PLATFORM_API_KEY")` for authentication
   - Include `"X-Management-Request": "true"` header for proxy calls
   - Return a plain dict or JSON string — never raise unhandled exceptions
   - Write a clear docstring (the LLM uses it to decide when to call the tool)

```python
def get_my_new_tool(deployment_id: str) -> dict:
    """
    One-sentence description of what data this returns and when to use it.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_your/endpoint"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        return response.json()
    except Exception as e:
        return {"error": str(e)}
```

2. Import it in `chatbot_app.py` and add it to the `tools` list inside `init_agent()`.

3. Optionally add a follow-up suggestion for it in `get_followup_suggestions()`.

### Adding a Quick Analysis prompt

Add an entry to the `QUICK_ACTIONS` dict in `chatbot_app.py`:

```python
"My New Analysis": (
    "The full prompt text the agent receives when this is clicked.",
    "🔭",                           # Emoji icon
    "Short description for the card",
),
```

The entry automatically appears in both the sidebar buttons and the welcome card grid.

### Swapping the local model

Change the model name in `init_agent()`:

```python
ollama_llm = ChatOllama(model="llama3.2:3b", temperature=0)   # lighter
ollama_llm = ChatOllama(model="mistral:7b", temperature=0)    # alternative
```

A smaller model reduces routing latency; a larger one improves the quality of locally-answered responses.

### Swapping Azure OpenAI for another provider

Replace `AzureChatOpenAI` with any LangChain-compatible chat model that supports tool calling:

```python
# OpenAI directly
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", api_key=os.getenv("OPENAI_API_KEY"))

# Anthropic Claude
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-opus-4-7", api_key=os.getenv("ANTHROPIC_API_KEY"))
```

---

## 15. Troubleshooting

### App starts but Ollama responses are empty

Ensure Ollama is running: `ollama serve`. Verify the model is pulled: `ollama list`. The router node catches connection errors and silently falls back to Azure OpenAI, so missing Ollama responses won't crash the app — but you will see every query routed to the cloud.

### `NEEDS_TOOLS` appearing in the chat response

The local model returned the routing token in its response text rather than as a standalone token. This indicates the llama3.1:8b model is not following the router prompt precisely. Try a larger Ollama model or tighten the router prompt's few-shot examples.

### Tool calls return `{"error": "API returned 403"}`

The `ELASTIC_PLATFORM_API_KEY` lacks the required permissions. Check the permission table in §6.

### Tool calls return `{"error": "API returned 404"}` for billing endpoints

The organization ID was not found. Set `ORGANIZATION_ID` in `.env` or ensure your platform API key has Organisation Viewer access so `_get_organization_ids()` can auto-discover it.

### `checkpoints.db` grows unbounded

The SQLite checkpoint store retains all conversation threads indefinitely. Delete the file to reset, or implement periodic cleanup:

```bash
# Safe to delete when the app is not running
rm checkpoints.db checkpoints.db-shm checkpoints.db-wal
```

### Status box does not collapse after the response

This is a known Streamlit rendering edge case when `st.status` is used with very long streaming outputs. Refreshing the page resolves it — the response is already saved to `st.session_state.messages`.

### Streamlit version compatibility

The `st.status` widget and `st.container(border=True)` require **Streamlit ≥ 1.28**. Upgrade if needed:

```bash
pip install --upgrade streamlit
```
