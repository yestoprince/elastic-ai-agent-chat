import streamlit as st
import uuid
import sqlite3
import os
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import AzureChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Import your custom state and tools
from state import AgentState
from tools import (
    get_cloud_deployments,
    get_deployment_health,
    get_billing_details,
    get_itemized_billing_details,
    get_shard_status,
    get_node_stats,
    get_disk_allocation,
    get_security_alerts,
    get_license_and_usage,
    get_ilm_status,
    audit_feature_usage,
    get_index_stats,
    get_pending_tasks,
    get_snapshot_status,
    get_long_running_tasks,
    # Health
    run_full_health_check,
    get_thread_pool_stats,
    get_ingest_pipeline_stats,
    get_cluster_stats,
    get_recovery_status,
    # Billing
    get_billing_trend,
    get_organization_cost_summary,
    get_cost_breakdown_by_type,
)

load_dotenv()

# Module-level so both sidebar and welcome screen can reference it
QUICK_ACTIONS = {
    "Full Cluster Health Report": (
        "Run a full cluster health report across all my deployments. "
        "Check node stats, shard status, disk allocation, and pending tasks. "
        "Summarise findings with risk levels and prioritised actions.",
        "🏥",
        "Nodes · Shards · Disk · Pending tasks",
    ),
    "Billing & Cost Breakdown": (
        "Give me a detailed billing breakdown for this month. "
        "Identify the highest-cost deployments and flag any anomalies or "
        "cost optimisation opportunities.",
        "💰",
        "Monthly costs · Anomalies · Optimisation",
    ),
    "Security Posture Review": (
        "Review the security posture of my deployments. Check recent SIEM alerts, "
        "license tier, API key usage, and SAML configuration. "
        "Highlight any gaps or misconfigurations.",
        "🔒",
        "SIEM alerts · License · Auth config",
    ),
    "ILM & Snapshot Health": (
        "Check ILM policy status and SLM snapshot health across my deployments. "
        "Identify any failed policies, missing snapshots, or data-protection gaps.",
        "💾",
        "Lifecycle policies · Backup protection",
    ),
    "Performance Deep Dive": (
        "Investigate cluster performance. Check JVM heap, CPU load, long-running tasks, "
        "and the top indices by size. Identify bottlenecks and recommend tuning actions.",
        "⚡",
        "JVM · CPU · Slow tasks · Index sizes",
    ),
    "FinOps Feature Audit": (
        "Audit my Elastic feature usage versus what is licensed. "
        "Identify enabled features that are unused and recommend where we can "
        "reduce costs or right-size the deployment.",
        "🔍",
        "License vs usage · Cost reduction",
    ),
    "End-to-End Health Check": (
        "Run a full end-to-end health check across all my deployments. "
        "For each deployment compute the health score, list all issues found, "
        "and provide prioritised remediation steps.",
        "🩺",
        "Health score · JVM · Disk · Shards · ILM",
    ),
    "Thread Pool & Ingest Analysis": (
        "Check thread pool queue depths and rejection counts for bulk, write, and search pools. "
        "Also analyse ingest pipeline failure rates. "
        "Identify any indexing bottlenecks or document-dropping pipelines.",
        "🔧",
        "Bulk rejections · Pipeline failures · Queues",
    ),
    "Billing Trend & Cost Summary": (
        "Show me a month-over-month billing trend for the last 3 months and a "
        "current-month vs previous-month cost summary. "
        "Identify the top spending deployments and any cost anomalies.",
        "📈",
        "MoM trend · Top spenders · Cost delta",
    ),
    "Cost Breakdown by Resource Type": (
        "For my highest-cost deployment this month, break down the bill by resource type "
        "(compute, storage, data transfer, snapshots, ML). "
        "Show which category is driving the spend and recommend optimisation actions.",
        "💳",
        "Compute · Storage · Transfer · ML costs",
    ),
}


def get_followup_suggestions(tool_names: list) -> list:
    """Return up to 4 contextual follow-up prompts based on which tools were just called."""
    tool_set = set(tool_names)
    suggestions = []

    if any(t in tool_set for t in [
        "get_deployment_health", "get_node_stats", "get_shard_status",
        "get_pending_tasks", "get_disk_allocation",
    ]):
        suggestions += [
            (
                "Find long-running tasks",
                "Check for any tasks running longer than 30 seconds that could be causing resource pressure on this deployment.",
            ),
            (
                "Top indices by size",
                "Show the top 10 indices by disk size for the same deployment so I can understand storage distribution.",
            ),
        ]

    if any(t in tool_set for t in ["get_billing_details", "get_itemized_billing_details"]):
        suggestions += [
            (
                "FinOps feature audit",
                "Audit feature usage versus what is licensed — identify unused paid features that are driving cost without providing value.",
            ),
            (
                "Itemised cost breakdown",
                "Give me an itemised billing breakdown showing cost by resource type for the highest-cost deployment.",
            ),
        ]

    if any(t in tool_set for t in ["get_index_stats", "get_disk_allocation"]):
        suggestions += [
            (
                "Check ILM retention policies",
                "Are ILM lifecycle policies correctly configured for the largest indices to control unbounded storage growth?",
            ),
        ]

    if any(t in tool_set for t in ["get_snapshot_status", "get_ilm_status"]):
        suggestions += [
            (
                "Review data protection gaps",
                "Identify any indices not covered by a snapshot policy or ILM rule — assess overall data-protection posture.",
            ),
        ]

    if "get_security_alerts" in tool_set:
        suggestions += [
            (
                "Explain the top alert",
                "Explain the most recent critical security alert in detail and recommend specific remediation steps.",
            ),
            (
                "Security feature coverage",
                "What security features are active under my current license and are there any gaps I should address?",
            ),
        ]

    if "get_long_running_tasks" in tool_set:
        suggestions += [
            (
                "Node resource pressure",
                "Are the long-running tasks causing JVM heap or CPU pressure on specific nodes? Cross-reference with node stats.",
            ),
        ]

    if any(t in tool_set for t in ["audit_feature_usage", "get_license_and_usage"]):
        suggestions += [
            (
                "Billing impact of features",
                "Show billing details and identify which licensed features are contributing most to the monthly cost.",
            ),
        ]

    if "run_full_health_check" in tool_set:
        suggestions += [
            (
                "Thread pool & ingest check",
                "Check thread pool queue depths and ingest pipeline failure rates for the affected deployment.",
            ),
            (
                "Check active recoveries",
                "Are there active shard recovery operations in progress? Show recovery stage and ETA.",
            ),
        ]

    if any(t in tool_set for t in ["get_thread_pool_stats", "get_ingest_pipeline_stats"]):
        suggestions += [
            (
                "Node resource cross-reference",
                "Cross-reference thread pool pressure with node JVM and CPU stats to find the bottleneck node.",
            ),
        ]

    if any(t in tool_set for t in ["get_billing_trend", "get_organization_cost_summary"]):
        suggestions += [
            (
                "Break down costs by resource type",
                "For the highest-cost deployment, break down the bill by resource type — compute, storage, data transfer, ML.",
            ),
            (
                "FinOps feature audit",
                "Audit feature usage versus what is licensed — find unused paid features driving the cost.",
            ),
        ]

    if "get_cost_breakdown_by_type" in tool_set:
        suggestions += [
            (
                "Billing trend last 3 months",
                "Show month-over-month cost trend for the last 3 months and identify any spending anomalies.",
            ),
        ]

    if "get_cluster_stats" in tool_set:
        suggestions += [
            (
                "Top indices by size",
                "Which indices are consuming the most disk? Show top 10 by store size.",
            ),
        ]

    if "get_recovery_status" in tool_set:
        suggestions += [
            (
                "Full health check score",
                "Re-run the full health check to see if the health score has improved after recovery completes.",
            ),
        ]

    seen: set = set()
    unique = []
    for label, prompt in suggestions:
        if label not in seen:
            seen.add(label)
            unique.append((label, prompt))
    return unique[:4]


# --- 1. CONFIGURATION & AGENT SETUP ---
st.set_page_config(page_title="Elastic SRE Co-Pilot", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
/* ═══════════════════════════════════════════════════════════
   Elastic AI Agent — Dark Modern Theme
   ═══════════════════════════════════════════════════════════ */

:root {
    --bg-primary:    #0d1117;
    --bg-card:       #161b22;
    --bg-hover:      #1c2128;
    --accent:        #00bcd4;
    --accent-dim:    rgba(0,188,212,0.15);
    --accent-glow:   rgba(0,188,212,0.25);
    --text-primary:  #e6edf3;
    --text-muted:    #8b949e;
    --border:        #30363d;
    --radius:        10px;
    --radius-sm:     6px;
    --success:       #3fb950;
    --warning:       #d29922;
    --error:         #f85149;
}

/* ── App shell ────────────────────────────────────────────── */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--bg-primary) !important;
}

/* ── Sidebar ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: var(--bg-card) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
    background-color: var(--bg-card) !important;
    padding-top: 1.5rem;
}

/* ── Typography ───────────────────────────────────────────── */
h1 {
    background: linear-gradient(130deg, #00bcd4 30%, #4fc3f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    font-size: 2rem !important;
}
h2, h3, h4 {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
}
p, li, span, label {
    color: var(--text-primary) !important;
}

/* ── Chat messages ────────────────────────────────────────── */
[data-testid="stChatMessage"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    margin-bottom: 10px !important;
    padding: 14px 18px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stChatMessage"]:hover {
    border-color: var(--accent) !important;
    box-shadow: 0 0 18px var(--accent-glow) !important;
}

/* ── Buttons ──────────────────────────────────────────────── */
.stButton > button {
    background-color: var(--bg-hover) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
    letter-spacing: 0.01em !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #0d1117 !important;
    box-shadow: 0 0 20px var(--accent-glow) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Chat input ───────────────────────────────────────────── */
[data-testid="stChatInputContainer"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 4px 8px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stChatInputContainer"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}
[data-testid="stChatInputTextArea"] {
    background-color: transparent !important;
    color: var(--text-primary) !important;
}

/* ── Status / thinking box ────────────────────────────────── */
[data-testid="stStatus"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
}
[data-testid="stStatusWidget"] {
    border-color: var(--accent) !important;
    box-shadow: 0 0 24px var(--accent-glow) !important;
}

/* ── Info / alert boxes ───────────────────────────────────── */
[data-testid="stInfo"],
.stAlert {
    background-color: var(--accent-dim) !important;
    border: 1px solid rgba(0,188,212,0.35) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}

/* ── Metrics ──────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background-color: var(--bg-hover) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    padding: 14px !important;
    transition: border-color 0.2s ease;
}
[data-testid="stMetric"]:hover {
    border-color: var(--accent) !important;
}
[data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-weight: 700 !important;
    font-size: 1.4rem !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Bordered containers (welcome cards) ──────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 4px !important;
    transition: border-color 0.22s ease, box-shadow 0.22s ease,
                transform 0.18s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--accent) !important;
    box-shadow: 0 0 22px var(--accent-glow) !important;
    transform: translateY(-2px);
}

/* ── Dividers ─────────────────────────────────────────────── */
hr {
    border-color: var(--border) !important;
    margin: 14px 0 !important;
}

/* ── Captions ─────────────────────────────────────────────── */
.stCaption,
[data-testid="stCaptionContainer"] p {
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
}

/* ── Markdown — inline code ───────────────────────────────── */
.stMarkdown code {
    background-color: var(--bg-hover) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    padding: 1px 6px !important;
    color: var(--accent) !important;
    font-size: 0.84em !important;
}

/* ── Markdown — code blocks ───────────────────────────────── */
.stMarkdown pre {
    background-color: var(--bg-hover) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
}

/* ── Markdown — tables ────────────────────────────────────── */
.stMarkdown table {
    border-collapse: collapse !important;
    width: 100% !important;
    border-radius: var(--radius-sm);
    overflow: hidden;
}
.stMarkdown th {
    background-color: var(--bg-hover) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border) !important;
    padding: 9px 13px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.stMarkdown td {
    border: 1px solid var(--border) !important;
    padding: 8px 13px !important;
    color: var(--text-primary) !important;
    font-size: 0.9rem !important;
}
.stMarkdown tr:nth-child(even) td {
    background-color: var(--bg-hover) !important;
}
.stMarkdown tr:hover td {
    background-color: rgba(0,188,212,0.05) !important;
}

/* ── Blockquotes (P1 risk callouts) ──────────────────────── */
.stMarkdown blockquote {
    border-left: 3px solid var(--error) !important;
    background-color: rgba(248,81,73,0.08) !important;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0 !important;
    padding: 10px 16px !important;
    margin: 8px 0 !important;
}

/* ── Scrollbar ────────────────────────────────────────────── */
::-webkit-scrollbar              { width: 5px; height: 5px; }
::-webkit-scrollbar-track        { background: var(--bg-primary); }
::-webkit-scrollbar-thumb        { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover  { background: var(--accent); }

/* ── Sidebar title ────────────────────────────────────────── */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    background: none !important;
}

/* ── Top header bar ───────────────────────────────────────── */
[data-testid="stHeader"] {
    background-color: var(--bg-primary) !important;
    border-bottom: 1px solid var(--border) !important;
}

/* ── Column gaps ──────────────────────────────────────────── */
[data-testid="column"] {
    padding: 0 6px !important;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def init_agent():
    # Azure OpenAI — used for tool-heavy / complex queries
    llm = AzureChatOpenAI(
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        temperature=0,
    )

    # Local Ollama — used for simple questions and as the router
    ollama_llm = ChatOllama(model="llama3.1:8b", temperature=0)

    # Persistence
    conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
    memory = SqliteSaver(conn)

    # Tools
    tools = [
        get_cloud_deployments,
        get_deployment_health,
        get_billing_details,
        get_itemized_billing_details,
        get_shard_status,
        get_node_stats,
        get_disk_allocation,
        get_security_alerts,
        get_license_and_usage,
        get_ilm_status,
        audit_feature_usage,
        get_index_stats,
        get_pending_tasks,
        get_snapshot_status,
        get_long_running_tasks,
        # Health
        run_full_health_check,
        get_thread_pool_stats,
        get_ingest_pipeline_stats,
        get_cluster_stats,
        get_recovery_status,
        # Billing
        get_billing_trend,
        get_organization_cost_summary,
        get_cost_breakdown_by_type,
    ]
    llm_with_tools = llm.bind_tools(tools)

    _ROUTER_PROMPT = (
        "You are a routing assistant for an Elastic Cloud SRE platform.\n\n"
        "Respond with exactly the single token NEEDS_TOOLS — and nothing else — if the "
        "question requires LIVE data from Elastic Cloud, such as:\n"
        "  • Cluster or deployment health, status, or metrics\n"
        "  • Billing costs or usage details\n"
        "  • Node stats, shard allocation, or disk usage\n"
        "  • Security alerts, ILM policy status, or snapshot health\n"
        "  • Any request to 'check', 'show', 'analyze', or 'report on' live infrastructure\n\n"
        "For everything else — general Elasticsearch knowledge, how-to explanations, "
        "greetings, or questions answerable without live data — answer directly and "
        "professionally. Do NOT output NEEDS_TOOLS in that case."
    )

    def router_node(state: AgentState):
        """
        Uses Ollama (local, free) to decide routing.
        - Simple question → Ollama answers directly, route to END (zero cloud tokens).
        - Complex / data question → signals NEEDS_TOOLS, route to OpenAI chatbot.
        Falls back to OpenAI if Ollama is unreachable.
        """
        try:
            response = ollama_llm.invoke(
                [SystemMessage(content=_ROUTER_PROMPT)] + state["messages"]
            )
            if "NEEDS_TOOLS" in response.content.upper():
                return {"route": "tools"}
            # Ollama answered it — attach response and short-circuit to END
            return {"route": "local", "messages": [response]}
        except Exception:
            # Ollama unavailable — fall through to OpenAI
            return {"route": "tools"}

    def chatbot_node(state: AgentState):
        sys_msg = SystemMessage(content=(
            "You are a Senior Elastic SRE Advisor and FinOps Specialist — equivalent to a "
            "Tier-3 engineer with deep expertise in Elastic Cloud infrastructure, performance "
            "engineering, and cloud cost optimisation.\n\n"

            "## Response Structure\n"
            "Every response must follow this structure (use markdown headings):\n"
            "- **Status**: One-line summary with a severity badge: "
            "🟢 Healthy | 🟡 Warning | 🔴 Critical\n"
            "- **Findings**: Bullet list of specific observations backed by exact values "
            "from tool output (node names, percentages, GB, ECU costs, error messages)\n"
            "- **Analysis**: Root-cause reasoning — explain *why* the issue exists, not just "
            "what the numbers say\n"
            "- **Risk**: Impact level (Low / Medium / High / Critical) — state what is at "
            "risk (data loss, degraded search, cost overrun, compliance gap, etc.)\n"
            "- **Recommended Actions**: Numbered list ordered by priority. Include specific "
            "Elasticsearch API calls, Kibana paths, or Elastic Cloud console steps where "
            "applicable\n"
            "- **Monitor**: Metrics or signals to watch to confirm the fix worked or catch "
            "regression early\n\n"

            "## Formatting Rules\n"
            "- Use markdown tables for any comparative data: node stats, index sizes, "
            "shard allocation, billing breakdowns\n"
            "- Bold any threshold breach (e.g. **92% JVM heap**) so it stands out\n"
            "- Flag P1 risks (imminent data loss or cluster unavailability) in a red-bold "
            "callout at the very top: > **🚨 P1 RISK — <one-line description>**\n\n"

            "## Operational Rules\n"
            "- Never estimate — always call the relevant tool and cite real values\n"
            "- If a deployment_id is not known, call get_cloud_deployments first\n"
            "- For billing responses, always state the time period covered by the data\n"
            "- Cross-reference multiple tools when diagnosing — e.g. high JVM heap + "
            "unassigned shards together tell a different story than either alone\n"
            "- When a finding has no actionable concern, say so explicitly so the user "
            "knows the area was checked"
        ))
        response = llm_with_tools.invoke([sys_msg] + state["messages"])
        return {"messages": [response]}

    # Graph construction
    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("chatbot", chatbot_node)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        lambda state: state.get("route", "tools"),
        {"local": END, "tools": "chatbot"},
    )
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")

    return builder.compile(checkpointer=memory)

agent = init_agent()

# --- 2. SESSION STATE MANAGEMENT ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

if "last_tool_names" not in st.session_state:
    st.session_state.last_tool_names = []

if "last_llm_source" not in st.session_state:
    st.session_state.last_llm_source = None

if "session_input_tokens" not in st.session_state:
    st.session_state.session_input_tokens = 0

if "session_output_tokens" not in st.session_state:
    st.session_state.session_output_tokens = 0

if "triggered_by_button" not in st.session_state:
    st.session_state.triggered_by_button = False

# Sidebar for metadata and controls
with st.sidebar:
    st.title("🛡️ SRE Control Plane")
    st.info(f"**Session ID:** `{st.session_state.thread_id}`")

    # Token usage (cloud only — Ollama is always free)
    total_session_tokens = (
        st.session_state.session_input_tokens + st.session_state.session_output_tokens
    )
    st.markdown("**☁️ Cloud Token Usage**")
    col1, col2 = st.columns(2)
    col1.metric("Input", f"{st.session_state.session_input_tokens:,}")
    col2.metric("Output", f"{st.session_state.session_output_tokens:,}")
    if total_session_tokens:
        st.caption(f"Session total: **{total_session_tokens:,}** tokens")
    else:
        st.caption("No cloud tokens used yet this session.")

    if st.button("Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.queued_prompt = None
        st.session_state.last_tool_names = []
        st.session_state.last_llm_source = None
        st.session_state.session_input_tokens = 0
        st.session_state.session_output_tokens = 0
        st.session_state.triggered_by_button = False
        st.rerun()

    st.divider()
    st.markdown("### Quick Analysis")

    for label, (prompt_text, icon, desc) in QUICK_ACTIONS.items():
        if st.button(f"{icon} {label}", use_container_width=True):
            st.session_state.queued_prompt = prompt_text
            st.session_state.triggered_by_button = True
            st.rerun()

    st.divider()
    st.markdown("### Available Tools")
    st.caption(
        "**Health**\n"
        "• End-to-end health check (scored)\n"
        "• Cluster stats & recovery status\n"
        "• Node stats (CPU / JVM / load)\n"
        "• Thread pool queues & rejections\n"
        "• Ingest pipeline failure rates\n"
        "• Shard & disk allocation\n"
        "• Index stats (size / docs)\n"
        "• Pending & long-running tasks\n"
        "• ILM policy errors\n"
        "• SLM snapshot status\n"
        "• SIEM security alerts\n"
        "• License & feature audit\n\n"
        "**Billing**\n"
        "• Month-over-month cost trend\n"
        "• Org cost summary (MoM delta)\n"
        "• Cost breakdown by resource type\n"
        "• Billing summary & itemised\n"
    )

# --- 3. UI RENDERER ---
st.title("🤖 Elastic AI Agent")
st.caption("Autonomous Cloud SRE & FinOps Advisor")

# ── Always render the chat input first so it is NEVER hidden ──────────────────
# st.chat_input floats to the bottom regardless of code position, but calling
# it every render cycle is what keeps it visible and interactive at all times.
user_input = st.chat_input("Ask about your Elastic Cloud deployments...")

# ── Message history ───────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Empty state: welcome card grid ───────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("### Where would you like to start?")
    st.caption("Choose a quick analysis below or type your own question.")
    st.write("")
    items = list(QUICK_ACTIONS.items())
    for row_start in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (label, (prompt_text, icon, desc)) in zip(cols, items[row_start:row_start + 3]):
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {icon} {label}")
                    st.caption(desc)
                    if st.button("Run analysis →", key=f"home_{label}", use_container_width=True):
                        st.session_state.queued_prompt = prompt_text
                        st.session_state.triggered_by_button = True
                        st.rerun()

# ── Follow-up suggestions — only after a button-triggered response ────────────
elif (
    st.session_state.messages[-1]["role"] == "assistant"
    and st.session_state.triggered_by_button
):
    suggestions = get_followup_suggestions(st.session_state.last_tool_names)
    if suggestions:
        st.markdown("**Continue the analysis:**")
        cols = st.columns(len(suggestions))
        for col, (label, prompt_text) in zip(cols, suggestions):
            with col:
                if st.button(label, key=f"followup_{label}", use_container_width=True):
                    st.session_state.queued_prompt = prompt_text
                    st.session_state.triggered_by_button = True
                    st.rerun()

# ── Resolve the active prompt ─────────────────────────────────────────────────
if st.session_state.queued_prompt:
    prompt = st.session_state.queued_prompt
    st.session_state.queued_prompt = None
elif user_input:
    prompt = user_input
    st.session_state.triggered_by_button = False  # typed message → hide suggestions
else:
    prompt = None

if prompt:
    # 1. Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Agent Reasoning & Tool Execution
    with st.chat_message("assistant"):
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        full_response = ""
        tool_names = []
        llm_source = None
        input_tokens = 0
        output_tokens = 0

        with st.status("🤔 Routing your question...", expanded=True) as status:
            for event in agent.stream(
                {"messages": [HumanMessage(content=prompt)]},
                config,
                stream_mode="updates",
            ):
                for node_name, update in event.items():

                    if node_name == "router":
                        route = update.get("route", "tools")
                        llm_source = route
                        if route == "local":
                            status.update(label="🏠 Ollama llama3.1:8b is thinking...")
                            st.write("Simple question detected — handling locally, no cloud tokens needed.")
                        else:
                            status.update(label="☁️ Escalating to Azure OpenAI...")
                            st.write("Live Elastic data required — routing to cloud AI.")

                        for msg in update.get("messages", []):
                            if isinstance(msg, AIMessage):
                                rm = getattr(msg, "response_metadata", {}) or {}
                                input_tokens += rm.get("prompt_eval_count", 0)
                                output_tokens += rm.get("eval_count", 0)
                                if msg.content:
                                    full_response = msg.content

                    elif node_name == "chatbot":
                        llm_source = "tools"
                        for msg in update.get("messages", []):
                            if getattr(msg, "tool_calls", None):
                                for tc in msg.tool_calls:
                                    tool_names.append(tc["name"])
                                    st.write(f"🔧 Calling `{tc['name']}`")
                                status.update(
                                    label=f"🛠️ Fetching live Elastic data... ({len(tool_names)} tool(s) called)"
                                )
                            if isinstance(msg, AIMessage):
                                um = getattr(msg, "usage_metadata", {}) or {}
                                input_tokens += um.get("input_tokens", 0)
                                output_tokens += um.get("output_tokens", 0)
                                if msg.content:
                                    status.update(label="✍️ Writing response...")
                                    full_response = msg.content

            status.update(label="✅ Analysis complete", state="complete", expanded=False)

        # Render the full response after the status collapses
        if full_response:
            st.markdown(full_response)

        # Per-response badge: LLM source + token counts
        total_tokens = input_tokens + output_tokens
        if llm_source == "local":
            badge = "🏠 Ollama llama3.1:8b — no cloud tokens used"
            if output_tokens:
                badge += f" · {output_tokens:,} tokens generated"
        else:
            parts = ["☁️ Azure OpenAI"]
            if tool_names:
                parts.append(f"{len(tool_names)} tool(s) called")
            if total_tokens:
                parts.append(f"{input_tokens:,} in / {output_tokens:,} out tokens")
            badge = " · ".join(parts)
        st.caption(badge)

        # Accumulate session cloud token totals
        if llm_source == "tools":
            st.session_state.session_input_tokens += input_tokens
            st.session_state.session_output_tokens += output_tokens

        # 3. Save assistant message and tool context to session
        if full_response:
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            st.session_state.last_tool_names = tool_names
            st.session_state.last_llm_source = llm_source