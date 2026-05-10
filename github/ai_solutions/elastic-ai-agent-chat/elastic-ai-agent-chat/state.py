from typing import Annotated, TypedDict, List, Union
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[List, add_messages]
    available_deployments: List[dict]
    selected_deployment_id: str
    choice: str
    cluster_health: str
    unassigned_shards: int
    metrics: dict
    route: str  # "local" | "tools" — set by router_node each turn
    