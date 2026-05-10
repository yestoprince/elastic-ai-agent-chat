from datetime import datetime, timedelta
import os
from typing import List, Optional
from elasticsearch import Elasticsearch, logger
from dotenv import load_dotenv
import requests
import json


load_dotenv()

# Initialize the Elastic Client via Cloud ID
es = Elasticsearch(
    cloud_id=os.getenv("CLOUD_ID"),
    api_key=os.getenv("API_KEY")
)

BILLING_API_BASE_URL = "https://api.elastic-cloud.com/api/v1/billing"
ORGANIZATION_API_BASE_URL = "https://api.elastic-cloud.com/api/v1/organizations"
    
def get_cloud_deployments():
    """Fetches a list of Elastic Cloud deployments accessible by the API key."""
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    billing_api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    cloud_api_url = "https://api.elastic-cloud.com/api/v1/deployments"
    headers = {"Authorization": f"ApiKey {api_key}"}
    
    try:
        response = requests.get(cloud_api_url, headers=headers, timeout=20)
        response.raise_for_status()
        data = response.json()
        
        # Elastic Cloud API returns a list under the "deployments" key
        deployments_raw = data.get("deployments", [])
        
        results = []
        for d in deployments_raw:
            # We wrap this in a try-block in case a specific deployment is malformed
            try:
                results.append({
                    "id": d.get('id'),
                    "name": d.get('name', 'Unnamed Deployment'),
                    "status": d.get('healthy', 'unknown')
                })
            except Exception:
                continue
        return results
    except Exception as e:
        print(f"DEBUG: API Call failed: {e}")
        return [] # Return empty list so the loop doesn't crash

def get_deployment_health(deployment_id):
    """
    Fetches the health report for a specific deployment.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    # Note: Ensure no double slashes or missing pretty params
    url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/_health_report"
    headers = {
        "Authorization": f"ApiKey {api_key}",
        "Content-Type": "application/json",
        "X-Management-Request": "true" 
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=15)
        
        # Check if the status code is 200
        if response.status_code != 200:
            return {"status": "unknown", "error": f"API returned {response.status_code}: {response.text}"}
            
        # Check if response has content
        if not response.text.strip():
            return {"status": "unknown", "error": "Empty response from Elastic Proxy"}

        return response.json()
    except Exception as e:
        return {"status": "error", "error": str(e)}

def get_cluster_info():
    """
    Returns a dictionary of the cluster's current health.
    In LangGraph, tools should return data that the LLM can reason about.
    """
    try:
        health = es.cluster.health()
        return {
            "status": health['status'],
            "nodes": health['number_of_nodes'],
            "unassigned_shards": health['unassigned_shards'],
            "active_shards_percent": health['active_shards_percent_as_number']
        }
    except Exception as e:
        return {"error": f"Failed to connect to Elastic: {str(e)}"}
    

def _get_organization_ids() -> List[str]:
    """Fetches organization IDs associated with the current API key."""

    ELASTIC_PLATFORM_API_KEY = os.getenv("ELASTIC_PLATFORM_API_KEY")

    headers = {
        "Authorization": f"ApiKey {ELASTIC_PLATFORM_API_KEY}",
        "Accept": "application/json"
    }
    organizations_api_url = ORGANIZATION_API_BASE_URL
    logger.info("Fetching organization IDs from: %s...", organizations_api_url)
    try:
        response = requests.get(organizations_api_url, headers=headers)
        response.raise_for_status()
        organizations_data = response.json()
        
        org_ids = [org['id'] for org in organizations_data.get('organizations', []) if org.get('id')]
        if not org_ids:
            logger.warning("No organization IDs found for the current API key via /organizations endpoint.")
        else:
            logger.info("Found %d organization IDs.", len(org_ids))
        return org_ids
    except requests.exceptions.RequestException as e:
        logger.error("Failed to fetch organization IDs from %s: %s", organizations_api_url, e)
        return []
    except json.JSONDecodeError:
        logger.error("Failed to decode JSON from organizations API response. Content: %s", response.text)
        return []



def get_billing_details(dep_id: Optional[str] = None, organization_id: Optional[str] = None, start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
    """
    Fetches summary billing details for a specific deployment or organization.
    
    This tool is highly efficient and can retrieve data for a full date range
    with a single call. For example, to get data for the last 6 months,
    you can set `start_date` to the beginning of that period and `end_date`
    to the end of that period.
    """
    ELASTIC_PLATFORM_API_KEY = os.getenv("ELASTIC_PLATFORM_API_KEY")

    logger.info("--- Calling get_billing_details for dep_id='%s', org_id='%s', start_date='%s', end_date='%s' ---", dep_id, organization_id, start_date, end_date)
    
    headers = {
        "Authorization": f"ApiKey {ELASTIC_PLATFORM_API_KEY}",
        "Accept": "application/json",
    }
    
    target_org_ids = []
    if organization_id:
        target_org_ids.append(organization_id)
    else:
        target_org_ids = _get_organization_ids()
        if not target_org_ids:
            return json.dumps({"error": "No organization IDs found or provided. Cannot retrieve billing details."})

    all_billing_data = []
    errors = []

    for org_id in target_org_ids:
        billing_api_url = f"{BILLING_API_BASE_URL}/costs/{org_id}/deployments"
        
        params = {}
        if start_date:
            try:
                datetime.strptime(start_date, '%Y-%m-%d')
                params['from'] = start_date
            except ValueError:
                errors.append(f"Invalid start_date format for organization {org_id}: {start_date}. Expected (%Y-%m-%d).")
                continue
        if end_date:
            try:
                datetime.strptime(end_date, '%Y-%m-%d')
                params['to'] = end_date
            except ValueError:
                errors.append(f"Invalid end_date format for organization {org_id}: {end_date}. Expected (%Y-%m-%d).")
                continue

        logger.info("Fetching billing data from URL: %s with params: %s for organization %s", billing_api_url, params, org_id)
        try:
            response = requests.get(billing_api_url, headers=headers, params=params)
            response.raise_for_status()
            billing_response_data = response.json()
            
            if dep_id:
                filtered_deployments = [
                    d for d in billing_response_data.get("deployments", [])
                    if d.get("deployment_id") == dep_id
                ]
                if filtered_deployments:
                    billing_response_data["deployments"] = filtered_deployments
                    billing_response_data["total_cost"] = sum(d["costs"]["total"] for d in filtered_deployments)
                else:
                    billing_response_data["deployments"] = []
                    billing_response_data["total_cost"] = 0.0
            
            for deployment in billing_response_data.get("deployments", []):
                deployment["organization_id"] = org_id
            
            all_billing_data.append(billing_response_data)

        except requests.exceptions.RequestException as req_err:
            error_msg = f"Error fetching billing details for organization {org_id}: {req_err}"
            logger.error("❌ %s", error_msg)
            errors.append(error_msg)
        except json.JSONDecodeError:
            error_msg = f"Failed to decode JSON from billing API response for organization {org_id}. Content: {response.text}"
            logger.error("❌ %s", error_msg)
            errors.append(error_msg)

    if not all_billing_data and not errors:
        return json.dumps({"message": "No summary billing data found for the provided criteria across all accessible organizations."})
    elif errors and not all_billing_data:
        return json.dumps({"error": "Multiple errors occurred during summary billing retrieval.", "details": errors})
    elif errors:
        return json.dumps({"success": "Partial summary billing data retrieved.", "data": all_billing_data, "errors": errors}, indent=2)
    
    return json.dumps(all_billing_data, indent=2)


def get_itemized_billing_details(organization_id: str, deployment_id: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
    """Fetches itemized billing details for a specific organization and deployment."""
    logger.info("--- Calling get_itemized_billing_details for org_id='%s', dep_id='%s', start_date='%s', end_date='%s' ---", organization_id, deployment_id, start_date, end_date)
    ELASTIC_PLATFORM_API_KEY = os.getenv("ELASTIC_DEVO_BILLING_API_KEY")
    headers = {
        "Authorization": f"ApiKey {ELASTIC_PLATFORM_API_KEY}",
        "Accept": "application/json",
    }
    
    itemized_billing_api_url = f"{BILLING_API_BASE_URL}/costs/{organization_id}/deployments/{deployment_id}/items"
    
    params = {}
    if start_date:
        try:
            datetime.strptime(start_date, '%Y-%m-%d')
            params['from'] = start_date
        except ValueError:
            return json.dumps({"error": f"Invalid start_date format: {start_date}. Expected (%Y-%m-%d)."})
    if end_date:
        try:
            datetime.strptime(end_date, '%Y-%m-%d')
            params['to'] = end_date
        except ValueError:
            return json.dumps({"error": f"Invalid end_date format: {end_date}. Expected (%Y-%m-%d)."})

    logger.info("Fetching itemized billing data from URL: %s with params: %s", itemized_billing_api_url, params)
    try:
        response = requests.get(itemized_billing_api_url, headers=headers, params=params)
        response.raise_for_status()
        itemized_data = response.json()
        
        itemized_data['organization_id'] = organization_id
        itemized_data['deployment_id'] = deployment_id

        return json.dumps(itemized_data, indent=2)

    except requests.exceptions.RequestException as req_err:
        error_msg = f"Error fetching itemized billing details for organization {organization_id}, deployment {deployment_id}: {req_err}"
        logger.error("❌ %s", error_msg)
        return json.dumps({"error": error_msg})
    except json.JSONDecodeError:
        error_msg = f"Failed to decode JSON from itemized billing API response for organization {organization_id}, deployment {deployment_id}. Content: {response.text}"
        logger.error("❌ %s", error_msg)
        return {"error": error_msg}
        


def get_shard_status(deployment_id):
    """
    Checks for unassigned or relocating shards to explain health issues.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    # Using ?v for headers and ?s=state to sort by issue
    url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/_cat/shards?format=json"
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}
    
    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200: return {"error": response.text}
        
        # Filter for only problematic shards to save tokens
        shards = response.json()
        issues = [s for s in shards if s['state'] != 'STARTED']
        return issues if issues else "All shards are STARTED."
    except Exception as e:
        return {"error": str(e)}
    


def get_node_stats(deployment_id):
    """
    Fetches CPU, Memory, and JVM stats for all nodes in the cluster.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/_nodes/stats/os,jvm,process"
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}
    
    try:
        response = requests.get(url, headers=headers, timeout=15)
        data = response.json()
        
        # We simplify the output to keep it under the token limit
        nodes_summary = {}
        for node_id, info in data.get("nodes", {}).items():
            nodes_summary[info['name']] = {
                "cpu_percent": info['os']['cpu']['percent'],
                "heap_used_percent": info['jvm']['mem']['heap_used_percent'],
                "load_average": info['os']['cpu'].get('load_average', {}).get('1m', 'N/A')
            }
        return nodes_summary
    except Exception as e:
        return {"error": str(e)}
    

def get_disk_allocation(deployment_id):
    """
    Lists disk usage and shard counts per node.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/_cat/allocation?format=json"
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}
    
    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200: return {"error": response.text}
        return response.json()
    except Exception as e:
        return {"error": str(e)}
    


def get_security_alerts(deployment_id, limit=5):
    """
    Fetches the most recent security detection alerts from the SIEM.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    # Security alerts are stored in a hidden system index
    url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/.alerts-security.alerts-default/_search"
    headers = {
        "Authorization": f"ApiKey {api_key}",
        "X-Management-Request": "true",
        "Content-Type": "application/json"
    }
    
    query = {
        "size": limit,
        "sort": [{"@timestamp": "desc"}],
        "query": {"bool": {"filter": [{"term": {"event.kind": "signal"}}]}}
    }
    
    try:
        response = requests.post(url, headers=headers, json=query, timeout=15)
        alerts = response.json().get("hits", {}).get("hits", [])
        
        # Summarize for the LLM to save tokens
        summary = []
        for a in alerts:
            src = a["_source"]
            summary.append({
                "time": src.get("@timestamp"),
                "rule": src.get("kibana.alert.rule.name"),
                "severity": src.get("event.severity"),
                "host": src.get("host.name"),
                "reason": src.get("message")
            })
        return summary if summary else "No recent security alerts found."
    except Exception as e:
        return {"error": str(e)}


def get_license_and_usage(deployment_id):
    """
    Checks license details. Handles both list and dict response formats.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    base_url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy"
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        # 1. Get License Info
        lic_res = requests.get(f"{base_url}/_license", headers=headers).json()
        
        # FIX: Handle cases where API returns a list [ {license_info} ]
        if isinstance(lic_res, list):
            lic_data = lic_res[0].get("license", {}) if lic_res else {}
        else:
            lic_data = lic_res.get("license", {})

        # 2. Get Usage Stats
        usage_res = requests.get(f"{base_url}/_xpack/usage", headers=headers).json()

        # 3. Minimalist extraction for LLM context
        tier = lic_data.get("type", "unknown")
        status = lic_data.get("status", "unknown")
        expiry = lic_data.get("expiry_date", "unknown")

        # Filter for high-cost features to see if they are actually used
        # We only check 'enabled' and 'available' to save tokens
        audit = {
            "tier": tier,
            "status": status,
            "expiry": expiry
        }
        return audit

    except Exception as e:
        return {"error": f"Audit failed: {str(e)}"}


def audit_feature_usage(deployment_id):
    """
    Check elastic license features to make sure if features that are enabled are actually being used. This can help SREs and FinOps identify misconfigurations or underutilized features that may be contributing to costs without providing value.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/_xpack/usage"
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        data = response.json()

        # We extract ONLY what matters for SRE and FinOps
        summary = {
            "ml_status": {
                "jobs_count": data.get("ml", {}).get("jobs", {}).get("_all", {}).get("count", 0),
                "datafeeds_started": data.get("ml", {}).get("datafeeds", {}).get("started", {}).get("count", 0)
            },
            "ilm_status": {
                "policy_count": data.get("ilm", {}).get("policy_count", 0),
                "indices_managed": sum(p.get("indices_managed", 0) for p in data.get("ilm", {}).get("policy_stats", []))
            },
            "slm_snapshots": {
                "total_taken": data.get("slm", {}).get("policy_stats", {}).get("total_snapshots_taken", 0),
                "total_failed": data.get("slm", {}).get("policy_stats", {}).get("total_snapshots_failed", 0)
            },
            "vector_search_ai": {
                "inference_models": len(data.get("inference", {}).get("models", [])),
                "embeddings_active": any(m.get("task_type") == "TEXT_EMBEDDING" for m in data.get("inference", {}).get("models", []))
            },
            "security": {
                "saml_enabled": data.get("security", {}).get("realms", {}).get("saml", {}).get("enabled", False),
                "api_keys_enabled": data.get("security", {}).get("api_key_service", {}).get("enabled", False)
            },
            "critical_health_indicators": {
                "shards_at_capacity": data.get("health_api", {}).get("indicators", {}).get("red", {}).get("shards_capacity", 0),
                "ilm_stagnating_actions": data.get("health_api", {}).get("diagnoses", {}).get("yellow", {}).get("elasticsearch:health:ilm:diagnosis:stagnating_action:rollover", 0)
            }
        }

        return summary

    except Exception as e:
        return {"error": f"Failed to parse usage: {str(e)}"}

def get_ilm_status(deployment_id):
    """
    Returns only indices that have failed their lifecycle policy (ILM).
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}/elasticsearch/_main/proxy/_ilm/explain"
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        data = requests.get(url, headers=headers).json()
        indices = data.get("indices", {})
        errors = {name: info["step_info"] for name, info in indices.items() if info.get("managed") and info.get("step") == "ERROR"}
        return errors if errors else "All ILM policies are running correctly."
    except Exception as e:
        return {"error": str(e)}


def get_index_stats(deployment_id: str, top_n: int = 10) -> dict:
    """
    Returns the top N user indices ranked by disk size, including document count and
    health status. Essential for storage growth analysis and capacity planning.
    System indices (starting with '.') are excluded.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_cat/indices?format=json&bytes=gb&s=store.size:desc"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            return {"error": response.text}
        all_indices = response.json()
        user_indices = [i for i in all_indices if not i.get("index", "").startswith(".")]
        top = user_indices[:top_n]
        return [
            {
                "index": i.get("index"),
                "health": i.get("health"),
                "status": i.get("status"),
                "docs_count": i.get("docs.count"),
                "docs_deleted": i.get("docs.deleted"),
                "store_size_gb": i.get("store.size"),
                "pri_store_size_gb": i.get("pri.store.size"),
                "pri_shards": i.get("pri"),
                "rep_shards": i.get("rep"),
            }
            for i in top
        ] if top else "No user indices found."
    except Exception as e:
        return {"error": str(e)}


def get_pending_tasks(deployment_id: str) -> dict:
    """
    Fetches pending cluster-level tasks. A non-empty or growing queue indicates
    master-node pressure or a cluster that is struggling to stabilize.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_cluster/pending_tasks"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        data = response.json()
        tasks = data.get("tasks", [])
        if not tasks:
            return "No pending cluster tasks — master node is healthy."
        return {
            "pending_task_count": len(tasks),
            "tasks": [
                {
                    "priority": t.get("priority"),
                    "source": t.get("source"),
                    "time_in_queue": t.get("time_in_queue"),
                }
                for t in tasks[:20]
            ],
        }
    except Exception as e:
        return {"error": str(e)}


def get_snapshot_status(deployment_id: str) -> dict:
    """
    Returns the status of all SLM (Snapshot Lifecycle Management) policies,
    including last success, last failure, and cumulative stats. Critical for
    assessing the cluster's data-protection and disaster-recovery posture.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    base_url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(f"{base_url}/_slm/policy", headers=headers, timeout=15)
        if response.status_code != 200:
            return {"error": response.text}
        slm_data = response.json()

        if not slm_data:
            return "No SLM policies configured. Cluster has no automated snapshot protection."

        policies = []
        for name, policy in slm_data.items():
            last_success = policy.get("last_success", {})
            last_failure = policy.get("last_failure", {})
            stats = policy.get("stats", {})
            policies.append({
                "policy": name,
                "schedule": policy.get("policy", {}).get("schedule"),
                "repository": policy.get("policy", {}).get("repository"),
                "last_success_snapshot": last_success.get("snapshot_name"),
                "last_success_time": last_success.get("time"),
                "last_failure_reason": last_failure.get("details") if last_failure else None,
                "snapshots_taken": stats.get("snapshots_taken", 0),
                "snapshots_failed": stats.get("snapshots_failed", 0),
                "snapshots_deleted": stats.get("snapshots_deleted", 0),
            })
        return policies
    except Exception as e:
        return {"error": str(e)}


def get_long_running_tasks(deployment_id: str, min_duration_seconds: int = 30) -> dict:
    """
    Lists currently executing tasks that have been running longer than
    min_duration_seconds. Useful for identifying stuck reindexing operations,
    runaway searches, or stalled bulk ingestion that may be degrading performance.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_tasks?detailed=true&human=true"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(url, headers=headers, timeout=20)
        data = response.json()

        long_tasks = []
        for node_id, node_info in data.get("nodes", {}).items():
            for task_id, task in node_info.get("tasks", {}).items():
                running_nanos = task.get("running_time_in_nanos", 0)
                if running_nanos / 1e9 >= min_duration_seconds:
                    long_tasks.append({
                        "task_id": task_id,
                        "action": task.get("action"),
                        "description": task.get("description", "")[:300],
                        "running_time": task.get("running_time"),
                        "node": node_info.get("name"),
                        "cancellable": task.get("cancellable", False),
                    })

        long_tasks.sort(key=lambda x: x.get("running_time", ""), reverse=True)
        if not long_tasks:
            return f"No tasks running longer than {min_duration_seconds}s — cluster task queue is clear."
        return {"long_running_task_count": len(long_tasks), "tasks": long_tasks}
    except Exception as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# END-TO-END HEALTH TOOLS
# ─────────────────────────────────────────────────────────────────────────────

def run_full_health_check(deployment_id: str) -> dict:
    """
    Performs a comprehensive end-to-end health check of a single deployment.
    Aggregates cluster health, node JVM/CPU usage, disk watermarks, pending
    tasks, and ILM errors into one scored report (health_score 0–100).
    Use this as the first tool for any health investigation — it tells you
    exactly where to look next.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    base = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    report: dict = {
        "deployment_id": deployment_id,
        "checks": {},
        "issues": [],
        "health_score": 100,
    }

    # 1 — Cluster health
    try:
        ch = requests.get(f"{base}/_cluster/health", headers=headers, timeout=10).json()
        status = ch.get("status", "unknown")
        report["checks"]["cluster"] = {
            "status": status,
            "nodes": ch.get("number_of_nodes"),
            "data_nodes": ch.get("number_of_data_nodes"),
            "active_shards_pct": round(ch.get("active_shards_percent_as_number", 0), 1),
            "unassigned_shards": ch.get("unassigned_shards", 0),
            "relocating_shards": ch.get("relocating_shards", 0),
            "initializing_shards": ch.get("initializing_shards", 0),
        }
        if status == "yellow":
            report["health_score"] -= 20
            report["issues"].append({
                "severity": "warning", "area": "cluster",
                "msg": f"Cluster is YELLOW — {ch.get('unassigned_shards', 0)} unassigned shards.",
            })
        elif status == "red":
            report["health_score"] -= 40
            report["issues"].append({
                "severity": "critical", "area": "cluster",
                "msg": f"Cluster is RED — {ch.get('unassigned_shards', 0)} unassigned shards. Data may be unavailable.",
            })
    except Exception as e:
        report["checks"]["cluster"] = {"error": str(e)}
        report["health_score"] -= 20

    # 2 — Node JVM & CPU
    try:
        nodes_data = requests.get(
            f"{base}/_nodes/stats/os,jvm", headers=headers, timeout=15
        ).json().get("nodes", {})
        node_summary = []
        for nid, n in nodes_data.items():
            heap_pct = n.get("jvm", {}).get("mem", {}).get("heap_used_percent", 0)
            cpu_pct = n.get("os", {}).get("cpu", {}).get("percent", 0)
            name = n.get("name", nid[:8])
            node_summary.append({"node": name, "jvm_heap_pct": heap_pct, "cpu_pct": cpu_pct})
            if heap_pct >= 85:
                report["health_score"] -= 15
                report["issues"].append({
                    "severity": "critical", "area": "jvm",
                    "msg": f"Node '{name}' JVM heap at {heap_pct}% — GC pressure imminent.",
                })
            elif heap_pct >= 75:
                report["health_score"] -= 8
                report["issues"].append({
                    "severity": "warning", "area": "jvm",
                    "msg": f"Node '{name}' JVM heap at {heap_pct}% — approaching high watermark.",
                })
            if cpu_pct >= 90:
                report["health_score"] -= 8
                report["issues"].append({
                    "severity": "warning", "area": "cpu",
                    "msg": f"Node '{name}' CPU at {cpu_pct}%.",
                })
        report["checks"]["nodes"] = node_summary
    except Exception as e:
        report["checks"]["nodes"] = {"error": str(e)}

    # 3 — Disk allocation
    try:
        alloc = requests.get(
            f"{base}/_cat/allocation?format=json", headers=headers, timeout=10
        ).json()
        disk_summary = []
        for node in alloc:
            raw = (node.get("disk.percent") or "0").replace("%", "")
            try:
                disk_pct = float(raw)
            except ValueError:
                disk_pct = 0.0
            disk_summary.append({
                "node": node.get("node"),
                "disk_used": node.get("disk.used"),
                "disk_avail": node.get("disk.avail"),
                "disk_pct": disk_pct,
                "shards": node.get("shards"),
            })
            if disk_pct >= 85:
                report["health_score"] -= 15
                report["issues"].append({
                    "severity": "critical", "area": "disk",
                    "msg": f"Node '{node.get('node')}' disk at {disk_pct}% — HIGH watermark risk.",
                })
            elif disk_pct >= 75:
                report["health_score"] -= 8
                report["issues"].append({
                    "severity": "warning", "area": "disk",
                    "msg": f"Node '{node.get('node')}' disk at {disk_pct}% — approaching watermark.",
                })
        report["checks"]["disk"] = disk_summary
    except Exception as e:
        report["checks"]["disk"] = {"error": str(e)}

    # 4 — Pending cluster tasks
    try:
        tasks = requests.get(
            f"{base}/_cluster/pending_tasks", headers=headers, timeout=10
        ).json().get("tasks", [])
        report["checks"]["pending_tasks"] = len(tasks)
        if len(tasks) > 10:
            report["health_score"] -= 10
            report["issues"].append({
                "severity": "warning", "area": "master",
                "msg": f"{len(tasks)} pending cluster tasks — master node under pressure.",
            })
        elif len(tasks) > 0:
            report["health_score"] -= 3
    except Exception as e:
        report["checks"]["pending_tasks"] = {"error": str(e)}

    # 5 — ILM errors
    try:
        indices = requests.get(
            f"{base}/_ilm/explain", headers=headers, timeout=15
        ).json().get("indices", {})
        ilm_errors = [
            n for n, i in indices.items()
            if i.get("managed") and i.get("step") == "ERROR"
        ]
        report["checks"]["ilm_errors"] = len(ilm_errors)
        if ilm_errors:
            report["health_score"] -= 5
            report["issues"].append({
                "severity": "warning", "area": "ilm",
                "msg": f"{len(ilm_errors)} ILM policies in ERROR state: {ilm_errors[:3]}",
            })
    except Exception as e:
        report["checks"]["ilm_errors"] = {"error": str(e)}

    report["health_score"] = max(0, report["health_score"])
    report["overall_status"] = (
        "healthy" if report["health_score"] >= 85
        else "degraded" if report["health_score"] >= 60
        else "critical"
    )
    report["issue_count"] = len(report["issues"])
    return report


def get_thread_pool_stats(deployment_id: str) -> dict:
    """
    Returns thread pool queue depths and rejection counts for the most
    critical pools: bulk, write, search, get, and analyze.
    High queue depth or non-zero rejections indicate the cluster is
    overwhelmed — a leading cause of indexing failures and search timeouts.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_cat/thread_pool"
        f"/bulk,write,search,get,analyze?format=json&v=true"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    WATCH_POOLS = {"bulk", "write", "search", "get", "analyze"}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            return {"error": response.text}
        rows = response.json()
        summary = []
        alerts = []
        for r in rows:
            pool = r.get("name", "")
            if pool not in WATCH_POOLS:
                continue
            queue = int(r.get("queue", 0) or 0)
            rejected = int(r.get("rejected", 0) or 0)
            summary.append({
                "node": r.get("node_name"),
                "pool": pool,
                "active": int(r.get("active", 0) or 0),
                "queue": queue,
                "rejected": rejected,
                "completed": int(r.get("completed", 0) or 0),
            })
            if rejected > 0:
                alerts.append(f"Pool '{pool}' on '{r.get('node_name')}' has {rejected} rejections.")
            if queue > 50:
                alerts.append(f"Pool '{pool}' on '{r.get('node_name')}' queue depth is {queue}.")
        result = {"thread_pools": summary}
        if alerts:
            result["alerts"] = alerts
        elif not summary:
            return "No thread pool data returned."
        return result
    except Exception as e:
        return {"error": str(e)}


def get_ingest_pipeline_stats(deployment_id: str) -> dict:
    """
    Returns per-processor success and failure counts for all ingest pipelines.
    Use this to identify pipelines with high failure rates that may be dropping
    or corrupting documents silently.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_nodes/stats/ingest"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        data = response.json()
        pipeline_totals: dict = {}

        for node_info in data.get("nodes", {}).values():
            for pipeline_name, stats in node_info.get("ingest", {}).get("pipelines", {}).items():
                if pipeline_name not in pipeline_totals:
                    pipeline_totals[pipeline_name] = {
                        "pipeline": pipeline_name,
                        "count": 0,
                        "failed": 0,
                        "time_ms": 0,
                    }
                pipeline_totals[pipeline_name]["count"] += stats.get("count", 0)
                pipeline_totals[pipeline_name]["failed"] += stats.get("failed", 0)
                pipeline_totals[pipeline_name]["time_ms"] += stats.get("time_in_millis", 0)

        pipelines = sorted(pipeline_totals.values(), key=lambda x: x["count"], reverse=True)
        for p in pipelines:
            total = p["count"]
            p["failure_rate_pct"] = round((p["failed"] / total) * 100, 2) if total > 0 else 0.0
            p["avg_time_ms"] = round(p["time_ms"] / total, 2) if total > 0 else 0.0

        if not pipelines:
            return "No ingest pipelines found or no documents processed."
        return {"pipeline_count": len(pipelines), "pipelines": pipelines}
    except Exception as e:
        return {"error": str(e)}


def get_cluster_stats(deployment_id: str) -> dict:
    """
    Returns cluster-wide aggregated statistics: total document count, total
    store size, shard counts, and field data cache usage.
    Useful for capacity planning and understanding overall cluster scale.
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_cluster/stats"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        data = response.json()
        indices = data.get("indices", {})
        nodes = data.get("nodes", {})
        return {
            "cluster_name": data.get("cluster_name"),
            "status": data.get("status"),
            "node_count": nodes.get("count", {}).get("total", 0),
            "indices": {
                "count": indices.get("count", 0),
                "total_docs": indices.get("docs", {}).get("count", 0),
                "deleted_docs": indices.get("docs", {}).get("deleted", 0),
                "store_size": indices.get("store", {}).get("size_in_bytes", 0),
                "store_size_human": indices.get("store", {}).get("size", "N/A"),
                "primary_shards": indices.get("shards", {}).get("primaries", 0),
                "total_shards": indices.get("shards", {}).get("total", 0),
            },
            "fielddata_cache_size": (
                nodes.get("jvm", {}).get("mem", {}).get("heap_used_in_bytes", 0)
            ),
            "jvm_heap_used_bytes": nodes.get("jvm", {}).get("mem", {}).get("heap_used_in_bytes"),
            "jvm_heap_max_bytes": nodes.get("jvm", {}).get("mem", {}).get("heap_max_in_bytes"),
        }
    except Exception as e:
        return {"error": str(e)}


def get_recovery_status(deployment_id: str) -> dict:
    """
    Lists active shard recovery operations across the cluster.
    Call this when the cluster is yellow or red to understand how long
    recovery will take and which indices are being recovered.
    Returns only ONGOING recoveries (type != 'DONE').
    """
    api_key = os.getenv("ELASTIC_PLATFORM_API_KEY")
    url = (
        f"https://api.elastic-cloud.com/api/v1/deployments/{deployment_id}"
        f"/elasticsearch/_main/proxy/_cat/recovery?format=json&active_only=true"
    )
    headers = {"Authorization": f"ApiKey {api_key}", "X-Management-Request": "true"}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            return {"error": response.text}
        recoveries = response.json()
        active = [
            {
                "index": r.get("index"),
                "shard": r.get("shard"),
                "type": r.get("type"),
                "stage": r.get("stage"),
                "source_node": r.get("source_node"),
                "target_node": r.get("target_node"),
                "files_pct": r.get("files_percent"),
                "bytes_pct": r.get("bytes_percent"),
                "time": r.get("time"),
            }
            for r in recoveries
            if r.get("stage", "").upper() != "DONE"
        ]
        if not active:
            return "No active shard recoveries — all shards are fully allocated."
        return {"active_recovery_count": len(active), "recoveries": active}
    except Exception as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# BILLING TOOLS
# ─────────────────────────────────────────────────────────────────────────────

def get_billing_trend(organization_id: Optional[str] = None, months: int = 3) -> str:
    """
    Returns month-over-month billing data for the last N months including
    total cost, deployment count, top spending deployment, and MoM % change.
    Use this to identify cost growth trends and anomalous billing spikes.
    """
    import calendar as _cal

    ELASTIC_PLATFORM_API_KEY = os.getenv("ELASTIC_PLATFORM_API_KEY")
    headers = {"Authorization": f"ApiKey {ELASTIC_PLATFORM_API_KEY}", "Accept": "application/json"}

    if not organization_id:
        org_ids = _get_organization_ids()
        if not org_ids:
            return json.dumps({"error": "No organization IDs found."})
        organization_id = org_ids[0]

    today = datetime.today().date()
    monthly = []

    for i in range(months - 1, -1, -1):
        year, month = today.year, today.month - i
        while month <= 0:
            month += 12
            year -= 1

        start = datetime(year, month, 1).date()
        end_day = _cal.monthrange(year, month)[1]
        end = (
            today
            if (year == today.year and month == today.month)
            else datetime(year, month, end_day).date()
        )
        label = start.strftime("%B %Y")

        try:
            r = requests.get(
                f"{BILLING_API_BASE_URL}/costs/{organization_id}/deployments",
                headers=headers,
                params={"from": start.strftime("%Y-%m-%d"), "to": end.strftime("%Y-%m-%d")},
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()
            deployments = data.get("deployments", [])
            total = round(sum(d.get("costs", {}).get("total", 0) for d in deployments), 2)
            top = max(deployments, key=lambda d: d.get("costs", {}).get("total", 0), default={})
            monthly.append({
                "month": label,
                "period": f"{start} → {end}",
                "total_cost": total,
                "deployment_count": len(deployments),
                "top_deployment": {
                    "name": top.get("deployment_name"),
                    "id": top.get("deployment_id"),
                    "cost": round(top.get("costs", {}).get("total", 0), 2),
                } if top else None,
            })
        except Exception as e:
            monthly.append({"month": label, "error": str(e)})

    # Month-over-month change
    for i in range(1, len(monthly)):
        prev = monthly[i - 1].get("total_cost", 0)
        curr = monthly[i].get("total_cost", 0)
        if prev and prev > 0:
            monthly[i]["mom_change_pct"] = round(((curr - prev) / prev) * 100, 1)

    return json.dumps({"organization_id": organization_id, "months": months, "trend": monthly}, indent=2)


def get_organization_cost_summary(organization_id: Optional[str] = None) -> str:
    """
    Returns a high-level cost summary for the current calendar month versus
    the previous month. Includes total spend, top 5 deployments by cost, and
    MoM change percentage. Use this for a quick FinOps executive overview.
    """
    import calendar as _cal

    ELASTIC_PLATFORM_API_KEY = os.getenv("ELASTIC_PLATFORM_API_KEY")
    headers = {"Authorization": f"ApiKey {ELASTIC_PLATFORM_API_KEY}", "Accept": "application/json"}

    if not organization_id:
        org_ids = _get_organization_ids()
        if not org_ids:
            return json.dumps({"error": "No organization IDs found."})
        organization_id = org_ids[0]

    today = datetime.today().date()

    def _fetch(start: str, end: str) -> list:
        r = requests.get(
            f"{BILLING_API_BASE_URL}/costs/{organization_id}/deployments",
            headers=headers,
            params={"from": start, "to": end},
            timeout=15,
        )
        r.raise_for_status()
        return r.json().get("deployments", [])

    try:
        # Current month
        cur_start = today.replace(day=1).strftime("%Y-%m-%d")
        cur_end = today.strftime("%Y-%m-%d")
        cur_deps = _fetch(cur_start, cur_end)
        cur_total = round(sum(d.get("costs", {}).get("total", 0) for d in cur_deps), 2)

        # Previous full month
        first_of_current = today.replace(day=1)
        prev_end = (first_of_current - timedelta(days=1))
        prev_start = prev_end.replace(day=1)
        prev_deps = _fetch(prev_start.strftime("%Y-%m-%d"), prev_end.strftime("%Y-%m-%d"))
        prev_total = round(sum(d.get("costs", {}).get("total", 0) for d in prev_deps), 2)

        mom_change = (
            round(((cur_total - prev_total) / prev_total) * 100, 1) if prev_total else None
        )

        top5 = sorted(cur_deps, key=lambda d: d.get("costs", {}).get("total", 0), reverse=True)[:5]

        return json.dumps({
            "organization_id": organization_id,
            "current_month": {
                "period": f"{cur_start} → {cur_end}",
                "total_cost": cur_total,
                "deployment_count": len(cur_deps),
            },
            "previous_month": {
                "period": f"{prev_start} → {prev_end}",
                "total_cost": prev_total,
                "deployment_count": len(prev_deps),
            },
            "mom_change_pct": mom_change,
            "top_5_deployments_this_month": [
                {
                    "name": d.get("deployment_name"),
                    "id": d.get("deployment_id"),
                    "cost": round(d.get("costs", {}).get("total", 0), 2),
                }
                for d in top5
            ],
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_cost_breakdown_by_type(
    organization_id: str,
    deployment_id: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    """
    Groups itemized billing costs by resource type (compute, storage,
    data transfer, snapshot storage, ML, etc.) for a specific deployment.
    Shows which resource category is driving the bill and the cost per unit.
    Defaults to the current calendar month if no dates are provided.
    """
    ELASTIC_PLATFORM_API_KEY = os.getenv("ELASTIC_PLATFORM_API_KEY")
    headers = {"Authorization": f"ApiKey {ELASTIC_PLATFORM_API_KEY}", "Accept": "application/json"}

    today = datetime.today().date()
    start_date = start_date or today.replace(day=1).strftime("%Y-%m-%d")
    end_date = end_date or today.strftime("%Y-%m-%d")

    url = f"{BILLING_API_BASE_URL}/costs/{organization_id}/deployments/{deployment_id}/items"
    try:
        r = requests.get(url, headers=headers, params={"from": start_date, "to": end_date}, timeout=15)
        r.raise_for_status()
        items = r.json().get("costs", {}).get("resources", [])

        by_type: dict = {}
        for item in items:
            kind = item.get("type") or item.get("kind") or "other"
            cost = item.get("cost", {}).get("total", 0) if isinstance(item.get("cost"), dict) else item.get("cost", 0)
            if kind not in by_type:
                by_type[kind] = {"type": kind, "total_cost": 0.0, "line_items": []}
            by_type[kind]["total_cost"] = round(by_type[kind]["total_cost"] + cost, 4)
            by_type[kind]["line_items"].append({
                "name": item.get("name") or item.get("sku"),
                "cost": round(cost, 4),
                "quantity": item.get("quantity"),
                "unit": item.get("unit"),
            })

        breakdown = sorted(by_type.values(), key=lambda x: x["total_cost"], reverse=True)
        total = round(sum(b["total_cost"] for b in breakdown), 2)

        return json.dumps({
            "deployment_id": deployment_id,
            "organization_id": organization_id,
            "period": f"{start_date} → {end_date}",
            "total_cost": total,
            "breakdown_by_type": breakdown,
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})
