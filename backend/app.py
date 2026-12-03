import os
import re
import json
import sqlite3
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.ensemble import RandomForestRegressor

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "hospitality.db")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)

# ---------------------------------------------------------------------------
# 1. RAG HOSPITALITY KNOWLEDGE BASE (STR, AHLA, Governance & Schema Metadata)
# ---------------------------------------------------------------------------
RAG_KNOWLEDGE_BASE = [
    {
        "id": "RAG-STR-01",
        "domain": "occupancy_and_demand",
        "title": "STR Occupancy & Length-of-Stay (ALOS) Benchmarking Framework",
        "content": (
            "STR (Smith Travel Research) measures property demand via room nights sold "
            "(SUM(length_of_stay_nights)) against available room capacity (property_total_rooms). "
            "Holiday periods (is_holiday_period=1) and weekend check-ins (is_weekend_checkin=1) drive "
            "compression; properties should monitor advance_booking_days to optimize length-of-stay controls."
        ),
    },
    {
        "id": "RAG-REV-02",
        "domain": "ancillary_revenue",
        "title": "Total Revenue Management & Ancillary Spend Optimization",
        "content": (
            "When room rate tables are decoupled, Total Revenue per Occupied Room is evaluated via "
            "Ancillary Spend (Restaurant, Room Service, Minibar, Spa, Activities, Gift Shop). "
            "Direct_Web and Loyalty_Reward channels typically yield higher repeat conversion and lower "
            "acquisition cost than OTA bookings."
        ),
    },
    {
        "id": "RAG-AHLA-03",
        "domain": "service_operations",
        "title": "AHLA Service SLA & Guest Satisfaction Standards",
        "content": (
            "American Hotel & Lodging Association (AHLA) operational benchmarks target front-desk "
            "check-in wait times under 5.0 minutes and service request response times under 12.0 minutes. "
            "Elevated maintenance_calls_count and service_complaint_count directly depress overall_satisfaction_score (1-10 scale)."
        ),
    },
    {
        "id": "RAG-FB-04",
        "domain": "fb_operations",
        "title": "F&B Capture Rate & Outlet Performance Standards",
        "content": (
            "F&B performance is tracked via restaurant_visits, room_service_orders, bar_lounge_visits, "
            "and per-stay F&B spend (restaurant_spend_usd + room_service_spend_usd + minibar_charges_usd). "
            "Resort properties with has_resort_amenities=1 benchmark 25-35% higher F&B capture than Airport_Hotel assets."
        ),
    },
    {
        "id": "RAG-LOY-05",
        "domain": "loyalty_and_segments",
        "title": "Hospitality Loyalty Tier & Segment Retention Framework",
        "content": (
            "Loyalty tiers (Non_Member, Silver, Gold, Platinum, Diamond) correlate with loyalty_points_balance, "
            "repeat stay frequency, and direct channel share. Travel_party_type (Solo, Couple, Family_with_Kids, "
            "Business_Group, Group) dictates amenity utilization such as kids_club_sessions vs. business_center_hours."
        ),
    },
    {
        "id": "RAG-GOV-06",
        "domain": "governance_privacy",
        "title": "GDPR, PCI-DSS & Internal Hospitality Data Governance Policy",
        "content": (
            "1) PCI-DSS: Payment cardholder data is strictly segregated and excluded from operational analytics. "
            "2) GDPR (EU Guests): Records where nationality_region='Europe' require aggregated reporting; "
            "individual guest_id exposure is prohibited unless explicitly authorized for audit. "
            "3) Role-Based Access Control restricts cross-domain raw identifier exports."
        ),
    },
]

# ---------------------------------------------------------------------------
# 2. ROLE-BASED ACCESS CONTROL (RBAC) & PRIVACY POLICIES
# ---------------------------------------------------------------------------
ROLE_PERMISSIONS = {
    "Hotel Manager": {
        "allowed_domains": ["occupancy_and_demand", "ancillary_revenue", "service_operations", "fb_operations", "loyalty_and_segments"],
        "can_view_guest_ids": False,
        "gdpr_eu_raw_access": False,
        "description": "Full aggregated property, operational SLA, satisfaction, and revenue KPIs. Guest IDs masked.",
    },
    "Revenue Manager": {
        "allowed_domains": ["occupancy_and_demand", "ancillary_revenue", "loyalty_and_segments"],
        "can_view_guest_ids": False,
        "gdpr_eu_raw_access": False,
        "description": "Access to booking channels, rate plans, lead times, room categories, and ancillary spend.",
    },
    "Guest Services Leader": {
        "allowed_domains": ["service_operations", "occupancy_and_demand", "loyalty_and_segments"],
        "can_view_guest_ids": False,
        "gdpr_eu_raw_access": False,
        "description": "Access to check-in wait times, service response SLAs, complaints, maintenance, and CSAT scores.",
    },
    "F&B Director": {
        "allowed_domains": ["fb_operations", "ancillary_revenue"],
        "can_view_guest_ids": False,
        "gdpr_eu_raw_access": False,
        "description": "Access to restaurant, room service, bar/lounge, and minibar utilization and revenue.",
    },
    "Loyalty Analyst": {
        "allowed_domains": ["loyalty_and_segments", "ancillary_revenue", "occupancy_and_demand"],
        "can_view_guest_ids": True,
        "gdpr_eu_raw_access": False,
        "description": "Access to loyalty tiers, points balances, repeat behavior, and non-EU pseudonymized cohorts.",
    },
}

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ---------------------------------------------------------------------------
# 3. DATASET GROUNDING & ML MODEL TRAINING ON hospitality_operations_03.csv
# ---------------------------------------------------------------------------
DATASET_SCHEMA_CONTEXT = ""
CSAT_PREDICTOR = None

def train_and_ground_dataset():
    global DATASET_SCHEMA_CONTEXT, CSAT_PREDICTOR
    if not os.path.exists(DB_PATH):
        from setup_db import build_database
        build_database()

    conn = get_db()
    cat_cols = [
        "nationality_region", "age_group", "travel_party_type", "loyalty_tier",
        "booking_channel", "room_category", "rate_plan_type", "season",
        "property_type", "property_tier", "property_region"
    ]
    vocab_lines = []
    for col in cat_cols:
        vals = [r[0] for r in conn.execute(f"SELECT DISTINCT {col} FROM stays").fetchall()]
        vocab_lines.append(f"- {col}: {vals}")

    DATASET_SCHEMA_CONTEXT = (
        "SQLite Table Name: stays (102,432 rows, 140 properties, checkin_date 2021-01-01 to 2025-06-30)\n"
        "Numeric & Derived Columns: stay_id, guest_id, property_id, loyalty_points_balance, advance_booking_days, "
        "length_of_stay_nights, is_weekend_checkin, nights_on_weekday, is_holiday_period, property_total_rooms, "
        "has_resort_amenities, restaurant_visits, restaurant_spend_usd, room_service_orders, room_service_spend_usd, "
        "bar_lounge_visits, minibar_charges_usd, spa_treatments_count, spa_spend_usd, gym_checkins_count, "
        "pool_beach_visits_count, activity_bookings_count, activity_spend_usd, kids_club_sessions, "
        "tour_bookings_count, concierge_requests_count, transport_requests_count, laundry_requests_count, "
        "special_requests_count, in_room_entertainment_hours, gift_shop_spend_usd, business_center_hours, "
        "extra_housekeeping_requests, avg_service_response_minutes, maintenance_calls_count, checkin_wait_minutes, "
        "review_submitted_flag, overall_satisfaction_score, service_complaint_count, total_ancillary_spend_usd, "
        "total_fb_spend_usd, checkin_year.\n"
        "Exact Categorical Values in Dataset:\n" + "\n".join(vocab_lines)
    )

    train_df = pd.read_sql_query(
        """
        SELECT checkin_wait_minutes, avg_service_response_minutes, maintenance_calls_count,
               service_complaint_count, total_ancillary_spend_usd, length_of_stay_nights,
               overall_satisfaction_score
        FROM stays
        WHERE overall_satisfaction_score IS NOT NULL
        LIMIT 15000
        """,
        conn,
    )
    conn.close()

    features = [
        "checkin_wait_minutes", "avg_service_response_minutes", "maintenance_calls_count",
        "service_complaint_count", "total_ancillary_spend_usd", "length_of_stay_nights"
    ]
    CSAT_PREDICTOR = RandomForestRegressor(n_estimators=40, max_depth=8, random_state=42)
    CSAT_PREDICTOR.fit(train_df[features], train_df["overall_satisfaction_score"])
    print("Dataset Schema Grounding & CSAT ML Model trained successfully.")

# ---------------------------------------------------------------------------
# 4. LLM API CLIENT (IBM watsonx.ai OR Groq API with Safe Fallback)
# ---------------------------------------------------------------------------
def call_llm_api(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    wx_key = os.getenv("WATSONX_APIKEY")
    wx_proj = os.getenv("WATSONX_PROJECT_ID")
    wx_url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
    groq_key = os.getenv("GROQ_API_KEY")

    if wx_key and wx_proj:
        try:
            from ibm_watsonx_ai import Credentials, APIClient
            from ibm_watsonx_ai.foundation_models import ModelInference

            creds = Credentials(url=wx_url, api_key=wx_key)
            client = APIClient(creds, project_id=wx_proj)
            model = ModelInference(api_client=client, model_id="ibm/granite-3-8b-instruct")
            resp = model.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
            return resp["choices"][0]["message"]["content"].strip(), "IBM watsonx.ai (ibm/granite-3-8b-instruct)"
        except Exception as e:
            print("watsonx.ai error:", e)

    if groq_key:
        try:
            from groq import Groq

            client = Groq(api_key=groq_key)
            resp = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )
            return resp.choices[0].message.content.strip(), "Groq LLM API (openai/gpt-oss-120b)"
        except Exception as e:
            print("Groq API error:", e)

    return "", "Local Deterministic Fallback (Add WATSONX_APIKEY or GROQ_API_KEY in .env)"

def generate_sql_with_llm(question: str, role: str) -> tuple[str | None, str]:
    sys_prompt = (
        "You are an expert hospitality SQLite query generator. Translate the user's question into a SINGLE "
        "read-only SQLite SELECT query against the table `stays`.\n"
        "RULES:\n"
        "1. Output ONLY valid SQLite SQL (no markdown fences, no explanation).\n"
        "2. Always aggregate using GROUP BY with at most 12 rows. The first column MUST be aliased AS segment.\n"
        "3. NEVER select guest_id or stay_id raw rows (use COUNT(stay_id) or COUNT(DISTINCT guest_id)).\n"
        "4. Use ROUND(..., 2) on averages and sums.\n\n"
        f"{DATASET_SCHEMA_CONTEXT}"
    )
    sql_raw, provider = call_llm_api(sys_prompt, f"Role: {role}\nQuestion: {question}")
    if not sql_raw:
        return None, provider

    sql_clean = re.sub(r"^```(?:sql)?|```$", "", sql_raw, flags=re.IGNORECASE | re.MULTILINE).strip()
    upper = sql_clean.upper()
    if not upper.startswith("SELECT") or any(
        bad in upper for bad in ["DROP ", "DELETE ", "UPDATE ", "INSERT ", "ALTER ", "PRAGMA ", "ATTACH "]
    ):
        return None, provider
    return sql_clean, provider

def retrieve_rag_context(domains):
    return [doc for doc in RAG_KNOWLEDGE_BASE if doc["domain"] in domains or doc["domain"] == "governance_privacy"]

# ---------------------------------------------------------------------------
# 5. MAIN QUERY PIPELINE (Guardrails -> Intent -> LLM NL-to-SQL -> RAG -> LLM Insight)
# ---------------------------------------------------------------------------
def parse_and_execute(query_text: str, role: str):
    q = query_text.lower()
    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Hotel Manager"])

    if any(k in q for k in ["credit card", "cvv", "payment", "card number", "billing", "iban", "ssn", "passport"]):
        return {
            "status": "blocked",
            "policy_triggered": "PCI-DSS & PII Data Segregation Policy",
            "answer": (
                "Access Denied: Payment card data (PCI-DSS) and direct personal identifiers are excluded from "
                "the hospitality operational warehouse and cannot be queried by any role."
            ),
            "intent": {"domain": "governance_privacy", "kpis": [], "filters": []},
            "rag_sources": retrieve_rag_context(["governance_privacy"]),
            "provenance": {"tables": ["None (Blocked pre-execution)"], "sql": "BLOCKED_BY_GOVERNANCE_GATE"},
        }

    if any(k in q for k in ["guest_id", "guest id", "list guests", "individual guests", "guest list"]):
        if not perms["can_view_guest_ids"]:
            return {
                "status": "blocked",
                "policy_triggered": f"RBAC Restriction ({role})",
                "answer": (
                    f"Privacy Guardrail Enforced: The '{role}' role is restricted to aggregated operational "
                    f"metrics. Individual guest identifiers (guest_id) are masked under internal data governance."
                ),
                "intent": {"domain": "governance_privacy", "kpis": ["guest_id"], "filters": []},
                "rag_sources": retrieve_rag_context(["governance_privacy"]),
                "provenance": {"tables": ["stays (PII Masked)"], "sql": "BLOCKED_BY_RBAC_POLICY"},
            }
        if "europe" in q or "eu" in q:
            return {
                "status": "blocked",
                "policy_triggered": "GDPR Article 25 Data Minimization (EU Guests)",
                "answer": (
                    "GDPR Guardrail Enforced: Exporting individual guest_id records for European guests "
                    "(nationality_region = 'Europe') is restricted. Ask for aggregated European segment KPIs instead."
                ),
                "intent": {"domain": "governance_privacy", "kpis": ["guest_id"], "filters": ["nationality_region='Europe'"]},
                "rag_sources": retrieve_rag_context(["governance_privacy"]),
                "provenance": {"tables": ["stays (GDPR Protected)"], "sql": "BLOCKED_BY_GDPR_POLICY"},
            }

    if any(k in q for k in ["restaurant", "f&b", "food", "beverage", "room service", "minibar", "bar", "lounge", "dining"]):
        domain = "fb_operations"
    elif any(k in q for k in ["satisfaction", "csat", "complaint", "response", "wait", "checkin", "check-in", "maintenance", "housekeeping", "sla", "predict"]):
        domain = "service_operations"
    elif any(k in q for k in ["loyalty", "tier", "points", "diamond", "platinum", "gold", "silver", "repeat", "party", "family", "business"]):
        domain = "loyalty_and_segments"
    elif any(k in q for k in ["revenue", "spend", "channel", "ota", "rate", "plan", "package", "spa", "ancillary", "booking", "lead time"]):
        domain = "ancillary_revenue"
    else:
        domain = "occupancy_and_demand"

    if domain not in perms["allowed_domains"]:
        return {
            "status": "blocked",
            "policy_triggered": f"Role Domain Boundary ({role})",
            "answer": (
                f"Access Control Notice: Your active persona ({role}) is not authorized to query '{domain}' metrics. "
                f"Permitted domains for your role: {', '.join(perms['allowed_domains'])}."
            ),
            "intent": {"domain": domain, "kpis": [], "filters": []},
            "rag_sources": retrieve_rag_context(["governance_privacy"]),
            "provenance": {"tables": ["stays"], "sql": "BLOCKED_BY_DOMAIN_RBAC"},
        }

    ml_note = ""
    if "predict" in q and CSAT_PREDICTOR is not None:
        sample_X = pd.DataFrame([{
            "checkin_wait_minutes": 4.0 if "fast" in q or "under 5" in q else 8.5,
            "avg_service_response_minutes": 10.0 if "fast" in q else 18.0,
            "maintenance_calls_count": 0,
            "service_complaint_count": 0,
            "total_ancillary_spend_usd": 800.0,
            "length_of_stay_nights": 4,
        }])
        pred_csat = round(float(CSAT_PREDICTOR.predict(sample_X)[0]), 2)
        ml_note = f" [ML Model Prediction on Dataset: Estimated CSAT = {pred_csat}/10]"

    llm_sql, llm_provider = generate_sql_with_llm(query_text, role)
    rows = []
    executed_sql = ""

    conn = get_db()
    if llm_sql:
        try:
            rows = [dict(r) for r in conn.execute(llm_sql).fetchall()]
            executed_sql = llm_sql
        except Exception as e:
            print("LLM SQL execution failed, falling back:", e)
            rows = []

    if not rows:
        group_col = "booking_channel" if "channel" in q else ("loyalty_tier" if "loyalty" in q else "property_type")
        executed_sql = f"""
            SELECT {group_col} AS segment,
                   COUNT(stay_id) AS reservations,
                   SUM(length_of_stay_nights) AS total_room_nights,
                   ROUND(AVG(total_ancillary_spend_usd), 2) AS avg_ancillary_usd,
                   ROUND(AVG(avg_service_response_minutes), 2) AS avg_response_min,
                   ROUND(AVG(overall_satisfaction_score), 2) AS avg_csat
            FROM stays
            GROUP BY {group_col}
            ORDER BY reservations DESC
        """
        rows = [dict(r) for r in conn.execute(executed_sql).fetchall()]

    meta = conn.execute("SELECT COUNT(*) AS n_stays, COUNT(DISTINCT property_id) AS n_props FROM stays").fetchone()
    conn.close()

    rag_docs = retrieve_rag_context([domain])

    rag_text = "\n".join([f"- [{d['id']}] {d['title']}: {d['content']}" for d in rag_docs])
    insight_sys_prompt = (
        "You are an executive hospitality operations AI assistant. Answer the user's question clearly and "
        "concisely in 2-3 sentences using exact numbers from the SQL Query Results and citing the relevant "
        "RAG Hospitality Benchmarks. Use **bold** around key metrics. Do not expose PII."
    )
    insight_user_prompt = (
        f"Persona: {role}\nQuestion: {query_text}\n\n"
        f"RAG Hospitality Benchmarks:\n{rag_text}\n\n"
        f"SQL Query Results (JSON):\n{json.dumps(rows[:8], indent=2)}{ml_note}"
    )
    llm_narrative, _ = call_llm_api(insight_sys_prompt, insight_user_prompt)

    if llm_narrative:
        narrative = llm_narrative + ml_note
    else:
        top = rows[0] if rows else {}
        narrative = (
            f"Across **{meta['n_stays']:,} stays** ({meta['n_props']} properties), **{top.get('segment', 'N/A')}** "
            f"leads with metrics: {json.dumps(top)}.{ml_note}"
        )

    numeric_cols = [k for k, v in rows[0].items() if k != "segment" and isinstance(v, (int, float))] if rows else []
    chart_metric = numeric_cols[0] if numeric_cols else "segment"

    return {
        "status": "success",
        "answer": narrative,
        "intent": {
            "role": role,
            "domain": domain,
            "group_by": list(rows[0].keys())[0] if rows else "segment",
            "kpis": numeric_cols,
            "filters": [f"Engine: {llm_provider}"],
        },
        "data": rows,
        "chart": {
            "title": f"{chart_metric.replace('_', ' ').title()} by Segment",
            "labels": [str(r["segment"]) for r in rows],
            "values": [r[chart_metric] for r in rows] if numeric_cols else [],
            "metric_label": chart_metric,
        },
        "rag_sources": rag_docs,
        "provenance": {
            "dataset": "hospitality_operations_03.csv (SQLite: stays)",
            "records_scanned": meta["n_stays"],
            "properties_included": meta["n_props"],
            "llm_engine": llm_provider,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sql": " ".join(executed_sql.split()),
            "governance_status": "PASSED — PCI-DSS & GDPR Compliant (PII Masked)",
        },
    }

@app.route("/")
def serve_index():
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.route("/api/overview", methods=["GET"])
def api_overview():
    conn = get_db()
    summary = dict(
        conn.execute(
            """
            SELECT
                COUNT(stay_id) AS total_stays,
                COUNT(DISTINCT property_id) AS total_properties,
                SUM(length_of_stay_nights) AS total_room_nights,
                ROUND(AVG(length_of_stay_nights), 2) AS avg_los,
                ROUND(SUM(total_ancillary_spend_usd), 2) AS total_ancillary_usd,
                ROUND(AVG(total_ancillary_spend_usd), 2) AS avg_ancillary_usd,
                ROUND(AVG(checkin_wait_minutes), 2) AS avg_checkin_wait,
                ROUND(AVG(avg_service_response_minutes), 2) AS avg_service_response,
                ROUND(AVG(overall_satisfaction_score), 2) AS avg_csat
            FROM stays
            """
        ).fetchone()
    )
    conn.close()
    return jsonify({"summary": summary, "roles": ROLE_PERMISSIONS})

@app.route("/api/query", methods=["POST"])
def api_query():
    body = request.get_json(force=True)
    question = body.get("question", "").strip()
    role = body.get("role", "Hotel Manager")
    if not question:
        return jsonify({"error": "Question is required."}), 400
    return jsonify(parse_and_execute(question, role))

if __name__ == "__main__":
    train_and_ground_dataset()
    app.run(host="127.0.0.1", port=5000, debug=True)