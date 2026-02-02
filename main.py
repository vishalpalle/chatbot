from fastapi import FastAPI,Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import psycopg2
from psycopg2.pool import SimpleConnectionPool
import json
import logging
from datetime import datetime, timedelta
import hashlib
import subprocess
import sys
from pathlib import Path
import re
from llm_engine import llm_generate, build_system_prompt, load_llm
from collections import Counter


from fastapi.middleware.cors import CORSMiddleware

# ========================= LOGGING =========================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("maritime-llm")
LLM_DEBUG = False

# ========================= CONFIG =========================
DB_CONFIG = {
    "host": "192.168.10.106",
    "port": "5432",
    "dbname": "filter_db",
    "user": "postgres",
    "password": "123456",
}

# Row limits
CHAT_ROWS_LIMIT = 2000        # for chatbot answers
PLOT_ROWS_LIMIT = 20000       # for plotting + drilldown

# Safety guard to prevent excessive memory usage
if PLOT_ROWS_LIMIT > 50000:
    PLOT_ROWS_LIMIT = 50000

SESSION_TTL_MINUTES = 60

QUERY_RESULTS_DIR = Path("/mnt/models/central_llm/query_results")
PLOTS_DIR = Path("/mnt/models/central_llm/plots/output")
QUERY_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ========================= FASTAPI =========================
app = FastAPI(title="Maritime Intelligence API", version="FINAL-STABLE")

@app.on_event("startup")
def load_models_on_startup():
    logger.info("Preloading LLM at startup...")
    load_llm()
    logger.info("LLM loaded successfully.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")

# ========================= MODELS =========================
class QueryRequest(BaseModel):
    question: str
    sessionId: str
    plot_selection: Optional[List[str]] = None

# ========================= DB =========================
db_pool = SimpleConnectionPool(
    minconn=1,
    maxconn=10,
    **DB_CONFIG
)

def get_cursor():
    """Get a connection and cursor from the pool."""
    try:
        conn = db_pool.getconn()
        cur = conn.cursor()
        return conn, cur
    except psycopg2.OperationalError:
        db_pool.closeall()
        raise RuntimeError("Database temporarily unavailable")

# ========================= TABLE METADATA =========================
TABLES = {
    "ifcior": {
        "keywords": ["ifcior", "incident", "incidents"],
        "date_col": "date",
        "lat": "latitude",
        "lon": "longitude",
        "desc": "maritime incidents"
    },
    "attacks": {
        "keywords": ["attack", "piracy", "robbery"],
        "date_col": "date_of_attack",
        "lat": "latitude",
        "lon": "longitude",
        "desc": "piracy / attack events"
    },
    "osint": {
        "keywords": ["osint", "news", "intelligence"],
        "date_col": "created_at",
        "lat": "latitude",
        "lon": "longitude",
        "desc": "open-source intelligence reports"
    }
}


# ========================= STATE =========================
conversation_state: Dict[str, Dict[str, Any]] = {}

def get_state(session):
    return conversation_state.setdefault(session, {})

def update_state(session, **kwargs):
    state = conversation_state.setdefault(session, {})
    state.update(kwargs)
    state["last_activity"] = datetime.utcnow()

# ========================= CLEANUP =========================
def cleanup_sessions():
    now = datetime.utcnow()
    expired = [
        sid for sid, s in conversation_state.items()
        if now - s.get("last_activity", now) > timedelta(minutes=SESSION_TTL_MINUTES)
    ]
    for sid in expired:
        conversation_state.pop(sid, None)

def wants_summary(q: str) -> bool:
    q = q.lower()
    return any(
        phrase in q
        for phrase in [
            "summary",
            "summarize",
            "brief",
            "insights",
            "explain the plot",
            "what does this show"
        ]
    )

def cleanup_query_jsons():
    now = datetime.utcnow()
    for session_dir in QUERY_RESULTS_DIR.iterdir():
        if not session_dir.is_dir():
            continue

        for f in session_dir.glob("*.json"):
            if now - datetime.utcfromtimestamp(f.stat().st_mtime) > timedelta(minutes=SESSION_TTL_MINUTES):
                f.unlink(missing_ok=True)

def reset_session(session: str):
    conversation_state.pop(session, None)

    session_dir = QUERY_RESULTS_DIR / session
    if session_dir.exists():
        for f in session_dir.glob("*.json"):
            f.unlink(missing_ok=True)

def get_session_query_dir(session: str) -> Path:
    d = QUERY_RESULTS_DIR / session
    d.mkdir(parents=True, exist_ok=True)
    return d

# ========================= UTIL =========================
RESET_WORDS = ["all", "overall", "entire", "everything"]
AGG_WORDS = [
    "most", "highest", "maximum", "peak", "spike",
    "least", "minimum", "lowest"
]
DETAIL_WORDS = ["details", "show", "list all", "full"]

RELATIVE_TIME_PATTERNS = {
    "yesterday": timedelta(days=1),
    "last week": timedelta(days=7),
    "past week": timedelta(days=7),
    "last month": timedelta(days=30),
    "past month": timedelta(days=30),
    "last 3 months": timedelta(days=90),
    "past 3 months": timedelta(days=90),
    "last six months": timedelta(days=180),
    "past six months": timedelta(days=180),
    "last year": timedelta(days=365),
    "past year": timedelta(days=365),
}

MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

def select_tables_for_query(question: str, available_tables: list[str]) -> list[str]:
    """
    Decide which tables should be used for this query.
    """
    mentioned = mentioned_tables(question)

    # Explicit table mention → respect it
    if mentioned:
        return [t for t in mentioned if t in available_tables]

    # Generic query → use ALL available tables
    return available_tables

def build_where_clause(session, table, state):
    where = ["session = %s"]
    params = [session]

    tf = state.get("time_filter")
    if tf:
        where.append(f"{TABLES[table]['date_col']} BETWEEN %s AND %s")
        params.extend([tf["from"], tf["to"]])

    return where, params

def extract_time_range(q: str):
    q = q.lower()
    now = datetime.utcnow()

    # relative ranges
    for k, delta in RELATIVE_TIME_PATTERNS.items():
        if k in q:
            return {
                "mode": "relative",
                "from": now - delta,
                "to": now
            }

    # absolute range
    m = re.search(
        r"from\s+(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})",
        q
    )
    if m:
        return {
            "mode": "absolute",
            "from": datetime.fromisoformat(m.group(1)),
            "to": datetime.fromisoformat(m.group(2))
        }

    # single-sided (from date)
    m = re.search(r"from\s+(\d{4}-\d{2}-\d{2})", q)
    if m:
        return {
            "mode": "absolute",
            "from": datetime.fromisoformat(m.group(1)),
            "to": now
        }

    return None

def load_plot_registry(table: str) -> List[Dict]:
    """
    Loads available plot definitions for a table from YAML.
    Safe for future tables.
    """
    path = Path(f"/mnt/models/central_llm/plots/definitions/{table}.yaml")

    if not path.exists():
        return []

    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}

    plots = cfg.get("plots", [])

    # normalize response for frontend checklist
    return [
        {
            "id": p.get("id"),
            "label": p.get("label", p.get("id")),
            "description": p.get("description", "")
        }
        for p in plots
        if p.get("id")
    ]

def safe_execute(sql, params=None):
    conn, cur = get_cursor()
    try:
        cur.execute(sql, params or [])
        if cur.description:
            return cur.fetchall()
        return None
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        db_pool.putconn(conn)

def extract_month(q: str):
    q = q.lower()
    for k, v in MONTHS.items():
        if re.search(rf"\b{k}\b", q):
            return v
    return None

def extract_year(q: str):
    m = re.search(r"\b(19|20)\d{2}\b", q)
    return int(m.group()) if m else None
    
def is_greeting(q: str) -> bool:
    return q.strip().lower() in ["hi", "hello", "hey", "good morning", "good evening"]

def is_correlation_query(q: str) -> bool:
    q = q.lower()
    return any(w in q for w in ["correlate", "related", "nearby", "close to", "association"])

def spatial_correlation(session: str, table_a: str, table_b: str, state, radius_km=50):
    a = TABLES[table_a]
    b = TABLES[table_b]

    where, params = build_where_clause(session, table_a, state)
    where = [w.replace("session =", "a.session =") for w in where]

    sql = f"""
    SELECT
        ST_Distance(
            ST_MakePoint(a.{a['lon']}, a.{a['lat']})::geography,
            ST_MakePoint(b.{b['lon']}, b.{b['lat']})::geography
        ) / 1000 AS distance_km
    FROM {table_a} a
    JOIN {table_b} b
      ON a.session = b.session
     AND ST_DWithin(
           ST_MakePoint(a.{a['lon']}, a.{a['lat']})::geography,
           ST_MakePoint(b.{b['lon']}, b.{b['lat']})::geography,
           {radius_km * 1000}
         )
    WHERE {' AND '.join(where)}
    """

    rows = safe_execute(sql, params) or []
    return [{"distance_km": r[0]} for r in rows]


def detect_intent(q: str) -> str:
    ql = q.lower()

    if is_greeting(ql):
        return "chat"

    if ql.startswith(("how many", "count")):
        return "count"

    if re.search(r"\bwhich\s+(year|month)\b", ql):
        return "temporal_aggregate"

    if any(w in ql for w in AGG_WORDS):
        return "aggregate"

    if any(w in ql for w in ["why", "reason", "explain"]):
        return "explain"

    if any(w in ql for w in ["plot", "graph", "chart", "visualize"]):
        return "plot"

    return "list"

def mentioned_tables(q: str) -> List[str]:
    q = q.lower()
    found = []
    for t, meta in TABLES.items():
        if any(re.search(rf"\b{k}\b", q) for k in meta["keywords"]):
            found.append(t)
    return found

def available_tables(session):
    tables = []
    conn, cur = get_cursor()
    try:
        for t in TABLES:
            cur.execute(f"SELECT 1 FROM {t} WHERE session=%s LIMIT 1", (session,))
            if cur.fetchone():
                tables.append(t)
        return tables
    finally:
        cur.close()
        db_pool.putconn(conn)

def get_active_layers(session: str) -> list[str]:
    active = []
    conn, cur = get_cursor()
    try:
        for table in TABLES:
            cur.execute(
                f"SELECT 1 FROM {table} WHERE session = %s LIMIT 1",
                (session,)
            )
            if cur.fetchone():
                active.append(table)
        return active
    finally:
        cur.close()
        db_pool.putconn(conn)

# ========================= AUTO SUMMARY =========================
def build_analyst_context(
    *,
    intent: str,
    table: str | None = None,
    time_filter: dict | None = None,
    counts: dict | None = None,
    aggregates: dict | None = None,
    spatial: dict | None = None,
    notes: str | None = None
) -> dict:
    return {
        "intent": intent,
        "dataset": table.upper() if table else None,
        "scope": "filtered" if time_filter else "overall",
        "time_filter": time_filter,
        "counts": counts,
        "aggregates": aggregates,
        "spatial": spatial,
        "notes": notes
    }

def generate_auto_summary(context):
    INTENT_TASK = {
        "list": "Summarize the results clearly in 1–2 sentences.",
        "count": "State the exact count in one sentence.",
        "aggregate": "State the computed metric exactly.",
        "spatial": "Summarize the spatial relationship using only the quantitative facts.",
        "explain": "Explain the observed pattern concisely."
    }

    task = INTENT_TASK.get(context["intent"], "State the result clearly.")
    facts = {k: v for k, v in context.items() if v is not None}

    prompt = build_system_prompt(task, facts)

    raw = llm_generate(prompt)

    # ---------------- HARD SANITIZATION ----------------

    # 1️⃣ If ANSWER section exists → return ONLY that
    if "ANSWER:" in raw:
        answer = raw.split("ANSWER:")[-1]
    else:
        answer = raw

    # 2️⃣ Remove everything after known prompt markers
    STOP_MARKERS = [
        "USER QUERY",
        "PRE-COMPUTED FACTS",
        "FACTS:",
        "TASK:",
        "INSTRUCTIONS:",
        "CONTEXT:"
    ]

    for marker in STOP_MARKERS:
        if marker in answer:
            answer = answer.split(marker)[0]

    # 3️⃣ Clean formatting noise
    answer = answer.strip()
    answer = answer.strip('"-')
    answer = re.sub(r"\n{2,}", " ", answer)

    # 4️⃣ Final safety fallback
    if len(answer) < 5:
        return "Analysis completed based on the available data."

    return answer




# ========================= CORE LOGIC =========================
def has_time_intent(q: str) -> bool:
    q = q.lower()
    return (
        extract_time_range(q) is not None
        or any(k in q for k in RELATIVE_TIME_PATTERNS)
        or any(m in q for m in MONTHS)
        or re.search(r"\b(19|20)\d{2}\b", q) is not None
    )

def process_query(question: str, session: str) -> Dict:
    cleanup_sessions()
    cleanup_query_jsons()
    state = get_state(session)
    
    # Compute available tables once per request
    tables = available_tables(session)
    selected_tables = select_tables_for_query(question, tables)

    # 🔒 HARD GUARD — must exist
    if not selected_tables:
        return {
            "answer": "No matching data found in the selected region for this query.",
            "data": []
        }

    # ---- TIME FILTER (NON-STICKY) ----
    time_range = extract_time_range(question)

    if time_range:
        # Apply only when explicitly asked
        update_state(session, time_filter=time_range)
    else:
        # ❗ NO time intent → clear old filter
        state.pop("time_filter", None)

    intent = detect_intent(question)

    if re.search(r"\b(total|overall|entire|all)\b", question.lower()):
        state.pop("time_filter", None)

    

    if not tables:
        return {"answer": "No data found in the selected area.", "data": []}

    # -------- CHAT --------
    if intent == "chat":
        return {
            "answer": "Hello 👋 You can ask about incidents, attacks, trends, or plots.",
            "data": []
        }
    
    # -------- CORRELATION (MUST COME BEFORE MULTI-TABLE SUMMARY) --------
    if is_correlation_query(question):
        mentioned = mentioned_tables(question)

        # If user explicitly mentioned tables, respect that
        correlation_tables = mentioned if len(mentioned) >= 2 else tables

        if len(correlation_tables) < 2:
            return {
                "answer": "Not enough distinct data types available for correlation.",
                "data": []
            }

        correlations = []

        for i in range(len(correlation_tables)):
            for j in range(i + 1, len(correlation_tables)):
                a, b = correlation_tables[i], correlation_tables[j]
                rows = spatial_correlation(session, a, b, state)

                if not rows:
                    continue

                distances = [
                    r["distance_km"]
                    for r in rows
                    if r.get("distance_km") is not None
                ]

                correlations.append({
                    "table_a": a,
                    "table_b": b,
                    "correlation_count": len(rows),
                    "average_distance_km": (
                        round(sum(distances) / len(distances), 1)
                        if distances else None
                    ),
                    "close_events": len([d for d in distances if d <= 20])
                })

        analyst_context = build_analyst_context(
            intent="spatial",
            spatial={
                "pairs": correlations
            }
        )

        return {
            "answer": generate_auto_summary(analyst_context),
            "data": []
        }
    
    # -------- MULTI-TABLE SUMMARY --------
    if len(selected_tables) > 1 and intent in {"list", "count"}:
        combined_counts = {}
        total = 0

        for t in selected_tables:
            where, params = build_where_clause(session, t, state)
            conn, cur = get_cursor()
            try:
                cur.execute(
                    f"SELECT COUNT(*) FROM {t} WHERE {' AND '.join(where)}",
                    params
                )
                c = cur.fetchone()[0]
            finally:
                cur.close()
                db_pool.putconn(conn)
            combined_counts[t] = c
            total += c

        analyst_context = build_analyst_context(
            intent=intent,
            table=None,
            time_filter=state.get("time_filter"),
            counts={
                "total_records": total,
                "by_table": combined_counts
            }
        )

        return {
            "answer": generate_auto_summary(analyst_context),
            "data": [],
            "tables_used": selected_tables
        }

    # -------- SINGLE TABLE --------
    mentioned = mentioned_tables(question)

    if mentioned:
        table = mentioned[0]
    else:
        table = selected_tables[0]

    update_state(session, last_table=table)



    # -------- RESET FILTER --------
    ql = question.lower()

    if any(
        re.search(rf"\b{w}\b", ql)
        for w in RESET_WORDS
    ):
        state.pop("time_filter", None)

    # -------- TIME FILTER --------

    time_filter = state.get("time_filter")

    # -------- AMBIGUOUS COUNT (MULTI-TABLE) --------
    if intent == "count" and len(selected_tables) > 1:
        summary = {}
        total = 0

        for t in tables:
            where, params = build_where_clause(session, t, state)

            conn, cur = get_cursor()
            try:
                cur.execute(
                    f"SELECT COUNT(*) FROM {t} WHERE {' AND '.join(where)}",
                    params
                )
                c = cur.fetchone()[0]

                cur.execute(
                    f"""
                    SELECT MIN({TABLES[t]['date_col']}), MAX({TABLES[t]['date_col']})
                    FROM {t}
                    WHERE {' AND '.join(where)}
                    """,
                    params
                )
                date_min, date_max = cur.fetchone()
            finally:
                cur.close()
                db_pool.putconn(conn)
            summary[t] = c
            total += c

        answer = f"There are {total} total records in the selected area:\n"
        for t, c in summary.items():
            answer += f"• {t.upper()}: {c} {TABLES[t]['desc']}\n"

        analyst_context = build_analyst_context(
            intent="count",
            table=None,
            time_filter=time_filter,
            counts={"total_records": c},
            notes=f"Data covers period from {date_min} to {date_max}"
        )

        return {
            "answer": generate_auto_summary(analyst_context),
            "data": []
        }





    # ---------------- TEMPORAL AGGREGATION ----------------
    if intent == "temporal_aggregate":
        where, params = build_where_clause(session, table, state)

        conn, cur = get_cursor()
        try:
            cur.execute(
                f"""
                SELECT DATE_PART('year', {TABLES[table]['date_col']}) AS year,
                       COUNT(*) AS count
                FROM {table}
                WHERE {' AND '.join(where)}
                GROUP BY year
                ORDER BY count DESC
                LIMIT 1
                """,
                params
            )
            year, count = cur.fetchone()
        finally:
            cur.close()
            db_pool.putconn(conn)

        analyst_context = build_analyst_context(
            intent="aggregate",
            table=table,
            aggregates={
                "metric": "year_with_max_events",
                "year": int(year),
                "value": count
            }
        )

        return {
            "answer": generate_auto_summary(analyst_context),
            "data": []
        }

    # ---------------- AGGREGATION ----------------
    if intent == "aggregate":
        q = question.lower()
        where, params = build_where_clause(session, table, state)
        tf = state.get("time_filter")

        # ---- AVERAGE PER MONTH ----
        if "average" in q or "avg" in q:
            where, params = build_where_clause(session, table, state)

            conn, cur = get_cursor()
            try:
                cur.execute(
                    f"""
                    SELECT AVG(cnt)
                    FROM (
                        SELECT COUNT(*) AS cnt
                        FROM {table}
                        WHERE {' AND '.join(where)}
                        GROUP BY DATE_TRUNC('month', {TABLES[table]['date_col']})
                    ) t
                    """,
                    params
                )

                avg = cur.fetchone()[0]
            finally:
                cur.close()
                db_pool.putconn(conn)

            analyst_context = build_analyst_context(
                intent="aggregate",
                table=table,
                time_filter=state.get("time_filter"),
                aggregates={
                    "metric": "average_per_month",
                    "value": round(avg, 2) if avg is not None else None
                }
            )

            return {
                "answer": generate_auto_summary(analyst_context),
                "data": []
            }



        # ---- WHY SPIKE (EXPLANATION) ----
        if "why" in q and state.get("time_filter"):
            month = state["time_filter"]

            where, params = build_where_clause(session, table, state)
            conn, cur = get_cursor()
            try:
                cur.execute(
                    f"""
                    SELECT category, COUNT(*) AS cnt
                    FROM {table}
                    WHERE {' AND '.join(where)}
                    GROUP BY category
                    ORDER BY cnt DESC
                    LIMIT 5
                    """,
                    params
                )

                rows = [
                    {"category": r[0], "count": r[1]}
                    for r in cur.fetchall()
                ]
            finally:
                cur.close()
                db_pool.putconn(conn)

            facts = {
                "table": table,
                "month": month,
                "top_categories": rows
            }

            prompt = build_system_prompt(
                "Explain why activity increased in this period.",
                facts
            )

            analyst_context = build_analyst_context(
                intent="explain",
                table=table,
                time_filter=month,
                counts={
                    "top_categories": rows
                }
            )

            return {
                "answer": generate_auto_summary(analyst_context),
                "data": []
            }


        # ---- HIGHEST / LOWEST MONTH ----
        order = "DESC"
        label = "highest"

        if any(w in q for w in ["minimum", "least", "lowest"]):
            order = "ASC"
            label = "lowest"

        conn, cur = get_cursor()
        try:
            cur.execute(
                f"""
                SELECT DATE_TRUNC('month', {TABLES[table]['date_col']}) AS period,
                    COUNT(*) AS count
                FROM {table}
                WHERE {' AND '.join(where)}
                GROUP BY period
                ORDER BY count {order}
                LIMIT 1
                """,
                params
            )
            r = cur.fetchone()
        finally:
            cur.close()
            db_pool.putconn(conn)

        analyst_context = build_analyst_context(
            intent="aggregate",
            table=table,
            aggregates={
                "metric": "maximum" if order == "DESC" else "minimum",
                "period": r[0].strftime("%Y-%m"),
                "value": r[1]
            },
            notes=(
                "Result is based on filtered data only."
                if time_filter else
                "Result is based on all available data."
            )
        )

        return {
            "answer": generate_auto_summary(analyst_context),
            "data": []
        }


    # ---------------- EXPLANATION ----------------
    if intent == "explain":
        table = state.get("last_table")
        month = state.get("time_filter")

        if not table:
            return {
                "answer": "Please specify what data you want an explanation for.",
                "data": []
            }
        analyst_context = build_analyst_context(
            intent="explain",
            table=table,
            time_filter=state.get("time_filter"),
            notes="Explain observed increase or notable pattern."
        )

        return {
            "answer": generate_auto_summary(analyst_context),
            "data": []
        }


    # -------- DRILL DOWN (FULL RECORDS) --------
    if any(w in question.lower() for w in DETAIL_WORDS):
        where, params = build_where_clause(session, table, state)

        conn, cur = get_cursor()
        try:
            cur.execute(
                f"SELECT * FROM {table} WHERE {' AND '.join(where)} LIMIT %s",
                params + [CHAT_ROWS_LIMIT]
            )
            rows = [
                dict(zip([d[0] for d in cur.description], r))
                for r in cur.fetchall()
            ]
        finally:
            cur.close()
            db_pool.putconn(conn)

        return {
            "answer": f"Showing detailed records for {table.upper()}.",
            "data": rows,
            "table_used": table
        }

    
    # -------- LIST (SUMMARY ONLY) --------
    where, params = build_where_clause(session, table, state)

    conn, cur = get_cursor()
    try:
        cur.execute(
            f"SELECT * FROM {table} WHERE {' AND '.join(where)} LIMIT %s",
            params + [CHAT_ROWS_LIMIT]
        )
        rows = [
            dict(zip([d[0] for d in cur.description], r))
            for r in cur.fetchall()
        ]
        cur.execute(f"""
            SELECT MIN({TABLES[table]['date_col']}), MAX({TABLES[table]['date_col']})
            FROM {table}
            WHERE {' AND '.join(where)}
        """, 
        params
        )
        date_min, date_max = cur.fetchone()
    finally:
        cur.close()
        db_pool.putconn(conn)

    update_state(session, last_rows=rows)
    qid = hashlib.md5(
        f"{session}{table}{time_filter}".encode()
    ).hexdigest()[:16]

    with open(get_session_query_dir(session) / f"{qid}.json", "w") as f:
        json.dump({"rows": rows}, f, default=str)

    update_state(session, last_query_id=qid)

    # ---- HUMAN READABLE SUMMARY ----
    summary = {}

    for r in rows:
        key = r.get("category") or r.get("attack_type") or "Other"
        summary[key] = summary.get(key, 0) + 1


    category_counts = Counter(
        r.get("category") or r.get("attack_type") or "Other"
        for r in rows
    )
    update_state(
        session,
        last_counts={
            "total_records": len(rows),
            "top_categories": dict(category_counts.most_common(5))
        }
    )

    analyst_context = build_analyst_context(
        intent="list",
        table=table,
        time_filter=time_filter,
        counts={
            "total_records": len(rows),
            "top_categories": dict(category_counts.most_common(5))
        }
    )

    return {
        "answer": generate_auto_summary(analyst_context),
        "data": [],
        "table_used": table
    }




# ========================= API =========================
@app.post("/query")
async def query(req: QueryRequest, request: Request):
    # -------- PLOT ID AS SHORTCUT --------
    if not req.plot_selection:
        plots = load_plot_registry(get_state(req.sessionId).get("last_table", ""))
        plot_ids = {p["id"] for p in plots}

        if req.question.strip() in plot_ids:
            req.plot_selection = [req.question.strip()]


    # -------- PLOT REQUEST --------
    if req.plot_selection:
        state = get_state(req.sessionId)
        qid = state.get("last_query_id")

        mentioned = mentioned_tables(req.question)

        if mentioned:
            table = mentioned[0]
        elif state.get("last_table"):
            table = state["last_table"]
        else:
            tables = available_tables(req.sessionId)
            if not tables:
                return {
                    "success": False,
                    "message": "No data available for plotting."
                }
            table = tables[0]

        update_state(req.sessionId, last_table=table)

        
        #  AUTO-BUILD QUERY DATA IF NO PRIOR QUERY EXISTS
        if not qid:
            where, params = build_where_clause(req.sessionId, table, state)

            conn, cur = get_cursor()
            try:
                cur.execute(
                    f"""
                    SELECT *
                    FROM {table}
                    WHERE {' AND '.join(where)}
                    LIMIT %s
                    """,
                    params + [PLOT_ROWS_LIMIT]
                )

                rows = [
                    dict(zip([d[0] for d in cur.description], r))
                    for r in cur.fetchall()
                ]
            finally:
                cur.close()
                db_pool.putconn(conn)

            if not rows:
                return {
                    "success": False,
                    "message": "No data available for plotting with current filters."
                }

            qid = hashlib.md5(
                f"{req.question}{req.sessionId}".encode()
            ).hexdigest()[:16]

            with open(get_session_query_dir(req.sessionId) / f"{qid}.json", "w") as f:
                json.dump({"rows": rows}, f, default=str)

            update_state(req.sessionId, last_query_id=qid)


        # RENDER PLOTS (PNG + HTML)
        subprocess.run([
            sys.executable,
            "/mnt/models/central_llm/plots/render.py",
            "--input", str(get_session_query_dir(req.sessionId) / f"{qid}.json"),
            "--table", table,
            "--plots", ",".join(req.plot_selection)
        ])

        base_url = str(request.base_url).rstrip("/")

        # RESPONSE (SUMMARY ONLY IF USER ASKS)
        plots = []

        for pid in req.plot_selection:
            plot_response = {
                "id": pid,
                "interactive_url": f"{base_url}/plots/{table}_{pid}.html"
            }

            # Re-compute counts from current query data for summary
            qid = state.get("last_query_id")
            summary_text = ""
            
            if qid:
                query_file = get_session_query_dir(req.sessionId) / f"{qid}.json"
                if query_file.exists():
                    with open(query_file) as f:
                        data = json.load(f)
                        rows = data.get("rows", [])
                        
                        category_counts = Counter(
                            r.get("category") or r.get("attack_type") or "Other"
                            for r in rows
                        )
                        
                        summary_text = generate_auto_summary(
                            build_analyst_context(
                                intent="list",
                                table=table,
                                time_filter=state.get("time_filter"),
                                counts={
                                    "total_records": len(rows),
                                    "top_categories": dict(category_counts.most_common(5))
                                }
                            )
                        )
            
            plot_response["summary"] = summary_text
            plots.append(plot_response)

        return {
            "success": True,
            "plots": plots
        }


    # -------- PLOT INTENT WITHOUT SELECTION --------
    if detect_intent(req.question) == "plot" and not req.plot_selection:
        state = get_state(req.sessionId)
        tables = available_tables(req.sessionId)

        if not tables:
            return {
                "success": False,
                "message": "No data available in the selected region."
            }

        # determine table
        mentioned = mentioned_tables(req.question)
        table = mentioned[0] if mentioned else state.get("last_table", tables[0])

        update_state(req.sessionId, last_table=table)

        plots = load_plot_registry(table)

        if not plots:
            return {
                "success": False,
                "message": f"No plots available for {table.upper()}."
            }

        return {
            "success": True,
            "needs_plot_selection": True,
            "table": table,
            "available_plots": plots
        }


    # -------- NORMAL QUERY --------
    result = process_query(req.question, req.sessionId)

    qid = hashlib.md5(
        f"{req.question}{req.sessionId}".encode()
    ).hexdigest()[:16]

    if result.get("data"):
        with open(get_session_query_dir(req.sessionId) / f"{qid}.json", "w") as f:
            json.dump({"rows": result["data"]}, f, default=str)

        update_state(req.sessionId, last_query_id=qid)

    return {
        "success": True,
        "query_id": qid,
        **result
    }


# ========================= RUN =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9000)
