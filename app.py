import os
import re
import pandas as pd
import streamlit as st
from databricks import sql
from databricks.ai_search.client import AISearchClient
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="RagEcommerce Live", layout="wide")


# -------------------- 1. SECRETS & CONFIG --------------------
def get_secret(key: str, default: str | None = None) -> str | None:
    # 1. Check local .env / environment variables first (avoids Streamlit secrets warning locally)
    val = os.getenv(key)
    if val is not None and val != "":
        return val

    # 2. Fall back to Streamlit Cloud secrets
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass

    return default

CATALOG = get_secret("CATALOG", "workspace")
SCHEMA = get_secret("SCHEMA", "ecommerce_rag")
TABLE_FQN = f"{CATALOG}.{SCHEMA}.bronze_products"
VS_ENDPOINT = "ecommerce_ai_search_endpoint"
VS_INDEX = f"{CATALOG}.{SCHEMA}.bronze_products_index"


# -------------------- 2. DATABRICKS SQL & AI SEARCH --------------------
def get_db_connection():
    host = get_secret("DATABRICKS_SERVER_HOSTNAME")
    http_path = get_secret("DATABRICKS_HTTP_PATH")
    token = get_secret("DATABRICKS_TOKEN")

    if not all([host, http_path, token]):
        st.error("Missing Databricks credentials. Add them to `.env` or Streamlit Cloud -> Settings -> Secrets.")
        st.stop()

    return sql.connect(
        server_hostname=host,
        http_path=http_path,
        access_token=token,
    )


@st.cache_resource
def get_ai_search_index():
    host = get_secret("DATABRICKS_SERVER_HOSTNAME")
    if not host.startswith("https://"):
        host = f"https://{host}"
    client = AISearchClient(
        workspace_url=host,
        personal_access_token=get_secret("DATABRICKS_TOKEN"),
    )
    return client.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX)


@st.cache_data(ttl=120, show_spinner="Loading products from Databricks...")
def load_products() -> pd.DataFrame:
    with get_db_connection() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT * FROM {TABLE_FQN}")
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
    return pd.DataFrame(rows, columns=cols)


@st.cache_data(ttl=600)
def get_table_schema() -> str:
    with get_db_connection() as conn, conn.cursor() as cur:
        cur.execute(f"DESCRIBE TABLE {TABLE_FQN}")
        cols = [f"{r[0]} ({r[1]})" for r in cur.fetchall() if r[0] and not r[0].startswith("#")]
    return f"Table: {TABLE_FQN}\nColumns: " + ", ".join(cols)


def update_product_in_databricks(prod_id: str, new_price: float, new_discount: float, new_stock: int):
    params = {
        "prod_id": prod_id,
        "price": float(new_price),
        "discount": float(new_discount),
        "stock": int(new_stock),
    }
    with get_db_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            UPDATE {TABLE_FQN}
            SET Selling_Price = %(price)s,
                Discount_Percent = %(discount)s,
                Stock_Quantity = %(stock)s
            WHERE CAST(Product_ID AS STRING) = %(prod_id)s
            """,
            params,
        )
    # Trigger incremental sync on Databricks AI Search
    try:
        get_ai_search_index().sync()
    except Exception:
        pass


# -------------------- 3. ENTITY RESOLUTION + TEXT-TO-SQL --------------------
def resolve_product_names(question: str, top_k: int = 5) -> str:
    """Uses Databricks AI Search (Hybrid) to resolve misspelled/fuzzy product names."""
    try:
        index = get_ai_search_index()
        results = index.similarity_search(
            query_text=question,
            columns=["Product_ID", "Product_Name"],
            num_results=top_k,
            query_type="HYBRID",
        )
        rows = results.get("result", {}).get("data_array", [])
        if not rows:
            return "None"
        return "\n".join([f"- Product_ID: {r[0]} | Product_Name: {r[1]}" for r in rows])
    except Exception as e:
        return f"Unavailable ({e})"


def ask_products_table(question: str) -> tuple[str, str, pd.DataFrame]:
    api_key = get_secret("LLM_API_KEY", "").strip()
    if not api_key:
        st.error("Missing `LLM_API_KEY`. Add your Groq key to `.env` or Streamlit Secrets.")
        st.stop()

    llm = OpenAI(
        api_key=api_key,
        base_url=get_secret("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
    )
    model = get_secret("LLM_MODEL", "openai/gpt-oss-120b")

    schema_text = get_table_schema()
    matched_products = resolve_product_names(question, top_k=5)

    # 1. Generate Spark SQL
    sql_resp = llm.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Databricks Spark SQL expert.\n"
                    f"{schema_text}\n\n"
                    "Possible matching products from fuzzy/vector search (use these exact names or IDs "
                    "if the user is asking about a specific product, even if misspelled; ignore them for "
                    "global questions like max, min, count, average, or top/bottom across the whole table):\n"
                    f"{matched_products}\n\n"
                    "Rules:\n"
                    "- Output ONLY raw Spark SQL (no markdown fences, no explanation).\n"
                    "- Use ONLY SELECT statements.\n"
                    "- Always include LIMIT 10 unless it is a single-row aggregation."
                ),
            },
            {"role": "user", "content": question},
        ],
    )
    sql_query = re.sub(
        r"^```sql\s*|\s*```$", "", sql_resp.choices[0].message.content.strip(), flags=re.IGNORECASE
    ).strip()

    # 2. Read-only safety guardrail
    upper_sql = sql_query.upper()
    if not upper_sql.startswith("SELECT") or any(
        kw in upper_sql for kw in ["DROP ", "DELETE ", "UPDATE ", "INSERT ", "ALTER ", "TRUNCATE "]
    ):
        raise ValueError(f"Blocked unsafe SQL: {sql_query}")

    # 3. Execute on Databricks
    with get_db_connection() as conn, conn.cursor() as cur:
        cur.execute(sql_query)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
    result_df = pd.DataFrame(rows, columns=cols)

    # 4. Summarize exact SQL results
    if result_df.empty:
        return "No matching records were found in the products table.", sql_query, result_df

    ans_resp = llm.chat.completions.create(
        model=model,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": "Answer the user's question clearly and concisely using ONLY the provided SQL result table.",
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nResult:\n{result_df.to_markdown(index=False)}",
            },
        ],
    )
    return ans_resp.choices[0].message.content, sql_query, result_df


# -------------------- 4. STREAMLIT UI (LOGIN + USER + ADMIN) --------------------
if "role" not in st.session_state:
    st.session_state.role = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if st.session_state.role is None:
    st.title("RagEcommerce Portal")
    st.write("Choose a role to query the live Databricks products table or manage inventory.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Login as Shopper (User)", use_container_width=True, type="primary"):
            st.session_state.role = "user"
            st.rerun()
    with c2:
        if st.button("Login as Catalog Admin", use_container_width=True):
            st.session_state.role = "admin"
            st.rerun()
    st.stop()

df_products = load_products()

# Sidebar
st.sidebar.markdown(f"### Role: `{st.session_state.role.upper()}`")
if st.sidebar.button("Refresh from Databricks"):
    load_products.clear()
    get_table_schema.clear()
    st.rerun()
if st.sidebar.button("Logout"):
    st.session_state.role = None
    st.session_state.messages = []
    st.rerun()

# ---- USER PORTAL ----
if st.session_state.role == "user":
    st.title("Shopper AI Assistant")

    with st.expander("Browse Live Products Table"):
        st.dataframe(df_products, use_container_width=True)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sql"):
                with st.expander("View Generated SQL & Data"):
                    st.code(msg["sql"], language="sql")
                    if msg.get("data") is not None and not msg["data"].empty:
                        st.dataframe(msg["data"], use_container_width=True)

    if prompt := st.chat_input("Ask anything (e.g., 'Which product has the max price?' or 'price of samsng buds')"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Resolving product names & querying Databricks..."):
                try:
                    answer, sql_query, result_df = ask_products_table(prompt)
                    st.markdown(answer)
                    with st.expander("View Generated SQL & Data"):
                        st.code(sql_query, language="sql")
                        if not result_df.empty:
                            st.dataframe(result_df, use_container_width=True)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sql": sql_query, "data": result_df}
                    )
                except Exception as e:
                    st.error(f"Query failed: {e}")

# ---- ADMIN PORTAL ----
elif st.session_state.role == "admin":
    st.title("Admin Catalog Manager (Live Databricks Sync)")
    st.dataframe(df_products, use_container_width=True)

    search_term = st.text_input("Filter Product_ID or Product_Name to Edit")
    filtered = df_products
    if search_term:
        filtered = df_products[
            df_products["Product_ID"].astype(str).str.contains(search_term, case=False, na=False)
            | df_products["Product_Name"].astype(str).str.contains(search_term, case=False, na=False)
        ]

    if filtered.empty:
        st.warning("No matching products found.")
    else:
        options = {f"{r.Product_ID} — {r.Product_Name}": str(r.Product_ID) for r in filtered.itertuples()}
        selected_label = st.selectbox("Select Product", list(options.keys()))
        selected_id = options[selected_label]
        row = df_products.loc[df_products["Product_ID"].astype(str) == selected_id].iloc[0]

        with st.form("admin_update_form"):
            c1, c2, c3 = st.columns(3)
            new_price = c1.number_input("Selling Price", value=float(row["Selling_Price"]), min_value=0.0, step=10.0)
            new_discount = c2.number_input(
                "Discount (%)", value=float(row["Discount_Percent"]), min_value=0.0, max_value=100.0, step=1.0
            )
            new_stock = c3.number_input("Stock Quantity", value=int(row["Stock_Quantity"]), min_value=0, step=1)

            if st.form_submit_button("Save to Databricks & Sync Index", type="primary"):
                with st.spinner("Updating Databricks table & syncing AI Search index..."):
                    update_product_in_databricks(selected_id, new_price, new_discount, new_stock)
                    load_products.clear()
                st.success(f"Updated {selected_id} in Databricks!")
                st.rerun()