import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from databricks import sql
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

load_dotenv()

CATALOG = os.getenv("CATALOG", "workspace")
SCHEMA = os.getenv("SCHEMA", "ecommerce_rag")

st.set_page_config(page_title="RagEcommerce Live", layout="wide")


# -------------------- 1. DATABRICKS SQL LAYER --------------------
def get_db_connection():
    return sql.connect(
        server_hostname=os.getenv("DATABRICKS_SERVER_HOSTNAME"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_TOKEN"),
    )


@st.cache_data(ttl=120, show_spinner="Loading live catalog from Databricks...")
def load_gold_docs() -> pd.DataFrame:
    query = f"""
        SELECT sku, name, brand, category, price, discount_pct, stock_qty, avg_rating, updated_at, chunk_text
        FROM {CATALOG}.{SCHEMA}.gold_rag_docs
        ORDER BY sku
    """
    with get_db_connection() as conn, conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
    return pd.DataFrame(rows, columns=cols)


def update_product_in_databricks(sku: str, new_price: float, new_discount: float, new_stock: int):
    stock_label = " (In Stock)" if new_stock > 0 else " (Out of Stock)"
    params = {
        "sku": sku,
        "price": float(new_price),
        "discount": float(new_discount),
        "stock": int(new_stock),
    }

    with get_db_connection() as conn, conn.cursor() as cur:
        # 1. Update Silver source-of-truth table
        cur.execute(
            f"""
            UPDATE {CATALOG}.{SCHEMA}.silver_products
            SET price = %(price)s,
                discount_pct = %(discount)s,
                stock_qty = %(stock)s,
                updated_at = current_timestamp()
            WHERE sku = %(sku)s
            """,
            params,
        )

        # 2. Rebuild this single SKU's RAG document in Gold
        cur.execute(
            f"""
            MERGE INTO {CATALOG}.{SCHEMA}.gold_rag_docs AS target
            USING (
                SELECT
                    p.sku, p.name, p.brand, p.category, p.price, p.discount_pct,
                    p.stock_qty, p.avg_rating, p.updated_at,
                    CONCAT_WS('\n',
                        CONCAT('SKU: ', p.sku, ' | Product: ', p.name, ' | Brand: ', p.brand),
                        CONCAT(
                            'Category: ', p.category,
                            ' | Price: ', FORMAT_NUMBER(p.price, 2),
                            ' (', CAST(p.discount_pct AS STRING), '% off)',
                            ' | Stock: ', CAST(p.stock_qty AS STRING),
                            '{stock_label}'
                        ),
                        CONCAT('Average Rating: ', CAST(p.avg_rating AS STRING), ' / 5'),
                        CONCAT('Customer Reviews: ', COALESCE(r.top_reviews, 'No reviews yet.')),
                        CONCAT('Last Updated: ', CAST(p.updated_at AS STRING))
                    ) AS chunk_text
                FROM {CATALOG}.{SCHEMA}.silver_products p
                LEFT JOIN {CATALOG}.{SCHEMA}.silver_reviews r ON p.sku = r.sku
                WHERE p.sku = %(sku)s
            ) AS src
            ON target.sku = src.sku
            WHEN MATCHED THEN UPDATE SET *
            """,
            {"sku": sku},
        )


# -------------------- 2. MODELS & RETRIEVAL INDEX --------------------
@st.cache_resource(show_spinner="Loading embedding & reranker models...")
def load_models():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return embedder, reranker


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@st.cache_resource(show_spinner="Indexing catalog for Hybrid Search...")
def build_search_index(chunks_tuple: tuple[str, ...]):
    embedder, _ = load_models()
    chunks = list(chunks_tuple)
    dense_embs = embedder.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
    bm25 = BM25Okapi([tokenize(c) for c in chunks])
    return dense_embs, bm25


def retrieve(
    query: str,
    df: pd.DataFrame,
    dense_embs: np.ndarray,
    bm25: BM25Okapi,
    mode: str = "Advanced (Hybrid + RRF + Rerank)",
    in_stock_only: bool = False,
    max_price: float = 0.0,
    top_k: int = 5,
) -> pd.DataFrame:
    embedder, reranker = load_models()

    # Apply metadata filters first
    mask = np.ones(len(df), dtype=bool)
    if in_stock_only:
        mask &= (df["stock_qty"].values > 0)
    if max_price > 0:
        mask &= (df["price"].values <= max_price)

    valid_idx = np.where(mask)[0]
    if len(valid_idx) == 0:
        return df.iloc[0:0]

    # Dense similarity scores
    q_emb = embedder.encode([query], normalize_embeddings=True)[0]
    dense_scores = np.dot(dense_embs[valid_idx], q_emb)

    if mode == "Naive (Vector Only)":
        top_local = np.argsort(dense_scores)[::-1][:top_k]
        return df.iloc[valid_idx[top_local]]

    # Advanced Mode: Hybrid Search (BM25 + Dense) merged with Reciprocal Rank Fusion (RRF)
    bm25_all = bm25.get_scores(tokenize(query))
    bm25_scores = bm25_all[valid_idx]

    dense_order = np.argsort(dense_scores)[::-1]
    bm25_order = np.argsort(bm25_scores)[::-1]

    rrf_k = 60
    rrf_scores = np.zeros(len(valid_idx), dtype=float)
    for rank, pos in enumerate(dense_order, start=1):
        rrf_scores[pos] += 1.0 / (rrf_k + rank)
    for rank, pos in enumerate(bm25_order, start=1):
        rrf_scores[pos] += 1.0 / (rrf_k + rank)

    # Take top 15 hybrid candidates -> Cross-Encoder Rerank to top_k
    candidate_local = np.argsort(rrf_scores)[::-1][: min(15, len(valid_idx))]
    candidate_global = valid_idx[candidate_local]
    candidate_texts = df.iloc[candidate_global]["chunk_text"].tolist()

    rerank_scores = reranker.predict([(query, text) for text in candidate_texts])
    best_order = np.argsort(rerank_scores)[::-1][:top_k]
    return df.iloc[candidate_global[best_order]]


# -------------------- 3. LLM GENERATION --------------------
def generate_answer(query: str, retrieved_df: pd.DataFrame) -> str:
    if retrieved_df.empty:
        return "No matching products found with your current filters."

    context = "\n\n---\n\n".join(retrieved_df["chunk_text"].tolist())
    api_key = os.getenv("LLM_API_KEY", "").strip()

    if not api_key:
        return (
            "**LLM_API_KEY not set (Retrieval-Only Mode).** "
            "Add a free Groq key in `.env` to enable natural-language answers. "
            "Top retrieved products are shown below."
        )

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
    )
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an e-commerce catalog assistant. Answer ONLY using the provided product context. "
                    "Always cite the exact SKU, current price, discount, and stock status. "
                    "If the information is not in the context, clearly say so."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    )
    return resp.choices[0].message.content


# -------------------- 4. STREAMLIT UI (LOGIN + USER + ADMIN) --------------------
if "role" not in st.session_state:
    st.session_state.role = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Login Gate
if st.session_state.role is None:
    st.title("RagEcommerce Portal")
    st.write("Choose a role to test live RAG retrieval and real-time Databricks catalog updates.")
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

# Load live catalog & search index
df_catalog = load_gold_docs()
dense_embs, bm25 = build_search_index(tuple(df_catalog["chunk_text"].tolist()))

# Sidebar Navigation
st.sidebar.markdown(f"### Role: `{st.session_state.role.upper()}`")
if st.sidebar.button("Refresh from Databricks"):
    load_gold_docs.clear()
    build_search_index.clear()
    st.rerun()
if st.sidebar.button("Logout"):
    st.session_state.role = None
    st.session_state.messages = []
    st.rerun()

# ---- USER PORTAL ----
if st.session_state.role == "user":
    st.title("Shopper AI Assistant")

    rag_mode = st.sidebar.radio(
        "Retrieval Strategy",
        ["Advanced (Hybrid + RRF + Rerank)", "Naive (Vector Only)"],
    )
    in_stock_only = st.sidebar.checkbox("In Stock Only", value=False)
    max_price = st.sidebar.number_input("Max Price (0 = no limit)", min_value=0.0, value=0.0, step=100.0)

    with st.expander("Browse Live Catalog from Databricks"):
        st.dataframe(
            df_catalog[["sku", "name", "brand", "category", "price", "discount_pct", "stock_qty", "avg_rating"]],
            use_container_width=True,
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources") is not None and not msg["sources"].empty:
                with st.expander("Retrieved Products (Context)"):
                    st.dataframe(
                        msg["sources"][["sku", "name", "price", "stock_qty", "avg_rating"]],
                        use_container_width=True,
                    )

    if prompt := st.chat_input("Ask about products, SKUs, prices, stock, or reviews..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner(f"Searching with {rag_mode}..."):
                hits = retrieve(
                    query=prompt,
                    df=df_catalog,
                    dense_embs=dense_embs,
                    bm25=bm25,
                    mode=rag_mode,
                    in_stock_only=in_stock_only,
                    max_price=max_price,
                    top_k=5,
                )
                answer = generate_answer(prompt, hits)

            st.markdown(answer)
            if not hits.empty:
                with st.expander("Retrieved Products (Context)"):
                    st.dataframe(
                        hits[["sku", "name", "price", "stock_qty", "avg_rating"]],
                        use_container_width=True,
                    )

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": hits})

# ---- ADMIN PORTAL ----
elif st.session_state.role == "admin":
    st.title("Admin Catalog Manager (Live Databricks Sync)")
    st.dataframe(
        df_catalog[["sku", "name", "brand", "price", "discount_pct", "stock_qty", "updated_at"]],
        use_container_width=True,
    )

    search_term = st.text_input("Filter SKU or Product Name to Edit")
    filtered = df_catalog
    if search_term:
        filtered = df_catalog[
            df_catalog["sku"].str.contains(search_term, case=False, na=False)
            | df_catalog["name"].str.contains(search_term, case=False, na=False)
        ]

    if filtered.empty:
        st.warning("No matching products found.")
    else:
        options = {f"{r.sku} — {r.name}": r.sku for r in filtered.itertuples()}
        selected_label = st.selectbox("Select Product", list(options.keys()))
        selected_sku = options[selected_label]
        row = df_catalog.loc[df_catalog["sku"] == selected_sku].iloc[0]

        with st.form("admin_update_form"):
            c1, c2, c3 = st.columns(3)
            new_price = c1.number_input("Selling Price", value=float(row["price"]), min_value=0.0, step=10.0)
            new_discount = c2.number_input("Discount (%)", value=float(row["discount_pct"]), min_value=0.0, max_value=100.0, step=1.0)
            new_stock = c3.number_input("Stock Quantity", value=int(row["stock_qty"]), min_value=0, step=1)

            submitted = st.form_submit_button("Save to Databricks & Re-Index", type="primary")
            if submitted:
                with st.spinner("Updating silver_products & gold_rag_docs in Databricks..."):
                    update_product_in_databricks(selected_sku, new_price, new_discount, new_stock)
                    load_gold_docs.clear()
                    build_search_index.clear()
                st.success(f"Updated {selected_sku} in Databricks! Switch to Shopper view to test the new values.")
                st.rerun()