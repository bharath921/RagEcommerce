import os
from databricks import sql
from dotenv import load_dotenv

load_dotenv()

CATALOG = os.getenv("CATALOG", "workspace")
SCHEMA = os.getenv("SCHEMA", "ecommerce_rag")

# Update these names if your bronze CSV headers differ
COLS = {
    "prod_id": "Product_ID",
    "prod_name": "Product_Name",
    "brand": "Brand",
    "category": "Category",
    "price": "Selling_Price",
    "discount": "Discount_Percent",
    "stock": "Stock_Quantity",
    "rating": "Avg_Rating",
    "sales_prod_id": "Product_ID",
    "review_text": "Review_Text",
}

def get_conn():
    return sql.connect(
        server_hostname=os.getenv("DATABRICKS_SERVER_HOSTNAME"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_TOKEN"),
    )

def run_setup():
    with get_conn() as conn, conn.cursor() as cur:
        # 0. Inspect bronze_products columns first (helpful if you need to adjust COLS)
        cur.execute(f"DESCRIBE TABLE {CATALOG}.{SCHEMA}.bronze_products")
        print("bronze_products columns:", [r[0] for r in cur.fetchall()])

        # 1. Create silver_products
        print("Creating silver_products...")
        cur.execute(f"""
            CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.silver_products AS
            SELECT
                CAST({COLS['prod_id']} AS STRING) AS sku,
                TRIM(CAST({COLS['prod_name']} AS STRING)) AS name,
                COALESCE(TRIM(CAST({COLS['brand']} AS STRING)), 'Generic') AS brand,
                COALESCE(TRIM(CAST({COLS['category']} AS STRING)), 'General') AS category,
                CAST({COLS['price']} AS DOUBLE) AS price,
                COALESCE(CAST({COLS['discount']} AS DOUBLE), 0.0) AS discount_pct,
                COALESCE(CAST({COLS['stock']} AS INT), 0) AS stock_qty,
                COALESCE(ROUND(CAST({COLS['rating']} AS DOUBLE), 2), 0.0) AS avg_rating,
                current_timestamp() AS updated_at
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY {COLS['prod_id']} ORDER BY {COLS['prod_id']}) AS rn
                FROM {CATALOG}.{SCHEMA}.bronze_products
            )
            WHERE rn = 1
        """)

        # 2. Aggregate top 3 customer reviews per SKU from bronze_sales
        print("Creating silver_reviews...")
        cur.execute(f"""
            CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.silver_reviews AS
            SELECT
                CAST({COLS['sales_prod_id']} AS STRING) AS sku,
                COUNT(*) AS review_count,
                CONCAT_WS(' | ', SLICE(COLLECT_SET(CAST({COLS['review_text']} AS STRING)), 1, 3)) AS top_reviews
            FROM {CATALOG}.{SCHEMA}.bronze_sales
            WHERE {COLS['review_text']} IS NOT NULL AND TRIM(CAST({COLS['review_text']} AS STRING)) != ''
            GROUP BY CAST({COLS['sales_prod_id']} AS STRING)
        """)

        # 3. Build gold_rag_docs (1 self-contained RAG document per product)
        print("Creating gold_rag_docs...")
        cur.execute(f"""
            CREATE OR REPLACE TABLE {CATALOG}.{SCHEMA}.gold_rag_docs AS
            SELECT
                p.sku,
                p.name,
                p.brand,
                p.category,
                p.price,
                p.discount_pct,
                p.stock_qty,
                p.avg_rating,
                p.updated_at,
                CONCAT_WS('\n',
                    CONCAT('SKU: ', p.sku, ' | Product: ', p.name, ' | Brand: ', p.brand),
                    CONCAT(
                        'Category: ', p.category,
                        ' | Price: ', FORMAT_NUMBER(p.price, 2),
                        ' (', CAST(p.discount_pct AS STRING), '% off)',
                        ' | Stock: ', CAST(p.stock_qty AS STRING),
                        CASE WHEN p.stock_qty > 0 THEN ' (In Stock)' ELSE ' (Out of Stock)' END
                    ),
                    CONCAT('Average Rating: ', CAST(p.avg_rating AS STRING), ' / 5'),
                    CONCAT('Customer Reviews: ', COALESCE(r.top_reviews, 'No reviews yet.')),
                    CONCAT('Last Updated: ', CAST(p.updated_at AS STRING))
                ) AS chunk_text
            FROM {CATALOG}.{SCHEMA}.silver_products p
            LEFT JOIN {CATALOG}.{SCHEMA}.silver_reviews r ON p.sku = r.sku
        """)

        cur.execute(f"SELECT COUNT(*) FROM {CATALOG}.{SCHEMA}.gold_rag_docs")
        print(f"Done! gold_rag_docs ready with {cur.fetchone()[0]} products.")

if __name__ == "__main__":
    run_setup()