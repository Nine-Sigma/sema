"""A neutral context for the NL2SQL consumer tests, and validator cases that hold under any
identifier quoting: `{q}` is the dialect's identifier quote."""

from sema.models.context import PhysicalAsset, SemanticContextObject

QUOTINGS = [("duckdb", '"'), ("databricks", "`")]
ACCEPTED = [
    "SELECT c.{q}customer_name{q} FROM shop.{q}customer{q} AS c",
    "SELECT C.customer_name, a.account_id FROM shop.customer c "
    "JOIN fixcat.shop.account a ON a.customer_id = c.customer_id",
    "WITH big AS (SELECT region_code, count(*) AS n FROM shop.customer GROUP BY 1) "
    "SELECT big.n, region_code FROM big",
    "SELECT s.n FROM (SELECT count(*) AS n FROM shop.customer) AS s WHERE n > 0",
    "SELECT region_code, count(*) AS {q}how many{q} FROM shop.customer "
    "GROUP BY 1 ORDER BY {q}how many{q}",
    "SELECT c.customer_id FROM shop.customer c WHERE EXISTS "
    "(SELECT 1 FROM shop.account a WHERE a.customer_id = c.customer_id)",
    "SELECT region_code AS r, count(*) AS n FROM shop.customer GROUP BY r HAVING n > 1 ORDER BY n",
    "WITH d AS (SELECT * FROM shop.customer) SELECT d.customer_id, region_code FROM d",
    "SELECT x.k FROM (SELECT customer_id AS k FROM shop.customer "
    "UNION ALL SELECT customer_id FROM shop.account) x ORDER BY k",
    "SELECT customer_id AS k FROM shop.customer UNION ALL "
    "SELECT customer_id FROM shop.account ORDER BY k",
    "SELECT t.v, w FROM (VALUES (1, 2)) AS t(v, w)",
    "SELECT region_code, count(*) AS n FROM shop.customer GROUP BY region_code "
    "QUALIFY row_number() OVER (ORDER BY n DESC) = 1",
    "SELECT x.customer_id FROM shop.customer c JOIN LATERAL (SELECT a.customer_id "
    "FROM shop.account a WHERE a.customer_id = c.customer_id) x ON TRUE",
    "SELECT u.item FROM shop.customer c, UNNEST([1, 2]) AS u",
    "SELECT r.{q}k{q}, k, m FROM (SELECT customer_id FROM shop.customer) AS r(k), "
    "(SELECT count(*) AS m FROM shop.account) AS r2",
]
# Each statement with a word its first error must hold.
REFUSED = [
    ("SELECT c.{q}account_id{q} FROM shop.customer c", "account_id"),
    ("SELECT a.nope FROM shop.customer c JOIN shop.account a "
     "ON a.customer_id = c.customer_id", "nope"),
    ("WITH big AS (SELECT 1 AS n) SELECT n FROM {q}bigger{q}", "bigger"),
    ("SELECT nope FROM (SELECT count(*) AS n FROM shop.customer) AS s", "nope"),
    ("SELECT 1; DROP TABLE shop.customer", "SELECT"),
    ("DROP TABLE shop.customer", "SELECT"),
    # An output alias names nothing outside its select's GROUP BY, HAVING, QUALIFY, ORDER BY.
    ("SELECT max(tax_ref) AS tax_ref FROM shop.customer", "tax_ref"),
    ("SELECT region_code, sum(amount) AS amount FROM shop.customer "
     "GROUP BY region_code", "amount"),
    ("SELECT customer_id FROM shop.customer WHERE secret IN (SELECT 1 AS secret)", "secret"),
    ("SELECT customer_id, row_number() OVER (ORDER BY hidden) AS hidden "
     "FROM shop.customer", "hidden"),
    # A CTE or a derived table gives only its own outputs; a star gives the listed columns.
    ("SELECT d.tax_ref FROM (SELECT * FROM shop.customer) d", "tax_ref"),
    ("WITH d AS (SELECT * FROM shop.customer) SELECT d.tax_ref FROM d", "tax_ref"),
    ("SELECT s.ssn FROM (SELECT customer_id FROM shop.customer) s", "ssn"),
    ("SELECT tax_ref FROM (SELECT * FROM shop.customer) d", "tax_ref"),
    # A star over a table and a table function still gives only what is known.
    ("SELECT d.tax_ref FROM (SELECT * FROM shop.customer c, UNNEST([1, 2]) AS u) d", "tax_ref"),
    ("WITH d AS (SELECT * FROM shop.customer c, UNNEST([1, 2]) AS u) "
     "SELECT d.tax_ref FROM d", "tax_ref"),
    ("SELECT d.tax_ref FROM (SELECT * FROM shop.customer c, (VALUES (1)) v) d", "tax_ref"),
    # A query that writes is not a read.
    ("SELECT customer_id INTO newtable FROM shop.customer", "SELECT"),
    ("WITH d AS (INSERT INTO shop.customer VALUES (1) RETURNING *) SELECT 1", "SELECT"),
]


def shop_sco() -> SemanticContextObject:
    return SemanticContextObject(
        physical_assets=[
            PhysicalAsset(catalog="fixcat", schema="shop", table="customer",
                          columns=["customer_id", "customer_name", "region_code"]),
            PhysicalAsset(catalog="fixcat", schema="shop", table="account",
                          columns=["account_id", "customer_id"]),
        ],
        consumer="nl2sql",
    )
