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
