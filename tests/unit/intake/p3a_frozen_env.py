"""Statements, hierarchy checks and path checks frozen at ab64e21, before unit P3a.

Generated once from the base builders over the scenarios in ``p3a_env``; the warehouse text
is today's backtick SQL. Do not regenerate after P3a lands: these are the reference.
"""

from __future__ import annotations

# One scenario name to its statements, in the order they ran.
WAREHOUSE_SQL: dict[str, list[str]] = {
    "count_rows": [
        "SELECT COUNT(*) FROM `sch`.`items`",
    ],
    "describe_relation": [
        (
            "SELECT COUNT(*), COUNT(`item_id`), COUNT(DISTINCT `item_id`), "
            "AVG(LENGTH(CAST(`item_id` AS STRING))), COUNT(`parent_id`), COUNT(DISTINCT "
            "`parent_id`), AVG(LENGTH(CAST(`parent_id` AS STRING))), COUNT(`label`), "
            "COUNT(DISTINCT `label`), AVG(LENGTH(CAST(`label` AS STRING))), COUNT(`rank`), "
            "COUNT(DISTINCT `rank`), AVG(LENGTH(CAST(`rank` AS STRING))) FROM `sch`.`items`"
        ),
    ],
    "check_join": [
        (
            "WITH a AS (SELECT CAST(`item_id` AS STRING) AS k, COUNT(*) AS n FROM `sch`.`items` "
            "WHERE `item_id` IS NOT NULL GROUP BY 1), b AS (SELECT CAST(`parent_id` AS STRING) AS "
            "k, COUNT(*) AS n FROM `sch`.`items` WHERE `parent_id` IS NOT NULL GROUP BY 1) SELECT "
            "(SELECT COUNT(*) FROM a), (SELECT COUNT(*) FROM a WHERE k IN (SELECT k FROM b)), "
            "(SELECT COUNT(*) FROM b), (SELECT COUNT(*) FROM b WHERE k IN (SELECT k FROM a)), "
            "(SELECT COALESCE(MAX(n), 0) FROM a WHERE k IN (SELECT k FROM b)), (SELECT "
            "COALESCE(MAX(n), 0) FROM b WHERE k IN (SELECT k FROM a))"
        ),
    ],
    "overlapping_ranges": [
        (
            "WITH s AS (SELECT MIN(`item_id`) AS lo0, MAX(`item_id`) AS hi0, MIN(`parent_id`) AS "
            "lo1, MAX(`parent_id`) AS hi1 FROM `sch`.`items`), r0 AS (SELECT 0 AS i, lo0 AS lo, "
            "hi0 AS hi FROM s UNION ALL SELECT 1 AS i, lo1 AS lo, hi1 AS hi FROM s) SELECT a.i, "
            "b.i FROM r0 a JOIN r0 b ON a.i < b.i AND a.lo <= b.hi AND b.lo <= a.hi"
        ),
    ],
    "count_distinct": [
        (
            "SELECT COUNT(*) FROM (SELECT DISTINCT `item_id`, `label` FROM `sch`.`items` WHERE "
            "(`rank` IS NOT NULL) AND `item_id` IS NOT NULL AND `label` IS NOT NULL) t"
        ),
    ],
    "count_where": [
        (
            "SELECT COUNT(*), COUNT(CASE WHEN `label` IS NULL THEN 1 END) FROM `sch`.`items` "
            "WHERE `rank` = 1"
        ),
    ],
    "check_levels": [
        (
            "SELECT (SELECT COUNT(*) FROM `sch`.`items` WHERE (`item_id` IS NULL AND (`parent_id` "
            "IS NOT NULL OR `label` IS NOT NULL)) OR (`parent_id` IS NULL AND (`label` IS NOT "
            "NULL))), (SELECT COUNT(*) FROM (SELECT `parent_id` FROM (SELECT DISTINCT `item_id`, "
            "`parent_id` FROM `sch`.`items` WHERE `parent_id` IS NOT NULL) p1 GROUP BY "
            "`parent_id` HAVING COUNT(*) > 1) m1) + (SELECT COUNT(*) FROM (SELECT `label` FROM "
            "(SELECT DISTINCT `item_id`, `parent_id`, `label` FROM `sch`.`items` WHERE `label` IS "
            "NOT NULL) p2 GROUP BY `label` HAVING COUNT(*) > 1) m2)"
        ),
    ],
    "sample_values": [
        (
            "SELECT DISTINCT `label` FROM `sch`.`items` WHERE `label` IS NOT NULL ORDER BY 1 "
            "LIMIT 5"
        ),
    ],
    "bounded_sample_values": [
        "SELECT COUNT(DISTINCT `label`) FROM `sch`.`items`",
        (
            "SELECT DISTINCT `label` FROM `sch`.`items` WHERE `label` IS NOT NULL ORDER BY 1 "
            "LIMIT 5"
        ),
    ],
    "sample_rows": [
        "SELECT `label`, `rank` FROM `sch`.`items` LIMIT 5",
    ],
    "read_schema_text": [
        "SELECT `label`, `rank` FROM `sch`.`items` ORDER BY 1, 2 LIMIT 5",
    ],
    "read_schema_text_all": [
        "SELECT `label` FROM `sch`.`items`",
    ],
    "count_listed_names": [
        (
            "SELECT COUNT(DISTINCT CASE WHEN o = 0 THEN n END), COUNT(DISTINCT CASE WHEN o = 0 "
            "AND n IN ('alpha beta', 'gamma') THEN n END), COUNT(CASE WHEN o = 1 THEN 1 END) FROM "
            "(SELECT CONCAT_WS(' ', NULLIF(CASE WHEN LENGTH(p0_0) >= 4 AND SUBSTR(p0_0, "
            "LENGTH(p0_0), 1) = 's' AND SUBSTR(p0_0, LENGTH(p0_0) - 1, 1) <> 's' THEN "
            "SUBSTR(p0_0, 1, LENGTH(p0_0) - 1) ELSE p0_0 END, ''), NULLIF(CASE WHEN LENGTH(p0_1) "
            ">= 4 AND SUBSTR(p0_1, LENGTH(p0_1), 1) = 's' AND SUBSTR(p0_1, LENGTH(p0_1) - 1, 1) "
            "<> 's' THEN SUBSTR(p0_1, 1, LENGTH(p0_1) - 1) ELSE p0_1 END, ''), NULLIF(CASE WHEN "
            "LENGTH(p1_0) >= 4 AND SUBSTR(p1_0, LENGTH(p1_0), 1) = 's' AND SUBSTR(p1_0, "
            "LENGTH(p1_0) - 1, 1) <> 's' THEN SUBSTR(p1_0, 1, LENGTH(p1_0) - 1) ELSE p1_0 END, "
            "'')) AS n, CASE WHEN regexp_extract(v, '[^ -~]', 0) <> '' OR c2 <> '' OR p0_2 <> '' "
            "OR p1_1 <> '' THEN 1 ELSE 0 END AS o FROM (SELECT v, c2, LOWER(regexp_extract(c0, "
            "'^([A-Z]+[a-z0-9]*|[a-z0-9]+)', 1)) AS p0_0, LOWER(regexp_extract(c0, "
            "'^[A-Z]*[a-z0-9]+([A-Z]+[a-z0-9]*)', 1)) AS p0_1, LOWER(regexp_extract(c0, "
            "'^[A-Z]*[a-z0-9]+(?:[A-Z]+[a-z0-9]+){1}([A-Z]+[a-z0-9]*)', 1)) AS p0_2, "
            "LOWER(regexp_extract(c1, '^([A-Z]+[a-z0-9]*|[a-z0-9]+)', 1)) AS p1_0, "
            "LOWER(regexp_extract(c1, '^[A-Z]*[a-z0-9]+([A-Z]+[a-z0-9]*)', 1)) AS p1_1 FROM "
            "(SELECT v, regexp_extract(v, '^[^A-Za-z0-9]*([A-Za-z0-9]+)', 1) AS c0, "
            "regexp_extract(v, '^[^A-Za-z0-9]*(?:[A-Za-z0-9]+[^A-Za-z0-9]+){1}([A-Za-z0-9]+)', 1) "
            "AS c1, regexp_extract(v, "
            "'^[^A-Za-z0-9]*(?:[A-Za-z0-9]+[^A-Za-z0-9]+){2}([A-Za-z0-9]+)', 1) AS c2 FROM "
            "(SELECT v FROM (SELECT TRIM(CAST(`label` AS STRING)) AS v FROM `sch`.`items` WHERE "
            "`label` IS NOT NULL) t WHERE v <> '' AND SUBSTR(v, 1, 6) <> '_sema_') s) c) p) w"
        ),
    ],
    "select_sql": [
        "SELECT `item_id`, `label` FROM `sch`.`items` WHERE `rank` IS NOT NULL",
    ],
    "fetch": [
        "SELECT `item_id`, `label` FROM `sch`.`items` WHERE `rank` IS NOT NULL",
    ],
    "fetch_in_order": [
        "DESCRIBE TABLE `sch`.`items`",
        "SELECT `item_id`, `label` FROM `sch`.`items` ORDER BY `item_id`, `label`",
    ],
    "null_rows": [
        (
            "SELECT `item_id`, `label` FROM `sch`.`items` WHERE (`rank` IS NOT NULL) AND "
            "(COALESCE(TRIM(CAST(`item_id` AS STRING)), '') = '' OR COALESCE(TRIM(CAST(`label` AS "
            "STRING)), '') = '')"
        ),
    ],
}

STAGING_SQL: dict[str, list[str]] = {
    "count_rows": [
        "SELECT COUNT(*) FROM \"land\".\"items\"",
    ],
    "describe_relation": [
        (
            "SELECT column_name, data_type, comment FROM duckdb_columns() WHERE schema_name = "
            "'land' AND table_name = 'items' ORDER BY column_index"
        ),
        (
            "SELECT COUNT(*), COUNT(\"item_id\"), COUNT(DISTINCT \"item_id\"), "
            "AVG(LENGTH(CAST(\"item_id\" AS STRING))), COUNT(\"parent_id\"), COUNT(DISTINCT "
            "\"parent_id\"), AVG(LENGTH(CAST(\"parent_id\" AS STRING))), COUNT(\"label\"), "
            "COUNT(DISTINCT \"label\"), AVG(LENGTH(CAST(\"label\" AS STRING))), COUNT(\"rank\"), "
            "COUNT(DISTINCT \"rank\"), AVG(LENGTH(CAST(\"rank\" AS STRING))) FROM "
            "\"land\".\"items\""
        ),
    ],
    "check_join": [
        (
            "WITH a AS (SELECT CAST(\"item_id\" AS STRING) AS k, COUNT(*) AS n FROM "
            "\"land\".\"items\" WHERE \"item_id\" IS NOT NULL GROUP BY 1), b AS (SELECT "
            "CAST(\"parent_id\" AS STRING) AS k, COUNT(*) AS n FROM \"land\".\"items\" WHERE "
            "\"parent_id\" IS NOT NULL GROUP BY 1) SELECT (SELECT COUNT(*) FROM a), (SELECT "
            "COUNT(*) FROM a WHERE k IN (SELECT k FROM b)), (SELECT COUNT(*) FROM b), (SELECT "
            "COUNT(*) FROM b WHERE k IN (SELECT k FROM a)), (SELECT COALESCE(MAX(n), 0) FROM a "
            "WHERE k IN (SELECT k FROM b)), (SELECT COALESCE(MAX(n), 0) FROM b WHERE k IN (SELECT "
            "k FROM a))"
        ),
    ],
    "overlapping_ranges": [
        (
            "WITH s AS (SELECT MIN(\"item_id\") AS lo0, MAX(\"item_id\") AS hi0, "
            "MIN(\"parent_id\") AS lo1, MAX(\"parent_id\") AS hi1 FROM \"land\".\"items\"), r0 AS "
            "(SELECT 0 AS i, lo0 AS lo, hi0 AS hi FROM s UNION ALL SELECT 1 AS i, lo1 AS lo, hi1 "
            "AS hi FROM s) SELECT a.i, b.i FROM r0 a JOIN r0 b ON a.i < b.i AND a.lo <= b.hi AND "
            "b.lo <= a.hi"
        ),
    ],
    "count_distinct": [
        (
            "SELECT COUNT(*) FROM (SELECT DISTINCT \"item_id\", \"label\" FROM \"land\".\"items\" "
            "WHERE (\"rank\" IS NOT NULL) AND \"item_id\" IS NOT NULL AND \"label\" IS NOT NULL) "
            "t"
        ),
    ],
    "count_where": [
        (
            "SELECT COUNT(*), COUNT(CASE WHEN \"label\" IS NULL THEN 1 END) FROM "
            "\"land\".\"items\" WHERE \"rank\" = 1"
        ),
    ],
    "check_levels": [
        (
            "SELECT (SELECT COUNT(*) FROM \"land\".\"items\" WHERE (\"item_id\" IS NULL AND "
            "(\"parent_id\" IS NOT NULL OR \"label\" IS NOT NULL)) OR (\"parent_id\" IS NULL AND "
            "(\"label\" IS NOT NULL))), (SELECT COUNT(*) FROM (SELECT \"parent_id\" FROM (SELECT "
            "DISTINCT \"item_id\", \"parent_id\" FROM \"land\".\"items\" WHERE \"parent_id\" IS "
            "NOT NULL) p1 GROUP BY \"parent_id\" HAVING COUNT(*) > 1) m1) + (SELECT COUNT(*) FROM "
            "(SELECT \"label\" FROM (SELECT DISTINCT \"item_id\", \"parent_id\", \"label\" FROM "
            "\"land\".\"items\" WHERE \"label\" IS NOT NULL) p2 GROUP BY \"label\" HAVING "
            "COUNT(*) > 1) m2)"
        ),
    ],
    "sample_values": [
        (
            "SELECT DISTINCT \"label\" FROM \"land\".\"items\" WHERE \"label\" IS NOT NULL ORDER "
            "BY 1 LIMIT 5"
        ),
    ],
    "bounded_sample_values": [
        "SELECT COUNT(DISTINCT \"label\") FROM \"land\".\"items\"",
        (
            "SELECT DISTINCT \"label\" FROM \"land\".\"items\" WHERE \"label\" IS NOT NULL ORDER "
            "BY 1 LIMIT 5"
        ),
    ],
    "sample_rows": [
        "SELECT \"label\", \"rank\" FROM \"land\".\"items\" LIMIT 5",
    ],
    "read_schema_text": [
        "SELECT \"label\", \"rank\" FROM \"land\".\"items\" ORDER BY 1, 2 LIMIT 5",
    ],
    "read_schema_text_all": [
        "SELECT \"label\" FROM \"land\".\"items\"",
    ],
    "count_listed_names": [
        (
            "SELECT COUNT(DISTINCT CASE WHEN o = 0 THEN n END), COUNT(DISTINCT CASE WHEN o = 0 "
            "AND n IN ('alpha beta', 'gamma') THEN n END), COUNT(CASE WHEN o = 1 THEN 1 END) "
            "FROM (SELECT COALESCE(ARRAY_TO_STRING([NULLIF(CASE WHEN LENGTH(p0_0) >= 4 AND "
            "SUBSTR(p0_0, LENGTH(p0_0), 1) = 's' AND SUBSTR(p0_0, LENGTH(p0_0) - 1, 1) <> 's' "
            "THEN SUBSTR(p0_0, 1, LENGTH(p0_0) - 1) ELSE p0_0 END, ''), NULLIF(CASE WHEN "
            "LENGTH(p0_1) >= 4 AND SUBSTR(p0_1, LENGTH(p0_1), 1) = 's' AND SUBSTR(p0_1, "
            "LENGTH(p0_1) - 1, 1) <> 's' THEN SUBSTR(p0_1, 1, LENGTH(p0_1) - 1) ELSE p0_1 END, "
            "''), NULLIF(CASE WHEN LENGTH(p1_0) >= 4 AND SUBSTR(p1_0, LENGTH(p1_0), 1) = 's' AND "
            "SUBSTR(p1_0, LENGTH(p1_0) - 1, 1) <> 's' THEN SUBSTR(p1_0, 1, LENGTH(p1_0) - 1) "
            "ELSE p1_0 END, '')], ' '), '') AS n, CASE WHEN regexp_extract(v, '[^ -~]', 0) <> '' "
            "OR c2 <> '' OR p0_2 <> '' OR p1_1 <> '' THEN 1 ELSE 0 END AS o FROM (SELECT v, c2, "
            "LOWER(regexp_extract(c0, '^([A-Z]+[a-z0-9]*|[a-z0-9]+)', 1)) AS p0_0, "
            "LOWER(regexp_extract(c0, '^[A-Z]*[a-z0-9]+([A-Z]+[a-z0-9]*)', 1)) AS p0_1, "
            "LOWER(regexp_extract(c0, '^[A-Z]*[a-z0-9]+(?:[A-Z]+[a-z0-9]+){1}([A-Z]+[a-z0-9]*)', "
            "1)) AS p0_2, LOWER(regexp_extract(c1, '^([A-Z]+[a-z0-9]*|[a-z0-9]+)', 1)) AS p1_0, "
            "LOWER(regexp_extract(c1, '^[A-Z]*[a-z0-9]+([A-Z]+[a-z0-9]*)', 1)) AS p1_1 FROM "
            "(SELECT v, regexp_extract(v, '^[^A-Za-z0-9]*([A-Za-z0-9]+)', 1) AS c0, "
            "regexp_extract(v, '^[^A-Za-z0-9]*(?:[A-Za-z0-9]+[^A-Za-z0-9]+){1}([A-Za-z0-9]+)', "
            "1) AS c1, regexp_extract(v, "
            "'^[^A-Za-z0-9]*(?:[A-Za-z0-9]+[^A-Za-z0-9]+){2}([A-Za-z0-9]+)', 1) AS c2 FROM "
            "(SELECT v FROM (SELECT TRIM(CAST(\"label\" AS STRING)) AS v FROM \"land\".\"items\" "
            "WHERE \"label\" IS NOT NULL) t WHERE v <> '' AND SUBSTR(v, 1, 6) <> '_sema_') s) c) "
            "p) w"
        ),
    ],
    "select_sql": [
        "SELECT \"item_id\", \"label\" FROM \"land\".\"items\" WHERE \"rank\" IS NOT NULL",
    ],
    "fetch": [
        "SELECT \"item_id\", \"label\" FROM \"land\".\"items\" WHERE \"rank\" IS NOT NULL",
    ],
    "fetch_in_order": [
        "DESCRIBE TABLE \"land\".\"items\"",
        (
            "SELECT \"item_id\", \"label\" FROM \"land\".\"items\" ORDER BY \"item_id\", "
            "\"label\""
        ),
    ],
    "null_rows": [
        (
            "SELECT \"item_id\", \"label\" FROM \"land\".\"items\" WHERE (\"rank\" IS NOT NULL) "
            "AND (COALESCE(TRIM(CAST(\"item_id\" AS STRING)), '') = '' OR "
            "COALESCE(TRIM(CAST(\"label\" AS STRING)), '') = '')"
        ),
    ],
    "list_relations": [
        (
            "SELECT table_name, comment FROM duckdb_tables() WHERE schema_name = 'land' ORDER BY "
            "table_name"
        ),
        "SELECT COUNT(*) FROM \"land\".\"items\"",
    ],
    "fill_down_sql": [
        (
            "CREATE OR REPLACE VIEW \"land\".\"items_filled\" AS SELECT * REPLACE "
            "(last_value(\"label\" IGNORE NULLS) OVER landed_order AS \"label\", "
            "last_value(\"rank\" IGNORE NULLS) OVER landed_order AS \"rank\") FROM "
            "\"land\".\"items\" WINDOW landed_order AS (ORDER BY "
            "TRY_CAST(string_split(\"_sema_locator\", '!')[-1] AS BIGINT) NULLS LAST, "
            "\"_sema_locator\" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
        ),
    ],
}

# Reviewed differences after the transpile, with a one-line reason each.
REVIEWED_SQL: dict[str, tuple[list[str], str]] = {
    "sample_values": (
        [
            (
                "SELECT DISTINCT `label` FROM `sch`.`items` WHERE NOT `label` IS NULL ORDER BY 1 "
                "NULLS LAST LIMIT 5"
            ),
        ],
        "NULLS LAST keeps DuckDB's order; the statement filters nulls out",
    ),
    "bounded_sample_values": (
        [
            "SELECT COUNT(DISTINCT `label`) FROM `sch`.`items`",
            (
                "SELECT DISTINCT `label` FROM `sch`.`items` WHERE NOT `label` IS NULL ORDER BY 1 "
                "NULLS LAST LIMIT 5"
            ),
        ],
        "NULLS LAST keeps DuckDB's order; the statement filters nulls out",
    ),
    "read_schema_text": (
        [
            (
                "SELECT `label`, `rank` FROM `sch`.`items` ORDER BY 1 NULLS LAST, 2 NULLS LAST "
                "LIMIT 5"
            ),
        ],
        "NULLS LAST: schema text now orders nulls as staging does",
    ),
    "fetch_in_order": (
        [
            "DESCRIBE `sch`.`items`",
            (
                "SELECT `item_id`, `label` FROM `sch`.`items` ORDER BY `item_id` NULLS LAST, "
                "`label` NULLS LAST"
            ),
        ],
        "DESCRIBE TABLE reads as DESCRIBE; NULLS LAST orders nulls as staging does",
    ),
    "count_listed_names": (
        [
            (
                "SELECT COUNT(DISTINCT CASE WHEN o = 0 THEN n END), COUNT(DISTINCT CASE WHEN o = 0 "
                "AND n IN ('alpha beta', 'gamma') THEN n END), COUNT(CASE WHEN o = 1 THEN 1 END) "
                "FROM (SELECT COALESCE(ARRAY_JOIN(ARRAY(NULLIF(CASE WHEN LENGTH(p0_0) >= 4 AND "
                "SUBSTR(p0_0, LENGTH(p0_0), 1) = 's' AND SUBSTR(p0_0, LENGTH(p0_0) - 1, 1) <> 's' "
                "THEN SUBSTR(p0_0, 1, LENGTH(p0_0) - 1) ELSE p0_0 END, ''), NULLIF(CASE WHEN "
                "LENGTH(p0_1) >= 4 AND SUBSTR(p0_1, LENGTH(p0_1), 1) = 's' AND SUBSTR(p0_1, "
                "LENGTH(p0_1) - 1, 1) <> 's' THEN SUBSTR(p0_1, 1, LENGTH(p0_1) - 1) ELSE p0_1 END, "
                "''), NULLIF(CASE WHEN LENGTH(p1_0) >= 4 AND SUBSTR(p1_0, LENGTH(p1_0), 1) = 's' "
                "AND SUBSTR(p1_0, LENGTH(p1_0) - 1, 1) <> 's' THEN SUBSTR(p1_0, 1, LENGTH(p1_0) - "
                "1) ELSE p1_0 END, '')), ' '), '') AS n, CASE WHEN regexp_extract(v, '[^ -~]', 0) "
                "<> '' OR c2 <> '' OR p0_2 <> '' OR p1_1 <> '' THEN 1 ELSE 0 END AS o FROM (SELECT "
                "v, c2, LOWER(regexp_extract(c0, '^([A-Z]+[a-z0-9]*|[a-z0-9]+)', 1)) AS p0_0, "
                "LOWER(regexp_extract(c0, '^[A-Z]*[a-z0-9]+([A-Z]+[a-z0-9]*)', 1)) AS p0_1, "
                "LOWER(regexp_extract(c0, "
                "'^[A-Z]*[a-z0-9]+(?:[A-Z]+[a-z0-9]+){1}([A-Z]+[a-z0-9]*)', 1)) AS p0_2, "
                "LOWER(regexp_extract(c1, '^([A-Z]+[a-z0-9]*|[a-z0-9]+)', 1)) AS p1_0, "
                "LOWER(regexp_extract(c1, '^[A-Z]*[a-z0-9]+([A-Z]+[a-z0-9]*)', 1)) AS p1_1 FROM "
                "(SELECT v, regexp_extract(v, '^[^A-Za-z0-9]*([A-Za-z0-9]+)', 1) AS c0, "
                "regexp_extract(v, '^[^A-Za-z0-9]*(?:[A-Za-z0-9]+[^A-Za-z0-9]+){1}([A-Za-z0-9]+)', "
                "1) AS c1, regexp_extract(v, "
                "'^[^A-Za-z0-9]*(?:[A-Za-z0-9]+[^A-Za-z0-9]+){2}([A-Za-z0-9]+)', 1) AS c2 FROM "
                "(SELECT v FROM (SELECT TRIM(CAST(`label` AS STRING)) AS v FROM `sch`.`items` "
                "WHERE `label` IS NOT NULL) t WHERE v <> '' AND SUBSTR(v, 1, 6) <> '_sema_') s) c) "
                "p) w"
            ),
        ],
        "CONCAT_WS -> ARRAY_TO_STRING: same results, and no COALESCE wrap of each word",
    ),
}

# Graph name to (cycle_count, root_count, max_depth).
HIERARCHY_CHECKS: dict[str, tuple[int, int, int]] = {
    "diamond20": (0, 2, 19),
    "diamond12w3": (0, 3, 11),
    "skip_edge": (0, 1, 2),
    "self_loop": (1, 1, 0),
    "dups_nulls_orphans": (0, 3, 2),
    "cycle_off_root": (3, 1, 0),
    "pure_cycle": (3, 0, 0),
    "chain10": (0, 1, 10),
    "tree": (0, 1, 3),
}

# (code_count, separated, malformed, implicit_count, spaced) over PATH_CODES.
PATH_CHECK = (11, 8, 3, 45, 2)
