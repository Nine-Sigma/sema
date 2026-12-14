"""Statements frozen at ab64e21 for the scenarios that ``p3a_frozen_env`` has no room for.

Generated once, the same way as ``p3a_frozen_env``, from the base builders over the caller
scenarios in ``p3a_env``. ``test_p3a_dialect`` merges these dicts into that module's. Do not
regenerate after P3a lands: these are the reference.
"""

from __future__ import annotations

# One scenario name to its statements, in the order they ran.
MORE_WAREHOUSE_SQL: dict[str, list[str]] = {
    "valid_dates": [
        (
            "SELECT COUNT(*), COUNT(CASE WHEN `label` IS NOT NULL AND TRY_CAST(CAST(`label` AS "
            "STRING) AS TIMESTAMP) IS NULL THEN 1 END) FROM `sch`.`items`"
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN `rank` IS NOT NULL AND TRY_CAST(CAST(`rank` AS "
            "STRING) AS TIMESTAMP) IS NULL THEN 1 END) FROM `sch`.`items`"
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN TRY_CAST(CAST(`label` AS STRING) AS TIMESTAMP) > "
            "TRY_CAST(CAST(`rank` AS STRING) AS TIMESTAMP) THEN 1 END) FROM `sch`.`items`"
        ),
    ],
    "role_value_checks": [
        (
            "SELECT COUNT(*), COUNT(CASE WHEN `label` IS NOT NULL AND CAST(`label` AS STRING) NOT "
            "IN ('a', 'b') THEN 1 END) FROM `sch`.`items`"
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN `label` IS NOT NULL AND NOT "
            "(regexp_extract(CAST(`label` AS STRING), '^[A-Za-z]{2,3}(-[A-Za-z0-9]{1,8})*$', 0) "
            "<> '') THEN 1 END) FROM `sch`.`items`"
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN (`label` IS NULL OR TRIM(CAST(`label` AS STRING)) = "
            "'') THEN 1 END) FROM `sch`.`items`"
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN `parent_id` IS NOT NULL AND "
            "LOWER(TRIM(CAST(`parent_id` AS STRING))) NOT IN (SELECT LOWER(TRIM(CAST(`item_id` AS "
            "STRING))) FROM `sch`.`items` WHERE `item_id` IS NOT NULL) THEN 1 END) FROM "
            "`sch`.`items`"
        ),
    ],
    "read_details": [
        (
            "SELECT `parent_id`, `label` FROM `sch`.`items` WHERE `parent_id` IN (SELECT "
            "`item_id` FROM `sch`.`items`)"
        ),
    ],
}

MORE_STAGING_SQL: dict[str, list[str]] = {
    "valid_dates": [
        (
            "SELECT COUNT(*), COUNT(CASE WHEN \"label\" IS NOT NULL AND TRY_CAST(CAST(\"label\" "
            "AS STRING) AS TIMESTAMP) IS NULL THEN 1 END) FROM \"land\".\"items\""
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN \"rank\" IS NOT NULL AND TRY_CAST(CAST(\"rank\" AS "
            "STRING) AS TIMESTAMP) IS NULL THEN 1 END) FROM \"land\".\"items\""
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN TRY_CAST(CAST(\"label\" AS STRING) AS TIMESTAMP) > "
            "TRY_CAST(CAST(\"rank\" AS STRING) AS TIMESTAMP) THEN 1 END) FROM \"land\".\"items\""
        ),
    ],
    "role_value_checks": [
        (
            "SELECT COUNT(*), COUNT(CASE WHEN \"label\" IS NOT NULL AND CAST(\"label\" AS STRING) "
            "NOT IN ('a', 'b') THEN 1 END) FROM \"land\".\"items\""
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN \"label\" IS NOT NULL AND NOT "
            "(regexp_extract(CAST(\"label\" AS STRING), '^[A-Za-z]{2,3}(-[A-Za-z0-9]{1,8})*$', 0) "
            "<> '') THEN 1 END) FROM \"land\".\"items\""
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN (\"label\" IS NULL OR TRIM(CAST(\"label\" AS "
            "STRING)) = '') THEN 1 END) FROM \"land\".\"items\""
        ),
        (
            "SELECT COUNT(*), COUNT(CASE WHEN \"parent_id\" IS NOT NULL AND "
            "LOWER(TRIM(CAST(\"parent_id\" AS STRING))) NOT IN (SELECT "
            "LOWER(TRIM(CAST(\"item_id\" AS STRING))) FROM \"land\".\"items\" WHERE \"item_id\" "
            "IS NOT NULL) THEN 1 END) FROM \"land\".\"items\""
        ),
    ],
    "read_details": [
        (
            "SELECT \"parent_id\", \"label\" FROM \"land\".\"items\" WHERE \"parent_id\" IN "
            "(SELECT \"item_id\" FROM \"land\".\"items\")"
        ),
    ],
}

# Reviewed differences after the transpile, with a one-line reason each.
MORE_REVIEWED_SQL: dict[str, tuple[list[str], str]] = {
    "valid_dates": (
        [
            (
                "SELECT COUNT(*), COUNT(CASE WHEN NOT `label` IS NULL AND TRY_CAST(CAST(`label` AS "
                "STRING) AS TIMESTAMP_NTZ) IS NULL THEN 1 END) FROM `sch`.`items`"
            ),
            (
                "SELECT COUNT(*), COUNT(CASE WHEN NOT `rank` IS NULL AND TRY_CAST(CAST(`rank` AS "
                "STRING) AS TIMESTAMP_NTZ) IS NULL THEN 1 END) FROM `sch`.`items`"
            ),
            (
                "SELECT COUNT(*), COUNT(CASE WHEN TRY_CAST(CAST(`label` AS STRING) AS "
                "TIMESTAMP_NTZ) > TRY_CAST(CAST(`rank` AS STRING) AS TIMESTAMP_NTZ) THEN 1 END) "
                "FROM `sch`.`items`"
            ),
        ],
        (
            "TIMESTAMP -> TIMESTAMP_NTZ matches DuckDB staging's zone-less TIMESTAMP; a date "
            "string with a UTC offset may parse or compare differently than at ab64e21 "
            "(unverified on Databricks)"
        ),
    ),
}
