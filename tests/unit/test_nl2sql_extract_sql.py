import pytest

from sema.consumers.nl2sql.consumer import _extract_sql

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "reply",
    [
        "```sql\nSELECT a FROM t",
        "```\nSELECT a FROM t\n",
        "Here is the query:\n\n```sql\nSELECT a FROM t\n",
    ],
    ids=["sql-tag", "bare", "after-prose"],
)
def test_an_unclosed_fence_runs_to_the_end_of_the_reply(reply: str) -> None:
    assert _extract_sql(reply) == "SELECT a FROM t"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("```\nSELECT 1\n```", "SELECT 1"),
        ("Query:\n```sql\nSELECT 1\n```\nIt counts rows.", "SELECT 1"),
        ("```sql\nSELECT 1\n```\n\n```sql\nSELECT 2\n```", "SELECT 1"),
        ("SELECT a FROM t", "SELECT a FROM t"),
        ("SELECT a FROM t\n```", "SELECT a FROM t\n```"),
        ("```sql\n```", ""),
    ],
    ids=[
        "closed-sql-tag", "closed-bare", "closed-with-prose", "first-of-two", "no-fence",
        "lone-closer", "closed-empty",
    ],
)
def test_closed_fences_and_bare_sql_keep_their_reading(reply: str, expected: str) -> None:
    assert _extract_sql(reply) == expected
