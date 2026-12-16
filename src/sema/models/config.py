from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sema.models.hierarchy_anchor import HierarchyAnchorConfig

# Defaults differ by caller: build reads values (``full``), intake starts at ``metadata_only``.
EvidenceTier = Literal["metadata_only", "bounded_values", "full"]


class DatabricksConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DATABRICKS_")

    host: str = ""
    token: SecretStr = SecretStr("")
    http_path: str = ""


class DuckDBConfig(BaseSettings):
    """File path of the DuckDB database."""

    model_config = SettingsConfigDict(env_prefix="DUCKDB_")

    path: str = ""
    # False refuses file and network reads and writes from SQL; the database file stays readable.
    external_access: bool = True


class Neo4jConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NEO4J_")

    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: SecretStr = SecretStr("graphrag")


class LLMConfig(BaseSettings):
    """LLM provider configuration.

    Supported providers:
        openrouter  - OpenRouter API (default, routes to any model)
        anthropic   - Direct Anthropic API
        openai      - Direct OpenAI API
        databricks  - Mosaic AI / Databricks Model Serving. `model` is a
                      serving-endpoint name (e.g., databricks-llama-4-maverick),
                      not an OpenAI-style provider/model string. `api_key` and
                      `base_url` are IGNORED; auth is resolved by the
                      Databricks SDK chain (DATABRICKS_HOST/DATABRICKS_TOKEN,
                      then ~/.databrickscfg profile).
        custom      - Any OpenAI-compatible endpoint (set base_url)
    """

    model_config = SettingsConfigDict(env_prefix="LLM_")

    provider: str = "databricks"
    model: str = "databricks-llama-4-maverick"
    api_key: SecretStr = SecretStr("")
    base_url: str | None = None
    use_structured_output: str = "auto"
    request_timeout: int = 120


class ModelPrice(BaseModel):
    input_per_1k: float = Field(ge=0)
    output_per_1k: float = Field(ge=0)


class IntakeModelConfig(BaseSettings):
    """Model calls for intake: its own provider (never the build default), caps, and prices.

    `provider` stays None unless set for intake, so a run fails at start instead of
    reading `LLM_PROVIDER`. Cost is an estimate from `prices`, keyed by model id.
    """

    model_config = SettingsConfigDict(env_prefix="INTAKE_MODEL_")

    provider: str | None = None
    model: str
    max_calls: int = Field(ge=0)
    max_cost: float = Field(ge=0)
    prices: dict[str, ModelPrice] = Field(default_factory=dict)
    recordings_dir: Path | None = None
    api_key: SecretStr = SecretStr("")
    base_url: str | None = None
    use_structured_output: str = "auto"
    request_timeout: int = 120
    agreement: bool = True


class TracingConfig(BaseSettings):
    """Where intake runs send traces; the trace store itself is MLflow's own setting."""

    model_config = SettingsConfigDict(env_prefix="INTAKE_TRACING_")

    backend: Literal["none", "mlflow", "langfuse"] = "none"

    @model_validator(mode="after")
    def _backend_is_available(self) -> TracingConfig:
        if self.backend == "langfuse":
            raise ValueError("tracing backend 'langfuse' is not available until slice S4")
        return self


class EmbeddingConfig(BaseSettings):
    """Embedding provider configuration.

    Supported providers:
        openrouter          - OpenRouter API (default)
        openai              - Direct OpenAI API
        sentence-transformers - Local sentence-transformers model. `cache_dir`
                              (EMBEDDING_CACHE_DIR) names the warm Hugging Face
                              cache; when set, loading is local-only.
        databricks          - Mosaic AI / Databricks Model Serving. `model` is
                              a serving-endpoint name (e.g.,
                              databricks-bge-large-en). `api_key` and
                              `base_url` are IGNORED; auth is resolved by the
                              Databricks SDK chain.
        custom              - Any OpenAI-compatible endpoint (set base_url)
    """

    model_config = SettingsConfigDict(env_prefix="EMBEDDING_")

    provider: str = "databricks"
    model: str = "databricks-bge-large-en"
    api_key: SecretStr = SecretStr("")
    base_url: str | None = None
    cache_dir: str | None = None
    embeddable_labels: list[str] = [
        "Entity", "Property", "Alias", "Term", "Metric",
    ]


class ProfilingConfig(BaseSettings):
    categorical_threshold: int = 500
    observed_value_bound: int = 50
    top_k_values: int = 100
    sample_rows: int = 5
    max_sample_values: int = 5
    skip_temporal_profiling: bool = True
    skip_numeric_profiling: bool = False
    enable_distinct_counts: bool = True


class BuildConfig(BaseSettings):
    source: str = "databricks"
    catalog: str = ""
    schemas: list[str] = []
    table_pattern: str | None = None
    domain: str | None = None
    domain_from_cli: bool = False
    verbose: bool = False
    skip_embeddings: bool = False
    resume: bool = False

    enable_domain_bias: bool = True
    enable_type_inventory: bool = True
    enable_vocab_hints: bool = True
    enable_few_shot: bool = True
    enable_stage_c: bool = True

    enable_fk_detection: bool = True
    materialize_structural_fk: bool = False
    # Intake's concept spec and the staging file its relations live in: stated domains, code lists.
    concept_spec: str | None = None
    concept_staging: str | None = None
    intake_run: str | None = None

    evidence_policy: EvidenceTier = "full"
    max_distinct_values_read: int = 200
    max_unmatched_reported: int = 20
    judge_workers: int = 4

    eval_dump_dir: str | None = None
    eval_config_label: str = "run"
    slice_tables: list[str] = []

    table_workers: int = 4
    vocab_workers: int = 8
    column_batch_size: int = 25
    retry_max_attempts: int = 3

    circuit_breaker_threshold: int = 5
    circuit_breaker_timeout: int = 60
    circuit_breaker_success_threshold: int = 2

    partial_coverage_floor: float = 0.60
    metadata_rich_column_comment_floor: float = 0.60

    quality_budget_max_failure_rate: float = 0.30
    quality_budget_max_non_contributing_rate: float = 0.40
    quality_budget_min_processed: int = 5

    databricks: DatabricksConfig = Field(default_factory=DatabricksConfig)
    duckdb: DuckDBConfig = Field(default_factory=DuckDBConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    profiling: ProfilingConfig = Field(default_factory=ProfilingConfig)

    @model_validator(mode="after")
    def _apply_evidence_policy(self) -> BuildConfig:
        if self.evidence_policy != "metadata_only":
            return self
        self.profiling = self.profiling.model_copy(update={
            "sample_rows": 0, "top_k_values": 0, "enable_distinct_counts": False,
        })
        self.enable_fk_detection = False
        return self

    @model_validator(mode="after")
    def _resolve_intake_run(self) -> BuildConfig:
        if self.intake_run is None:
            return self
        if self.model_fields_set & {"concept_spec", "concept_staging"}:
            raise ValueError("intake_run cannot be set with concept_spec or concept_staging")
        folder = Path(self.intake_run)
        spec, staging = folder / "artifacts" / "spec.json", folder / "staging.duckdb"
        for path in (folder, spec, staging):
            if not path.exists():
                raise ValueError(f"intake run {folder} has no {path}")
        registry = folder.parent / "registry.sqlite"
        try:
            with closing(sqlite3.connect(f"{registry.resolve().as_uri()}?mode=ro", uri=True)) as db:
                row = db.execute(
                    "SELECT stage, status FROM runs WHERE run_id = ?", (folder.name,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise ValueError(f"cannot read the intake registry {registry}: {exc}") from exc
        if row != ("import", "approved"):
            raise ValueError(f"intake run {folder.name} is not approved at import: {row}")
        self.concept_spec, self.concept_staging = str(spec), str(staging)
        return self

    @property
    def fk_materialization_threshold(self) -> float:
        return 0.70 if self.materialize_structural_fk else 0.80

    @classmethod
    def from_file(cls, path: str, overrides: dict[str, Any] | None = None) -> BuildConfig:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        if overrides:
            data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)


class IngestDatabricksTargetConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INGEST_DATABRICKS_")

    catalog: str = "workspace"
    schemas: list[str] = Field(default_factory=list)


class IngestOmopConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INGEST_OMOP_")

    cdm_version: str = "5.4"
    vocab_path: str | None = None


class IngestConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INGEST_")

    duckdb_path: str = "~/.sema/poc.duckdb"
    cache_dir: str = "~/.sema/cache/cbioportal"
    cloud_staging_uri: str | None = None

    databricks: IngestDatabricksTargetConfig = Field(
        default_factory=IngestDatabricksTargetConfig
    )
    omop: IngestOmopConfig = Field(default_factory=IngestOmopConfig)
    databricks_creds: DatabricksConfig = Field(default_factory=DatabricksConfig)

    @classmethod
    def from_file(
        cls, path: str, overrides: dict[str, Any] | None = None
    ) -> IngestConfig:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        if overrides:
            data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)


class QueryConfig(BaseSettings):
    question: str
    consumer: str = "nl2sql"
    operation: str = "plan"
    verbose: bool = False
    session_id: str | None = None
    hierarchy_anchor: HierarchyAnchorConfig = Field(default_factory=HierarchyAnchorConfig)
    # The whole prompt's budget in tokens, for the fit and the consumer.
    query_budget_tokens: int = 16000
    query_sql_dialect: str = "databricks"

    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    databricks: DatabricksConfig = Field(default_factory=DatabricksConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)

    @property
    def query_max_chars(self) -> int:
        return self.query_budget_tokens * 4
