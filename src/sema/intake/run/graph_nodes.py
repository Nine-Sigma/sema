"""The ingestion graph's node bodies: each recomputes its inputs, runs its stage, and writes
its node event, verdict, and artifacts. The graph module wires them and owns the interrupts.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from sema.binding.importer import import_concept_source, write_import
from sema.binding.spec import load_concept_source_spec
from sema.connectors.base import Connector
from sema.intake.run.decisions import Decision, check_whole_bindings, offered, validate_decisions
from sema.intake.roles.eligibility import assemble_spec
from sema.intake.report.enrichment import apply_enrichment
from sema.intake.run.graph_review_utils import with_causes
from sema.intake.run.graph_stages import (
    DECIDE,
    DRY_RUN,
    LAND,
    PROPOSE,
    RESOLVE_ROLES,
    RESOLVE_STRUCTURE,
    ROLES,
    STRUCTURE,
    Current,
    Stages,
)
from sema.intake.run.graph_utils import (
    APPROVE,
    ENRICH,
    FAIL,
    IMPORT,
    PASS,
    REJECT,
    REVIEW,
    RUNNING,
    VALUE_ASK,
    AmbiguityList,
    DecisionsArtifact,
    Hooks,
    IngestState,
    approvals_of,
    approved_pairs,
    dry_run_payload,
    inputs_of,
    model_bound,
    proposal_summary,
    records_failure,
    reviewed_of,
    route_value_ask,
    unapproved,
    value_payload,
    verdict_update,
)
from sema.intake.calls.embedding_meter import embedding_use
from sema.intake.run.metrics import RunMetrics, run_metrics
from sema.intake.roles.eligibility_utils import Embedder
from sema.intake.calls.model_calls import BUDGET_REASON, IntakeClient
from sema.intake.land.profile_utils import NeedsValues
from sema.intake.verify.base import Ambiguity, Verdict
from sema.intake.verify.land import verify_land
from sema.intake.verify.structure import verify_structure
from sema.log import logger
from sema.models.config import IntakeModelConfig

NODE_KIND, VERDICT_KIND, RESUME_KIND = "node", "verdict", "resume"
WAITING, APPROVED, REJECTED = "waiting_review", "approved", "rejected"
IMPORT_DIR, MANIFEST_FILE, EVIDENCE_FILE = "import", "manifest.yaml", "authored_evidence.json"
SPEC_ARTIFACT, STRUCTURE_ARTIFACT, METRICS_ARTIFACT = "spec", "structure", "run_metrics"
DECISIONS_ARTIFACT, AMBIGUITY_SUFFIX = "decisions", "_ambiguities"

Update = dict[str, Any]


class Session:
    """One process's view of one run: the stages, built once from the run's state."""

    def __init__(
        self,
        root: Path,
        config: IntakeModelConfig,
        client: IntakeClient | None,
        hooks: Hooks,
        embedder: Embedder | None = None,
        warehouse: Connector | None = None,
    ) -> None:
        self.root, self.config, self.client, self.hooks = root, config, client, hooks
        self.embedder, self.warehouse = embedder, warehouse
        self.answering = False
        self._stages: Stages | None = None

    def take_answer(self) -> bool:
        """True once after a reviewer's answer resumes Review, so it is not recomputed."""
        answering, self.answering = self.answering, False
        return answering

    def stages(self, state: IngestState) -> Stages:
        if self._stages is None:
            self._stages = Stages(
                inputs_of(state), self.root, self.config, self.client, self.embedder,
                self.warehouse,
            )
        return self._stages

    def close(self) -> None:
        if self._stages is not None:
            self._stages.close()



class Nodes:
    def __init__(self, session: Session) -> None:
        self.session = session

    @records_failure
    def land(self, state: IngestState) -> Update:
        stages, update = self._enter(state, LAND)
        land, tools = stages.land(), stages.tools(LAND)
        verdict = verify_land(land, tools, provider=stages.provider_name)
        return update | self._verdict(state, LAND, LAND, verdict)

    @records_failure
    def structure(self, state: IngestState) -> Update:
        stages, update = self._enter(state, STRUCTURE)
        _write(stages, update, STRUCTURE_ARTIFACT, stages.structure())
        return update

    @records_failure
    def resolve_structure(self, state: IngestState) -> Update:
        stages, update = self._enter(state, RESOLVE_STRUCTURE)
        resolved = stages.resolved()
        _write(stages, update, STRUCTURE_ARTIFACT, resolved)
        verdict = verify_structure(
            resolved, stages.land(), stages.tools(RESOLVE_STRUCTURE),
            provider=stages.provider_name,
        )
        return update | self._verdict(state, RESOLVE_STRUCTURE, STRUCTURE, verdict)

    @records_failure
    def propose_layouts(self, state: IngestState) -> Update:
        stages, update = self._enter(state, PROPOSE)
        approvals = approvals_of(state)
        proposal = stages.proposals(approvals)
        _write(stages, update, STRUCTURE_ARTIFACT, proposal.structure)
        if asked := _asking(state, PROPOSE, stages.value_requests(PROPOSE, approvals)):
            return update | asked
        verdict = verify_structure(
            proposal.structure, stages.land(), stages.tools(PROPOSE),
            provider=stages.provider_name,
        )
        return update | {"asking": None} | self._verdict(state, PROPOSE, STRUCTURE, verdict)

    @records_failure
    def roles(self, state: IngestState) -> Update:
        """Roles asks for the values a policy withheld from its tools before it resolves."""
        stages, update = self._enter(state, ROLES)
        requests = stages.value_requests(ROLES, approvals_of(state))
        return update | (_asking(state, ROLES, requests) or {"asking": None})

    @records_failure
    def resolve_roles(self, state: IngestState) -> Update:
        stages, update = self._enter(state, RESOLVE_ROLES)
        approvals = approvals_of(state)
        roles = stages.resolved_roles(approvals)
        spec = assemble_spec(stages.descriptor(), roles)
        if spec is not None:
            _write(stages, update, SPEC_ARTIFACT, spec)
        tools = stages.tools(RESOLVE_ROLES, stages.proposals(approvals).structure, approvals)
        verdict = self.session.hooks.verify_roles(roles, tools, spec=spec)
        update["has_spec"] = spec is not None
        return update | self._verdict(state, RESOLVE_ROLES, ROLES, verdict)

    @records_failure
    def enrich(self, state: IngestState) -> Update:
        stages, update = self._enter(state, ENRICH)
        current = stages.current(reviewed_of(state))
        if self._enrichment(stages, current, ENRICH) is not None:
            update["artifacts"].append(ENRICH)
        return update

    @records_failure
    def dry_run(self, state: IngestState) -> Update:
        stages, update = self._enter(state, DRY_RUN)
        ran = stages.dry_run(reviewed_of(state))
        if ran is None:
            return update | {"has_spec": False, "verdict": PASS}
        return update | self._verdict(state, DRY_RUN, DRY_RUN, ran[0])

    def value_ask(self, state: IngestState) -> dict[str, Any]:
        """The payload the value interrupt presents: every column not yet approved."""
        stages, _ = self._enter(state, VALUE_ASK)
        approvals = approvals_of(state)
        asker = route_value_ask(state)
        requests = unapproved(stages.value_requests(asker, approvals), approvals)
        stages.registry.advance(state["run_id"], VALUE_ASK, WAITING)
        return value_payload(requests)

    def after_values(self, state: IngestState, payload: dict[str, Any]) -> Update:
        approvals = [*state.get("approvals", []), *approved_pairs(payload)]
        return {"approvals": approvals, "reached": [VALUE_ASK]}

    def review(self, state: IngestState) -> dict[str, Any]:
        """Writes what Review presents and returns its payload: open structure entries, then
        settled ones with their source, then role entries."""
        stages, update = self._enter(state, REVIEW)
        current = _presented(stages.current(reviewed_of(state)))
        listed = self._ambiguity_lists(stages, current, update)
        metrics = self._metrics(stages, state, current, update)
        ran = stages.dry_run(reviewed_of(state)) if DRY_RUN in state.get("reached", []) else None
        stages.registry.advance(state["run_id"], REVIEW, WAITING, reason=state.get("reason"))
        spec = current.spec.model_dump(mode="json", by_alias=True) if current.spec else None
        written = sorted({*state.get("artifacts", []), *update["artifacts"]})
        return {
            "ambiguities": [entry.model_dump(mode="json") for entry in listed],
            "proposals": proposal_summary(current.proposal),
            "spec": spec,
            "dry_run": dry_run_payload(ran),
            "run_metrics": metrics.model_dump(mode="json"),
            "ledger": {"directory": str(stages.ledger.directory), "artifacts": written},
        }

    def after_review(self, state: IngestState, answer: dict[str, Any]) -> Update:
        stages = self.session.stages(state)
        action, approver = answer["action"], answer.get("approver")
        update: Update = {
            "action": action, "approver": approver, "reason": None, "stopped": False,
        }
        update["artifacts"] = []
        if action == REJECT:
            stages.registry.advance(state["run_id"], REVIEW, REJECTED)
            stages.registry.set_approver(state["run_id"], approver)
        if action in (APPROVE, REJECT):
            return update
        edited = answer.get("spec")
        if edited:
            _write(stages, update, SPEC_ARTIFACT, load_concept_source_spec(Path(edited)))
        decisions = [*state.get("decisions", []), *answer.get("decisions", [])]
        return update | {"decisions": decisions, "spec_path": edited}

    @records_failure
    def decide(self, state: IngestState) -> Update:
        stages, update = self._enter(state, DECIDE)
        reviewed = reviewed_of(state)
        if reviewed.decisions:
            written = DecisionsArtifact(decisions=reviewed.decisions)
            _write(stages, update, DECISIONS_ARTIFACT, written)
        current = stages.current(reviewed)
        _write(stages, update, STRUCTURE_ARTIFACT, current.structure)
        if current.spec is not None and (reviewed.spec_path is None or reviewed.decisions):
            _write(stages, update, SPEC_ARTIFACT, current.spec)
        self._ambiguity_lists(stages, _presented(current), update)
        self._metrics(stages, state, _presented(current), update)
        update |= self._decided_verdicts(state, stages, current)
        return update | {"has_spec": current.spec is not None}

    @records_failure
    def import_(self, state: IngestState) -> Update:
        stages, update = self._enter(state, IMPORT)
        current = stages.current(reviewed_of(state))
        if current.spec is None:
            raise ValueError(f"run {state['run_id']} has no spec to import")
        imported = import_concept_source(current.spec, stages.provider, dataset_map={})
        if state.get("enrich_on"):
            found = self._enrichment(stages, current, IMPORT)
            manifest = apply_enrichment(imported.manifest, found)
            imported = dataclasses.replace(imported, manifest=manifest)
        directory = stages.ledger.directory / IMPORT_DIR
        directory.mkdir(parents=True, exist_ok=True)
        write_import(imported, directory / MANIFEST_FILE, directory / EVIDENCE_FILE)
        stages.registry.advance(state["run_id"], IMPORT, APPROVED)
        stages.registry.set_approver(state["run_id"], state.get("approver"))
        logger.info(f"Run {state['run_id']} imported to {directory}")
        return update

    def checked(self, state: IngestState, decisions: Sequence[Decision]) -> tuple[Decision, ...]:
        """Decisions against what Review presented, recomputed, so a refusal re-runs nothing."""
        stages = self.session.stages(state)
        current = stages.current(reviewed_of(state))
        roles = current.roles.ambiguities if current.roles is not None else ()
        landed = [f"{r.schema}.{r.name}" for r in stages.land().relations]
        checked = validate_decisions(
            decisions, [*current.structure.ambiguities, *roles], landed=landed
        )
        check_whole_bindings(checked, current.structure.bound)
        return checked

    def has_spec(self, state: IngestState) -> bool:
        return self.session.stages(state).current(reviewed_of(state)).spec is not None

    def budgeted(self, state: IngestState, update: Update) -> Update:
        """A call the budget refused in this process stops the run at Review."""
        if not self.session.stages(state).calls.refused:
            return update
        return update | {"stopped": True, "reason": BUDGET_REASON}

    def resumed(self, state: IngestState, node: str) -> None:
        self.session.stages(state).ledger.event(node, RESUME_KIND, {})

    def _enrichment(self, stages: Stages, current: Current, stage: str) -> Any:
        if current.spec is None or current.roles is None:
            return None
        tools = stages.tools(stage, current.structure)
        return self.session.hooks.enrich(
            current.spec, current.roles, tools, stages.calls, stages.ledger, enabled=True
        )

    def _decided_verdicts(self, state: IngestState, stages: Stages, current: Current) -> Update:
        """Every decided binding is still verified; any failure returns the run to Review."""
        tools = stages.tools(DECIDE, current.structure)
        structure = verify_structure(
            current.structure, current.land, tools, provider=stages.provider_name
        )
        found = [(STRUCTURE, structure)]
        if current.roles is not None:
            verdict = self.session.hooks.verify_roles(current.roles, tools, spec=current.spec)
            found.append((ROLES, verdict))
        update: Update = {}
        for stage, verdict in found:
            update |= self._verdict({**state, **update}, f"{DECIDE}.{stage}", stage, verdict)
        passed = all(verdict.status == PASS for _, verdict in found)
        return update | {"verdict": PASS if passed else FAIL}

    def _enter(self, state: IngestState, node: str) -> tuple[Stages, Update]:
        stages = self.session.stages(state)
        stages.ledger.event(node, NODE_KIND, {})
        stages.registry.advance(state["run_id"], node, RUNNING)
        return stages, {"stage": node, "reached": [node], "artifacts": []}

    def _verdict(self, state: Any, key: str, stage: str, verdict: Verdict) -> Update:
        status, attempt, update = verdict_update(state, key, verdict)
        failures = [failure.model_dump(mode="json") for failure in verdict.failures]
        payload = {"status": status, "attempt": attempt, "failures": failures}
        self.session.stages(state).ledger.event(stage, VERDICT_KIND, payload)
        return update

    def _ambiguity_lists(
        self, stages: Stages, current: Current, update: Update
    ) -> list[Ambiguity]:
        roles = current.roles.ambiguities if current.roles is not None else ()
        counts = current.roles.disagreements if current.roles is not None else {}
        structure = current.structure
        opened = tuple(offered(entry) for entry in structure.ambiguities)
        for stage, listed, found in ((STRUCTURE, opened, {}), (ROLES, roles, counts)):
            entry = AmbiguityList(
                stage=stage, count=len(listed), ambiguities=tuple(listed),
                disagreements={relation: n for relation, n in found.items() if n},
            )
            _write(stages, update, stage + AMBIGUITY_SUFFIX, entry)
        return [*opened, *(offered(entry) for entry in structure.settled), *roles]

    def _metrics(
        self, stages: Stages, state: IngestState, current: Current, update: Update
    ) -> RunMetrics:
        proposal = current.proposal
        metrics = run_metrics(
            current.land, current.structure, current.roles,
            stages.registry.get(state["run_id"]),
            proposals_made=len(proposal.attempts) if proposal else 0,
            proposals_bound=len(model_bound(proposal)) if proposal else 0,
            value_asks=state.get("value_asks", 0),
            embeddings=embedding_use(stages.ledger, self.session.config.prices),
        )
        _write(stages, update, METRICS_ARTIFACT, metrics)
        return metrics


def _presented(current: Current) -> Current:
    """With no spec, the entries naming each cause are open, so the metrics count them."""
    if current.spec is not None or current.roles is None:
        return current
    return dataclasses.replace(current, roles=with_causes(current.roles, current.unassembled))


def _asking(state: IngestState, node: str, requests: Sequence[NeedsValues]) -> Update:
    """The update that sends ``node`` to the value ask, or empty when nothing is withheld."""
    if not unapproved(requests, approvals_of(state)):
        return {}
    return {"asking": node, "value_asks": state.get("value_asks", 0) + 1}


def _write(stages: Stages, update: Update, name: str, obj: BaseModel) -> None:
    stages.ledger.artifact(name, obj)
    update["artifacts"].append(name)
