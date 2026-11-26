'''Tests for refined outcome logic in IndustrialAgentContextAssembler (M9.5.5 – Final Classification Refinement).'''

import uuid
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.equipment import EquipmentRegistry
from src.history import (
    CaseStatus,
    HypothesisDetermination,
    InspectionType,
    InvestigationHistoryStore,
    OutcomeConfidence,
)
from src.industrial_agent import IndustrialAgentContextAssembler
from src.models import (
    AnalysisStatus,
    FaultAnalysisResult,
    InvestigativeHypothesis,
    VerificationStatus,
    EvidenceStrength,
)
from src.storage import EvidenceStore


@pytest.fixture
def temp_dir(tmp_path):
    return tmp_path


@pytest.fixture
def evidence_store(temp_dir):
    store = EvidenceStore(base_dir=temp_dir / "evidence")
    store.create_dataset("DS-TEST-1", name="Dataset 1")
    return store


@pytest.fixture
def equipment_registry(temp_dir, evidence_store):
    return EquipmentRegistry(store=evidence_store, db_path=temp_dir / "equipment.db")


@pytest.fixture
def history_store(temp_dir):
    return InvestigationHistoryStore(db_path=temp_dir / "history.db")


def _make_dummy_analysis(incident_id, machine_id="M-001", symptom="vibration", dataset_id="DS-TEST-1"):
    return FaultAnalysisResult(
        incident_id=incident_id,
        analyzed_at=datetime.now(timezone.utc).isoformat(),
        status=AnalysisStatus.COMPLETED,
        incident_facts={
            "incident_id": incident_id,
            "dataset_id": dataset_id,
            "machine_id": machine_id,
            "symptom": symptom,
            "maintenance_action": "checked",
        },
        retrieved_evidence=[],
        hypotheses=[
            InvestigativeHypothesis(
                title="Test hypothesis",
                description="desc",
                qualification="Confirmed",
                supporting_evidence=[],
                contradictory_evidence=[],
                suggested_checks=["check"],
                verification_status=VerificationStatus.SUPPORTED,
                evidence_strength=EvidenceStrength.STRONG,
            )
        ],
        missing_information=[],
        limitations=[],
        evidence_counts=None,
    )


def _create_resolved_case(
    history_store,
    evidence_store,
    ds_id,
    incident_id,
    machine_id,
    symptom,
    observations,
    follow_up_observations=None,
):
    """Helper: creates and resolves a case with repair inspection and optional post-repair follow-up."""
    analysis = _make_dummy_analysis(incident_id, machine_id, symptom)
    run = history_store.save_run(
        store=evidence_store,
        run_id=str(uuid.uuid4()),
        dataset_id=ds_id,
        incident_snapshot=analysis.incident_facts,
        result=analysis.to_dict(),
    )
    case = history_store.create_case(
        store=evidence_store,
        dataset_id=ds_id,
        run_id=run["run_id"],
        title="Case",
    )
    history_store.log_inspection(
        store=evidence_store,
        dataset_id=ds_id,
        case_id=case["case_id"],
        inspector_name="Inspector",
        inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
        observations=observations,
        physical_action_taken="Repaired seal",
        parts_replaced=["seal"],
        inspected_at="2026-11-01T10:00:00+00:00",
    )
    if follow_up_observations is not None:
        history_store.log_inspection(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case["case_id"],
            inspector_name="Follow-up Inspector",
            inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations=follow_up_observations,
            physical_action_taken="",
            parts_replaced=[],
            inspected_at="2026-11-02T10:00:00+00:00",
        )
    history_store.record_hypothesis_outcome(
        store=evidence_store,
        dataset_id=ds_id,
        case_id=case["case_id"],
        hypothesis_id="H1",
        failure_mode="Seal failure",
        determination=HypothesisDetermination.VERIFIED_CORRECT,
        confidence=OutcomeConfidence.HIGH,
    )
    history_store.transition_case_status(
        store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
        new_status=CaseStatus.IN_REVIEW, reason="review",
    )
    history_store.transition_case_status(
        store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
        new_status=CaseStatus.RESOLVED, reason="resolved", closure_summary="fixed",
    )
    return case


class TestEffectivenessDistinction:
    """M9.5.5 – Post-repair verification keyword and temporal ordering logic."""

    def test_positive_keyword_verified_yields_effective(
        self, evidence_store, equipment_registry, history_store
    ):
        """Follow-up inspection after repair with 'Equipment verified operating normally' -> EFFECTIVE."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-A", "PUMP-1", "bearing vibration",
            "Replaced worn seal.",
            follow_up_observations="Equipment verified operating normally after repair.",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW", "PUMP-X", "leak"),
        )
        assert len(ctx.historical_outcomes) == 1
        assert ctx.historical_outcomes[0].effectiveness == "EFFECTIVE"

    def test_positive_keyword_successful_yields_effective(
        self, evidence_store, equipment_registry, history_store
    ):
        """Follow-up inspection after repair containing 'successful repair' -> EFFECTIVE."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-B", "PUMP-2", "bearing vibration",
            "Replaced worn seal.",
            follow_up_observations="Successful repair completed and pump restarted.",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW2",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW2", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "EFFECTIVE"

    def test_negated_verified_not_operating_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """'not verified' must NOT produce EFFECTIVE."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-C", "PUMP-3", "seal leak pressure",
            "Replaced worn seal.",
            follow_up_observations="Equipment not verified – further checks required.",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW3",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW3", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_not_operating_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """'not operating' must NOT produce EFFECTIVE."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-D", "PUMP-4", "seal leak pressure",
            "Replaced worn seal.",
            follow_up_observations="Unit is not operating as expected after repair.",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW4",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW4", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_operation_unknown_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """'operation unknown' must NOT produce EFFECTIVE."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-E", "PUMP-5", "seal leak pressure",
            "Replaced worn seal.",
            follow_up_observations="Operation unknown; no follow-up data available.",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW5",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW5", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_operating_status_unknown_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """'operating status unknown' must NOT produce EFFECTIVE."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-E2", "PUMP-5B", "seal leak pressure",
            "Replaced worn seal.",
            follow_up_observations="Operating status unknown pending test run.",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW5B",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW5B", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_no_observation_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """No follow-up inspection/observation -> UNKNOWN (verified diagnosis alone is not sufficient)."""
        ds_id = "DS-TEST-1"
        analysis = _make_dummy_analysis("INC-F", "PUMP-6", "seal leak pressure")
        run = history_store.save_run(
            store=evidence_store,
            run_id=str(uuid.uuid4()),
            dataset_id=ds_id,
            incident_snapshot=analysis.incident_facts,
            result=analysis.to_dict(),
        )
        case = history_store.create_case(
            store=evidence_store,
            dataset_id=ds_id,
            run_id=run["run_id"],
            title="Case No Inspection",
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case["case_id"],
            hypothesis_id="H1",
            failure_mode="Seal failure",
            determination=HypothesisDetermination.VERIFIED_CORRECT,
            confidence=OutcomeConfidence.HIGH,
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.IN_REVIEW, reason="review",
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.RESOLVED, reason="resolved", closure_summary="fixed",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW6",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW6", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_parts_replaced_alone_does_not_yield_effective(
        self, evidence_store, equipment_registry, history_store
    ):
        """Parts replaced without post-repair verification observation -> UNKNOWN."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-G", "PUMP-7", "seal leak pressure",
            "Parts replaced. No further follow-up recorded.",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW7",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW7", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_pre_repair_positive_observation_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """Positive observation recorded BEFORE corrective maintenance must NOT yield EFFECTIVE."""
        ds_id = "DS-TEST-1"
        analysis = _make_dummy_analysis("INC-H", "PUMP-8", "seal leak pressure")
        run = history_store.save_run(
            store=evidence_store, run_id=str(uuid.uuid4()), dataset_id=ds_id,
            incident_snapshot=analysis.incident_facts, result=analysis.to_dict(),
        )
        case = history_store.create_case(
            store=evidence_store, dataset_id=ds_id, run_id=run["run_id"], title="Pre-repair only"
        )
        history_store.log_inspection(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            inspector_name="Tech", inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Verified seal leak while operating.",
            physical_action_taken="",
            inspected_at="2026-11-01T08:00:00+00:00",
        )
        history_store.log_inspection(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            inspector_name="Tech", inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Replaced seal.",
            physical_action_taken="Replaced seal",
            parts_replaced=["seal"],
            inspected_at="2026-11-01T12:00:00+00:00",
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            hypothesis_id="H1", failure_mode="Seal failure",
            determination=HypothesisDetermination.VERIFIED_CORRECT,
            confidence=OutcomeConfidence.HIGH,
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.IN_REVIEW, reason="review",
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.RESOLVED, reason="resolved", closure_summary="fixed",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW8", dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW8", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_same_inspection_repair_and_observation_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """A single inspection with both repair and positive observation does NOT prove post-repair ordering."""
        ds_id = "DS-TEST-1"
        _create_resolved_case(
            history_store, evidence_store, ds_id,
            "INC-I", "PUMP-9", "seal leak pressure",
            "Equipment verified operating normally.",
            follow_up_observations=None,
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW9", dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW9", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"

    def test_unparseable_timestamp_yields_unknown(
        self, evidence_store, equipment_registry, history_store
    ):
        """If inspection timestamps cannot establish post-repair ordering, EFFECTIVE must not be inferred."""
        ds_id = "DS-TEST-1"
        analysis = _make_dummy_analysis("INC-J", "PUMP-10", "seal leak pressure")
        run = history_store.save_run(
            store=evidence_store, run_id=str(uuid.uuid4()), dataset_id=ds_id,
            incident_snapshot=analysis.incident_facts, result=analysis.to_dict(),
        )
        case = history_store.create_case(
            store=evidence_store, dataset_id=ds_id, run_id=run["run_id"], title="Bad timestamp"
        )
        history_store.log_inspection(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            inspector_name="Tech", inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Replaced seal.",
            physical_action_taken="Replaced seal",
            parts_replaced=["seal"],
            inspected_at="not-a-timestamp",
        )
        history_store.log_inspection(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            inspector_name="Tech", inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Equipment verified operating normally.",
            physical_action_taken="",
            inspected_at="2026-11-02T10:00:00+00:00",
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            hypothesis_id="H1", failure_mode="Seal failure",
            determination=HypothesisDetermination.VERIFIED_CORRECT,
            confidence=OutcomeConfidence.HIGH,
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.IN_REVIEW, reason="review",
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.RESOLVED, reason="resolved", closure_summary="fixed",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW10", dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW10", "PUMP-X", "leak"),
        )
        assert ctx.historical_outcomes[0].effectiveness == "UNKNOWN"


class TestRecurrenceDistinction:
    """M9.5.5 – Recurrence is symptom-only, requires >=2 overlapping tokens."""

    def test_recurrence_requires_two_tokens(self, evidence_store, equipment_registry, history_store):
        """Single overlapping token does NOT constitute recurrence."""
        ds_id = "DS-TEST-1"
        past = _make_dummy_analysis("INC-OLD", "MOTOR-1", "high temperature rise")
        run = history_store.save_run(
            store=evidence_store, run_id=str(uuid.uuid4()), dataset_id=ds_id,
            incident_snapshot=past.incident_facts, result=past.to_dict(),
        )
        case = history_store.create_case(store=evidence_store, dataset_id=ds_id, run_id=run["run_id"], title="Old")
        history_store.log_inspection(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            inspector_name="Tech", inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="obs", physical_action_taken="action",
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            hypothesis_id="H1", failure_mode="", determination=HypothesisDetermination.VERIFIED_CORRECT,
            confidence=OutcomeConfidence.HIGH,
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.IN_REVIEW, reason="review",
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.RESOLVED, reason="done", closure_summary="fixed",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW", "MOTOR-1", "temperature spike"),
        )
        ho = ctx.historical_outcomes[0]
        assert ho.is_recurring_symptom is False

    def test_two_overlapping_tokens_produce_recurrence(self, evidence_store, equipment_registry, history_store):
        """Two overlapping meaningful tokens DO constitute symptom recurrence."""
        ds_id = "DS-TEST-1"
        past = _make_dummy_analysis("INC-OLD2", "MOTOR-2", "excessive heat and vibration noise")
        run = history_store.save_run(
            store=evidence_store, run_id=str(uuid.uuid4()), dataset_id=ds_id,
            incident_snapshot=past.incident_facts, result=past.to_dict(),
        )
        case = history_store.create_case(store=evidence_store, dataset_id=ds_id, run_id=run["run_id"], title="Old2")
        history_store.log_inspection(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            inspector_name="Tech", inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="obs", physical_action_taken="action",
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            hypothesis_id="H1", failure_mode="", determination=HypothesisDetermination.VERIFIED_CORRECT,
            confidence=OutcomeConfidence.HIGH,
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.IN_REVIEW, reason="review",
        )
        history_store.transition_case_status(
            store=evidence_store, dataset_id=ds_id, case_id=case["case_id"],
            new_status=CaseStatus.RESOLVED, reason="done", closure_summary="fixed",
        )
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-NEW2",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-NEW2", "MOTOR-2", "excessive heat and vibration"),
        )
        ho = ctx.historical_outcomes[0]
        assert ho.is_recurring_symptom is True


class TestEquipmentReviewGate:
    """Equipment context must only use REVIEWED associations."""

    def test_equipment_context_requires_reviewed_association(
        self, evidence_store, equipment_registry, history_store
    ):
        ds_id = "DS-TEST-1"
        asset = equipment_registry.create_equipment(
            dataset_id=ds_id, asset_name="Pump",
            category_code="pump", subtype_code="centrifugal",
            manufacturer="Acme", model="X1",
            serial_number="SN123", criticality="HIGH",
        )
        incidents_df = pd.DataFrame([{"incident_id": "INC-PEND", "dataset_id": ds_id}])
        assoc = equipment_registry.create_incident_association(
            dataset_id=ds_id, incident_id="INC-PEND", equipment_id=asset["equipment_id"],
            incidents=incidents_df, role="PRIMARY",
        )
        assert assoc["review_status"] == "PENDING_REVIEW"
        assembler = IndustrialAgentContextAssembler(evidence_store, equipment_registry, history_store=history_store)
        ctx = assembler.assemble_context(
            incident_id="INC-PEND",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-PEND", "PUMP-1", "leak"),
        )
        assert ctx.equipment is None
