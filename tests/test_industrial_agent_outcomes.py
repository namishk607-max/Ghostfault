"""Tests for Industrial Intelligence Agent Reliability & Maintenance Outcome Integration (Milestone M9.5.5)."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
import pytest

from src.ai_gateway import GatewayConfig, GatewayResponseError
from src.equipment import EquipmentRegistry
from src.history import (
    CasePriority,
    CaseStatus,
    HypothesisDetermination,
    InspectionType,
    InvestigationHistoryStore,
    OutcomeConfidence,
)
from src.industrial_agent import (
    AdvisoryOutcomeEvaluation,
    AgentHistoricalOutcome,
    AgentIncidentContext,
    IndustrialAdvisoryReport,
    IndustrialAgentContext,
    IndustrialAgentContextAssembler,
    build_safe_agent_payload,
    generate_industrial_advisory,
    _validate_structured_report_json,
)
from src.models import (
    AnalysisStatus,
    EvidenceCounts,
    FaultAnalysisResult,
    InvestigativeHypothesis,
    VerificationStatus,
    EvidenceStrength,
)
from src.storage import EvidenceStore


@pytest.fixture
def temp_dir(tmp_path: Path):
    return tmp_path


@pytest.fixture
def evidence_store(temp_dir: Path):
    store = EvidenceStore(base_dir=temp_dir / "evidence")
    store.create_dataset("DS-TEST-1", name="Dataset 1")
    store.create_dataset("DS-TEST-2", name="Dataset 2")
    return store


@pytest.fixture
def equipment_registry(temp_dir: Path, evidence_store: EvidenceStore):
    return EquipmentRegistry(store=evidence_store, db_path=temp_dir / "equipment.db")


@pytest.fixture
def history_store(temp_dir: Path):
    return InvestigationHistoryStore(db_path=temp_dir / "history.db")


def _make_dummy_analysis(
    incident_id: str,
    machine_id: str = "PUMP-101",
    symptom: str = "Bearing overheating and vibration",
    dataset_id: str = "DS-TEST-1",
) -> FaultAnalysisResult:
    return FaultAnalysisResult(
        incident_id=incident_id,
        analyzed_at=datetime.now(timezone.utc).isoformat(),
        status=AnalysisStatus.COMPLETED,
        incident_facts={
            "incident_id": incident_id,
            "dataset_id": dataset_id,
            "machine_id": machine_id,
            "symptom": symptom,
            "maintenance_action": "Applied grease",
        },
        retrieved_evidence=[],
        hypotheses=[
            InvestigativeHypothesis(
                title="Bearing Lubrication Starvation",
                description="Thermal degradation due to inadequate grease",
                qualification="Confirmed",
                supporting_evidence=[],
                contradictory_evidence=[],
                suggested_checks=["Check grease level"],
                verification_status=VerificationStatus.SUPPORTED,
                evidence_strength=EvidenceStrength.STRONG,
            )
        ],
        missing_information=[],
        limitations=[],
        evidence_counts=EvidenceCounts(
            raw_retrieved_count=1,
            unique_deduplicated_count=1,
            substantive_retained_count=1,
            excluded_low_value_count=0,
            supporting_hypotheses_count=1,
        ),
    )


class TestIndustrialAgentOutcomeIntegration:
    """Milestone M9.5.5 outcome and reliability integration tests."""

    def test_distinguishes_verified_outcomes_vs_recorded_observations_vs_unresolved(
        self, evidence_store, equipment_registry, history_store
    ):
        """Case records must be distinguished into VERIFIED_OUTCOME, RECORDED_OBSERVATION, UNRESOLVED, and INSUFFICIENT_DATA."""
        ds_id = "DS-TEST-1"

        # 1. Run 1 & Case 1: Resolved with verified correct hypothesis
        res1 = _make_dummy_analysis("INC-1", "PUMP-101", "Vibration on pump drive")
        run1 = history_store.save_run(
            store=evidence_store,
            run_id=str(uuid.uuid4()),
            dataset_id=ds_id,
            incident_snapshot=res1.incident_facts,
            result=res1.to_dict(),
        )
        case1 = history_store.create_case(
            store=evidence_store,
            dataset_id=ds_id,
            run_id=run1["run_id"],
            title="Overheating Case 1",
        )
        history_store.log_inspection(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            inspector_name="John Doe",
            inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Grease was completely blackened and dry.",
            physical_action_taken="Flushed bearing and replaced with synthetic grease.",
            parts_replaced=["Grease seal"],
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            hypothesis_id="H1",
            failure_mode="Bearing Lubrication Starvation",
            determination=HypothesisDetermination.VERIFIED_CORRECT,
            confidence=OutcomeConfidence.HIGH,
        )
        history_store.transition_case_status(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            new_status=CaseStatus.IN_REVIEW,
            reason="Beginning engineering review.",
        )
        history_store.transition_case_status(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            new_status=CaseStatus.RESOLVED,
            reason="Work completed and verified.",
            closure_summary="Confirmed lubrication starvation and flushed.",
        )

        # 2. Run 2 & Case 2: Only recorded observation, no hypothesis outcome
        res2 = _make_dummy_analysis("INC-2", "PUMP-102", "Noise in impeller")
        run2 = history_store.save_run(
            store=evidence_store,
            run_id=str(uuid.uuid4()),
            dataset_id=ds_id,
            incident_snapshot=res2.incident_facts,
            result=res2.to_dict(),
        )
        case2 = history_store.create_case(
            store=evidence_store,
            dataset_id=ds_id,
            run_id=run2["run_id"],
            title="Impeller Noise Case",
        )
        history_store.log_inspection(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case2["case_id"],
            inspector_name="Jane Smith",
            inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Minor cavitation marks.",
            physical_action_taken="Adjusted suction valve.",
        )
        # Case 2 remains IN_REVIEW (unresolved)
        history_store.transition_case_status(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case2["case_id"],
            new_status=CaseStatus.IN_REVIEW,
            reason="Investigation ongoing.",
        )

        # 3. Run 3 & Case 3: Empty case, no inspections or outcomes (INSUFFICIENT_DATA)
        res3 = _make_dummy_analysis("INC-3", "PUMP-103", "Seal leak")
        run3 = history_store.save_run(
            store=evidence_store,
            run_id=str(uuid.uuid4()),
            dataset_id=ds_id,
            incident_snapshot=res3.incident_facts,
            result=res3.to_dict(),
        )
        history_store.create_case(
            store=evidence_store,
            dataset_id=ds_id,
            run_id=run3["run_id"],
            title="Seal Leak Case",
        )

        # Now assemble context for a new incident INC-4
        assembler = IndustrialAgentContextAssembler(
            store=evidence_store,
            equipment_registry=equipment_registry,
            history_store=history_store,
        )
        analysis_inc4 = _make_dummy_analysis("INC-4", "PUMP-101", "Vibration on pump drive")
        ctx = assembler.assemble_context(
            incident_id="INC-4",
            dataset_id=ds_id,
            analysis_result=analysis_inc4,
        )

        # Must have gathered the 3 past cases with correct classifications
        outcomes = ctx.historical_outcomes
        assert len(outcomes) >= 3

        outcomes_by_case = {o.case_id: o for o in outcomes}
        assert case1["case_id"] in outcomes_by_case
        assert case2["case_id"] in outcomes_by_case

        o1 = outcomes_by_case[case1["case_id"]]
        assert o1.outcome_status == "VERIFIED_OUTCOME"
        assert o1.determination.upper() == "VERIFIED_CORRECT"
        assert o1.physical_action_taken == "Flushed bearing and replaced with synthetic grease."
        assert o1.parts_replaced == ["Grease seal"]
        assert o1.is_same_machine is True  # INC-1 and INC-4 are both PUMP-101
        assert o1.is_recurring_symptom is True  # Both have "vibration" and "pump"

        o2 = outcomes_by_case[case2["case_id"]]
        assert o2.outcome_status == "UNRESOLVED"
        assert o2.effectiveness == "INSUFFICIENT_DATA"

    def test_recurrence_detection_and_maintenance_effectiveness(
        self, evidence_store, equipment_registry, history_store
    ):
        """Detects ineffective or recurring failures on the same machine."""
        ds_id = "DS-TEST-1"

        res_prev = _make_dummy_analysis("INC-OLD", "MOTOR-01", "Excessive heat and high vibration")
        run_prev = history_store.save_run(
            store=evidence_store,
            run_id=str(uuid.uuid4()),
            dataset_id=ds_id,
            incident_snapshot=res_prev.incident_facts,
            result=res_prev.to_dict(),
        )
        case_prev = history_store.create_case(
            store=evidence_store,
            dataset_id=ds_id,
            run_id=run_prev["run_id"],
            title="Past Motor Case",
        )
        history_store.log_inspection(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case_prev["case_id"],
            inspector_name="Tech 1",
            inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Motor bearing was hot.",
            physical_action_taken="Replaced motor bearing.",
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case_prev["case_id"],
            hypothesis_id="H1",
            failure_mode="Bearing Wear",
            determination=HypothesisDetermination.VERIFIED_CORRECT,
        )
        history_store.transition_case_status(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case_prev["case_id"],
            new_status=CaseStatus.IN_REVIEW,
            reason="Under investigation.",
        )
        history_store.transition_case_status(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case_prev["case_id"],
            new_status=CaseStatus.RESOLVED,
            reason="Bearing replaced successfully.",
            closure_summary="Bearing replaced.",
        )

        assembler = IndustrialAgentContextAssembler(
            store=evidence_store,
            equipment_registry=equipment_registry,
            history_store=history_store,
        )
        # New incident on SAME machine with RECURRING symptom
        analysis_new = _make_dummy_analysis("INC-NEW", "MOTOR-01", "Excessive heat and high vibration")
        ctx = assembler.assemble_context(
            incident_id="INC-NEW",
            dataset_id=ds_id,
            analysis_result=analysis_new,
        )

        assert len(ctx.historical_outcomes) == 1
        ho = ctx.historical_outcomes[0]
        assert ho.is_same_machine is True
        assert ho.is_recurring_symptom is True
        # Since the failure recurred on the same machine after previous resolution, effectiveness is INEFFECTIVE_OR_RECURRED
        assert ho.effectiveness == "INEFFECTIVE_OR_RECURRED"

    def test_dataset_isolation_in_historical_outcomes(
        self, evidence_store, equipment_registry, history_store
    ):
        """Historical outcomes from other datasets are never included."""
        # Create a run in DS-TEST-2
        res_other = _make_dummy_analysis("INC-OTHER", "PUMP-999", dataset_id="DS-TEST-2")
        run_other = history_store.save_run(
            store=evidence_store,
            run_id=str(uuid.uuid4()),
            dataset_id="DS-TEST-2",
            incident_snapshot=res_other.incident_facts,
            result=res_other.to_dict(),
        )
        case_other = history_store.create_case(
            store=evidence_store,
            dataset_id="DS-TEST-2",
            run_id=run_other["run_id"],
            title="Other Dataset Case",
        )

        assembler = IndustrialAgentContextAssembler(
            store=evidence_store,
            equipment_registry=equipment_registry,
            history_store=history_store,
        )
        # Querying DS-TEST-1 must not see DS-TEST-2 cases
        ctx = assembler.assemble_context(
            incident_id="INC-1",
            dataset_id="DS-TEST-1",
            analysis_result=_make_dummy_analysis("INC-1", "PUMP-999"),
        )
        assert len(ctx.historical_outcomes) == 0

    def test_safe_payload_sanitizes_provenance_and_identifiers(
        self, evidence_store, equipment_registry, history_store
    ):
        """Verify build_safe_agent_payload strips all internal IDs (case_id, run_id, machine_id) while preserving effectiveness signals."""
        ds_id = "DS-TEST-1"
        res_sec = _make_dummy_analysis("INC-SECRET-1", "MACHINE-SECRET-99")
        run1 = history_store.save_run(
            store=evidence_store,
            run_id=str(uuid.uuid4()),
            dataset_id=ds_id,
            incident_snapshot=res_sec.incident_facts,
            result=res_sec.to_dict(),
        )
        case1 = history_store.create_case(
            store=evidence_store,
            dataset_id=ds_id,
            run_id=run1["run_id"],
            title="Secret Case",
        )
        history_store.log_inspection(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            inspector_name="Secret Inspector",
            inspection_type=InspectionType.PHYSICAL_DISASSEMBLY,
            observations="Observed gear wear.",
            physical_action_taken="Realigned coupling.",
        )
        history_store.record_hypothesis_outcome(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            hypothesis_id="H1",
            failure_mode="Coupling Misalignment",
            determination=HypothesisDetermination.VERIFIED_CORRECT,
        )
        history_store.transition_case_status(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            new_status=CaseStatus.IN_REVIEW,
            reason="Reviewing secret case.",
        )
        history_store.transition_case_status(
            store=evidence_store,
            dataset_id=ds_id,
            case_id=case1["case_id"],
            new_status=CaseStatus.RESOLVED,
            reason="Alignment verified.",
            closure_summary="Alignment completed.",
        )

        assembler = IndustrialAgentContextAssembler(
            store=evidence_store,
            equipment_registry=equipment_registry,
            history_store=history_store,
        )
        ctx = assembler.assemble_context(
            incident_id="INC-SECRET-2",
            dataset_id=ds_id,
            analysis_result=_make_dummy_analysis("INC-SECRET-2", "MACHINE-SECRET-99"),
        )

        payload = build_safe_agent_payload(ctx)
        payload_json = json.dumps(payload)

        # Internal IDs must NOT appear
        assert case1["case_id"] not in payload_json
        assert run1["run_id"] not in payload_json
        assert "INC-SECRET-1" not in payload_json
        assert "INC-SECRET-2" not in payload_json
        assert "MACHINE-SECRET-99" not in payload_json
        assert ds_id not in payload_json

        # Historical effectiveness signals must be present
        hist_exp = payload["historical_experience"]
        assert len(hist_exp) == 1
        assert hist_exp[0]["outcome_status"] == "VERIFIED_OUTCOME"
        assert hist_exp[0]["past_action_taken"] == "Realigned coupling."
        assert hist_exp[0]["past_failure_mode"] == "Coupling Misalignment"

    def test_structured_report_outcome_evaluation_parsing_and_validation(self):
        """Test parsing of outcome_evaluation in _validate_structured_report_json."""
        raw_json = json.dumps({
            "diagnostic_explanation": {
                "primary_hypothesis_title": "Bearing Lubrication Starvation",
                "physical_mechanism_explanation": "Frictional heating due to depleted oil film.",
                "contributing_factors": ["High ambient temperature"],
                "contradicting_factors": []
            },
            "maintenance_recommendations": [
                {
                    "action_type": "INSPECTION",
                    "priority": "IMMEDIATE",
                    "recommended_procedure": "Inspect oil reservoir and seal integrity.",
                    "safety_precaution": "Lock out motor power (qualified engineer verification required).",
                    "authoritative_reference": "ISO 13373-1"
                }
            ],
            "reliability_assessment": {
                "recurrence_risk": "HIGH",
                "failure_pattern_analysis": "Repeat bearing overheating pattern observed.",
                "fleet_impact_commentary": "Applies to identical pump assets."
            },
            "uncertainty_and_gaps": {
                "missing_information": ["Oil sample lab results"],
                "assumptions_made": ["Standard synthetic lubricant used"],
                "unverified_parameters": ["Operating bearing temperature"]
            },
            "validation_checks": [
                {
                    "target_component": "Inboard bearing",
                    "verification_method": "Vibration spectrum analysis",
                    "acceptance_criteria": "Verify within ISO 10816-3 Zone A/B limits."
                }
            ],
            "outcome_evaluation": {
                "maintenance_effectiveness": "INEFFECTIVE_OR_RECURRED",
                "effectiveness_rationale": "Previous grease application failed to prevent overheating recurrence.",
                "recurrence_observation": "Same machine experienced identical symptoms within 30 days.",
                "historical_learning_points": ["Grease replenishment without seal inspection is insufficient."]
            }
        })

        report = _validate_structured_report_json(
            raw_json_str=raw_json,
            incident_id="INC-1",
            dataset_id="DS-1",
            allowed_hypothesis_titles=["Bearing Lubrication Starvation"],
        )

        assert report.outcome_evaluation is not None
        assert report.outcome_evaluation.maintenance_effectiveness == "INEFFECTIVE_OR_RECURRED"
        assert "Previous grease application" in report.outcome_evaluation.effectiveness_rationale
        assert len(report.outcome_evaluation.historical_learning_points) == 1

    def test_insufficient_outcome_data_graceful_handling(self):
        """When outcome evaluation is omitted or has insufficient data, defaults gracefully."""
        raw_json = json.dumps({
            "diagnostic_explanation": {
                "primary_hypothesis_title": "Bearing Lubrication Starvation",
                "physical_mechanism_explanation": "Frictional heating due to depleted oil film.",
                "contributing_factors": [],
                "contradicting_factors": []
            },
            "maintenance_recommendations": [
                {
                    "action_type": "INSPECTION",
                    "priority": "ROUTINE",
                    "recommended_procedure": "Check lubrication level.",
                    "safety_precaution": "Verify with site engineer.",
                    "authoritative_reference": "OEM Manual"
                }
            ],
            "reliability_assessment": {
                "recurrence_risk": "UNKNOWN",
                "failure_pattern_analysis": "No history available.",
                "fleet_impact_commentary": "Unknown."
            },
            "uncertainty_and_gaps": {
                "missing_information": [],
                "assumptions_made": [],
                "unverified_parameters": []
            },
            "validation_checks": [
                {
                    "target_component": "Bearing",
                    "verification_method": "Visual inspection",
                    "acceptance_criteria": "OEM limits"
                }
            ],
            "outcome_evaluation": {
                "maintenance_effectiveness": "INVALID_ENUM_VALUE",
                "effectiveness_rationale": "",
                "recurrence_observation": "",
                "historical_learning_points": []
            }
        })

        report = _validate_structured_report_json(
            raw_json_str=raw_json,
            incident_id="INC-1",
            dataset_id="DS-1",
            allowed_hypothesis_titles=["Bearing Lubrication Starvation"],
        )

        assert report.outcome_evaluation is not None
        # Invalid enum falls back safely to INSUFFICIENT_DATA
        assert report.outcome_evaluation.maintenance_effectiveness == "INSUFFICIENT_DATA"
        assert report.outcome_evaluation.effectiveness_rationale == "Insufficient historical outcome data recorded."
