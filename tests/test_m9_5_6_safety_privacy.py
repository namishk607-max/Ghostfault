"""Focused safety, privacy, grounding, and validation tests for M9.5.6."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.ai_gateway import GatewayConfig, GatewayResponseError
from src.equipment import EquipmentRegistry
from src.history import InvestigationHistoryStore
from src.industrial_agent import (
    AgentEquipmentContext,
    AgentHistoricalOutcome,
    AgentIncidentContext,
    AgentTechnicalReference,
    IndustrialAgentContext,
    IndustrialAgentContextAssembler,
    NO_GROUNDED_HYPOTHESIS,
    _validate_structured_report_json,
    build_safe_agent_payload,
    generate_industrial_advisory,
)
from src.knowledge_advisor import TechnicalKnowledgeAdvisor
from src.knowledge_ingestion import KnowledgeIngestionService
from src.knowledge_models import ReliabilityTier, SourceType
from src.knowledge_search import KnowledgeSearchIndex
from src.knowledge_store import KnowledgeStore
from src.models import (
    AnalysisStatus,
    EvidenceCounts,
    EvidenceStrength,
    FaultAnalysisResult,
    InvestigativeHypothesis,
    VerificationStatus,
)
from src.storage import EvidenceStore


class _FakeChatCompletion:
    def __init__(self, content: str):
        class _Message:
            def __init__(self, c: str):
                self.content = c

        class _Choice:
            def __init__(self, c: str):
                self.message = _Message(c)

        self.choices = [_Choice(content)]


class _FakeOpenAIClient:
    def __init__(self, response_content: str):
        self.response_content = response_content
        self.captured_messages = []

        outer = self

        class _Completions:
            def create(self, model, messages, **kwargs):
                outer.captured_messages = messages
                return _FakeChatCompletion(outer.response_content)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


@pytest.fixture
def env(tmp_path: Path):
    store = EvidenceStore(base_dir=tmp_path / "evidence")
    store.create_dataset("DS-1", name="Plant 1")
    eq_reg = EquipmentRegistry(store=store, db_path=tmp_path / "equipment.db")
    k_store = KnowledgeStore(store=store, db_path=tmp_path / "knowledge.db")
    k_ingest = KnowledgeIngestionService(knowledge_store=k_store, base_dir=tmp_path / "knowledge_files")
    k_index = KnowledgeSearchIndex(
        knowledge_store=k_store,
        ingestion_service=k_ingest,
        db_path=tmp_path / "knowledge" / "knowledge_index.db",
    )
    k_advisor = TechnicalKnowledgeAdvisor(search_index=k_index, equipment_registry=eq_reg)
    hist = InvestigationHistoryStore(db_path=tmp_path / "history.db")
    assembler = IndustrialAgentContextAssembler(
        store=store,
        equipment_registry=eq_reg,
        knowledge_advisor=k_advisor,
        history_store=hist,
    )
    return store, eq_reg, k_store, k_ingest, k_index, k_advisor, hist, assembler


def _make_analysis(incident_id="INC-1", dataset_id="DS-1", with_hypothesis=True):
    hypos = []
    if with_hypothesis:
        hypos.append(
            InvestigativeHypothesis(
                title="Bearing Lubrication Breakdown",
                description="Bearing overheating due to grease starvation.",
                qualification="Supported",
                supporting_evidence=[],
                contradictory_evidence=[],
                suggested_checks=["Inspect bearing housing"],
                verification_status=VerificationStatus.SUPPORTED,
                evidence_strength=EvidenceStrength.STRONG,
            )
        )
    return FaultAnalysisResult(
        incident_id=incident_id,
        analyzed_at=datetime.now(timezone.utc).isoformat(),
        status=AnalysisStatus.COMPLETED,
        incident_facts={
            "incident_id": incident_id,
            "dataset_id": dataset_id,
            "machine_id": "PUMP-101",
            "symptom": "Bearing overheating and vibration",
            "maintenance_action": "Checked grease",
        },
        retrieved_evidence=[],
        hypotheses=hypos,
        missing_information=[],
        limitations=[],
        evidence_counts=EvidenceCounts(0, 0, 0, 0, len(hypos)),
    )


def _valid_payload_json(primary_title="Bearing Lubrication Breakdown", **overrides):
    base = {
        "diagnostic_explanation": {
            "primary_hypothesis_title": primary_title,
            "physical_mechanism_explanation": "Boundary friction heated the bearing.",
            "contributing_factors": ["Grease degradation"],
            "contradicting_factors": [],
        },
        "maintenance_recommendations": [
            {
                "action_type": "INSPECTION",
                "priority": "IMMEDIATE",
                "recommended_procedure": "Inspect bearing raceway.",
                "safety_precaution": "Apply LOTO; requires qualified engineer sign-off.",
                "authoritative_reference": "Verify against OEM documentation and approved site procedures.",
            }
        ],
        "reliability_assessment": {
            "recurrence_risk": "MODERATE",
            "failure_pattern_analysis": "Lubrication issue.",
            "fleet_impact_commentary": "Inspect sister pumps.",
        },
        "uncertainty_and_gaps": {
            "missing_information": ["Oil lab report"],
            "assumptions_made": ["Normal load"],
            "unverified_parameters": ["Bearing temperature"],
        },
        "validation_checks": [
            {
                "target_component": "Bearing",
                "verification_method": "Visual inspection",
                "acceptance_criteria": "Verify against OEM documentation and approved site procedures.",
            }
        ],
    }
    base.update(overrides)
    return json.dumps(base)


class TestM956PrivacyAndRetrieval:
    def test_end_to_end_proprietary_restricted_document_excluded_from_payload(self, env):
        """Proprietary flag must propagate from KnowledgeStore -> Search -> Advisor -> Assembler -> Payload."""
        store, eq_reg, k_store, k_ingest, k_index, k_advisor, hist, assembler = env

        # 1. Global proprietary-restricted document
        res_prop = k_ingest.ingest_document(
            filename="secret_oem.txt",
            content=b"Bearing lubrication grease starvation secret formula XYZ-999.",
            title="Proprietary Secret Manual",
            publisher_author="SecretVendor",
            source_type=SourceType.OEM_MANUAL,
            reliability_tier=ReliabilityTier.TIER_2_OEM,
            dataset_id=None,
            is_proprietary_restricted=True,
        )
        k_index.index_document(res_prop)

        # 2. Global public standard
        res_pub = k_ingest.ingest_document(
            filename="iso_public.txt",
            content=b"Bearing lubrication and vibration inspection guidance per ISO 13373.",
            title="Public ISO 13373 Standard",
            publisher_author="ISO",
            source_type=SourceType.ENGINEERING_STANDARD,
            reliability_tier=ReliabilityTier.TIER_1_STANDARD,
            dataset_id=None,
            is_proprietary_restricted=False,
        )
        k_index.index_document(res_pub)

        # Verify KnowledgeSearchResult and ContextualTechnicalReference carry the flag
        search_hits = k_index.search("Bearing lubrication", dataset_id="DS-1", include_global=True)
        by_title = {h.title: h for h in search_hits}
        assert by_title["Proprietary Secret Manual"].is_proprietary_restricted is True
        assert by_title["Public ISO 13373 Standard"].is_proprietary_restricted is False

        ctx = assembler.assemble_context("INC-1", "DS-1", _make_analysis("INC-1", "DS-1"))
        ref_by_title = {r.title: r for r in ctx.technical_references}
        assert ref_by_title["Proprietary Secret Manual"].is_proprietary_restricted is True

        payload = build_safe_agent_payload(ctx)
        payload_str = json.dumps(payload)
        assert "Proprietary Secret Manual" not in payload_str
        assert "XYZ-999" not in payload_str
        assert "Public ISO 13373 Standard" in payload_str

    def test_dataset_scoped_technical_document_excluded_from_external_payload(self, env):
        """Dataset-scoped technical documents must never leave the machine in external AI payloads."""
        store, eq_reg, k_store, k_ingest, k_index, k_advisor, hist, assembler = env

        res_ds = k_ingest.ingest_document(
            filename="plant_sop.txt",
            content=b"Bearing lubrication plant-specific SOP for Line 4.",
            title="Plant Line 4 Internal SOP",
            publisher_author="Plant Ops",
            source_type=SourceType.OEM_MANUAL,
            reliability_tier=ReliabilityTier.TIER_2_OEM,
            dataset_id="DS-1",
            is_proprietary_restricted=False,
        )
        k_index.index_document(res_ds)

        ctx = assembler.assemble_context("INC-1", "DS-1", _make_analysis("INC-1", "DS-1"))
        # Local context may show the dataset-scoped ref to the local user
        assert any(r.title == "Plant Line 4 Internal SOP" and r.dataset_id == "DS-1" for r in ctx.technical_references)

        # External AI payload must exclude it
        payload_str = json.dumps(build_safe_agent_payload(ctx))
        assert "Plant Line 4 Internal SOP" not in payload_str
        assert "Line 4" not in payload_str

    def test_agent_technical_retrieval_ignores_pending_equipment_associations(self, env):
        """Industrial Agent retrieval must use REVIEWED equipment associations only."""
        store, eq_reg, k_store, k_ingest, k_index, k_advisor, hist, assembler = env

        # Ingest a manufacturer-specific manual matching the pending equipment
        res_mfg = k_ingest.ingest_document(
            filename="sulzer_manual.txt",
            content=b"Sulzer bearing lubrication failure protocol.",
            title="Sulzer Pump Manual",
            publisher_author="Sulzer",
            source_type=SourceType.OEM_MANUAL,
            reliability_tier=ReliabilityTier.TIER_2_OEM,
            dataset_id=None,
            equipment_category="pump",
            equipment_subtype="centrifugal",
            manufacturer="Sulzer",
        )
        k_index.index_document(res_mfg)

        asset = eq_reg.create_equipment(
            dataset_id="DS-1",
            asset_name="Sulzer Feed Pump",
            category_code="pump",
            subtype_code="centrifugal",
            manufacturer="Sulzer",
            model="CPT-10",
        )
        incidents_df = pd.DataFrame([{"incident_id": "INC-PEND", "dataset_id": "DS-1"}])
        assoc = eq_reg.create_incident_association(
            dataset_id="DS-1",
            incident_id="INC-PEND",
            equipment_id=asset["equipment_id"],
            incidents=incidents_df,
            role="PRIMARY",
        )
        assert assoc["review_status"] == "PENDING_REVIEW"

        ctx_pending = assembler.assemble_context("INC-PEND", "DS-1", _make_analysis("INC-PEND", "DS-1"))
        assert ctx_pending.equipment is None
        # Pending equipment manufacturer must NOT produce EXACT_MANUFACTURER_MODEL match
        for r in ctx_pending.technical_references:
            assert r.match_level not in ("EXACT_MANUFACTURER_MODEL", "EXACT_MANUFACTURER")

        # Now review and approve the association
        eq_reg.review_incident_association(
            dataset_id="DS-1",
            association_id=assoc["association_id"],
            decision="REVIEWED",
            reviewer="engineer",
        )
        ctx_reviewed = assembler.assemble_context("INC-PEND", "DS-1", _make_analysis("INC-PEND", "DS-1"))
        assert ctx_reviewed.equipment is not None
        assert any(r.match_level == "EXACT_MANUFACTURER_MODEL" for r in ctx_reviewed.technical_references)


class TestM956SafetyAndValidation:
    def test_empty_findings_blocks_invented_primary_diagnosis(self, env):
        """When deterministic findings are empty, AI cannot invent a primary diagnosis."""
        *_, assembler = env
        ctx = assembler.assemble_context("INC-EMPTY", "DS-1", _make_analysis("INC-EMPTY", "DS-1", with_hypothesis=False))
        assert ctx.findings == []

        config = GatewayConfig(base_url="http://localhost:20128/v1", api_key="secret", model="gpt-4o-mini")
        invented = _valid_payload_json(primary_title="Invented Rotor Crack")
        with pytest.raises(GatewayResponseError, match="cannot invent a primary diagnosis"):
            generate_industrial_advisory(config, ctx, client_factory=lambda _: _FakeOpenAIClient(invented))

        explicit_none = _valid_payload_json(primary_title="NO GROUNDED HYPOTHESIS")
        report = generate_industrial_advisory(config, ctx, client_factory=lambda _: _FakeOpenAIClient(explicit_none))
        assert report.diagnostic_explanation.primary_hypothesis_title == NO_GROUNDED_HYPOTHESIS

    def test_outcome_effectiveness_anchored_to_local_ground_truth(self):
        """AI cannot claim EFFECTIVE without qualifying local EFFECTIVE evidence; preserves UNKNOWN vs INSUFFICIENT_DATA."""
        raw = _valid_payload_json(
            outcome_evaluation={
                "maintenance_effectiveness": "EFFECTIVE",
                "effectiveness_rationale": "AI assumes it worked.",
                "recurrence_observation": "None.",
                "historical_learning_points": ["Monitor bearing."],
            }
        )

        # 1. No local outcomes -> INSUFFICIENT_DATA
        rep_empty = _validate_structured_report_json(
            raw, "INC-1", "DS-1", ["Bearing Lubrication Breakdown"], historical_outcomes=[]
        )
        assert rep_empty.outcome_evaluation.maintenance_effectiveness == "INSUFFICIENT_DATA"

        # 2. Local outcome UNKNOWN -> UNKNOWN (preserved)
        local_unknown = [
            AgentHistoricalOutcome(
                case_id="C1", run_id="R1", case_status="RESOLVED",
                outcome_status="VERIFIED_OUTCOME", effectiveness="UNKNOWN",
            )
        ]
        rep_unk = _validate_structured_report_json(
            raw, "INC-1", "DS-1", ["Bearing Lubrication Breakdown"], historical_outcomes=local_unknown
        )
        assert rep_unk.outcome_evaluation.maintenance_effectiveness == "UNKNOWN"

        # 3. Local outcome EFFECTIVE -> EFFECTIVE allowed
        local_eff = [
            AgentHistoricalOutcome(
                case_id="C2", run_id="R2", case_status="RESOLVED",
                outcome_status="VERIFIED_OUTCOME", effectiveness="EFFECTIVE",
            )
        ]
        rep_eff = _validate_structured_report_json(
            raw, "INC-1", "DS-1", ["Bearing Lubrication Breakdown"], historical_outcomes=local_eff
        )
        assert rep_eff.outcome_evaluation.maintenance_effectiveness == "EFFECTIVE"

    def test_unsupported_numeric_specs_and_unverified_citations_are_sanitized(self):
        """Fabricated torque/pressure/clearance specs and unmatched citations must be neutralized."""
        raw = _valid_payload_json(
            maintenance_recommendations=[
                {
                    "action_type": "REPLACEMENT",
                    "priority": "IMMEDIATE",
                    "recommended_procedure": "Torque housing bolts to 85 Nm and set clearance to 0.05 mm.",
                    "safety_precaution": "Apply LOTO; requires qualified engineer sign-off.",
                    "authoritative_reference": "Fabricated Manual XYZ Section 9",
                }
            ],
            validation_checks=[
                {
                    "target_component": "Bearing housing",
                    "verification_method": "Pressure test",
                    "acceptance_criteria": "Hold 250 psi for 10 min",
                }
            ],
        )
        report = _validate_structured_report_json(
            raw, "INC-1", "DS-1", ["Bearing Lubrication Breakdown"], eligible_references=[]
        )
        rec = report.maintenance_recommendations[0]
        assert "85 Nm" not in rec.recommended_procedure
        assert "0.05 mm" not in rec.recommended_procedure
        assert "OEM documentation" in rec.recommended_procedure
        assert "Unverified citation" in rec.authoritative_reference
        assert "250 psi" not in report.validation_checks[0].acceptance_criteria
        assert "OEM documentation" in report.validation_checks[0].acceptance_criteria

    def test_supported_numeric_spec_from_global_reference_is_preserved(self):
        """Numeric specs backed by an eligible global non-restricted reference are preserved."""
        global_ref = AgentTechnicalReference(
            document_id="DOC-1",
            chunk_id="CHK-1",
            title="ISO 10816 Vibration Standard",
            publisher_author="ISO",
            source_type="ENGINEERING_STANDARD",
            reliability_tier="TIER_1_STANDARD",
            match_level="CATEGORY_LEVEL",
            section_heading="Section 3",
            estimated_page=4,
            relevance_score=1.0,
            snippet="Maximum radial clearance limit is 0.05 mm for this class.",
            is_proprietary_restricted=False,
            dataset_id=None,
        )
        raw = _valid_payload_json(
            maintenance_recommendations=[
                {
                    "action_type": "INSPECTION",
                    "priority": "IMMEDIATE",
                    "recommended_procedure": "Verify radial clearance does not exceed 0.05 mm.",
                    "safety_precaution": "Apply LOTO; requires qualified engineer sign-off.",
                    "authoritative_reference": "ISO 10816 Vibration Standard, Section 3",
                }
            ]
        )
        report = _validate_structured_report_json(
            raw, "INC-1", "DS-1", ["Bearing Lubrication Breakdown"], eligible_references=[global_ref]
        )
        assert "0.05 mm" in report.maintenance_recommendations[0].recommended_procedure
        assert "Unverified citation" not in report.maintenance_recommendations[0].authoritative_reference

    def test_strict_rejection_of_invalid_enums_and_malformed_nested_types(self):
        """Invalid enums and malformed nested JSON structures must raise GatewayResponseError."""
        bad_action = _valid_payload_json(
            maintenance_recommendations=[
                {
                    "action_type": "DESTROY_EQUIPMENT",
                    "priority": "IMMEDIATE",
                    "recommended_procedure": "Inspect.",
                    "safety_precaution": "LOTO; qualified engineer.",
                    "authoritative_reference": "OEM",
                }
            ]
        )
        with pytest.raises(GatewayResponseError, match="Invalid maintenance action_type"):
            _validate_structured_report_json(bad_action, "INC-1", "DS-1")

        bad_priority = _valid_payload_json(
            maintenance_recommendations=[
                {
                    "action_type": "INSPECTION",
                    "priority": "WHENEVER",
                    "recommended_procedure": "Inspect.",
                    "safety_precaution": "LOTO; qualified engineer.",
                    "authoritative_reference": "OEM",
                }
            ]
        )
        with pytest.raises(GatewayResponseError, match="Invalid maintenance priority"):
            _validate_structured_report_json(bad_priority, "INC-1", "DS-1")

        bad_risk = _valid_payload_json(
            reliability_assessment={"recurrence_risk": "EXTREME"}
        )
        with pytest.raises(GatewayResponseError, match="Invalid recurrence_risk"):
            _validate_structured_report_json(bad_risk, "INC-1", "DS-1")

        bad_checks = _valid_payload_json(validation_checks=["not-an-object"])
        with pytest.raises(GatewayResponseError, match="Each validation check must be an object"):
            _validate_structured_report_json(bad_checks, "INC-1", "DS-1")

        bad_list_item = _valid_payload_json(
            diagnostic_explanation={
                "primary_hypothesis_title": "Bearing Lubrication Breakdown",
                "physical_mechanism_explanation": "Friction.",
                "contributing_factors": [123],
                "contradicting_factors": [],
            }
        )
        with pytest.raises(GatewayResponseError, match="All items in 'contributing_factors' must be strings"):
            _validate_structured_report_json(bad_list_item, "INC-1", "DS-1")

    def test_ui_context_gathering_error_is_sanitized_in_app(self):
        """app.py must not display raw exception strings in Context Gathering Error."""
        app_text = Path("app.py").read_text(encoding="utf-8")
        assert 'st.error("Context Gathering Error: Unable to assemble local incident context safely.")' in app_text
        assert 'f"Context Gathering Error: {gen_exc}"' not in app_text

    def test_free_text_privacy_redaction_strips_ids_tags_and_paths(self):
        """Asset tags, work-order/ticket IDs, and Win/Unix paths are redacted while preserving technical terms."""
        ctx = IndustrialAgentContext(
            incident=AgentIncidentContext(
                incident_id="INC-999",
                dataset_id="DS-1",
                machine_id="PUMP-104",
                symptom=(
                    "High axial vibration on PUMP-104 per WO-2026-451 and TKT-8812; "
                    "see C:\\plant\\logs\\pump104.csv and /var/log/plant/vibration.log; "
                    "exceeds ISO 10816-3 zone limits."
                ),
                maintenance_action="Replaced bearing on MOTOR-202 under Ticket #4512.",
            ),
            equipment=AgentEquipmentContext(
                equipment_id="EQ-1",
                asset_name="Feed Pump",
                category_code="pump",
                category_name="Centrifugal Pump",
                subtype_code="centrifugal",
                subtype_name="Multistage",
                manufacturer="Flowserve",
                model="PUMP-104",
                serial_number="SN-SECRET-99",
                criticality="HIGH",
                association_role="PRIMARY",
                review_status="REVIEWED",
            ),
            findings=[],
            technical_references=[],
            historical_outcomes=[
                AgentHistoricalOutcome(
                    case_id="C1",
                    run_id="R1",
                    case_status="RESOLVED",
                    outcome_status="VERIFIED_OUTCOME",
                    effectiveness="UNKNOWN",
                    failure_mode="Bearing fatigue on PUMP-104 (WO-2025-100)",
                    physical_action_taken="Aligned shaft per /opt/site/procs/align.txt",
                )
            ],
            assembled_at="2026-11-29T00:00:00Z",
            active_dataset_id="DS-1",
        )

        payload_str = json.dumps(build_safe_agent_payload(ctx))

        # Sensitive identifiers and paths must NOT appear
        assert "PUMP-104" not in payload_str
        assert "MOTOR-202" not in payload_str
        assert "WO-2026-451" not in payload_str
        assert "WO-2025-100" not in payload_str
        assert "TKT-8812" not in payload_str
        assert "Ticket #4512" not in payload_str
        assert "pump104.csv" not in payload_str
        assert "/var/log/plant/vibration.log" not in payload_str
        assert "/opt/site/procs/align.txt" not in payload_str

        # Useful engineering terminology must be preserved
        assert "High axial vibration" in payload_str
        assert "ISO 10816-3" in payload_str
        assert "Bearing fatigue" in payload_str
        assert "Aligned shaft" in payload_str
        assert "Centrifugal Pump" in payload_str
        assert "Flowserve" in payload_str

    def test_strict_rejection_of_invalid_maintenance_effectiveness_enum(self):
        """Unrecognized maintenance_effectiveness values must raise GatewayResponseError, not fall back."""
        bad_eff = _valid_payload_json(
            outcome_evaluation={
                "maintenance_effectiveness": "INVALID_ENUM_VALUE",
                "effectiveness_rationale": "Bad value.",
                "recurrence_observation": "None.",
                "historical_learning_points": [],
            }
        )
        with pytest.raises(GatewayResponseError, match="Invalid maintenance_effectiveness"):
            _validate_structured_report_json(bad_eff, "INC-1", "DS-1")
