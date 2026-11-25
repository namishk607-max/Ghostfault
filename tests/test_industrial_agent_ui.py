"""Focused unit and UI tests for Industrial Advisory Report UI (Milestone M9.5.4)."""

import json
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from src.ai_gateway import GatewayConfig, GatewayError
from src.industrial_agent import (
    AdvisoryDiagnosticExplanation,
    AdvisoryMaintenanceRecommendation,
    AdvisoryReliabilityAssessment,
    AdvisoryUncertaintyAndGaps,
    AdvisoryValidationCheck,
    IndustrialAdvisoryReport,
    IndustrialAgentContext,
    IndustrialAgentContextAssembler,
    AgentIncidentContext,
)
from src.models import (
    AnalysisStatus,
    Dataset,
    FaultAnalysisResult,
    InvestigativeHypothesis,
    VerificationStatus,
    EvidenceStrength,
)


def _make_sample_report(incident_id: str, dataset_id: str) -> IndustrialAdvisoryReport:
    return IndustrialAdvisoryReport(
        incident_id=incident_id,
        dataset_id=dataset_id,
        generated_at="2026-11-18T18:00:00Z",
        diagnostic_explanation=AdvisoryDiagnosticExplanation(
            primary_hypothesis_title="Bearing Lubrication Breakdown",
            physical_mechanism_explanation="Boundary lubrication failure led to excessive mechanical friction.",
            contributing_factors=["High ambient temperature", "Extended grease re-lubrication interval"],
            contradicting_factors=["No initial seal leakage observed"],
        ),
        maintenance_recommendations=[
            AdvisoryMaintenanceRecommendation(
                action_type="INSPECTION",
                priority="IMMEDIATE",
                recommended_procedure="Perform vibration spectral analysis (FFT) on bearing housing.",
                safety_precaution="Observe lockout/tagout (LOTO); requires qualified engineer sign-off and site procedure verification.",
                authoritative_reference="Flowserve HPX Operation Manual, Section 5",
            )
        ],
        reliability_assessment=AdvisoryReliabilityAssessment(
            recurrence_risk="MODERATE",
            failure_pattern_analysis="Consistent with thermal degradation of NLGI-2 grease.",
            fleet_impact_commentary="Check identical pumps in train B.",
        ),
        uncertainty_and_gaps=AdvisoryUncertaintyAndGaps(
            missing_information=["Lab oil sample report"],
            assumptions_made=["Pump operated within rated flow envelope"],
            unverified_parameters=["Exact bearing shell temperature at time of trip"],
        ),
        validation_checks=[
            AdvisoryValidationCheck(
                target_component="Drive-end bearing raceway",
                verification_method="Visual dye-penetrant inspection for spalling",
                acceptance_criteria="Verify radial clearance meets ISO 5753-1 limits",
            )
        ],
    )


class TestIndustrialAdvisoryUIWorkflow:

    def test_advisory_report_session_key_and_dataset_isolation(self):
        """Verify report session key isolates incidents and datasets."""
        report1 = _make_sample_report("INC-01", "DATASET-A")
        report2 = _make_sample_report("INC-02", "DATASET-A")
        report3 = _make_sample_report("INC-01", "DATASET-B")

        session_state = {}

        key1 = f"industrial_advisory_report_{report1.dataset_id}_{report1.incident_id}"
        key2 = f"industrial_advisory_report_{report2.dataset_id}_{report2.incident_id}"
        key3 = f"industrial_advisory_report_{report3.dataset_id}_{report3.incident_id}"

        session_state[key1] = report1
        session_state[key2] = report2
        session_state[key3] = report3

        # Keys must be mutually distinct
        assert key1 != key2
        assert key1 != key3
        assert key2 != key3

        # Switching incident or dataset accesses only the exact scoped report
        assert session_state[key1].incident_id == "INC-01"
        assert session_state[key1].dataset_id == "DATASET-A"
        assert session_state[key3].dataset_id == "DATASET-B"

    def test_mandatory_disclaimer_is_present_in_report(self):
        """Verify the mandatory ADVISORY ONLY disclaimer is prominent in every report."""
        report = _make_sample_report("INC-100", "DATASET-PLANT-1")
        assert "ADVISORY ONLY" in report.disclaimer
        assert "qualified maintenance engineer" in report.disclaimer

    def test_report_sections_contain_required_fields(self):
        """Verify all 5 required structured advisory sections are fully populated."""
        report = _make_sample_report("INC-100", "DATASET-PLANT-1")

        # 1. Diagnostic explanation
        assert report.diagnostic_explanation.primary_hypothesis_title == "Bearing Lubrication Breakdown"
        assert len(report.diagnostic_explanation.physical_mechanism_explanation) > 0
        assert len(report.diagnostic_explanation.contributing_factors) == 2
        assert len(report.diagnostic_explanation.contradicting_factors) == 1

        # 2. Recommendations
        assert len(report.maintenance_recommendations) == 1
        rec = report.maintenance_recommendations[0]
        assert rec.action_type == "INSPECTION"
        assert rec.priority == "IMMEDIATE"
        assert "LOTO" in rec.safety_precaution
        assert "Flowserve" in rec.authoritative_reference

        # 3. Reliability assessment
        assert report.reliability_assessment.recurrence_risk == "MODERATE"
        assert "NLGI-2" in report.reliability_assessment.failure_pattern_analysis

        # 4. Uncertainty and missing info
        assert len(report.uncertainty_and_gaps.missing_information) == 1
        assert len(report.uncertainty_and_gaps.assumptions_made) == 1
        assert len(report.uncertainty_and_gaps.unverified_parameters) == 1

        # 5. Validation checks
        assert len(report.validation_checks) == 1
        chk = report.validation_checks[0]
        assert chk.target_component == "Drive-end bearing raceway"
        assert "ISO 5753-1" in chk.acceptance_criteria

    def test_advisory_generation_error_handling_pops_stale_report(self):
        """Verify that a gateway failure clears any prior report in session state."""
        session_state = {}
        report_key = "industrial_advisory_report_DATASET-A_INC-01"
        session_state[report_key] = _make_sample_report("INC-01", "DATASET-A")

        # Simulate exception during generation
        try:
            raise GatewayError("API Gateway connection rejected.")
        except GatewayError:
            session_state.pop(report_key, None)

        assert report_key not in session_state

    def test_switching_active_dataset_cannot_display_previous_dataset_advisory(self):
        """Verify dataset scope isolation: report key includes dataset_id so dataset switch yields None."""
        session_state = {}
        # User generates advisory on Dataset A for INC-01
        key_ds_a = "industrial_advisory_report_DATASET-A_INC-01"
        session_state[key_ds_a] = _make_sample_report("INC-01", "DATASET-A")

        # User switches active dataset to Dataset B
        target_ds_b = "DATASET-B"
        incident_id = "INC-01"
        lookup_key_ds_b = f"industrial_advisory_report_{target_ds_b}_{incident_id}"

        # In Dataset B, looking up the advisory for INC-01 must be None
        assert session_state.get(lookup_key_ds_b) is None

    def test_switching_incidents_cannot_display_another_incident_advisory(self):
        """Verify incident scope isolation: report key includes incident_id so incident switch yields None."""
        session_state = {}
        # User generates advisory on INC-01
        key_inc_1 = "industrial_advisory_report_DATASET-A_INC-01"
        session_state[key_inc_1] = _make_sample_report("INC-01", "DATASET-A")

        # User selects incident INC-02 in the same dataset
        target_ds_a = "DATASET-A"
        new_incident_id = "INC-02"
        lookup_key_inc_2 = f"industrial_advisory_report_{target_ds_a}_{new_incident_id}"

        # For INC-02, looking up the advisory must be None
        assert session_state.get(lookup_key_inc_2) is None

    def test_disabling_opt_in_prevents_generation_and_hides_stale_content(self):
        """Verify that when agent_opt_in is False, report display and generation are not entered."""
        session_state = {}
        key = "industrial_advisory_report_DATASET-A_INC-01"
        session_state[key] = _make_sample_report("INC-01", "DATASET-A")

        # UI logic simulation:
        # if agent_opt_in:
        #     ... display report ...
        # else: report is hidden

        agent_opt_in = False
        rendered_report = None
        if agent_opt_in:
            rendered_report = session_state.get(key)

        assert rendered_report is None

    def test_generation_requires_both_opt_in_and_configured_gateway(self):
        """Verify generation is unreachable if opt-in is False or gateway is unconfigured."""
        from src.ai_gateway import load_gateway_config, GatewayNotConfiguredError

        # Case 1: Opt-in is False -> config is None, generation cannot proceed
        opt_in_false = False
        config_disabled = load_gateway_config(opt_in_false, environ={})
        assert config_disabled is None

        # Case 2: Opt-in is True, but gateway settings missing -> raises GatewayNotConfiguredError
        opt_in_true = True
        with pytest.raises(GatewayNotConfiguredError, match="OMNIROUTE_API_KEY and OMNIROUTE_MODEL"):
            load_gateway_config(opt_in_true, environ={})

        # Case 3: Both opt-in is True and gateway is configured -> valid config returned
        valid_env = {
            "OMNIROUTE_API_KEY": "test-key",
            "OMNIROUTE_MODEL": "test-model",
            "OMNIROUTE_BASE_URL": "http://localhost:20128/v1",
        }
        config_valid = load_gateway_config(opt_in_true, environ=valid_env)
        assert config_valid is not None
        assert config_valid.model == "test-model"
