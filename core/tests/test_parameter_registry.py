"""
Unit tests for the Versioned Clinical and Operational Parameter Registry.
Verifies that all proposed thresholds, windows, and safety floor overrides
remain disabled by default and raise ParameterNotApprovedError if accessed for operational use.
"""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from core.parameters.registry import (
    ClinicalParameter,
    ParameterApprovalStatus,
    ParameterDomain,
    ParameterNotApprovedError,
    ParameterRegistry,
)


def test_registry_initializes_with_unapproved_proposals():
    registry = ParameterRegistry()
    params = registry.list_all_parameters()
    assert len(params) >= 14

    for p in params:
        assert p.status == ParameterApprovalStatus.PENDING_APPROVAL
        assert p.is_enabled is False


def test_registry_operational_query_blocks_unapproved_parameter():
    registry = ParameterRegistry()
    with pytest.raises(ParameterNotApprovedError, match="strictly prohibits operational use"):
        registry.get_operational_value("PARAM-TTL-01")


def test_registry_operational_query_blocks_disabled_parameter():
    registry = ParameterRegistry()
    with pytest.raises(ParameterNotApprovedError):
        registry.get_operational_value("PARAM-SI-01")


def test_parameter_immutability():
    registry = ParameterRegistry()
    param = registry.get_parameter_metadata("PARAM-NEWS-01")
    with pytest.raises(ValidationError):
        param.is_enabled = True  # type: ignore


def test_register_new_proposed_parameter():
    registry = ParameterRegistry()
    new_param = ClinicalParameter(
        identifier="PARAM-CUSTOM-01",
        name="Custom Lactate Threshold",
        domain=ParameterDomain.CLINICAL_THRESHOLD,
        description="Serum lactate threshold for septic shock.",
        responsible="Intensive Care Unit",
        source_or_justification="Surviving Sepsis Campaign 2021",
        proposed_value=2.0,
        registration_date=datetime.now(timezone.utc),
        status=ParameterApprovalStatus.PENDING_APPROVAL,
        is_enabled=False,
    )
    registry.register_parameter(new_param)
    meta = registry.get_parameter_metadata("PARAM-CUSTOM-01")
    assert meta.identifier == "PARAM-CUSTOM-01"
    assert meta.status == ParameterApprovalStatus.PENDING_APPROVAL

    with pytest.raises(ParameterNotApprovedError):
        registry.get_operational_value("PARAM-CUSTOM-01")
