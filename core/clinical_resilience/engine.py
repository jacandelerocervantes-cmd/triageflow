"""
Local Resilience Core Evaluator.
Evaluates local subsystem health, kill switch status, and external dependency health.
Preserves Phase 1 fail-closed guarantees and never invokes clinical scoring, diagnosis,
treatment, or automated ESI inference.
"""
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from core.clinical_capture.states import (
    TriageEligibilityResult,
    TriageEligibilityState,
)
from core.clinical_resilience.dependencies import (
    DependencyHealthStatus,
    IOptionalExternalDependency,
)
from core.clinical_resilience.events import TechnicalReasonCode
from core.clinical_resilience.infrastructure import (
    ILocalAuthenticationHealth,
    ILocalPersistenceHealth,
)
from core.clinical_resilience.kill_switch import (
    IKillSwitchAuthority,
    KillSwitchStatus,
)
from core.clinical_resilience.states import (
    ResilienceEvaluationResult,
    ResilienceTechnicalEvidence,
    ResilienceTechnicalState,
)


class LocalResilienceEvaluator:
    """
    Evaluator for local resilience, isolation of external dependencies,
    and fail-closed safety gating.
    """

    def evaluate(
        self,
        phase1_result: TriageEligibilityResult,
        persistence_health: ILocalPersistenceHealth,
        auth_health: ILocalAuthenticationHealth,
        kill_switch_authority: IKillSwitchAuthority,
        external_dependencies: Tuple[IOptionalExternalDependency, ...] = (),
        reference_time: Optional[datetime] = None,
    ) -> ResilienceEvaluationResult:
        """
        Performs fail-closed technical resilience evaluation.
        Never downgrades a Phase 1 restrictive state.
        Never calculates or outputs ESI, scores, diagnoses, or clinical recommendations.
        """
        now = reference_time or datetime.now(timezone.utc)
        correlation_id = str(uuid.uuid4())

        kill_switch_status = kill_switch_authority.get_status()
        persistence_state_name = persistence_health.get_persistence_health_state().value
        auth_state_name = auth_health.get_authentication_health_state().value

        # 1. Kill Switch Gate (Highest Priority)
        if kill_switch_authority.is_automation_prohibited() or kill_switch_status != KillSwitchStatus.INACTIVE:
            if kill_switch_status == KillSwitchStatus.UNAVAILABLE_FAIL_CLOSED:
                reason = TechnicalReasonCode.KILL_SWITCH_AUTHORITY_UNAVAILABLE
            else:
                reason = TechnicalReasonCode.KILL_SWITCH_ACTIVE

            return ResilienceEvaluationResult(
                technical_state=ResilienceTechnicalState.KILL_SWITCH_ACTIVE,
                effective_triage_state=TriageEligibilityState.MANUAL_TRIAGE_REQUIRED,
                local_core_healthy=False,
                reason_codes=(reason,),
                evaluated_at=now,
                technical_evidence=ResilienceTechnicalEvidence(
                    persistence_health_state=persistence_state_name,
                    authentication_health_state=auth_state_name,
                    kill_switch_status=kill_switch_status.value,
                    degraded_external_dependencies=(),
                    audit_correlation_id=correlation_id,
                ),
            )

        # 2. Local Persistence Layer Gate
        if not persistence_health.is_persistence_available():
            return ResilienceEvaluationResult(
                technical_state=ResilienceTechnicalState.PERSISTENCE_DEGRADED,
                effective_triage_state=TriageEligibilityState.MANUAL_TRIAGE_REQUIRED,
                local_core_healthy=False,
                reason_codes=(TechnicalReasonCode.PERSISTENCE_LAYER_UNAVAILABLE,),
                evaluated_at=now,
                technical_evidence=ResilienceTechnicalEvidence(
                    persistence_health_state=persistence_state_name,
                    authentication_health_state=auth_state_name,
                    kill_switch_status=kill_switch_status.value,
                    degraded_external_dependencies=(),
                    audit_correlation_id=correlation_id,
                ),
            )

        # 3. Local Authentication Service Gate
        if not auth_health.is_authentication_available():
            return ResilienceEvaluationResult(
                technical_state=ResilienceTechnicalState.AUTHENTICATION_DEGRADED,
                effective_triage_state=TriageEligibilityState.MANUAL_TRIAGE_REQUIRED,
                local_core_healthy=False,
                reason_codes=(TechnicalReasonCode.AUTHENTICATION_SERVICE_UNAVAILABLE,),
                evaluated_at=now,
                technical_evidence=ResilienceTechnicalEvidence(
                    persistence_health_state=persistence_state_name,
                    authentication_health_state=auth_state_name,
                    kill_switch_status=kill_switch_status.value,
                    degraded_external_dependencies=(),
                    audit_correlation_id=correlation_id,
                ),
            )

        # 4. Phase 1 Safety State Preservation
        if phase1_result.state != TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE:
            tech_state = (
                ResilienceTechnicalState.MANUAL_TRIAGE_REQUIRED
                if phase1_result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
                else ResilienceTechnicalState.LOCAL_CORE_AVAILABLE
            )
            return ResilienceEvaluationResult(
                technical_state=tech_state,
                effective_triage_state=phase1_result.state,
                local_core_healthy=True,
                reason_codes=(TechnicalReasonCode.PHASE1_RESTRICTIVE_STATE_PRESERVED,),
                evaluated_at=now,
                technical_evidence=ResilienceTechnicalEvidence(
                    persistence_health_state=persistence_state_name,
                    authentication_health_state=auth_state_name,
                    kill_switch_status=kill_switch_status.value,
                    degraded_external_dependencies=(),
                    audit_correlation_id=correlation_id,
                ),
            )

        # 5. Optional External Dependencies Evaluation
        degraded_deps: List[str] = []
        dep_reason_codes: List[TechnicalReasonCode] = []

        for dep in external_dependencies:
            status = dep.check_health()
            if status != DependencyHealthStatus.HEALTHY:
                degraded_deps.append(dep.dependency_name)
                dep_reason_codes.append(dep.get_last_reason_code())

        if degraded_deps:
            return ResilienceEvaluationResult(
                technical_state=ResilienceTechnicalState.EXTERNAL_DEPENDENCY_DEGRADED,
                effective_triage_state=TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE,
                local_core_healthy=True,
                reason_codes=tuple(dep_reason_codes),
                evaluated_at=now,
                technical_evidence=ResilienceTechnicalEvidence(
                    persistence_health_state=persistence_state_name,
                    authentication_health_state=auth_state_name,
                    kill_switch_status=kill_switch_status.value,
                    degraded_external_dependencies=tuple(degraded_deps),
                    audit_correlation_id=correlation_id,
                ),
            )

        # 6. Fully Operational Local Core
        return ResilienceEvaluationResult(
            technical_state=ResilienceTechnicalState.LOCAL_CORE_AVAILABLE,
            effective_triage_state=TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE,
            local_core_healthy=True,
            reason_codes=(TechnicalReasonCode.LOCAL_CORE_HEALTHY,),
            evaluated_at=now,
            technical_evidence=ResilienceTechnicalEvidence(
                persistence_health_state=persistence_state_name,
                authentication_health_state=auth_state_name,
                kill_switch_status=kill_switch_status.value,
                degraded_external_dependencies=(),
                audit_correlation_id=correlation_id,
            ),
        )
