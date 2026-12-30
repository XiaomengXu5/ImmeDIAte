# Copyright (c) 2026 Xiaomeng Xu
# Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

"""
FAIMS-Aware Four-Way Physical Causal QC Classifier & Safety Circuit Breaker (`v2.1`).

Distinguishes hardware spray loss vs. single-vial missed injection without relying
on `m/z 445.12003` (which FAIMS filters out), by combining `0.0-0.8 min` pre-gradient
solvent baseline TIC ensemble with `% MS1 scans pegged at MaxIIT`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import enum
from typing import Dict


class FaultCategory(str, enum.Enum):
    NORMAL = "NORMAL"
    BLANK_CARRYOVER_CHECK = "BLANK_CARRYOVER_CHECK"
    CLOGGED_EMITTER_SPRAY_LOST = "CLOGGED_EMITTER_SPRAY_LOST"
    MISSED_INJECTION_EMPTY_VIAL = "MISSED_INJECTION_EMPTY_VIAL"
    PEG_DETERGENT_CONTAMINATION = "PEG_DETERGENT_CONTAMINATION"
    COLUMN_AGING_DRIFT = "COLUMN_AGING_DRIFT"
    SAMPLE_PREP_DIGESTION_ANOMALY = "SAMPLE_PREP_DIGESTION_ANOMALY"


class QueueAction(str, enum.Enum):
    CONTINUE = "GREEN_CONTINUE"
    NOTIFY_AND_REQUEUE_ONCE = "YELLOW_REQUEUE_TAIL_ONCE"
    WARN_TREND_OR_SAMPLE_PREP = "BLUE_ATTRIBUTION_REPORT"
    PAUSE_QUEUE_IMMEDIATELY = "RED_EMERGENCY_PAUSE_QUEUE"


@dataclass
class CausalQcDiagnosis:
    run_name: str
    vial_position: str
    fault: FaultCategory
    action: QueueAction
    reason: str
    carryover_pct: float = 0.0


@dataclass
class SafetyCircuitBreaker:
    """
    Mandatory v2.1 closed-loop safety circuit breaker:
      1. `max_reinject_per_vial = 1` (prevents infinite reinjection loops)
      2. `consecutive_missed_limit = 2` (2 consecutive missed vials => clogged syringe -> RED PAUSE!)
    """

    max_reinject_per_vial: int = 1
    consecutive_missed_limit: int = 2
    vial_reinject_counts: Dict[str, int] = field(default_factory=dict)
    consecutive_missed_vials: int = 0

    def evaluate(self, diag: CausalQcDiagnosis) -> CausalQcDiagnosis:
        if diag.fault != FaultCategory.MISSED_INJECTION_EMPTY_VIAL:
            if diag.fault in (FaultCategory.NORMAL, FaultCategory.BLANK_CARRYOVER_CHECK):
                self.consecutive_missed_vials = 0
            return diag

        self.consecutive_missed_vials += 1
        if self.consecutive_missed_vials >= self.consecutive_missed_limit:
            return CausalQcDiagnosis(
                run_name=diag.run_name,
                vial_position=diag.vial_position,
                fault=FaultCategory.MISSED_INJECTION_EMPTY_VIAL,
                action=QueueAction.PAUSE_QUEUE_IMMEDIATELY,
                reason=(
                    f"Circuit breaker tripped: {self.consecutive_missed_vials} consecutive vials "
                    f"showed missed injection (likely autosampler syringe/loop clog, NOT empty vial)."
                ),
            )

        prior = self.vial_reinject_counts.get(diag.vial_position, 0)
        if prior >= self.max_reinject_per_vial:
            return CausalQcDiagnosis(
                run_name=diag.run_name,
                vial_position=diag.vial_position,
                fault=FaultCategory.MISSED_INJECTION_EMPTY_VIAL,
                action=QueueAction.WARN_TREND_OR_SAMPLE_PREP,
                reason=f"Vial {diag.vial_position} already re-injected {prior} time(s); skipping further re-queue.",
            )

        self.vial_reinject_counts[diag.vial_position] = prior + 1
        return diag


def diagnose_run_causal_qc(
    run_name: str,
    vial_position: str,
    is_blank_sample: bool,
    n_proteins_1pct: int,
    baseline_expected_proteins: int,
    pre_grad_bg_tic: float,
    rolling_ref_pre_grad_bg_tic: float,
    grad_tic_mean: float,
    rolling_ref_grad_tic_mean: float,
    pct_ms1_at_max_iit: float,
    peg_comb_score: float,
    missed_cleavage_ratio: float = 0.12,
    fwhm_inflation_ratio: float = 1.0,
    prev_run_top_intensity_ratio: float = 0.0,
    circuit_breaker: SafetyCircuitBreaker | None = None,
) -> CausalQcDiagnosis:
    """Deterministic FAIMS-compatible 4-way physical causal fault tree."""
    if is_blank_sample:
        carry_pct = 100.0 * prev_run_top_intensity_ratio
        diag = CausalQcDiagnosis(
            run_name=run_name,
            vial_position=vial_position,
            fault=FaultCategory.BLANK_CARRYOVER_CHECK,
            action=QueueAction.CONTINUE if carry_pct < 3.0 else QueueAction.WARN_TREND_OR_SAMPLE_PREP,
            reason=f"Blank run verified via <80-anchor short-circuit; estimated carry-over = {carry_pct:.2f}%.",
            carryover_pct=carry_pct,
        )
        return circuit_breaker.evaluate(diag) if circuit_breaker else diag

    prot_ratio = n_proteins_1pct / max(1, baseline_expected_proteins)
    bg_ratio = pre_grad_bg_tic / max(1.0, rolling_ref_pre_grad_bg_tic)
    tic_ratio = grad_tic_mean / max(1.0, rolling_ref_grad_tic_mean)

    # 1. PEG / detergent contamination (high TIC, suppressed IIT, strong 44.026 Da comb, protein drop)
    if peg_comb_score >= 0.18 and prot_ratio < 0.65 and tic_ratio > 1.2:
        diag = CausalQcDiagnosis(
            run_name=run_name,
            vial_position=vial_position,
            fault=FaultCategory.PEG_DETERGENT_CONTAMINATION,
            action=QueueAction.PAUSE_QUEUE_IMMEDIATELY,
            reason=f"Polymer/PEG series detected (score={peg_comb_score:.2f}, TIC={tic_ratio:.2f}x, IDs={prot_ratio:.0%}).",
        )
    # 2. Clogged emitter / spray lost (FAIMS-safe: pre-gradient solvent baseline vanishes + MaxIIT saturation)
    elif prot_ratio < 0.30 and (bg_ratio < 0.25 or pct_ms1_at_max_iit >= 0.80):
        diag = CausalQcDiagnosis(
            run_name=run_name,
            vial_position=vial_position,
            fault=FaultCategory.CLOGGED_EMITTER_SPRAY_LOST,
            action=QueueAction.PAUSE_QUEUE_IMMEDIATELY,
            reason=(
                f"Electrospray failure: IDs={prot_ratio:.0%}, 0-0.8 min solvent baseline={bg_ratio:.0%}, "
                f"MaxIIT saturation={pct_ms1_at_max_iit:.0%}."
            ),
        )
    # 3. Empty vial / missed injection (0-0.8 min solvent baseline healthy, peptide hump missing!)
    elif prot_ratio < 0.30 and bg_ratio >= 0.50 and pct_ms1_at_max_iit < 0.70:
        diag = CausalQcDiagnosis(
            run_name=run_name,
            vial_position=vial_position,
            fault=FaultCategory.MISSED_INJECTION_EMPTY_VIAL,
            action=QueueAction.NOTIFY_AND_REQUEUE_ONCE,
            reason=(
                f"Single-vial missed injection: IDs={prot_ratio:.0%} while 0-0.8 min solvent baseline "
                f"remained stable ({bg_ratio:.0%}). Keep queue running."
            ),
        )
    # 4a. Sample prep digestion failure
    elif missed_cleavage_ratio > 0.25:
        diag = CausalQcDiagnosis(
            run_name=run_name,
            vial_position=vial_position,
            fault=FaultCategory.SAMPLE_PREP_DIGESTION_ANOMALY,
            action=QueueAction.WARN_TREND_OR_SAMPLE_PREP,
            reason=f"Sample digestion anomaly: missed cleavage ratio = {missed_cleavage_ratio:.1%} (>25%).",
        )
    # 4b. Analytical column aging
    elif fwhm_inflation_ratio >= 1.50:
        diag = CausalQcDiagnosis(
            run_name=run_name,
            vial_position=vial_position,
            fault=FaultCategory.COLUMN_AGING_DRIFT,
            action=QueueAction.WARN_TREND_OR_SAMPLE_PREP,
            reason=f"Chromatographic peak broadening: FWHM inflated {fwhm_inflation_ratio:.2f}x baseline.",
        )
    else:
        diag = CausalQcDiagnosis(
            run_name=run_name,
            vial_position=vial_position,
            fault=FaultCategory.NORMAL,
            action=QueueAction.CONTINUE,
            reason=f"Healthy acquisition ({n_proteins_1pct} proteins, solvent baseline {bg_ratio:.0%}).",
        )

    return circuit_breaker.evaluate(diag) if circuit_breaker else diag
