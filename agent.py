"""
reflective_agent/agent.py — Reflective / self-critique pattern.

Domain: Bank reconciliation — matching bank statement lines to GL entries.

The agent produces a PROPOSAL (a candidate match), then runs a separate
CRITIQUE pass that checks the proposal against matching rules BEFORE
it's surfaced as a result. If the critique finds a problem, the agent
either revises the proposal or downgrades its confidence — it does not
silently discard the critique.

This is the defining trait of the reflective pattern: a second, distinct
reasoning pass over the agent's own output, structurally separate from
the pass that produced it. Contrast with ReAct, where each step reacts
to new external information — here, the second pass interrogates the
agent's own first conclusion with no new external information at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

AMOUNT_TOLERANCE = 0.01
DATE_WINDOW_DAYS = 3


@dataclass
class MatchProposal:
    bank_line_id: str
    gl_entry_id: Optional[str]
    confidence: float
    match_basis: str


@dataclass
class Critique:
    issues: list[str] = field(default_factory=list)
    passed: bool = True


@dataclass
class ReconciliationResult:
    bank_line_id: str
    final_match_id: Optional[str]
    final_confidence: float
    status: str  # "MATCHED" | "REVISED_MATCH" | "NO_MATCH" | "NEEDS_REVIEW"
    proposal: MatchProposal
    critique: Critique


class BankReconciliationAgent:
    """
    Reflective agent: PROPOSE a match, then CRITIQUE it before finalizing.

    The critique pass is intentionally a SEPARATE method with its own
    independent checks — it does not just re-run the same logic that
    produced the proposal. It checks things the proposal step doesn't:
    duplicate matches against other bank lines, date window violations,
    and whether amount tolerance was stretched too far.
    """

    def __init__(self, gl_entries: Optional[list[dict]] = None) -> None:
        self.gl_entries = gl_entries if gl_entries is not None else self._default_gl_entries()
        self._already_matched: set[str] = set()  # tracks GL entries claimed by prior calls

    def run(self, bank_line: dict) -> ReconciliationResult:
        proposal = self._propose(bank_line)
        critique = self._critique(bank_line, proposal)

        if critique.passed:
            if proposal.gl_entry_id:
                self._already_matched.add(proposal.gl_entry_id)
            return ReconciliationResult(
                bank_line_id=bank_line["bank_line_id"],
                final_match_id=proposal.gl_entry_id,
                final_confidence=proposal.confidence,
                status="MATCHED" if proposal.gl_entry_id else "NO_MATCH",
                proposal=proposal,
                critique=critique,
            )

        # No candidate was ever found — nothing to revise, this is a clean
        # "no match" outcome rather than a failed-after-revision outcome.
        if proposal.gl_entry_id is None:
            return ReconciliationResult(
                bank_line_id=bank_line["bank_line_id"],
                final_match_id=None,
                final_confidence=0.0,
                status="NO_MATCH",
                proposal=proposal,
                critique=critique,
            )

        # A candidate was found but the critique rejected it — attempt one
        # revision pass with the critique's findings.
        revised = self._revise(bank_line, proposal, critique)
        revised_critique = self._critique(bank_line, revised)

        if revised_critique.passed and revised.gl_entry_id:
            self._already_matched.add(revised.gl_entry_id)
            return ReconciliationResult(
                bank_line_id=bank_line["bank_line_id"],
                final_match_id=revised.gl_entry_id,
                final_confidence=revised.confidence,
                status="REVISED_MATCH",
                proposal=revised,
                critique=revised_critique,
            )

        # Still failing after one revision attempt — do not guess further, escalate.
        return ReconciliationResult(
            bank_line_id=bank_line["bank_line_id"],
            final_match_id=None,
            final_confidence=0.0,
            status="NEEDS_REVIEW",
            proposal=revised,
            critique=revised_critique,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # PROPOSE — first pass, find the best candidate match
    # ─────────────────────────────────────────────────────────────────────────

    def _propose(self, bank_line: dict) -> MatchProposal:
        bank_amount = bank_line["amount"]
        bank_date = bank_line["date"]

        best_match = None
        best_score = 0.0
        best_basis = ""

        for gl in self.gl_entries:
            if gl["gl_entry_id"] in self._already_matched:
                continue  # already claimed by a different bank line this run

            amount_diff = abs(gl["amount"] - bank_amount)
            date_diff = abs(self._days_between(gl["date"], bank_date))

            if amount_diff <= AMOUNT_TOLERANCE and date_diff <= DATE_WINDOW_DAYS:
                score = 1.0 - (date_diff / (DATE_WINDOW_DAYS + 1)) * 0.3
                basis = "exact_amount_within_date_window"
            elif amount_diff <= AMOUNT_TOLERANCE * 100:  # within $1, looser tolerance
                score = 0.6 - (date_diff / 10.0)
                basis = "approximate_amount_match"
            else:
                continue

            if score > best_score:
                best_score = score
                best_match = gl
                best_basis = basis

        if best_match is None:
            return MatchProposal(
                bank_line_id=bank_line["bank_line_id"],
                gl_entry_id=None,
                confidence=0.0,
                match_basis="no_candidate_found",
            )

        return MatchProposal(
            bank_line_id=bank_line["bank_line_id"],
            gl_entry_id=best_match["gl_entry_id"],
            confidence=round(best_score, 2),
            match_basis=best_basis,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # CRITIQUE — second, independent pass checking the proposal
    # ─────────────────────────────────────────────────────────────────────────

    def _critique(self, bank_line: dict, proposal: MatchProposal) -> Critique:
        issues: list[str] = []

        if proposal.gl_entry_id is None:
            return Critique(issues=["No candidate match found."], passed=False)

        if proposal.gl_entry_id in self._already_matched:
            issues.append(
                f"GL entry {proposal.gl_entry_id} was already matched to a different "
                f"bank line in this batch — possible duplicate claim."
            )

        gl = next((g for g in self.gl_entries if g["gl_entry_id"] == proposal.gl_entry_id), None)
        if gl:
            amount_diff = abs(gl["amount"] - bank_line["amount"])
            if amount_diff > AMOUNT_TOLERANCE and proposal.match_basis == "approximate_amount_match":
                issues.append(
                    f"Match used approximate amount tolerance (diff=${amount_diff:.2f}) — "
                    f"confidence may be overstated for an exact-match claim."
                )

            date_diff = abs(self._days_between(gl["date"], bank_line["date"]))
            if date_diff > DATE_WINDOW_DAYS:
                issues.append(
                    f"Date difference ({date_diff} days) exceeds the {DATE_WINDOW_DAYS}-day window."
                )

        if proposal.confidence < 0.5:
            issues.append(f"Confidence {proposal.confidence} is below the 0.5 acceptance threshold.")

        return Critique(issues=issues, passed=len(issues) == 0)

    # ─────────────────────────────────────────────────────────────────────────
    # REVISE — one attempt to fix the proposal given critique findings
    # ─────────────────────────────────────────────────────────────────────────

    def _revise(self, bank_line: dict, proposal: MatchProposal, critique: Critique) -> MatchProposal:
        """
        If the critique flagged a duplicate claim, exclude that GL entry and
        re-propose from the remaining candidates. Other critique failures
        (low confidence, date window) are not auto-revisable — they require
        a human, so the original proposal is returned unchanged for those.
        """
        duplicate_issue = any("already matched" in i for i in critique.issues)
        if duplicate_issue and proposal.gl_entry_id:
            excluded = {proposal.gl_entry_id} | self._already_matched
            original_matched = self._already_matched
            self._already_matched = excluded
            try:
                revised = self._propose(bank_line)
            finally:
                self._already_matched = original_matched
            return revised

        return proposal

    @staticmethod
    def _days_between(date1: str, date2: str) -> int:
        from datetime import date as _date
        d1 = _date.fromisoformat(date1)
        d2 = _date.fromisoformat(date2)
        return (d1 - d2).days

    @staticmethod
    def _default_gl_entries() -> list[dict]:
        return [
            {"gl_entry_id": "GL-001", "amount": 4500.00, "date": "2024-12-03"},
            {"gl_entry_id": "GL-002", "amount": 4500.00, "date": "2024-12-04"},  # near-duplicate amount
            {"gl_entry_id": "GL-003", "amount": 1250.50, "date": "2024-12-10"},
            {"gl_entry_id": "GL-004", "amount": 980.00, "date": "2024-12-15"},
        ]
