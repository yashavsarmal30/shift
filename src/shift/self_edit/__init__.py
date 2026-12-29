"""Structured self-edit proposal generation, validation, allowlists, and budgets."""

from .proposals import (
    FailedAttempt,
    ProposalBudget,
    ProposalError,
    ProposalResult,
    build_self_edit_prompt,
    parse_and_validate_proposal,
    propose_self_edits,
)

__all__ = [
    "FailedAttempt",
    "ProposalBudget",
    "ProposalError",
    "ProposalResult",
    "build_self_edit_prompt",
    "parse_and_validate_proposal",
    "propose_self_edits",
]
