"""Validation engine — deterministic named predicates over a candidate answer.

These checks make a lesson change *reasoning* (whether a conclusion is acceptable),
generalized across all four goal types. No LLM calls; pure graph/structure logic.
"""
from __future__ import annotations

import json
import logging

from ..schemas import (
    CHECK_CHAIN_GROUNDED,
    CHECK_CLOSURE_COMPLETE,
    CHECK_DECISION_CURRENT,
    CHECK_NO_CONTRADICTION,
    CHECK_NOT_STATUS_LABEL_ONLY,
    CHECK_SINGLE_OWNER,
    CHECK_TERMINAL_IS_EARLIEST,
)

log = logging.getLogger(__name__)

_KNOWN_CHECKS = {
    CHECK_TERMINAL_IS_EARLIEST,
    CHECK_CHAIN_GROUNDED,
    CHECK_NOT_STATUS_LABEL_ONLY,
    CHECK_SINGLE_OWNER,
    CHECK_CLOSURE_COMPLETE,
    CHECK_DECISION_CURRENT,
    CHECK_NO_CONTRADICTION,
}


class ValidationEngine:
    def __init__(self, retrieval, graph):
        self.retrieval = retrieval
        self.graph = graph

    def run(self, check: str, ctx: dict) -> bool:
        """Return True if the candidate answer PASSES the check."""
        terminal = ctx.get("terminal")
        if check == CHECK_TERMINAL_IS_EARLIEST:
            if terminal is None:
                return False
            return not self.retrieval.has_upstream_cause(terminal, ctx.get("follow_edges"))
        if check == CHECK_CHAIN_GROUNDED:
            return len(ctx.get("path", [])) > 1
        if check == CHECK_NOT_STATUS_LABEL_ONLY:
            ent = self.graph.get_entity(terminal) if terminal else None
            return bool(ent) and ent.get("type") != "ticket"
        if check == CHECK_SINGLE_OWNER:
            return len(ctx.get("owner_persons", [])) == 1
        if check == CHECK_CLOSURE_COMPLETE:
            return bool(ctx.get("closure_complete", False))
        if check == CHECK_DECISION_CURRENT:
            ent = self.graph.get_entity(terminal) if terminal else None
            if not ent:
                return False
            attrs = ent.get("attrs")
            attrs = json.loads(attrs) if isinstance(attrs, str) else (attrs or {})
            return bool(attrs.get("current", True))
        if check == CHECK_NO_CONTRADICTION:
            return not ctx.get("contradiction", False)
        # Unknown check: fail-open but log a warning so the issue is visible.
        log.warning("ValidationEngine: unknown check %r — failing open. "
                    "Check the lesson procedure for a malformed check name.", check)
        return True
