"""Investigation strategy — base procedures per class + goal-type assemblers.

The base procedure is ELORE's *innate* strategy for a class (the answer shape +
traversal), with NO validation checks (so the base stays humble). A learned lesson
refines it with checks + a reasoning rule + conditional directives.

A GoalAssembler builds the *candidate answer* for a goal_type, then the same
check/directive loop runs over it — so deeper/wider traversal is always a
CONSEQUENCE of a failed check, never the lesson's content.
"""
from __future__ import annotations

from ..platform.config import BASE_HOP, MAX_INVESTIGATION_STEPS
from ..schemas import (
    CHECK_TERMINAL_IS_EARLIEST,
    ConfidenceSignals,
    Procedure,
    RULE_EARLIEST_BLOCKING_CAUSE,
    RULE_MOST_AUTHORITATIVE,
    RULE_NONE,
    TraversalSpec,
)

# Innate strategy per question class (goal_type + traversal; no checks).
BASE_PROCEDURES: dict[str, Procedure] = {
    "release_delay": Procedure(goal_type="causal_root_cause",
                               traversal_spec=TraversalSpec(edge_types=["caused_by", "blocks"],
                                                            direction="backward", max_steps=MAX_INVESTIGATION_STEPS,
                                                            stop_condition="no_further_upstream"),
                               selection_rule=RULE_EARLIEST_BLOCKING_CAUSE),
    "incident": Procedure(goal_type="causal_root_cause",
                          traversal_spec=TraversalSpec(edge_types=["caused_by", "blocks"],
                                                       direction="backward", max_steps=MAX_INVESTIGATION_STEPS,
                                                       stop_condition="no_further_upstream"),
                          selection_rule=RULE_EARLIEST_BLOCKING_CAUSE),
    "ownership": Procedure(goal_type="entity_lookup",
                           traversal_spec=TraversalSpec(edge_types=["owns"], direction="forward",
                                                        max_steps=1, stop_condition="reached_owner"),
                           selection_rule=RULE_MOST_AUTHORITATIVE),
    "dependency_mapping": Procedure(goal_type="subgraph_enumeration",
                                    traversal_spec=TraversalSpec(edge_types=["depends_on"], direction="forward",
                                                                 max_steps=MAX_INVESTIGATION_STEPS,
                                                                 stop_condition="closure_complete"),
                                    selection_rule=RULE_NONE),
    "design_decision": Procedure(goal_type="rationale_retrieval",
                                 traversal_spec=TraversalSpec(edge_types=["caused_by"], direction="backward",
                                                              max_steps=1, stop_condition="reached_decision"),
                                 selection_rule=RULE_NONE),
    "project_blocker": Procedure(goal_type="causal_root_cause",
                                 traversal_spec=TraversalSpec(edge_types=["caused_by", "blocks"],
                                                              direction="backward", max_steps=MAX_INVESTIGATION_STEPS,
                                                              stop_condition="no_further_upstream"),
                                 selection_rule=RULE_EARLIEST_BLOCKING_CAUSE),
    "unknown": Procedure(goal_type="causal_root_cause"),
}


def base_procedure(qclass: str) -> Procedure:
    return BASE_PROCEDURES.get(qclass, BASE_PROCEDURES["unknown"]).model_copy(deep=True)


def decide_confidence(sig: ConfidenceSignals) -> str:
    """Deterministic 4-signal table (no probabilities). HIGH is EARNED by a
    validated procedure; the base stays humble (MEDIUM)."""
    if not sig.grounded:
        return "ABSTAIN"
    if not sig.no_contradiction:
        return "LOW"
    if sig.validation_attempted and not sig.validation_passed:
        return "LOW"
    if sig.validation_passed and sig.answer_complete and sig.no_contradiction:
        return "HIGH"
    return "MEDIUM"


class GoalAssembler:
    """Builds the candidate answer for a goal_type and runs the check loop."""

    def __init__(self, retrieval, graph, validator):
        self.r = retrieval
        self.graph = graph
        self.v = validator

    def assemble(self, goal_type, seeds, procedure: Procedure, text, base_evidence, have_proc):
        if goal_type == "entity_lookup":
            return self._lookup(seeds, procedure, have_proc)
        if goal_type == "subgraph_enumeration":
            return self._enumeration(seeds, procedure, have_proc)
        if goal_type == "rationale_retrieval":
            return self._rationale(seeds, procedure, have_proc)
        return self._causal(seeds, procedure, text, base_evidence, have_proc)

    # -- causal_root_cause ----------------------------------------------
    def _causal(self, seeds, procedure, text, base_evidence, have_proc):
        checks = procedure.validation_checks
        follow = list(dict.fromkeys(procedure.traversal_spec.edge_types +
                                    [e for d in procedure.investigation_directives for e in d.follow_edges]))
        inspect = list(dict.fromkeys([c for d in procedure.investigation_directives
                                      for c in d.inspect_evidence_categories]))
        best = None
        for seed in (seeds or []):
            c = self._causal_chain(seed, checks, inspect, follow, text, base_evidence, have_proc)
            # grounded chains win first, so a seed with no causal edge can't shadow a real chain
            key = (c["grounded"], c["answer_complete"], len(c["ordered_path"]))
            if best is None or key > (best["grounded"], best["answer_complete"], len(best["ordered_path"])):
                best = c
        if best is None:
            return _empty("causal_root_cause")
        return best

    def _causal_chain(self, seed, checks, inspect, follow, text, base_evidence, have_proc):
        path, visited, evidence, edges_t = [seed], {seed}, [], []
        fired, directives, behavior = [], [], []
        current, steps = seed, 0

        def hop():
            nonlocal current, steps
            for e in self.r.causal_edges(current, follow):
                if e["dst_id"] in visited:
                    continue
                path.append(e["dst_id"]); visited.add(e["dst_id"])
                edges_t.append({"id": e["id"], "source": e["src_id"], "target": e["dst_id"],
                                "rel_type": e["rel_type"], "evidence_chunk_id": e["evidence_chunk_id"]})
                if e["evidence_chunk_id"]:
                    ev = self.r.evidence_from_chunk(e["evidence_chunk_id"], "graph_edge")
                    if ev:
                        evidence.append(ev)
                current = e["dst_id"]; steps += 1
                return True
            return False

        for _ in range(BASE_HOP):
            if not hop():
                break
        conclusion_before = current

        stop_reason = "base_only"
        if have_proc and CHECK_TERMINAL_IS_EARLIEST in checks:
            stop_reason = "validated_earliest_cause"
            while steps < MAX_INVESTIGATION_STEPS:
                if not self.r.has_upstream_cause(current, follow):
                    break
                fired.append(CHECK_TERMINAL_IS_EARLIEST)
                prev = current
                if not hop():
                    stop_reason = "no_further_cause"; break
                directives.append("continue_traversal")
                behavior.append(f"continued past {prev} to {current} (rejected as symptom)")
                present = {e.source_type for e in base_evidence.values()} | {e.source_type for e in evidence}
                for cat in inspect:
                    if cat in present:
                        continue
                    ev = self.r.best_chunk_of_category(text, cat)
                    if ev:
                        evidence.append(ev); present.add(cat)
                        directives.append(f"inspect:{cat}")
                        behavior.append(f"inspected {cat} evidence category")
            else:
                stop_reason = "step_budget_reached"

        terminal_is_earliest = not self.r.has_upstream_cause(current, follow)
        contradiction = any(len(self.r.causal_edges(n, follow)) > 1 for n in path[:-1])
        ctx = {"terminal": current, "path": path, "follow_edges": follow}
        validated = bool(checks) and all(self.v.run(c, ctx) for c in checks)
        return {"goal_type": "causal_root_cause", "terminal": current, "ordered_path": path,
                "members": [], "edges": edges_t, "evidence": evidence, "grounded": len(path) > 1,
                "answer_complete": terminal_is_earliest, "no_contradiction": not contradiction,
                "validation_attempted": bool(checks), "validation_passed": validated,
                "checks_fired": list(dict.fromkeys(fired)), "directives_executed": directives,
                "behavior_changes": behavior, "conclusion_before": conclusion_before,
                "stop_reason": stop_reason}

    # -- entity_lookup ---------------------------------------------------
    def _lookup(self, seeds, procedure, have_proc):
        follow = procedure.traversal_spec.edge_types or ["owns"]
        edges_t, evidence, owner_persons, owners = [], [], [], []
        seed_used = None
        for seed in (seeds or []):
            outs = self.graph_outgoing(seed, follow)
            if not outs:
                continue
            seed_used = seed
            for e in outs:
                owners.append(e["dst_id"]); edges_t.append(
                    {"id": e["id"], "source": e["src_id"], "target": e["dst_id"],
                     "rel_type": e["rel_type"], "evidence_chunk_id": e["evidence_chunk_id"]})
                ent = self.graph.get_entity(e["dst_id"])
                if ent and ent.get("type") == "person":
                    owner_persons.append(e["dst_id"])
                if e["evidence_chunk_id"]:
                    ev = self.r.evidence_from_chunk(e["evidence_chunk_id"], "graph_edge")
                    if ev:
                        evidence.append(ev)
            break
        terminal = owner_persons[0] if owner_persons else (owners[0] if owners else None)
        path = [seed_used, terminal] if (seed_used and terminal) else ([seed_used] if seed_used else [])
        ctx = {"terminal": terminal, "path": path, "owner_persons": owner_persons}
        checks = procedure.validation_checks
        validated = bool(checks) and all(self.v.run(c, ctx) for c in checks)
        return {"goal_type": "entity_lookup", "terminal": terminal, "ordered_path": path,
                "members": owners, "edges": edges_t, "evidence": evidence, "grounded": bool(owners),
                "answer_complete": len(owner_persons) == 1, "no_contradiction": len(owner_persons) <= 1,
                "validation_attempted": bool(checks), "validation_passed": validated,
                "checks_fired": [], "directives_executed": [], "behavior_changes": [],
                "conclusion_before": terminal, "stop_reason": "reached_owner"}

    # -- subgraph_enumeration -------------------------------------------
    def _enumeration(self, seeds, procedure, have_proc):
        follow = procedure.traversal_spec.edge_types or ["depends_on"]
        max_steps = procedure.traversal_spec.max_steps
        visited, members, edges_t, evidence, frontier = set(seeds or []), [], [], [], list(seeds or [])
        depth, complete = 0, True
        while frontier and depth < max_steps:
            nxt = []
            for node in frontier:
                for e in self.graph_outgoing(node, follow):
                    edges_t.append({"id": e["id"], "source": e["src_id"], "target": e["dst_id"],
                                    "rel_type": e["rel_type"], "evidence_chunk_id": e["evidence_chunk_id"]})
                    if e["evidence_chunk_id"]:
                        ev = self.r.evidence_from_chunk(e["evidence_chunk_id"], "graph_edge")
                        if ev:
                            evidence.append(ev)
                    if e["dst_id"] not in visited:
                        visited.add(e["dst_id"]); members.append(e["dst_id"]); nxt.append(e["dst_id"])
            frontier = nxt; depth += 1
        if frontier:
            complete = False
        ctx = {"members": members, "closure_complete": complete}
        checks = procedure.validation_checks
        validated = bool(checks) and all(self.v.run(c, ctx) for c in checks)
        return {"goal_type": "subgraph_enumeration", "terminal": None, "ordered_path": list(seeds or []),
                "members": members, "edges": edges_t, "evidence": evidence, "grounded": bool(members),
                "answer_complete": complete, "no_contradiction": True,
                "validation_attempted": bool(checks), "validation_passed": validated,
                "checks_fired": [], "directives_executed": [], "behavior_changes": [],
                "conclusion_before": None, "stop_reason": "closure_complete" if complete else "budget"}

    # -- rationale_retrieval --------------------------------------------
    def _rationale(self, seeds, procedure, have_proc):
        terminal = None
        for seed in (seeds or []):
            ent = self.graph.get_entity(seed)
            if ent and ent.get("type") == "decision":
                terminal = seed; break
        if terminal is None and seeds:
            terminal = seeds[0]
        ctx = {"terminal": terminal, "path": [terminal] if terminal else []}
        checks = procedure.validation_checks
        validated = bool(checks) and all(self.v.run(c, ctx) for c in checks)
        ent = self.graph.get_entity(terminal) if terminal else None
        grounded = bool(ent) and ent.get("type") == "decision"
        return {"goal_type": "rationale_retrieval", "terminal": terminal,
                "ordered_path": [terminal] if terminal else [], "members": [], "edges": [],
                "evidence": [], "grounded": grounded, "answer_complete": grounded,
                "no_contradiction": True, "validation_attempted": bool(checks),
                "validation_passed": validated, "checks_fired": [], "directives_executed": [],
                "behavior_changes": [], "conclusion_before": terminal, "stop_reason": "reached_decision"}

    # helper (graph outgoing without causal default)
    def graph_outgoing(self, node, rel_types):
        return self.graph.outgoing(node, rel_types)


def _empty(goal_type):
    return {"goal_type": goal_type, "terminal": None, "ordered_path": [], "members": [], "edges": [],
            "evidence": [], "grounded": False, "answer_complete": False, "no_contradiction": True,
            "validation_attempted": False, "validation_passed": False, "checks_fired": [],
            "directives_executed": [], "behavior_changes": [], "conclusion_before": None,
            "stop_reason": "no_seed_entities"}
