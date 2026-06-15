"""Headless end-to-end demo + safety net. Usage: python scripts/run_demo.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from elore.controllers import ELOREApp
from elore.platform.database import Database
from elore.seed import seed_database


def pct(x): return f"{x * 100:.0f}%"


def main() -> None:
    db = Database(":memory:")
    db.init_schema()
    print(f"\n=== ELORE seeded: {seed_database(db)} ===")
    app = ELOREApp(db)

    print("\n=== SELF-IMPROVING CYCLE — 'Why was release 2.3 delayed?' ===")
    out = app.full_learning_cycle("q_rel23")
    r = out["report"]
    print(f"V1  : coverage={pct(r['v1']['coverage'])}  root_cause={r['v1']['root_cause']}  (symptom, MEDIUM)")
    print(f"V2  : coverage={pct(r['v2']['coverage'])}  root_cause={r['v2']['root_cause']}  (validated, HIGH)")
    print(f"ABL : coverage={pct(r['v2_ablation']['coverage'])}  root_cause={r['v2_ablation']['root_cause']}"
          f"  (V2 without the lesson)")
    print(f"Δ(V2-V1)={pct(r['deltas']['coverage'])} cov / +{r['deltas']['root_cause']} rc   "
          f"Ablation Δ={pct(r['ablation_delta']['coverage'])} cov  gap-closure={pct(r['gap_closure'])}")

    proc = out["lesson_procedure"]
    print(f"\nLESSON (generalized procedure, entity-free={out['lesson_entity_free']}):")
    print(f"  goal_type      : {proc['goal_type']}")
    print(f"  validation_checks: {proc['validation_checks']}")
    print(f"  reasoning_rule : {proc['selection_rule']}")

    print("\nATTRIBUTION CHAIN (each link cites events):")
    for ln in out["attribution_chain"]["links"]:
        print(f"  {ln['step']}. {ln['link_type']}: {ln['payload']}")
    print(f"  => helpful={out['attribution_chain']['helpful']} "
          f"lesson_necessary={out['attribution_chain']['lesson_necessary']}")

    print("\n=== GENERALIZATION PROBE — 'Why was release 3.1 delayed?' (held-out) ===")
    ho = app.run_heldout_probe("q_rel31")
    print(f"lessons_applied={ho['lessons_applied']}  concluded={ho['terminal_entity_id']}  "
          f"true={ho['true_root_cause']}  found_real_cause={ho['found_real_cause']}  "
          f"tier={ho['confidence_tier']}  conclusion_changed={ho['conclusion_changed_vs_ablation']}")

    print("\n=== GOAL-TYPE COVERAGE (generalized procedure across classes) ===")
    for qid in ("q_inc101", "q_own_ranking", "q_dep_checkout", "q_dec_backoff", "q_proj_atlas"):
        s = app.investigate(qid, run_kind="v1", apply_lessons=False)
        ans = s.root_cause.terminal_entity_id or f"{{{', '.join(s.root_cause.members)}}}"
        print(f"  {qid:8} goal={s.goal_type:22} tier={s.confidence_tier:7} answer={ans}")
    db.close()


if __name__ == "__main__":
    main()
