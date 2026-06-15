"""ELORE — Expert-Learning Organizational Reasoning Engine.

A single-process engine that investigates a hybrid knowledge base and learns
from expert corrections by distilling reusable, class-keyed investigation
procedures (Lessons) that are injected advisorily into future investigations.

Package layout follows an MVC separation:
    elore.models       -> data structures (Pydantic) + persistence (SQLite)
    elore.services     -> business logic (the reasoning/learning engine)
    elore.controllers  -> use-case orchestration (the application layer)
    elore.views        -> delivery (thin FastAPI HTTP layer)
"""

__version__ = "1.0.0"
