"""Engine container — wires the capabilities over one DB, embedder, and LLM.

This is where the architecture's modules compose:
    memory (semantic/graph/episodic/procedural) -> retrieval -> reasoning
    -> learning -> evaluation
"""
from __future__ import annotations

from .evaluation import Evaluator
from .learning import GapAnalyzer, ProcedureDistiller
from .memory.episodic import EpisodicMemory
from .memory.graph import GraphStore
from .memory.procedural import ProceduralMemory
from .memory.semantic import SemanticMemory
from .platform.database import Database
from .platform.embedding import Embedder, default_embedder
from .platform.llm import BaseLLM, get_llm
from .reasoning import Reasoner
from .retrieval import Retrieval


class Engine:
    def __init__(self, db: Database, llm: BaseLLM | None = None, embedder: Embedder | None = None):
        self.db = db
        self.embedder = embedder or default_embedder()
        self.llm = llm or get_llm()
        # memories
        self.semantic = SemanticMemory(db, self.embedder)
        self.graph = GraphStore(db)
        self.episodic = EpisodicMemory(db)
        self.procedural = ProceduralMemory(db, self.embedder)
        # capabilities
        self.retrieval = Retrieval(self.semantic, self.graph, self.embedder)
        self.reasoner = Reasoner(db, self.retrieval, self.procedural, self.episodic, self.graph, self.llm)
        self.gap_analyzer = GapAnalyzer(db, self.episodic, self.llm)
        self.distiller = ProcedureDistiller(db, self.episodic, self.procedural, self.graph,
                                            self.embedder, self.llm)
        self.evaluator = Evaluator(db, self.episodic, self.procedural, self.llm)
