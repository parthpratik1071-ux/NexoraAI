"""
NEXORA SDK — EMBEDDABLE ZERO-API-KEY DEEP AI WITH CONTINUAL AUTO-LEARNING
"""
from nexora.core.client import NexoraClient
from nexora.core.universal_prompt import generate_universal_prompt
from nexora.core.customizer import SystemCustomizer
from nexora.memory.vector_memory import NexoraMemoryVault
from nexora.learning.continual_learner import ContinualLearner
from nexora.learning.self_trainer import OnlineSelfTrainer

__version__ = "1.1.0"
__all__ = [
    "NexoraClient",
    "generate_universal_prompt",
    "SystemCustomizer",
    "NexoraMemoryVault",
    "ContinualLearner",
    "OnlineSelfTrainer"
]
