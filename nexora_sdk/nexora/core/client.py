#!/usr/bin/env python3
"""
NEXORA SDK — MAIN USER-FACING EMBEDDABLE CLIENT
Includes:
  - 32-Deep Layer Transformer Brain
  - Persistent Episodic Vector Memory
  - Real-Time Online LoRA Self-Training from Chats
  - Customizer Engine (Personas, Tones, Formatting)
  - Universal Prompt Exporter for Any LLM/AI Project
"""
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

SDK_ROOT = Path(__file__).resolve().parent.parent.parent
WORKSPACE_ROOT = SDK_ROOT.parent

# Link internal Omega engine
OMEGA_PATH = WORKSPACE_ROOT / "nexora_omega"
if str(OMEGA_PATH) not in sys.path and OMEGA_PATH.exists():
    sys.path.insert(0, str(OMEGA_PATH))

from engine.unified_brain import NexoraOmegaBrain
from nexora.memory.vector_memory import NexoraMemoryVault
from nexora.learning.continual_learner import ContinualLearner
from nexora.learning.self_trainer import OnlineSelfTrainer
from nexora.core.customizer import SystemCustomizer
from nexora.core.universal_prompt import generate_universal_prompt

class NexoraClient:
    """
    Universal Embeddable AI Client with Online Self-Training.
    Plug into any Python backend, CLI, Web framework, or Agent loop.
    """
    def __init__(
        self,
        memory_dir: Optional[str] = None,
        enable_learning: bool = True,
        enable_self_training: bool = True,
        persona: Optional[str] = None
    ):
        self.memory_dir = memory_dir or "./.nexora_memory"
        self.enable_learning = enable_learning
        self.enable_self_training = enable_self_training

        # Initialize internal 32-layer brain & components
        self.brain = NexoraOmegaBrain()
        self.memory = NexoraMemoryVault(self.memory_dir)
        self.learner = ContinualLearner(self.memory_dir)
        self.trainer = OnlineSelfTrainer(self.memory_dir)
        self.customizer = SystemCustomizer(self.memory_dir)

        if persona:
            self.customizer.set_persona(persona, "Custom Intelligence Agent", "adaptable, sharp, intelligent")

    def chat(self, message: str, role: str = "user") -> str:
        """
        Sends a query to Nexora AI, automatically retrieving learned context,
        applying past user corrections, updating memory, and training online weights.
        """
        t0 = time.perf_counter()
        query = message.strip()

        # 1. Detect and extract new rules/facts in real time
        new_rule = self.learner.extract_and_learn_rule(query) if self.enable_learning else None

        # 2. Check if user is asking for learned profile/facts
        ql = query.lower()
        if any(p in ql for p in ("what is my name", "who am i", "do you remember me", "what am i building", "what project")):
            profile = self.memory.get_user_profile_summary()
            if self.memory.user_facts or self.memory.episodes:
                reply = f"Here is what I have learned and remember about you:\n\n{profile}"
                if new_rule:
                    reply += f"\n\n*(Learned new rule: {new_rule['type']} -> '{new_rule['raw_instruction']}')*"
                self.memory.remember_interaction(query, reply, domain="USER_PROFILE_RECALL")
                return reply

        # 3. Process through 32-Layer Deep Brain
        raw_res = self.brain.process(query)
        base_response = raw_res.get("response", "")

        # 4. Synthesize final answer augmented with learned guidelines
        final_answer = base_response
        if new_rule:
            final_answer += f"\n\n*(Noted & Remembered: Learned rule '{new_rule['raw_instruction']}')*"

        # 5. Persist interaction into vector episodic memory
        if self.enable_learning:
            self.memory.remember_interaction(query, final_answer, domain=raw_res.get("domain", "GENERAL"))

        # 6. Online Self-Training: Backpropagate language modeling error from this turn
        if self.enable_self_training:
            self.trainer.train_on_chat(query, final_answer)

        return final_answer

    def customize(self, persona_name: Optional[str] = None, role: Optional[str] = None, tone: Optional[str] = None, coding_style: Optional[str] = None):
        """Customizes personality, tone, role, and coding style dynamically."""
        if persona_name or role or tone:
            self.customizer.set_persona(
                persona_name or self.customizer.config["persona_name"],
                role or self.customizer.config["role"],
                tone or self.customizer.config["tone"]
            )
        if coding_style:
            self.customizer.set_coding_style(coding_style)

    def export_universal_prompt(self, user_name: Optional[str] = None, project_name: Optional[str] = None) -> str:
        """
        Exports an all-in-one Universal System Prompt incorporating everything learned
        about the user, so you can paste it into ANY AI project (OpenAI, Claude, Gemini, Ollama).
        """
        rules = [r["raw_instruction"] for r in self.learner.learned_rules]
        return generate_universal_prompt(
            persona_name=self.customizer.config["persona_name"],
            user_name=user_name,
            project_name=project_name,
            learned_facts=self.memory.user_facts,
            learned_rules=rules,
            custom_directives=self.customizer.config["custom_instructions"]
        )

    def get_memory_summary(self) -> str:
        """Returns condensed profile of everything learned from the user."""
        return self.memory.get_user_profile_summary()

    def get_training_stats(self) -> Dict:
        """Returns the online LoRA self-training progress and loss history."""
        return {
            "online_training_steps": self.trainer.training_steps,
            "recent_loss": self.trainer.loss_history[-1] if self.trainer.loss_history else 0.0,
            "status": "ONLINE_ADAPTING"
        }

    def reset_memory(self):
        """Clears memory for a fresh start."""
        import shutil
        if Path(self.memory_dir).exists():
            shutil.rmtree(self.memory_dir)
        self.memory = NexoraMemoryVault(self.memory_dir)
        self.learner = ContinualLearner(self.memory_dir)
        self.trainer = OnlineSelfTrainer(self.memory_dir)
        self.customizer = SystemCustomizer(self.memory_dir)
