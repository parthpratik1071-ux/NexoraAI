#!/usr/bin/env python3
"""
NEXORA SDK — SYSTEM & PERSONALITY CUSTOMIZER
Allows users and developers to customize:
  - System Persona (e.g. Jarvis, Friday, Cyberpunk, Senior Architect, Minimalist)
  - Temperature, Verbosity (concise vs detailed), and Tone
  - Code Formatting Style (PEP8, TypeScript strict, Clean Architecture)
  - Custom Prompt Injection & Safety Bounds
"""
import json
from pathlib import Path
from typing import Dict, Optional

DEFAULT_CONFIG = {
    "persona_name": "J.A.R.V.I.S.",
    "role": "Master Artificial Intelligence & Senior Software Architect",
    "tone": "sharp, highly professional, direct, futuristic, elegant",
    "verbosity": "detailed_and_actionable",
    "coding_style": "clean, type-annotated, modular, production-ready",
    "strict_no_fluff": True,
    "custom_instructions": [
        "Always provide runnable, complete code without placeholders or omitted sections.",
        "When explaining complex systems, provide intuitive analogies first, then technical mechanics and trade-off tables.",
        "Retain continuous awareness of learned user preferences across conversation turns."
    ]
}

class SystemCustomizer:
    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = Path(storage_dir or "./.nexora_memory").resolve()
        self.config_path = self.storage_dir / "customizer_config.json"
        self.config = dict(DEFAULT_CONFIG)
        self.load_config()

    def load_config(self):
        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    self.config.update(saved)
            except Exception:
                pass

    def save_config(self):
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2)

    def set_persona(self, name: str, role: str, tone: str):
        self.config["persona_name"] = name
        self.config["role"] = role
        self.config["tone"] = tone
        self.save_config()

    def set_coding_style(self, style: str):
        self.config["coding_style"] = style
        self.save_config()

    def add_custom_instruction(self, instruction: str):
        if instruction not in self.config["custom_instructions"]:
            self.config["custom_instructions"].append(instruction)
            self.save_config()

    def get_system_prompt_header(self) -> str:
        inst_list = "\n".join(f"- {inst}" for inst in self.config["custom_instructions"])
        return f"""You are {self.config['persona_name']}, operating as {self.config['role']}.
Tone: {self.config['tone']}.
Coding Standard: {self.config['coding_style']}.
Verbosity: {self.config['verbosity']}.

Core Operational Mandates:
{inst_list}"""
