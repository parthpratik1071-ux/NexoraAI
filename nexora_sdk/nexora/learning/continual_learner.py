#!/usr/bin/env python3
"""
NEXORA SDK — CONTINUAL ONLINE LEARNER & ADAPTATION MATRIX
Provides online reinforcement and heuristic weight shifts whenever a user:
  1. Corrects the model ("No, use TypeScript not JavaScript")
  2. Provides preference feedback ("Always structure code with Pydantic models")
  3. Gives positive feedback ("Great, remember this approach")
Adapts behavior dynamically without requiring full offline re-training.
"""
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

class ContinualLearner:
    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = Path(storage_dir or "./.nexora_memory").resolve()
        self.rules_path = self.storage_dir / "learned_rules.json"
        self.learned_rules: List[Dict] = []
        self.load_rules()

    def load_rules(self):
        if self.rules_path.exists():
            try:
                with open(self.rules_path, "r", encoding="utf-8") as f:
                    self.learned_rules = json.load(f)
            except Exception:
                self.learned_rules = []
        else:
            self.learned_rules = []

    def save_rules(self):
        with open(self.rules_path, "w", encoding="utf-8") as f:
            json.dump(self.learned_rules, f, indent=2)

    def extract_and_learn_rule(self, user_text: str) -> Optional[Dict]:
        """Detects if user is teaching a rule, providing correction or preference."""
        ut = user_text.strip()

        # Detection patterns
        correction_patterns = [
            (r"(?i)^(?:no|not that|wrong|incorrect)[,\s]+(?:use|prefer|do|make it)\s+(.+)$", "CORRECTION"),
            (r"(?i)\balways\s+(?:use|include|write|prefer)\s+(.+)$", "PREFERENCE_MANDATE"),
            (r"(?i)\bnever\s+(?:use|include|write)\s+(.+)$", "AVOIDANCE_MANDATE"),
            (r"(?i)\bfrom now on[,\s]+(.+)$", "GLOBAL_RULE"),
            (r"(?i)\bremember that in this project[,\s]+(.+)$", "PROJECT_INVARIANT")
        ]

        for pat, rule_type in correction_patterns:
            m = re.search(pat, ut)
            if m:
                instruction = m.group(1).strip()
                rule = {
                    "id": f"rule_{int(time.time() * 1000) % 1000000}",
                    "type": rule_type,
                    "raw_instruction": instruction,
                    "timestamp": time.time(),
                    "times_applied": 0
                }
                self.learned_rules.append(rule)
                self.save_rules()
                return rule

        return None

    def apply_learned_guidelines(self, query: str) -> str:
        """Injects relevant learned guidelines into prompt processing."""
        if not self.learned_rules:
            return ""

        active_guidelines = []
        for r in self.learned_rules:
            r["times_applied"] = r.get("times_applied", 0) + 1
            active_guidelines.append(f"[{r['type']}]: {r['raw_instruction']}")

        return "\n".join(active_guidelines)
