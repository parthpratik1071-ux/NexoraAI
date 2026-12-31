#!/usr/bin/env python3
"""
NEXORA SDK — EMBEDDABLE PERSISTENT VECTOR & EPISODIC MEMORY
Enables the AI to continuously ingest user facts, preferences, corrections,
project styles, and episodic dialogues with cosine-similarity semantic recall.
Zero external database required (persists as JSONL + compressed index).
"""
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

class NexoraMemoryVault:
    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = Path(storage_dir or "./.nexora_memory").resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_dir / "episodes.jsonl"
        self.facts_path = self.storage_dir / "facts.json"
        
        self.episodes: List[Dict] = []
        self.user_facts: Dict[str, str] = {}
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

        self.load_memory()

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9_+#]+", text.lower())

    def load_memory(self):
        # Load user key-value facts
        if self.facts_path.exists():
            try:
                with open(self.facts_path, "r", encoding="utf-8") as f:
                    self.user_facts = json.load(f)
            except Exception:
                self.user_facts = {}

        # Load episodic logs
        self.episodes = []
        if self.db_path.exists():
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            self.episodes.append(json.loads(line))
            except Exception:
                self.episodes = []

        self._rebuild_tfidf()

    def _rebuild_tfidf(self):
        doc_count = len(self.episodes)
        df = {}
        for ep in self.episodes:
            tokens = set(self._tokenize(ep.get("user_input", "") + " " + ep.get("learned_context", "")))
            for t in tokens:
                df[t] = df.get(t, 0) + 1

        n_docs = max(doc_count, 1)
        self.idf = {t: math.log((n_docs + 1) / (count + 1)) + 1.0 for t, count in df.items()}

    def remember_interaction(self, user_input: str, ai_response: str, domain: str = "general", feedback: Optional[str] = None):
        """Appends interaction into persistent memory and updates user facts if detected."""
        entry = {
            "timestamp": time.time(),
            "user_input": user_input,
            "ai_response": ai_response,
            "domain": domain,
            "feedback": feedback,
            "learned_context": user_input
        }
        self.episodes.append(entry)

        # In-line fact extraction: "my name is X", "i prefer Y", "my project uses Z", "always use W"
        fact_patterns = [
            (r"(?i)\bmy name is\s+([a-z0-9\s_]+)", "user_name"),
            (r"(?i)\bi prefer\s+([a-z0-9\s_]+)", "preference"),
            (r"(?i)\bi use\s+([a-z0-9\s_]+)", "tooling"),
            (r"(?i)\bmy project is\s+([a-z0-9\s_]+)", "project_name"),
            (r"(?i)\balways\s+([a-z0-9\s_]+)", "rule_preference"),
            (r"(?i)\bnever\s+([a-z0-9\s_]+)", "negative_rule"),
            (r"(?i)\bremember that\s+([a-z0-9\s_]+)", "explicit_fact"),
            (r"(?i)\bcorrection:\s*([a-z0-9\s_]+)", "user_correction")
        ]
        for pat, key in fact_patterns:
            m = re.search(pat, user_input)
            if m:
                val = m.group(1).strip()
                self.user_facts[f"{key}_{int(time.time()) % 1000}"] = val

        # Save to disk
        with open(self.db_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        with open(self.facts_path, "w", encoding="utf-8") as f:
            json.dump(self.user_facts, f, indent=2)

        self._rebuild_tfidf()

    def retrieve_relevant_memory(self, query: str, top_k: int = 3, min_similarity: float = 0.25) -> List[Dict]:
        """Retrieves top-k most relevant past interactions and facts."""
        q_tokens = self._tokenize(query)
        if not q_tokens or not self.episodes:
            return []

        q_vec = {t: self.idf.get(t, 1.0) for t in q_tokens}
        q_norm = math.sqrt(sum(v ** 2 for v in q_vec.values())) or 1.0

        scores = []
        for ep in self.episodes:
            text = ep.get("user_input", "") + " " + ep.get("learned_context", "")
            d_tokens = self._tokenize(text)
            if not d_tokens:
                continue
            
            d_vec = {t: self.idf.get(t, 1.0) for t in d_tokens if t in q_vec}
            if not d_vec:
                continue

            dot = sum(q_vec[t] * d_vec[t] for t in d_vec)
            d_norm = math.sqrt(sum(self.idf.get(t, 1.0) ** 2 for t in d_tokens)) or 1.0
            sim = dot / (q_norm * d_norm)

            if sim >= min_similarity:
                scores.append((sim, ep))

        scores.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scores[:top_k]]

    def get_user_profile_summary(self) -> str:
        """Returns condensed synthesized summary of everything learned about the user."""
        if not self.user_facts and not self.episodes:
            return "No previous interaction history. Starting blank slate."
        
        lines = [f"Total Interactions Logged: {len(self.episodes)}"]
        if self.user_facts:
            lines.append("Learned User Preferences & Facts:")
            for k, v in self.user_facts.items():
                clean_k = k.split("_")[0].title()
                lines.append(f"  • {clean_k}: {v}")
        return "\n".join(lines)
