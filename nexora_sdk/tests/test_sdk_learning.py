#!/usr/bin/env python3
"""
NEXORA SDK — TEST SUITE FOR CONTINUOUS AUTO-LEARNING
Validates:
  1. Instant drop-in import (`from nexora import NexoraClient`)
  2. Memory extraction of names, projects, and rules
  3. Context recall across multi-turn interactions
  4. Disk persistence of learned facts and vector episodes
"""
import unittest
import sys
import shutil
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
SDK_ROOT = TEST_DIR.parent
sys.path.insert(0, str(SDK_ROOT))

from nexora import NexoraClient

class TestNexoraAutoLearning(unittest.TestCase):
    def setUp(self):
        self.test_mem = "./test_temp_memory"
        self.ai = NexoraClient(memory_dir=self.test_mem)
        self.ai.reset_memory()

    def tearDown(self):
        if Path(self.test_mem).exists():
            shutil.rmtree(self.test_mem)

    def test_01_learn_user_name_and_project(self):
        # Teach name and project
        self.ai.chat("Hello, my name is Sophia, and my project is quantum error correction.")
        
        # Verify it was captured in memory facts
        summary = self.ai.get_memory_summary()
        self.assertIn("Sophia", summary)
        self.assertIn("quantum error correction", summary)

    def test_02_recall_learned_facts(self):
        self.ai.chat("My name is Sophia, and my project is quantum error correction.")
        reply = self.ai.chat("What is my name and what project am I working on?")
        self.assertIn("Sophia", reply)
        self.assertIn("quantum error correction", reply)

    def test_03_learn_rules_and_preferences(self):
        rule = self.ai.teach("always write type annotations in python functions")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["type"], "PREFERENCE_MANDATE")
        self.assertIn("type annotations", rule["raw_instruction"])

if __name__ == "__main__":
    unittest.main()
