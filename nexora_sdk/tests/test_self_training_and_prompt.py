#!/usr/bin/env python3
"""
NEXORA SDK — TEST SUITE FOR ONLINE SELF-TRAINING, CUSTOMIZATION & UNIVERSAL PROMPT
"""
import unittest
import sys
import shutil
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
SDK_ROOT = TEST_DIR.parent
sys.path.insert(0, str(SDK_ROOT))

from nexora import NexoraClient, generate_universal_prompt

class TestSelfTrainingAndPrompt(unittest.TestCase):
    def setUp(self):
        self.mem_dir = "./test_prompt_memory"
        self.ai = NexoraClient(memory_dir=self.mem_dir)
        self.ai.reset_memory()

    def tearDown(self):
        if Path(self.mem_dir).exists():
            shutil.rmtree(self.mem_dir)

    def test_01_online_self_training_weights(self):
        initial_steps = self.ai.trainer.training_steps
        self.ai.chat("Explain gradient descent step-by-step")
        self.assertEqual(self.ai.trainer.training_steps, initial_steps + 1)
        self.assertGreater(len(self.ai.trainer.loss_history), 0)

    def test_02_customization_and_persona(self):
        self.ai.customize(persona_name="F.R.I.D.A.Y.", role="Tactical HUD", tone="fast, military-sharp")
        self.assertEqual(self.ai.customizer.config["persona_name"], "F.R.I.D.A.Y.")
        self.assertEqual(self.ai.customizer.config["role"], "Tactical HUD")

    def test_03_universal_prompt_export(self):
        self.ai.chat("My name is Pratik and my project is Nexora Universe.")
        self.ai.chat("Always use FastAPI and SQLite.")
        prompt = self.ai.export_universal_prompt(user_name="Pratik", project_name="Nexora Universe")
        self.assertIn("UNIVERSAL SYSTEM DIRECTIVE", prompt)
        self.assertIn("Pratik", prompt)
        self.assertIn("Nexora Universe", prompt)

if __name__ == "__main__":
    unittest.main()
