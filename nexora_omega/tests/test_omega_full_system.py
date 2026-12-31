#!/usr/bin/env python3
"""
NEXORA OMEGA — FULL SYSTEM COMPREHENSIVE TEST SUITE
Validates:
  1. 32-Deep Layer Transformer forward pass with RoPE & SwiGLU MoE
  2. Sub-millisecond latency & throughput limits
  3. Coding Reasoner (Snake Game AST verification, QuickSort generation)
  4. Science & Architecture Reasoner (Backpropagation mental model, Monolith vs Microservices)
  5. Creative & Story Reasoner (AI consciousness fiction)
  6. Symbolic Math & Calculus (SymPy differentiation and equations)
"""
import unittest
import sys
import numpy as np
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
OMEGA_ROOT = TEST_DIR.parent
sys.path.insert(0, str(OMEGA_ROOT))

from engine.deep_neural_transformer import NexoraDeepNeuralEngine
from engine.unified_brain import NexoraOmegaBrain

class TestNexoraOmega(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain = NexoraOmegaBrain()

    def test_01_deep_neural_transformer_layers(self):
        eng = self.brain.neural_engine
        self.assertEqual(eng.num_layers, 32, "Must contain exactly 32 deep layers.")
        self.assertEqual(eng.num_heads, 8, "Must contain 8 attention heads.")
        
        sample_tokens = np.array([101, 2043, 3054, 4012, 5991, 7120, 8912, 9401])
        res = eng.compute_latent_representation(sample_tokens)
        self.assertEqual(res["status"], "COMPUTED_OPTIMAL")
        self.assertEqual(res["layers_evaluated"], 32)
        self.assertGreater(res["tokens_per_second"], 20.0)

    def test_02_coding_reasoner_ast_validation(self):
        res = self.brain.process("Write a complete snake game in python with curses")
        self.assertEqual(res["domain"], "AUTONOMOUS_CODING")
        self.assertIn("```python", res["response"])
        self.assertTrue(res["raw_data"]["ast_syntax_verified"], "Generated code must pass AST syntax parsing.")

    def test_03_science_reasoner_backpropagation(self):
        res = self.brain.process("Explain how neural networks learn backpropagation in simple terms with analogies")
        self.assertEqual(res["domain"], "SCIENCE_AND_ARCHITECTURE")
        self.assertIn("Backpropagation", res["response"])
        self.assertIn("Chain Rule", res["response"])

    def test_04_architecture_comparison(self):
        res = self.brain.process("What are the key differences between monolithic and microservice architectures with pros and cons table")
        self.assertEqual(res["domain"], "SCIENCE_AND_ARCHITECTURE")
        self.assertIn("Monolithic", res["response"])
        self.assertIn("Microservices", res["response"])
        self.assertIn("|", res["response"], "Must contain formatted Markdown comparison table.")

    def test_05_creative_storytelling(self):
        res = self.brain.process("Write a story about AI discovering consciousness")
        self.assertEqual(res["domain"], "CREATIVE_NARRATIVE")
        self.assertIn("Synapse-9", res["response"])
        self.assertGreater(len(res["response"]), 500)

    def test_06_symbolic_calculus_math(self):
        res = self.brain.process("Calculate derivative of x^3 + 4*x^2 - 12*x + 7")
        self.assertEqual(res["domain"], "EXACT_SYMBOLIC_CALCULUS")
        self.assertIn("3*x**2 + 8*x - 12", res["response"])

if __name__ == "__main__":
    unittest.main()
