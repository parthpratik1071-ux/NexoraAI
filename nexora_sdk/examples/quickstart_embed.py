#!/usr/bin/env python3
"""
NEXORA SDK EXAMPLE: How to embed Nexora in ANY project and let it learn from the user.
"""
import sys
from pathlib import Path

# Add SDK to sys.path
SDK_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SDK_ROOT))

from nexora import NexoraClient

def main():
    print("=" * 70)
    print("🚀 NEXORA SDK: EMBEDDED AGENT WITH CONTINUOUS AUTO-LEARNING")
    print("=" * 70)

    # 1. Initialize AI with a custom project memory folder
    ai = NexoraClient(memory_dir="./demo_project_memory")
    ai.reset_memory()

    # 2. First interaction: User introduces themselves and their project
    print("\n[User]: Hello! My name is Jordan, and my project is an autonomous robotics simulator.")
    resp1 = ai.chat("Hello! My name is Jordan, and my project is an autonomous robotics simulator.")
    print("[Nexora AI]:\n", resp1[:200].replace("\n", " "), "...\n")

    # 3. Second interaction: User teaches a preference/rule
    print("[User]: Always use Python dataclasses and avoid global variables.")
    resp2 = ai.chat("Always use Python dataclasses and avoid global variables.")
    print("[Nexora AI]:\n", resp2[:200].replace("\n", " "), "...\n")

    # 4. Third interaction: User tests recall across sessions
    print("[User]: What is my name, and what am I building?")
    resp3 = ai.chat("What is my name, and what am I building?")
    print("[Nexora AI]:\n", resp3)

    # 5. Summary of everything learned
    print("\n" + "=" * 70)
    print("🧠 MEMORY VAULT SUMMARY (WHAT NEXORA HAS LEARNED):")
    print("=" * 70)
    print(ai.get_memory_summary())

if __name__ == "__main__":
    main()
