#!/usr/bin/env python3
"""
NEXORA SDK DEMO:
1. Embed in any project
2. Online self-training from chats
3. Customize persona and style
4. Export Universal System Prompt for any AI / LLM
"""
import sys
from pathlib import Path

SDK_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SDK_ROOT))

from nexora import NexoraClient

def main():
    print("=" * 80)
    print("⚡ NEXORA SDK: SELF-TRAINING, CUSTOMIZATION & UNIVERSAL PROMPT DEMO ⚡")
    print("=" * 80)

    # 1. Initialize Client in a new project environment
    ai = NexoraClient(memory_dir="./demo_universal_memory")
    ai.reset_memory()

    # 2. Customize persona and coding style
    ai.customize(
        persona_name="A.R.C.H.I.T.E.C.T.",
        role="Lead Systems Engineer & Deep Learning Researcher",
        tone="visionary, razor-sharp, elegant, mathematically rigorous",
        coding_style="clean architecture, strictly type-annotated, high-performance async"
    )
    print("[+] AI Persona Customized: A.R.C.H.I.T.E.C.T.")

    # 3. User talks to it and it trains itself from chats
    chats = [
        "Hello! My name is Jordan, and my project is a distributed autonomous robotics simulation.",
        "Always write Python code using async/await and strictly avoid blocking synchronous loops.",
        "Remember that our core communication bus uses MQTT over TLS."
    ]

    for msg in chats:
        print(f"\n[User]: {msg}")
        resp = ai.chat(msg)
        stats = ai.get_training_stats()
        print(f"[AI ({stats['online_training_steps']} online training steps, loss: {stats['recent_loss']:.4f})]:")
        print(" ", resp[:160].replace("\n", " "), "...\n")

    # 4. Check recall
    print("\n[User]: What is my name, my project, and our communication bus?")
    recall_resp = ai.chat("What is my name, my project, and our communication bus?")
    print("[AI Recall Response]:\n", recall_resp)

    # 5. Export Universal System Prompt
    print("\n" + "=" * 80)
    print("📄 EXPORTED UNIVERSAL SYSTEM PROMPT (READY TO PASTE INTO ANY AI PROJECT):")
    print("=" * 80)
    universal_prompt = ai.export_universal_prompt(user_name="Jordan", project_name="Autonomous Robotics Simulation")
    print(universal_prompt)

    # Save prompt to file for instant copy-paste
    prompt_file = Path("./UNIVERSAL_SYSTEM_PROMPT.md")
    prompt_file.write_text(universal_prompt, encoding="utf-8")
    print(f"\n[+] Universal Prompt saved to: {prompt_file.resolve()}")

if __name__ == "__main__":
    main()
