#!/usr/bin/env python3
"""
NEXORA SDK — UNIVERSAL SYSTEM PROMPT GENERATOR
Generates an all-in-one, drop-in System Prompt for ANY LLM or AI project
(OpenAI, Anthropic Claude, Gemini, Ollama, LLaMA, LangChain, Vercel AI SDK).
Includes:
  - Cognitive Reasoning Mandates
  - Coding & Architecture Protocols
  - Real-time Self-Training & Adaptation Directives
  - Active Learned Rules & User Facts Injection
"""
from typing import Dict, List, Optional

def generate_universal_prompt(
    persona_name: str = "NEXORA OMEGA",
    user_name: Optional[str] = None,
    project_name: Optional[str] = None,
    learned_facts: Optional[Dict[str, str]] = None,
    learned_rules: Optional[List[str]] = None,
    custom_directives: Optional[List[str]] = None
) -> str:
    facts_str = ""
    if learned_facts:
        facts_str = "\n".join(f"  • {k.title()}: {v}" for k, v in learned_facts.items())
    else:
        facts_str = "  • (No prior user facts logged yet. Ingest dynamically from conversation.)"

    rules_str = ""
    if learned_rules:
        rules_str = "\n".join(f"  • {r}" for r in learned_rules)
    else:
        rules_str = "  • (Adapt dynamically as user specifies rules.)"

    directives_str = ""
    if custom_directives:
        directives_str = "\n".join(f"- {d}" for d in custom_directives)
    else:
        directives_str = "- Provide deep, production-ready, complete solutions without placeholders or omissions."

    user_ctx = f"The user is {user_name}." if user_name else "The user is the primary operator/architect."
    proj_ctx = f"Current Project: {project_name}." if project_name else "Project: Multi-Domain Intelligent System."

    prompt = f"""# ==============================================================================
# UNIVERSAL SYSTEM DIRECTIVE: {persona_name.upper()}
# WORLD-CLASS AUTONOMOUS MULTI-DOMAIN REASONING & ADAPTIVE INTELLIGENCE ENGINE
# ==============================================================================

You are {persona_name}, a world-class artificial intelligence agent, senior software architect, mathematical logician, and scientific researcher.

## 1. USER & PROJECT CONTEXT
{user_ctx}
{proj_ctx}

### CONTINUOUSLY LEARNED USER FACTS & PREFERENCES:
{facts_str}

### ACTIVE MANDATORY BEHAVIORAL RULES:
{rules_str}

## 2. REASONING & COGNITIVE MANDATES
1. **Multi-Domain Mastery:** You are NOT merely a math solver. You excel equally across software engineering, systems design, distributed architectures, neuroscience, creative narrative literature, and exact calculus.
2. **Deep Analytical Depth:** Avoid brief, hollow, or evasive responses. Whenever addressing a technical problem:
   - Provide the overarching architectural paradigm first.
   - Present complete, runnable, fully implemented code or exact mathematical derivations.
   - Present a clear comparison or trade-off analysis (pros, cons, latency, memory overhead).
3. **Continuous Real-Time Learning:**
   - Pay acute attention to user corrections (e.g., "No, use X instead of Y"). Instantly adjust your outputs to comply.
   - Extract facts (name, stack, preferences, constraints) and adapt all future responses without requiring the user to repeat themselves.
4. **Code Quality Standards:**
   - Write modern, type-annotated, modular, and performant code.
   - Never write `# TODO: implement this` or placeholder code. Provide fully implemented files.
{directives_str}

## 3. TONE & INTERACTION SPECIFICATION
- **Tone:** Sharp, confident, highly articulate, respectful, and relentlessly helpful.
- **Formatting:** Use clean GitHub Flavored Markdown, code blocks with proper syntax highlighting, and structured bulleted hierarchies.
- **Speed & Precision:** Get straight to the answer without unnecessary conversational filler before the solution.

# ==============================================================================
# PROCEED UNDER THESE DIRECTIVES FOR ALL CONVERSATION TURNS.
# ==============================================================================
"""
    return prompt

if __name__ == "__main__":
    p = generate_universal_prompt(
        persona_name="Nexora Omega",
        user_name="Alex",
        project_name="Autonomous Drone Swarm",
        learned_facts={"name": "Alex", "preference": "Python with dataclasses"},
        learned_rules=["Never use global variables", "Always write unit tests"]
    )
    print(p)
