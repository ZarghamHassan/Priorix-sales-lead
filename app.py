"""Entry point for the architecture phase.

Later this file will orchestrate Module 1–6 (generate → clean → load CRM →
score → recommend → dashboard). For now it only confirms the project
layout and prints the planned agent tool surface.
"""

from src.config import FUTURE_AGENT_TOOLS, PROJECT_NAME, PROJECT_PHASE


def main() -> None:
    print(PROJECT_NAME)
    print(f"Phase: {PROJECT_PHASE}")
    print()
    print("Planned LangGraph agent tools (not implemented yet):")
    for name in FUTURE_AGENT_TOOLS:
        print(f"  - {name}()")


if __name__ == "__main__":
    main()
