import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load OPENAI_API_KEY etc. from the project-root .env before anything reads the environment.
# Variables already set in the shell take precedence.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from client import SchedulingApiClient  # noqa: E402
from engine import Agent  # noqa: E402
from tracing import Tracer  # noqa: E402


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set. Add it to .env (see .env.example) or export it.")

    from extractor import LLMExtractor
    from guardrails import LLMGuard

    scenario = sys.argv[1] if len(sys.argv) > 1 else None  # e.g. "api_failure"
    tracer = Tracer()
    api = SchedulingApiClient(mock_scenario=scenario, tracer=tracer)
    agent = Agent(api, tracer, LLMExtractor(tracer), LLMGuard(tracer))

    print(f"Scheduling assistant. Session {tracer.session_id}. Type 'quit' to exit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit"):
            break
        if text:
            print("bot>", agent.handle(text))


if __name__ == "__main__":
    main()
