"""Ask the MLB agent a question from the terminal.

    ollama pull qwen2.5:3b          # one time, free
    python agent_cli.py "Is there value on the Yankees tonight at -140 against Boston?"
    python agent_cli.py              # interactive chat
"""

import json
import sys

from mlb_agent import Agent, OllamaClient


def show(result, verbose):
    if verbose:
        for s in result.steps:
            print(f"  -> {s['tool']}({json.dumps(s['arguments'])})")
    print(result.answer, "\n")


def main():
    args = [a for a in sys.argv[1:] if a != "-v"]
    verbose = "-v" in sys.argv
    agent = Agent(OllamaClient())
    if args:
        show(agent.run(" ".join(args)), verbose)
        return
    history = []
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in {"", "quit", "exit"}:
            break
        r = agent.run(q, history)
        show(r, verbose)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.answer}]


if __name__ == "__main__":
    main()
