"""Ask the maintenance assistant a question from the terminal."""

import sys

from ml_machining.assistant import ask


def main():
    question = " ".join(sys.argv[1:]) or "How worn is tool 3 right now?"
    result = ask(question)
    print(result["answer"])
    print("\n--- tool calls ---")
    for call in result["tool_calls"]:
        print(f"{call['name']}({call['input']}) -> {call['output']}")


if __name__ == "__main__":
    main()
    