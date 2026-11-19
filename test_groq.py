"""Step 1 test: verify the Groq connection with a real API call."""

import sys

from config.llm_config import ConfigError, get_llm


def main() -> None:
    try:
        llm = get_llm(temperature=0.2, max_tokens=200)
    except ConfigError as e:
        print(f"[CONFIG ERROR] {e}")
        sys.exit(1)

    print(f"Calling Groq with model: {llm.model} ...\n")

    try:
        response = llm.call(
            "In two sentences, explain what a multi-agent AI system is."
        )
    except Exception as e:
        print(f"[API ERROR] {type(e).__name__}: {e}")
        print("\nCheck: API key valid? Model name current? Internet working?")
        sys.exit(1)

    print("Groq responded successfully:\n")
    print(response)


if __name__ == "__main__":
    main()