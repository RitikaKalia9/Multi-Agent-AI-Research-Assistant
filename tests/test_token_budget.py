"""Run the real crew and real CrewAI LLM class; only the network call is replaced."""
import json

import litellm
import pytest

import main
import services.ml_discovery as ml
from config import settings
from services.arxiv_client import Paper
from services.report_builder import WRITTEN

LONG = "\n".join("| graph study | objective | method | dataset | accuracy of 91.5% on 2,999 items |"
                 for _ in range(250))  # far longer than any agent should write


@pytest.mark.parametrize("count", [20, 40])
def test_no_request_exceeds_the_token_limit(monkeypatch, count):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    papers = [Paper("", f"A fairly long title about transformer models number {i}", [],
                    "Transformer attention experiments report 93% accuracy. " * 40)
              for i in range(count)]
    papers, _, result = ml.discover("transformer models", lambda q, max_results: (papers, []), count)
    sizes, attempts = [], []
    draft = "# T\n\n" + "\n\n".join(f"## {n}\n\nFinding [1]." for n in WRITTEN) + "\n" + LONG

    def completion(**kwargs):
        messages = kwargs["messages"]
        text = "\n".join(m["content"] for m in messages)
        output = kwargs.get("max_tokens") or kwargs["max_completion_tokens"]
        sizes.append(litellm.token_counter(model="gpt-3.5-turbo", messages=messages) + output)
        if "Reply with ONLY this JSON" in text:
            attempts.append("check")
            reply = "not json" if len(attempts) == 1 else json.dumps({"claims": [
                {"claim": f"Claim number {i} about transformers.", "papers": [1],
                 "status": "unsupported", "quote": ""} for i in range(12)]})
        elif "Write the research report" in text:
            attempts.append("write")
            reply = LONG if attempts.count("write") == 1 else draft  # force one retry
        else:
            reply = LONG
        return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": reply},
                                               "finish_reason": "stop"}])

    monkeypatch.setattr(litellm, "completion", completion)
    facts = []
    main.build_crew(None, papers, facts).kickoff(
        inputs=main.crew_inputs("transformer models", papers, result))

    assert len(sizes) == 6  # four agents plus two guardrail retries
    assert max(sizes) <= settings.LLM_TPM_LIMIT, sizes
    print("request sizes:", sizes)


def test_retry_keeps_the_draft_and_the_instruction():
    from services.token_budget import fit_text
    text = ("Rules\n### Previous result:\n" + "Draft finding [1].\n" * 500
            + "Try again, making sure to address the validation error.")
    short = fit_text(text, 3000)
    assert len(short) <= 3000 and "Draft finding" in short and short.endswith("validation error.")
