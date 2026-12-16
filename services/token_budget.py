"""Keep every LLM request under the provider's tokens-per-minute limit.

Groq counts the prompt PLUS the reserved max_tokens, and rejects a request whose
total is over the limit (HTTP 413). Before each call, the longest parts of an
oversized prompt are shortened.
"""

from crewai.hooks.llm_hooks import register_before_llm_call_hook

from config import settings

CHARS_PER_TOKEN = 3.5  # deliberately cautious for English text
MARGIN_TOKENS = 300    # chat formatting overhead
_DIVIDER = "\n\n----------\n\n"   # CrewAI puts this between context outputs
_CONTEXT = "context you're working with:\n"


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: max(0, limit - 6)]
    edge = max(cut.rfind("\n"), cut.rfind(" "))
    return (cut[:edge] if edge > limit // 2 else cut) + " [...]"


def _level(parts, budget: int) -> int:
    """Largest cap such that all parts, each cut to the cap, fit the budget."""
    low, high = 0, max(map(len, parts), default=0)
    while low < high:
        mid = (low + high + 1) // 2
        if sum(min(len(p), mid) for p in parts) <= budget:
            low = mid
        else:
            high = mid - 1
    return low


def _shrink(parts, budget: int):
    """Short parts stay whole; only the longest ones are cut."""
    cap = _level(parts, budget)
    return [_cut(p, cap) for p in parts]


def fit_text(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text

    # 1. A guardrail retry resends the failed draft, which is all the agent gets
    #    back from before, so shorten it rather than dropping it.
    start = text.find("### Previous result:")
    end = text.find("Try again, making sure")
    if 0 <= start < end:
        room = budget - start - (len(text) - end) - 2
        if room > 0:
            return text[:start] + _cut(text[start:end], room) + "\n\n" + text[end:]

    # 2. Share the space between the earlier agents' outputs.
    head, marker, context = text.partition(_CONTEXT)
    if marker and len(text) > budget:
        parts = context.split(_DIVIDER)
        room = budget - len(head) - len(marker) - len(_DIVIDER) * (len(parts) - 1)
        # Leave each output a readable share even when the instructions are long
        context = _DIVIDER.join(_shrink(parts, max(room, budget // 3)))
        text = head + marker + context

    # 3. Still too long (many papers): cut the longest lines, i.e. abstracts.
    if len(text) > budget:
        lines = text.split("\n")
        text = "\n".join(_shrink(lines, budget - len(lines)))
    return text[:budget]


def max_prompt_chars(max_tokens: int) -> int:
    return int((settings.LLM_TPM_LIMIT - max_tokens - MARGIN_TOKENS) * CHARS_PER_TOKEN)


def limit_request(context) -> None:
    """CrewAI hook: edit the messages in place before they are sent."""
    budget = max_prompt_chars(getattr(context.llm, "max_tokens", None) or 2048)
    messages = context.messages
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= budget or not messages:
        return
    target = max(range(len(messages)), key=lambda i: len(str(messages[i].get("content") or "")))
    content = str(messages[target].get("content") or "")
    others = total - len(content)
    messages[target] = {**messages[target], "content": fit_text(content, budget - others)}
    print(f"[TOKEN BUDGET] Shortened a prompt from {total} to "
          f"{others + len(messages[target]['content'])} characters")


register_before_llm_call_hook(limit_request)
