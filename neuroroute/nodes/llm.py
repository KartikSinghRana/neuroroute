"""LLM node: prompt construction + one Ollama chat call.

Prompts depend only on the *detected* input format (multiple choice or open), never on the dataset.
"""
from __future__ import annotations

from typing import Any

from neuroroute.backends.ollama import ChatResult, OllamaClient, TokenCallback
from neuroroute.config import load_config, model_tag

SYSTEM = "You are a careful, accurate assistant."

BRIEF = "Think briefly if needed (at most 5 short lines), then give the final line."
FMT_MCQ = "The final line must be exactly `ANSWER: <letter>` with only the option letter."
FMT_OPEN = ("The final line must be exactly `ANSWER: <answer>` where <answer> is short: a number "
            "(no units) if the question asks for a quantity, otherwise a few words.")
EXPR_INSTR = ("Do not compute the final result yourself. Think briefly (at most 5 short lines) about "
              "how to compute the answer, then give one final line `EXPR: <arithmetic expression>` "
              "that evaluates to the final answer, using only numbers, + - * / ** and parentheses.")


def format_passages(passages: list[dict[str, Any]]) -> str:
    lines = ["Reference passages (they may or may not be relevant):"]
    for i, p in enumerate(passages, 1):
        lines.append(f"[{i}] {p['text']}")
    return "\n".join(lines)


def build_messages(text: str, *, is_mcq: bool, prompt: str = "answer", think: bool = False,
                   passages: list[dict[str, Any]] | None = None,
                   image_b64: str | None = None) -> list[dict[str, Any]]:
    parts = []
    if passages:
        parts.append(format_passages(passages))
    parts.append(text)
    if prompt == "expr":
        parts.append(EXPR_INSTR)
    else:
        fmt = FMT_MCQ if is_mcq else FMT_OPEN
        parts.append(fmt if think else f"{BRIEF}\n{fmt}")
    user: dict[str, Any] = {"role": "user", "content": "\n\n".join(parts)}
    if image_b64:
        user["images"] = [image_b64]
    return [{"role": "system", "content": SYSTEM}, user]


def gen_options(think: bool) -> tuple[dict[str, Any], int]:
    g = dict(load_config()["gen"]["think" if think else "default"])
    top = int(g.pop("top_logprobs", 5))
    g.pop("logprobs", None)
    return g, top


async def run(client: OllamaClient, ladder_id: str, messages: list[dict[str, Any]], *,
              think: bool = False, on_token: TokenCallback | None = None,
              meter_energy: bool = True) -> ChatResult:
    opts, top = gen_options(think)
    return await client.chat(model_tag(ladder_id), messages, think=think, options=opts,
                             top_logprobs=top, on_token=on_token, meter_energy=meter_energy)
