"""Per-thread LLM token usage and cost tracking for ExperimentFlow."""

from __future__ import annotations

from typing import Any, Optional

DEFAULT_MODEL = "gemini-3.8-flash"

# Standard paid-tier rates in USD per 1,000,000 tokens (output includes thinking tokens).
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
}


def empty_usage(model: str = DEFAULT_MODEL) -> dict[str, Any]:
    return {
        "model": model,
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
    }


def estimate_cost_usd(input_tokens: int, output_tokens: int, model: str = DEFAULT_MODEL) -> float:
    rates = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M[DEFAULT_MODEL])
    cost = (input_tokens / 1_000_000) * rates["input"] + (output_tokens / 1_000_000) * rates["output"]
    return round(cost, 6)


def merge_usage(
    base: Optional[dict[str, Any]],
    delta: Optional[dict[str, Any]],
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    resolved_model = (delta or {}).get("model") or (base or {}).get("model") or model
    merged = empty_usage(resolved_model)
    for part in (base, delta):
        if not part:
            continue
        merged["calls"] += int(part.get("calls") or 0)
        merged["input_tokens"] += int(part.get("input_tokens") or 0)
        merged["output_tokens"] += int(part.get("output_tokens") or 0)
        merged["thought_tokens"] += int(part.get("thought_tokens") or 0)
        merged["total_tokens"] += int(part.get("total_tokens") or 0)
    if merged["total_tokens"] == 0 and (merged["input_tokens"] or merged["output_tokens"]):
        merged["total_tokens"] = merged["input_tokens"] + merged["output_tokens"]
    merged["cost_usd"] = estimate_cost_usd(
        merged["input_tokens"],
        merged["output_tokens"],
        resolved_model,
    )
    return merged


def extract_genai_usage(response: Any, model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Extract token counts from a ``google-genai`` generate_content response."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {**empty_usage(model), "calls": 1}

    input_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
    candidates = int(getattr(meta, "candidates_token_count", 0) or 0)
    thoughts = int(getattr(meta, "thoughts_token_count", 0) or 0)
    output_tokens = candidates + thoughts
    total_tokens = int(getattr(meta, "total_token_count", 0) or (input_tokens + output_tokens))
    return {
        "model": model,
        "calls": 1,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thought_tokens": thoughts,
        "total_tokens": total_tokens,
        "cost_usd": estimate_cost_usd(input_tokens, output_tokens, model),
    }


def extract_langchain_usage(result: Any, model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Sum token counts across all AI messages in a LangChain agent result."""
    messages = result.get("messages") if isinstance(result, dict) else None
    if not messages:
        return empty_usage(model)

    usage = empty_usage(model)
    for msg in messages:
        meta = getattr(msg, "usage_metadata", None)
        if not isinstance(meta, dict):
            continue
        in_tok = int(meta.get("input_tokens") or 0)
        out_tok = int(meta.get("output_tokens") or 0)
        tot_tok = int(meta.get("total_tokens") or (in_tok + out_tok))
        details = meta.get("output_token_details") or {}
        thoughts = int(details.get("reasoning") or 0) if isinstance(details, dict) else 0
        # Avoid double-counting if output_tokens already includes reasoning tokens.
        if thoughts and tot_tok > in_tok + out_tok:
            out_tok += thoughts
        usage = merge_usage(
            usage,
            {
                "model": model,
                "calls": 1,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thought_tokens": thoughts,
                "total_tokens": tot_tok,
            },
            model=model,
        )
    return usage


def format_usage_lines(usage: Optional[dict[str, Any]], thread_id: Optional[str] = None) -> list[str]:
    info = merge_usage(empty_usage(), usage)
    lines = []
    if thread_id:
        lines.append(f"  Thread ID     : {thread_id}")
    lines.append(f"  LLM Model     : {info['model']}")
    lines.append(f"  LLM Calls     : {info['calls']}")
    output_detail = (
        f" (incl. {info['thought_tokens']:,} thinking)" if info["thought_tokens"] else ""
    )
    lines.append(f"  Input Tokens  : {info['input_tokens']:,}")
    lines.append(f"  Output Tokens : {info['output_tokens']:,}{output_detail}")
    lines.append(f"  Total Tokens  : {info['total_tokens']:,}")
    lines.append(f"  Est. Cost     : ${info['cost_usd']:.6f} USD")
    return lines
