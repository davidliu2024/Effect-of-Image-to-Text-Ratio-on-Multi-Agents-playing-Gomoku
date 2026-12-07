"""Token and cost estimates. Pi's text mode returns no usage data, so tokens are
estimated from prompt length and image count (see PricingConfig)."""
from __future__ import annotations

import pandas as pd

from ..config import PricingConfig


def add_token_estimates(moves: pd.DataFrame, pricing: PricingConfig) -> pd.DataFrame:
    m = moves.copy()
    llm = m["is_llm"].astype(bool)
    m["est_input_tokens"] = 0.0
    m["est_output_tokens"] = 0.0
    m.loc[llm, "est_input_tokens"] = (m.loc[llm, "prompt_chars"] / pricing.chars_per_token
                                      + m.loc[llm, "n_images"] * m.loc[llm, "llm_calls"] * pricing.tokens_per_image)
    m.loc[llm, "est_output_tokens"] = m.loc[llm, "reply_chars"] / pricing.chars_per_token
    return m


def cost_usd(input_tokens: float, output_tokens: float, pricing: PricingConfig, cached: bool) -> float:
    if cached:
        rate_in = pricing.cached_fraction * pricing.cached_input + (1 - pricing.cached_fraction) * pricing.input
    else:
        rate_in = pricing.input
    return (input_tokens * rate_in + output_tokens * pricing.output) / 1e6
