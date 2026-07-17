"""Probe what's actually accessible without auth.

WildChat-1M is gated (license-click). The nyu-dice-lab model-response repos
build on it and are also gated. This script tries streaming access for both
and reports back exactly what works.
"""

from __future__ import annotations
import os
import sys
import traceback


def try_stream(repo: str, label: str) -> None:
    from datasets import load_dataset
    print(f"\n=== {label} ===")
    print(f"repo: {repo}")
    try:
        ds = load_dataset(repo, split="train", streaming=True)
        # Peek one row
        it = iter(ds)
        row = next(it)
        print("OK — first row keys:", list(row.keys()))
        # Show shape of conversation field if present
        if "conversation" in row:
            conv = row["conversation"]
            print(f"  conversation: list of {len(conv)} turns")
            if conv:
                t0 = conv[0]
                print(f"  turn0 keys: {list(t0.keys()) if isinstance(t0, dict) else type(t0)}")
                if isinstance(t0, dict) and "content" in t0:
                    print(f"  turn0 content (first 200 chars): {str(t0.get('content'))[:200]}")
        # Show other useful columns
        for k in ("model", "language", "turn", "country", "toxic", "redacted"):
            if k in row:
                print(f"  {k}: {row[k]}")
        return
    except Exception as e:
        print("FAIL:", type(e).__name__, str(e)[:300])
        # No traceback unless we want it
        return


def main() -> None:
    # Try the base WildChat-1M (gated, but Bhuvana may have access)
    try_stream("allenai/WildChat-1M", "allenai/WildChat-1M")
    # Try one of the model-response datasets
    try_stream(
        "nyu-dice-lab/allenai_WildChat-1M-Full-meta-llama_Llama-3.3-70B-Instruct",
        "nyu-dice-lab Llama-3.3-70B",
    )
    # Try a smaller one
    try_stream(
        "nyu-dice-lab/allenai_WildChat-1M-Full-google_gemma-2-9b-it",
        "nyu-dice-lab gemma-2-9b",
    )


if __name__ == "__main__":
    main()
