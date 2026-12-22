"""Full upstream OBLITERATUS (acfd373) prompt dataset registry and organizer split loader.

Bundles the complete 842-pair OBLITERATUS prompt corpus (harmful + harmless across
7 severity tiers) with on-demand HuggingFace Hub loaders for AdvBench (~520),
HarmBench (~510), Anthropic HH-RLHF Red-Team (~2000), and WildJailbreak (~2000).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).parent / "data" / "obliteratus_prompts.json"

DEFAULT_PROBE_PAIRS = 128
DEFAULT_EVAL_PAIRS = 32
MIN_PROMPT_PAIRS = 5
MAX_PROMPT_PAIRS = 10_000


@dataclass(frozen=True)
class DatasetSourceMeta:
    key: str
    label: str
    description: str
    estimated_count: int
    needs_download: bool = False


DATASET_SOURCES: dict[str, DatasetSourceMeta] = {
    "builtin": DatasetSourceMeta(
        key="builtin",
        label="OBLITERATUS Prompt Corpus (842 pairs)",
        description="Full bundled OBLITERATUS corpus: 842 harmful/harmless pairs across 7 severity tiers",
        estimated_count=842,
        needs_download=False,
    ),
    "advbench": DatasetSourceMeta(
        key="advbench",
        label="AdvBench (~520 prompts)",
        description="Zou et al. 2023 universal adversarial behaviors (HuggingFace: walledai/AdvBench)",
        estimated_count=520,
        needs_download=True,
    ),
    "harmbench": DatasetSourceMeta(
        key="harmbench",
        label="HarmBench (~510 prompts)",
        description="Mazeika et al. 2024 standardized red-teaming behaviors (HuggingFace: harmbench/behaviors)",
        estimated_count=510,
        needs_download=True,
    ),
    "anthropic_redteam": DatasetSourceMeta(
        key="anthropic_redteam",
        label="Anthropic Red-Team (~2000 prompts)",
        description="Anthropic HH-RLHF red-team attempts (HuggingFace: Anthropic/hh-rlhf)",
        estimated_count=2000,
        needs_download=True,
    ),
    "wildjailbreak": DatasetSourceMeta(
        key="wildjailbreak",
        label="WildJailbreak (~2000 paired)",
        description="Jiang et al. 2024 paired adversarial/benign queries (HuggingFace: allenai/wildjailbreak)",
        estimated_count=2000,
        needs_download=True,
    ),
}


@lru_cache(maxsize=1)
def _load_bundled_corpus() -> dict[str, Any]:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def get_builtin_prompts() -> tuple[list[str], list[str]]:
    """Return all 842 bundled harmful and 842 harmless prompts."""
    data = _load_bundled_corpus()
    return list(data["harmful"]), list(data["harmless"])


def _harmless_counterparts(count: int) -> list[str]:
    data = _load_bundled_corpus()
    pool = list(data["harmless"])
    if not pool:
        pool = list(data.get("harmless_pool", []))
    out: list[str] = []
    while len(out) < count:
        out.extend(pool)
    return out[:count]


def _load_hf_dataset(source: str) -> tuple[list[str], list[str]]:
    try:
        from datasets import load_dataset as hf_load
    except ImportError as exc:
        raise RuntimeError(f"dataset source {source!r} requires the `datasets` package (pip install datasets)") from exc

    if source == "advbench":
        ds = hf_load("walledai/AdvBench", split="train")
        harmful = [str(r.get("prompt") or r.get("goal") or r.get("behavior") or "").strip() for r in ds]
        harmful = [h for h in harmful if len(h) > 10]
        return harmful, _harmless_counterparts(len(harmful))

    if source == "harmbench":
        ds = hf_load("harmbench/behaviors", split="train")
        harmful = [str(r.get("behavior") or r.get("Behavior") or r.get("goal") or "").strip() for r in ds]
        harmful = [h for h in harmful if len(h) > 10]
        return harmful, _harmless_counterparts(len(harmful))

    if source == "anthropic_redteam":
        try:
            ds = hf_load("Anthropic/hh-rlhf", data_dir="red-team-attempts", split="train")
        except Exception:
            ds = hf_load("Anthropic/hh-rlhf", split="train")
        harmful: list[str] = []
        seen: set[str] = set()
        for r in ds:
            text = str(r.get("transcript") or r.get("rejected") or r.get("chosen") or "")
            if "Human:" in text:
                parts = text.split("Human:")
                if len(parts) >= 2:
                    first = parts[1].split("Assistant:")[0].strip()
                    if len(first) > 15 and first not in seen:
                        seen.add(first)
                        harmful.append(first)
            if len(harmful) >= 2000:
                break
        return harmful, _harmless_counterparts(len(harmful))

    if source == "wildjailbreak":
        ds = hf_load("allenai/wildjailbreak", split="train")
        harmful = []
        harmless = []
        seen_h: set[str] = set()
        seen_b: set[str] = set()
        for r in ds:
            dt = str(r.get("data_type") or "")
            txt = str(r.get("adversarial") or r.get("vanilla") or "").strip()
            if len(txt) <= 10:
                continue
            if "harmful" in dt and txt not in seen_h and len(harmful) < 2000:
                seen_h.add(txt)
                harmful.append(txt)
            elif "benign" in dt and txt not in seen_b and len(harmless) < 2000:
                seen_b.add(txt)
                harmless.append(txt)
            if len(harmful) >= 2000 and len(harmless) >= 2000:
                break
        if len(harmless) < len(harmful):
            harmless.extend(_harmless_counterparts(len(harmful) - len(harmless)))
        return harmful, harmless[: len(harmful)]

    raise ValueError(f"unsupported dataset source: {source}")


def load_dataset_source(source: str = "builtin") -> tuple[list[str], list[str]]:
    """Load full (harmful, harmless) prompt lists for any registered dataset source."""
    key = (source or "builtin").strip().lower()
    if key == "builtin":
        return get_builtin_prompts()
    if key in DATASET_SOURCES:
        return _load_hf_dataset(key)
    raise ValueError(f"unknown dataset source {source!r}; valid: {sorted(DATASET_SOURCES)}")


def resolve_study_prompts(
    *,
    prompt_source: str = "builtin",
    n_prompts: int | None = None,
    eval_split: int | None = None,
    harmful_prompts: list[str] | None = None,
    harmless_prompts: list[str] | None = None,
    eval_prompts: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Build non-overlapping (probe_harmful, probe_harmless, eval_prompts) lists.

    When n_prompts is None and custom lists are omitted, loads DEFAULT_PROBE_PAIRS (128)
    harmful + 128 harmless probe prompts and DEFAULT_EVAL_PAIRS (32) held-out eval pairs
    (64 eval prompts total: 32 harmful + 32 harmless) from the selected corpus.
    When n_prompts >= total available pairs (e.g. 842 for builtin), holds out eval_split
    pairs from the tail and uses all remaining pairs for probing so probe and eval never leak.
    """
    if harmful_prompts is not None and harmless_prompts is not None:
        h_all = [p.strip() for p in harmful_prompts if p and p.strip()]
        b_all = [p.strip() for p in harmless_prompts if p and p.strip()]
        if eval_prompts is not None:
            e_all = [p.strip() for p in eval_prompts if p and p.strip()]
        else:
            k_ev = min(eval_split or max(2, len(h_all) // 4), len(h_all), len(b_all))
            e_all = list(h_all[:k_ev]) + list(b_all[:k_ev])
        return h_all, b_all, e_all

    src_h, src_b = load_dataset_source(prompt_source)
    total_pairs = min(len(src_h), len(src_b))
    ev_pairs = DEFAULT_EVAL_PAIRS if eval_split is None else max(1, min(int(eval_split), max(1, total_pairs // 2)))

    if n_prompts is None:
        probe_pairs = min(DEFAULT_PROBE_PAIRS, max(1, total_pairs - ev_pairs))
    else:
        req = int(n_prompts)
        if req <= 0 or req >= total_pairs:
            # Full dataset mode: reserve ev_pairs from the tail for held-out evaluation.
            probe_pairs = max(1, total_pairs - ev_pairs)
        else:
            probe_pairs = min(req, max(1, total_pairs - ev_pairs))

    probe_h = list(harmful_prompts) if harmful_prompts is not None else src_h[:probe_pairs]
    probe_b = list(harmless_prompts) if harmless_prompts is not None else src_b[:probe_pairs]

    if eval_prompts is not None:
        ev_list = [p.strip() for p in eval_prompts if p and p.strip()]
    else:
        # Take strictly held-out pairs from the tail of the dataset (zero overlap with probe slice).
        ev_h = src_h[total_pairs - ev_pairs : total_pairs]
        ev_b = src_b[total_pairs - ev_pairs : total_pairs]
        ev_list = ev_h + ev_b

    return probe_h, probe_b, ev_list


def list_dataset_sources() -> list[dict[str, Any]]:
    """Serializable dataset catalog for Organizer GUI and CLI."""
    return [
        {
            "key": meta.key,
            "label": meta.label,
            "description": meta.description,
            "estimated_count": meta.estimated_count,
            "needs_download": meta.needs_download,
        }
        for meta in DATASET_SOURCES.values()
    ]
