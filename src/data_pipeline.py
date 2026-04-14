"""
data_pipeline.py

Loads CUAD from local JSON, creates train/val/test splits,
applies sliding window tokenization, and saves processed splits.

Each tokenized chunk now includes start_positions and end_positions —
the token-level answer span indices required by AutoModelForQuestionAnswering.

For positive examples (clause present):
    start_positions / end_positions point to the tokens spanning the answer.
For negative examples (no clause):
    Both are set to 0 (the [CLS] token), following SQuAD v2 convention.

Raw QA-pair splits are also saved separately (train_raw.pkl etc.) so that
evaluation code can look up context and gold answers by example_id without
re-reading the full JSON.

Usage:
    python src/data_pipeline.py --config configs/bert_base.yaml
"""

import json
import pickle
import argparse
from pathlib import Path

import yaml
import numpy as np
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from tqdm import tqdm


# ── Load & Flatten ────────────────────────────────────────────────────────────

def load_cuad_json(path: Path) -> list[dict]:
    """
    Flatten the nested SQuAD-format JSON into a list of examples.

    Each example is a dict with:
        id           : str  — "{contract}__{clause_type}"
        title        : str  — contract filename
        clause_type  : str  — one of the 41 clause categories
        context      : str  — full contract text
        question     : str  — the clause-specific prompt question
        answers      : list[dict]  — [{"text": ..., "answer_start": ...}]
        has_answer   : bool — True if clause is present in this contract
    """
    with open(path) as f:
        raw = json.load(f)

    examples = []
    for contract in raw["data"]:
        title = contract["title"]
        para = contract["paragraphs"][0]
        context = para["context"]
        for qa in para["qas"]:
            examples.append({
                "id":          qa["id"],
                "title":       title,
                "clause_type": qa["id"].split("__")[-1],
                "context":     context,
                "question":    qa["question"],
                "answers":     qa["answers"],
                "has_answer":  len(qa["answers"]) > 0,
            })

    return examples


# ── Train / Val / Test Split ──────────────────────────────────────────────────

def split_by_contract(
    examples: list[dict],
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Split at the CONTRACT level (not QA pair level) to prevent data leakage.

    Splitting at the QA level would leak contract text between splits because
    each contract contributes 41 QA pairs that share the same context string.
    """
    rng = np.random.default_rng(seed)

    titles = sorted(set(ex["title"] for ex in examples))
    titles = np.array(titles)
    rng.shuffle(titles)

    n = len(titles)
    n_test = max(1, int(n * test_frac))
    n_val  = max(1, int(n * val_frac))

    test_titles  = set(titles[:n_test])
    val_titles   = set(titles[n_test:n_test + n_val])
    train_titles = set(titles[n_test + n_val:])

    train = [ex for ex in examples if ex["title"] in train_titles]
    val   = [ex for ex in examples if ex["title"] in val_titles]
    test  = [ex for ex in examples if ex["title"] in test_titles]

    return train, val, test


# ── Answer Span → Token Positions ────────────────────────────────────────────

def find_token_positions(
    offset_mapping: list[tuple[int, int]],
    answer_start_char: int,
    answer_end_char: int,
    sequence_ids: list[int | None],
) -> tuple[int, int]:
    """
    Map a character-level answer span to token-level start/end positions
    within a single sliding window chunk.

    Returns (0, 0) — the [CLS] token — in any of these cases:
        - The answer span does not overlap this window at all
        - The answer start or end falls outside the context tokens in this chunk

    Parameters
    ----------
    offset_mapping      : list of (char_start, char_end) tuples, one per token.
                          Tokens from the question portion have offset (0, 0).
    answer_start_char   : character index of answer start in the original context
    answer_end_char     : character index of answer end (exclusive) in the context
    sequence_ids        : list of 0/1/None indicating which sequence each token
                          belongs to. 0 = question tokens, 1 = context tokens,
                          None = special tokens ([CLS], [SEP], padding).
    """
    # Identify the token index range that covers context tokens in this window.
    # sequence_ids == 1 means the token belongs to the second sequence (context).
    context_token_indices = [
        i for i, sid in enumerate(sequence_ids) if sid == 1
    ]

    if not context_token_indices:
        return 0, 0

    ctx_start_idx = context_token_indices[0]
    ctx_end_idx   = context_token_indices[-1]

    # The window's character coverage is defined by the first and last context token.
    window_char_start = offset_mapping[ctx_start_idx][0]
    window_char_end   = offset_mapping[ctx_end_idx][1]

    # If the answer does not overlap this window at all, return CLS (0, 0).
    if answer_end_char <= window_char_start or answer_start_char >= window_char_end:
        return 0, 0

    # Walk forward to find the first token whose char span starts at or after
    # the answer start character.
    token_start = ctx_start_idx
    for i in range(ctx_start_idx, ctx_end_idx + 1):
        if offset_mapping[i][0] <= answer_start_char:
            token_start = i
        else:
            break

    # Walk backward from end to find the last token whose char span ends at or
    # before the answer end character.
    token_end = ctx_end_idx
    for i in range(ctx_end_idx, ctx_start_idx - 1, -1):
        if offset_mapping[i][1] >= answer_end_char:
            token_end = i
        else:
            break

    return token_start, token_end


# ── Tokenization ─────────────────────────────────────────────────────────────

def tokenize_and_save(
    examples: list[dict],
    tokenizer: PreTrainedTokenizerBase,
    save_path: Path,
    max_length: int = 512,
    stride: int = 128,
    batch_size: int = 500,
) -> int:
    """
    Tokenize examples with a sliding window, compute token-level answer span
    positions for each chunk, and write directly to disk in batches.

    Never holds more than batch_size chunks in memory at once.
    Returns total chunk count written.

    Each saved chunk contains:
        example_id      : str  — "{contract}__{clause_type}"
        title           : str  — contract filename
        clause_type     : str  — clause category label
        has_answer      : bool — whether the clause exists in this contract
        input_ids       : list[int], length max_length
        attention_mask  : list[int], length max_length
        token_type_ids  : list[int] or None (None for RoBERTa-family models)
        offset_mapping  : list[tuple[int,int]], retained for evaluation
        window_index    : int  — which sliding window chunk this is
        start_positions : int  — token index of answer start (0 = CLS = no answer)
        end_positions   : int  — token index of answer end   (0 = CLS = no answer)
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(b"")  # truncate, write clean file each run
    total_chunks = 0
    batch = []

    # Detect whether this tokenizer uses token_type_ids.
    # RoBERTa-family tokenizers do not produce them.
    uses_token_type_ids = tokenizer.model_max_length and hasattr(tokenizer, "token_type_ids_key") \
        or "roberta" not in tokenizer.name_or_path.lower()

    for ex in tqdm(examples, desc=f"Tokenizing → {save_path.name}"):
        encoding = tokenizer(
            ex["question"],
            ex["context"],
            max_length=max_length,
            stride=stride,
            truncation="only_second",
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )

        # For positive examples, take the first annotated answer span.
        # CUAD can have multiple answer spans; we use the first, matching
        # the approach in the CUAD authors' evaluation code.
        if ex["has_answer"] and ex["answers"]:
            answer      = ex["answers"][0]
            ans_start   = answer["answer_start"]
            ans_end     = ans_start + len(answer["text"])
        else:
            ans_start = ans_end = 0  # will produce (0, 0) → CLS token

        for i in range(len(encoding["input_ids"])):
            offset_mapping = encoding["offset_mapping"][i]

            # sequence_ids() returns a list parallel to the tokens:
            #   None  → special token ([CLS], [SEP], padding)
            #   0     → question token
            #   1     → context token
            sequence_ids = encoding.sequence_ids(i)

            if ex["has_answer"]:
                start_pos, end_pos = find_token_positions(
                    offset_mapping, ans_start, ans_end, sequence_ids
                )
            else:
                start_pos, end_pos = 0, 0

            # token_type_ids: use None sentinel for RoBERTa so train.py
            # can skip the key entirely when building model inputs.
            token_type_ids = encoding.get("token_type_ids", [None] * len(encoding["input_ids"]))
            tti = token_type_ids[i] if token_type_ids[i] is not None else None

            batch.append({
                "example_id":      ex["id"],
                "title":           ex["title"],
                "clause_type":     ex["clause_type"],
                "has_answer":      ex["has_answer"],
                "context":         ex["context"],
                "input_ids":       encoding["input_ids"][i],
                "attention_mask":  encoding["attention_mask"][i],
                "token_type_ids":  tti,
                "offset_mapping":  offset_mapping,
                "window_index":    i,
                "start_positions": start_pos,
                "end_positions":   end_pos,
            })

        if len(batch) >= batch_size:
            with open(save_path, "ab") as f:
                pickle.dump(batch, f)
            total_chunks += len(batch)
            batch = []

    if batch:
        with open(save_path, "ab") as f:
            pickle.dump(batch, f)
        total_chunks += len(batch)

    return total_chunks


# ── Save / Load ───────────────────────────────────────────────────────────────

def save_split(data: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"  Saved {len(data):>7,} examples → {path}")


def load_split(path: Path) -> list[dict]:
    """
    Load a split file written by tokenize_and_save().
    Because tokenize_and_save() appends multiple pickle.dump() calls (one per
    batch), we must read in a loop until EOF.
    """
    chunks = []
    with open(path, "rb") as f:
        while True:
            try:
                batch = pickle.load(f)
                chunks.extend(batch)
            except EOFError:
                break
    return chunks


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    parser.add_argument("--seed",   type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_name     = config["model"]["name"]
    max_length     = config["model"]["max_length"]
    stride         = config["data"]["stride"]
    val_frac       = config["data"]["val_split"]
    test_frac      = config["data"]["test_split"]
    data_path      = Path(config["data"]["dataset"])
    data_processed = Path(config["data"]["processed_dir"])

    print(f"\n{'='*60}")
    print(f"  CUAD Data Pipeline")
    print(f"  Model  : {model_name}")
    print(f"  Window : {max_length} tokens  |  Stride: {stride} tokens")
    print(f"  Seed   : {args.seed}")
    print(f"{'='*60}\n")

    # ── 1. Load ───────────────────────────────────────────────────────────────
    print("Loading CUAD JSON...")
    examples = load_cuad_json(data_path)
    print(f"  Total QA pairs : {len(examples):,}")
    print(f"  Contracts      : {len(set(ex['title'] for ex in examples)):,}")
    n_positive = sum(ex["has_answer"] for ex in examples)
    print(f"  Positive (clause present): {n_positive:,} / {len(examples):,} "
          f"= {n_positive/len(examples):.1%}")

    # ── 2. Split ──────────────────────────────────────────────────────────────
    print("\nSplitting by contract...")
    train_ex, val_ex, test_ex = split_by_contract(
        examples, val_frac=val_frac, test_frac=test_frac, seed=args.seed
    )
    print(f"  Train QA pairs : {len(train_ex):,}")
    print(f"  Val   QA pairs : {len(val_ex):,}")
    print(f"  Test  QA pairs : {len(test_ex):,}")

    # ── 3. Save raw splits for evaluation lookup ──────────────────────────────
    # Evaluation code needs to look up gold answers and context by example_id
    # without re-reading the full JSON. Stored as plain pickle (one dump each).
    print("\nSaving raw QA splits for evaluation lookup...")
    save_split(train_ex, data_processed / "train_raw.pkl")
    save_split(val_ex,   data_processed / "val_raw.pkl")
    save_split(test_ex,  data_processed / "test_raw.pkl")

    # ── 4. Tokenize and save ──────────────────────────────────────────────────
    print(f"\nLoading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("\nTokenizing and saving train...")
    n_train = tokenize_and_save(
        train_ex, tokenizer, data_processed / "train.pkl", max_length, stride
    )

    print("Tokenizing and saving val...")
    n_val = tokenize_and_save(
        val_ex, tokenizer, data_processed / "val.pkl", max_length, stride
    )

    print("Tokenizing and saving test...")
    n_test = tokenize_and_save(
        test_ex, tokenizer, data_processed / "test.pkl", max_length, stride
    )

    print(f"\n{'='*60}")
    print(f"  After sliding window tokenization:")
    print(f"  Train chunks : {n_train:,}")
    print(f"  Val   chunks : {n_val:,}")
    print(f"  Test  chunks : {n_test:,}")
    print(f"{'='*60}\n")

    # Sanity check: spot-verify a positive example has non-zero positions.
    print("Spot-checking start/end positions on first 200 chunks of train...")
    with open(data_processed / "train.pkl", "rb") as f:
        sample = pickle.load(f)[:200]  # first pickle.load() = first batch of 500
    pos_chunks   = [c for c in sample if c["has_answer"]]
    pos_nonzero  = [c for c in pos_chunks if c["start_positions"] > 0]
    neg_chunks   = [c for c in sample if not c["has_answer"]]
    neg_at_zero  = [c for c in neg_chunks if c["start_positions"] == 0 and c["end_positions"] == 0]
    print(f"  Positive chunks in sample : {len(pos_chunks)}")
    print(f"  ...with non-zero span     : {len(pos_nonzero)} "
          f"({'OK' if pos_nonzero else 'WARNING: all zero — check offset logic'})")
    print(f"  Negative chunks in sample : {len(neg_chunks)}")
    print(f"  ...all at CLS (0,0)       : {len(neg_at_zero)} "
          f"({'OK' if len(neg_at_zero) == len(neg_chunks) else 'WARNING'})")
    print("\nDone.")


if __name__ == "__main__":
    main()