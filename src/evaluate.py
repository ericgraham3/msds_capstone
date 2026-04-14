"""
evaluate.py

Evaluates a trained CUAD model checkpoint using the CUAD paper's official
evaluation methodology: Jaccard-based span matching with precision-recall
curves, AUPR, and Precision @ 80% / 90% Recall.

Evaluation is performed at the QA-PAIR level (one contract × one clause type),
NOT at the chunk level. A contract can produce many sliding window chunks for
a given clause type. This script:

    Stage 1 — Inference:
        Runs all test chunks through the model to get start/end logits.
        For each chunk, computes a confidence score = max(start_logit) +
        max(end_logit). Groups chunks by example_id and selects the best
        predicted span across all windows (highest confidence score where
        start ≤ end). Also tracks the "no-answer" score (logit at position 0)
        so we can vary the confidence threshold for PR curves.

    Stage 2 — Scoring:
        Converts the predicted token span to text using offset_mapping
        (stored in the test chunks by data_pipeline.py). Compares predicted
        text against gold answer text using Jaccard similarity (word overlap).
        A match requires Jaccard ≥ 0.5, following the CUAD paper exactly.

    Stage 3 — Metrics:
        Sweeps confidence thresholds to build a precision-recall curve.
        Computes AUPR (area under the curve) and Precision @ 80% / 90% Recall.
        Also reports per-clause-type breakdown — the core research contribution.

Results are saved as:
    results/tables/<safe_model>_seed<seed>_results.csv   — per-QA-pair predictions
    results/tables/<safe_model>_seed<seed>_metrics.json  — aggregate + per-clause metrics

Usage:
    python src/evaluate.py --config configs/bert_base.yaml --seed 42
    python src/evaluate.py --config configs/bert_base.yaml --seed 42 --checkpoint best
    python src/evaluate.py --config configs/bert_base.yaml --seed 42 --max-chunks 500
"""

import argparse
import json
import logging
import pickle
import re
import string
from collections import defaultdict
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from tqdm import tqdm

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ── Text Normalization ────────────────────────────────────────────────────────

def normalize_text(text: str) -> list[str]:
    """
    Normalize a text span to a list of words for Jaccard comparison.

    Following the CUAD paper exactly:
        1. Lowercase
        2. Remove punctuation
        3. Split on whitespace

    Returns an empty list for empty/None input.
    """
    if not text or not text.strip():
        return []
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.split()


def jaccard_similarity(pred_words: list[str], gold_words: list[str]) -> float:
    """
    Compute Jaccard similarity between two word lists.

    J(A, B) = |A ∩ B| / |A ∪ B|

    Returns 0.0 if both sets are empty (no prediction, no gold answer).
    This follows the CUAD paper's definition. Threshold for a "match" is J ≥ 0.5.
    """
    if not pred_words and not gold_words:
        return 0.0
    pred_set = set(pred_words)
    gold_set = set(gold_words)
    intersection = pred_set & gold_set
    union        = pred_set | gold_set
    return len(intersection) / len(union)


# ── Chunk Index Loading ───────────────────────────────────────────────────────

def load_chunk_index(pkl_path: Path) -> dict[str, list[dict]]:
    """
    Load test chunks from disk and build an index keyed by example_id.

    We need the raw chunks (not the TensorDataset) because the TensorDataset
    drops metadata fields like example_id, clause_type, offset_mapping, and
    context — which are all required for span-to-text conversion and scoring.

    Returns a dict: example_id → list of chunk dicts (all windows for that QA pair).
    """
    logger.info(f"Loading chunk index from {pkl_path} ...")
    index: dict[str, list[dict]] = defaultdict(list)
    count = 0
    with open(pkl_path, "rb") as f:
        while True:
            try:
                batch = pickle.load(f)
                for chunk in batch:
                    index[chunk["example_id"]].append(chunk)
                    count += 1
            except EOFError:
                break
    logger.info(f"  Loaded {count:,} chunks across {len(index):,} QA pairs")
    return dict(index)


def load_raw_examples(pkl_path: Path) -> dict[str, dict]:
    """
    Load the raw QA examples (context + gold answers) saved by data_pipeline.py.

    Returns a dict: example_id → raw example dict with 'answers', 'context', etc.
    Raw examples are stored as a single pickle.dump (not batched), so one load
    call is sufficient.
    """
    logger.info(f"Loading raw QA examples from {pkl_path} ...")
    with open(pkl_path, "rb") as f:
        examples = pickle.load(f)
    index = {ex["id"]: ex for ex in examples}
    logger.info(f"  Loaded {len(index):,} raw QA pairs")
    return index


# ── TensorDataset Loading ─────────────────────────────────────────────────────

def _build_test_tensor_dataset(
    pkl_path: Path,
    has_token_type_ids: bool,
    max_chunks: int | None,
) -> tuple[TensorDataset, list[dict]]:
    """
    Build a TensorDataset from test chunks AND return the ordered chunk list
    so inference results can be mapped back to their example_id / offset_mapping.

    Returns (dataset, ordered_chunks) where ordered_chunks[i] corresponds to
    dataset[i]. The ordering must match exactly for the span extraction in Stage 2.
    """
    logger.info(f"Building test TensorDataset from {pkl_path} ...")
    ordered_chunks: list[dict] = []

    with open(pkl_path, "rb") as f:
        while True:
            try:
                batch = pickle.load(f)
                ordered_chunks.extend(batch)
                if max_chunks and len(ordered_chunks) >= max_chunks:
                    ordered_chunks = ordered_chunks[:max_chunks]
                    break
            except EOFError:
                break

    total = len(ordered_chunks)
    seq_len = 512
    input_ids      = np.zeros((total, seq_len), dtype=np.int32)
    attention_mask = np.zeros((total, seq_len), dtype=np.int32)
    start_positions = np.zeros(total, dtype=np.int32)
    end_positions   = np.zeros(total, dtype=np.int32)
    if has_token_type_ids:
        token_type_ids = np.zeros((total, seq_len), dtype=np.int32)

    for i, chunk in enumerate(ordered_chunks):
        input_ids[i]       = chunk["input_ids"]
        attention_mask[i]  = chunk["attention_mask"]
        start_positions[i] = chunk["start_positions"]
        end_positions[i]   = chunk["end_positions"]
        if has_token_type_ids:
            tti = chunk["token_type_ids"]
            token_type_ids[i] = tti if tti is not None else 0

    t_input_ids       = torch.tensor(input_ids,       dtype=torch.long)
    t_attention_mask  = torch.tensor(attention_mask,  dtype=torch.long)
    t_start_positions = torch.tensor(start_positions, dtype=torch.long)
    t_end_positions   = torch.tensor(end_positions,   dtype=torch.long)

    if has_token_type_ids:
        t_token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)
        dataset = TensorDataset(
            t_input_ids, t_attention_mask, t_token_type_ids,
            t_start_positions, t_end_positions
        )
    else:
        dataset = TensorDataset(
            t_input_ids, t_attention_mask,
            t_start_positions, t_end_positions
        )

    logger.info(f"  Test dataset: {total:,} chunks")
    return dataset, ordered_chunks


# ── Stage 1: Inference ────────────────────────────────────────────────────────

def run_inference(
    model: torch.nn.Module,
    dataset: TensorDataset,
    ordered_chunks: list[dict],
    device: torch.device,
    has_token_type_ids: bool,
    batch_size: int = 32,
) -> dict[str, list[dict]]:
    """
    Run model inference over all test chunks and group results by example_id.

    For each chunk, we store:
        - start_logits / end_logits (full distributions over all token positions)
        - The chunk dict itself (for offset_mapping and metadata in Stage 2)

    We do NOT take argmax here. We keep the full logit vectors so that Stage 2
    can find the globally best span (start ≤ end, both in context region)
    across all windows for a QA pair, rather than just the per-chunk argmax.

    Returns: dict mapping example_id → list of {chunk, start_logits, end_logits}
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # We'll accumulate all logits in CPU numpy arrays for memory efficiency
    all_start_logits: list[np.ndarray] = []
    all_end_logits:   list[np.ndarray] = []

    logger.info(f"Running inference over {len(dataset):,} chunks ...")
    with torch.no_grad():
        for batch in tqdm(loader, desc="  Inference"):
            if has_token_type_ids:
                input_ids, attention_mask, token_type_ids, _, _ = batch
                inputs = {
                    "input_ids":      input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                    "token_type_ids": token_type_ids.to(device),
                }
            else:
                input_ids, attention_mask, _, _ = batch
                inputs = {
                    "input_ids":      input_ids.to(device),
                    "attention_mask": attention_mask.to(device),
                }

            with autocast(enabled=(device.type == "cuda")):
                outputs = model(**inputs)

            all_start_logits.append(outputs.start_logits.cpu().numpy())
            all_end_logits.append(outputs.end_logits.cpu().numpy())

    start_logits_all = np.concatenate(all_start_logits, axis=0)  # (N, 512)
    end_logits_all   = np.concatenate(all_end_logits,   axis=0)  # (N, 512)

    # Group by example_id
    results_by_example: dict[str, list[dict]] = defaultdict(list)
    for i, chunk in enumerate(ordered_chunks):
        results_by_example[chunk["example_id"]].append({
            "chunk":        chunk,
            "start_logits": start_logits_all[i],  # shape (512,)
            "end_logits":   end_logits_all[i],     # shape (512,)
        })

    logger.info(f"  Grouped into {len(results_by_example):,} QA pairs")
    return dict(results_by_example)


# ── Stage 2: Span Extraction ──────────────────────────────────────────────────

def extract_best_span(
    chunk_results: list[dict],
    n_best: int = 20,
    max_answer_length: int = 512,
) -> tuple[str, float, float]:
    """
    Find the best predicted answer span across all sliding windows for one QA pair.

    Strategy (following CUAD / SQuAD v2 conventions):
        1. For each chunk, enumerate candidate (start, end) pairs where
           start ≤ end and both positions are in the context region (not question).
        2. Score each candidate as start_logit[s] + end_logit[e].
        3. Track the global best scoring (chunk, start, end) triple.
        4. Also track the best "null" score (logit at position 0 = CLS token)
           as a confidence proxy for "no answer" vs "has answer".

    Returns
    -------
    predicted_text  : str  — predicted answer text (empty string = no clause)
    best_score      : float — score of the best span (start + end logit)
    null_score      : float — score of the null/no-answer prediction
    """
    best_score    = -float("inf")
    best_text     = ""
    null_score    = float("inf")  # we'll take min null score across windows

    for result in chunk_results:
        chunk        = result["chunk"]
        start_logits = result["start_logits"]  # (512,)
        end_logits   = result["end_logits"]    # (512,)
        offset_map   = chunk["offset_mapping"]  # list of (char_start, char_end)

        # The null score for this window: logit at position 0 (CLS token)
        # A lower null score = model is more confident there IS an answer
        window_null = float(start_logits[0] + end_logits[0])
        null_score  = min(null_score, window_null)

        # Identify context token positions using token_type_ids (segment B).
        # token_type_ids == 1 marks context tokens in BERT-family models.
        # This is more reliable than the offset_mapping heuristic, which fails
        # for some tokenizers (including Legal-BERT) that assign non-zero offsets
        # to question tokens.
        token_type_ids = chunk.get("token_type_ids")

        if token_type_ids is not None and any(t == 1 for t in token_type_ids):
            # Prefer token_type_ids: context = segment B (type 1)
            context_positions = [
                i for i in range(1, len(token_type_ids))
                if token_type_ids[i] == 1
            ]
        else:
            # Fallback for RoBERTa (no token_type_ids): use offset heuristic
            context_positions = [
                i for i in range(1, len(offset_map))
                if offset_map[i] != (0, 0) and offset_map[i] != [0, 0]
            ]

        if not context_positions:
            continue

        # Get top-n start and end positions within context to avoid O(N²) search
        ctx_start_logits = [(start_logits[i], i) for i in context_positions]
        ctx_end_logits   = [(end_logits[i],   i) for i in context_positions]

        ctx_start_logits.sort(reverse=True)
        ctx_end_logits.sort(reverse=True)

        top_starts = ctx_start_logits[:n_best]
        top_ends   = ctx_end_logits[:n_best]

        for start_logit, start_idx in top_starts:
            for end_logit, end_idx in top_ends:
                if end_idx < start_idx:
                    continue
                if (end_idx - start_idx + 1) > max_answer_length:
                    continue

                score = float(start_logit + end_logit)
                if score > best_score:
                    # Extract text using character offsets
                    char_start = offset_map[start_idx][0]
                    char_end   = offset_map[end_idx][1]
                    # Context is stored in the raw chunk (we need it there)
                    # If context was stripped from chunks, we'd need raw_examples lookup.
                    # data_pipeline.py stores context in each chunk — use it here.
                    context = chunk.get("context", "")
                    if context:
                        predicted_text = context[char_start:char_end].strip()
                    else:
                        predicted_text = ""

                    best_score = score
                    best_text  = predicted_text

    # Handle case where no valid span was found
    if null_score == float("inf"):
        null_score = 0.0

    return best_text, best_score, null_score


# ── Stage 3: Precision-Recall Metrics ────────────────────────────────────────

def compute_pr_metrics(
    predictions: list[dict],
    jaccard_threshold: float = 0.5,
    recall_targets: tuple[float, ...] = (0.80, 0.90),
) -> dict:
    """
    Build a precision-recall curve from per-QA-pair predictions and compute
    AUPR, Precision @ 80% Recall, and Precision @ 90% Recall.

    CUAD evaluation logic:
        - For each QA pair, we have: has_answer (gold), predicted_text, confidence.
        - We sweep confidence thresholds from high to low.
        - At each threshold, any QA pair whose best span score exceeds the
          threshold is counted as a positive prediction. We check if that
          prediction matches the gold answer (Jaccard ≥ 0.5).
        - Pairs where we DON'T make a prediction (score below threshold) are
          treated as "no clause found" — correct if has_answer=False.

    For positive (has_answer=True) QA pairs:
        True positive  = predicted AND Jaccard ≥ threshold
        False negative = not predicted OR Jaccard < threshold

    For negative (has_answer=False) QA pairs:
        True negative  = not predicted
        False positive = predicted (regardless of Jaccard — there's no gold span)

    Parameters
    ----------
    predictions       : list of dicts, one per QA pair:
                            has_answer    : bool
                            jaccard       : float (Jaccard vs best gold answer)
                            best_score    : float (model confidence)
    jaccard_threshold : minimum Jaccard for a span to count as correct
    recall_targets    : compute Precision @ each of these recall levels

    Returns dict with keys: aupr, precision_at_80_recall, precision_at_90_recall,
    and the full precision/recall arrays for plotting.
    """
    # Sort by confidence descending — sweep from most to least confident
    sorted_preds = sorted(predictions, key=lambda x: x["best_score"], reverse=True)

    n_positive = sum(1 for p in predictions if p["has_answer"])
    if n_positive == 0:
        logger.warning("No positive examples in evaluation set — metrics undefined")
        return {
            "aupr": 0.0,
            "precision_at_80_recall": 0.0,
            "precision_at_90_recall": 0.0,
            "n_positive": 0,
            "n_total": len(predictions),
        }

    precisions = []
    recalls    = []
    tp = 0
    fp = 0

    for pred in sorted_preds:
        if pred["has_answer"] and pred["jaccard"] >= jaccard_threshold:
            tp += 1
        else:
            fp += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall    = tp / n_positive
        precisions.append(precision)
        recalls.append(recall)

    # Add origin point for proper AUC computation
    precisions = [1.0] + precisions
    recalls    = [0.0] + recalls

    # AUPR via trapezoidal rule
    aupr = float(np.trapz(precisions, recalls))

    # Precision @ specific recall targets
    precision_at_target = {}
    for target in recall_targets:
        # Find the precision at the point where recall first meets or exceeds target
        p_at_target = 0.0
        for p, r in zip(precisions, recalls):
            if r >= target:
                p_at_target = p
                break
        precision_at_target[target] = p_at_target

    return {
        "aupr":                   aupr * 100,  # report as percentage like the paper
        "precision_at_80_recall": precision_at_target.get(0.80, 0.0) * 100,
        "precision_at_90_recall": precision_at_target.get(0.90, 0.0) * 100,
        "n_positive":             n_positive,
        "n_total":                len(predictions),
        "precisions":             precisions,
        "recalls":                recalls,
    }


# ── Checkpoint Path Helper ────────────────────────────────────────────────────

def _checkpoint_path(config: dict, seed: int, tag: str) -> Path:
    model_name  = config["model"]["name"]
    safe_model  = re.sub(r"[/\\]", "-", model_name)
    results_dir = Path(config.get("output", {}).get("results_dir", "results"))
    return results_dir / "models" / f"{safe_model}_seed{seed}_{tag}.pt"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CUAD model checkpoint"
    )
    parser.add_argument("--config",     required=True, help="Path to model YAML config")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--checkpoint", choices=["best", "final"], default="best",
                        help="Which checkpoint to evaluate (default: best val loss)")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="Cap test chunks for fast dev/debug runs")
    parser.add_argument("--split",      default="test", choices=["test", "val"],
                        help="Which split to evaluate on (default: test)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_name    = config["model"]["name"]
    processed_dir = Path(config["data"]["processed_dir"])
    results_dir   = Path(config.get("output", {}).get("results_dir", "results"))
    safe_model    = re.sub(r"[/\\]", "-", model_name)
    batch_size    = config["training"]["batch_size"] * 2  # larger batch OK at eval

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device     : {device}")
    logger.info(f"Model      : {model_name}")
    logger.info(f"Seed       : {args.seed}")
    logger.info(f"Checkpoint : {args.checkpoint}")
    logger.info(f"Split      : {args.split}")

    has_token_type_ids = "roberta" not in model_name.lower()

    # ── Load model from checkpoint ────────────────────────────────────────────
    ckpt_path = _checkpoint_path(config, args.seed, args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run train.py first to produce a checkpoint."
        )

    logger.info(f"Loading model from {ckpt_path}")
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()

    # ── Load test data ────────────────────────────────────────────────────────
    test_pkl = processed_dir / f"{args.split}.pkl"
    raw_pkl  = processed_dir / f"{args.split}_raw.pkl"

    dataset, ordered_chunks = _build_test_tensor_dataset(
        test_pkl, has_token_type_ids, args.max_chunks
    )

    # Load raw examples for gold answer lookup
    raw_examples = load_raw_examples(raw_pkl)

    # ── Stage 1: Inference ────────────────────────────────────────────────────
    results_by_example = run_inference(
        model, dataset, ordered_chunks, device, has_token_type_ids, batch_size
    )

    # ── Stage 2: Span Extraction & Jaccard Scoring ───────────────────────────
    logger.info("Extracting best spans and scoring ...")
    per_pair_results = []

    for example_id, chunk_results in tqdm(results_by_example.items(), desc="  Scoring"):
        # Get gold answer from raw examples
        raw_ex    = raw_examples.get(example_id)
        has_answer = raw_ex["has_answer"] if raw_ex else False

        # Gold answer text(s) — CUAD can have multiple; we score against each
        # and take the best Jaccard (most lenient correct matching, per paper).
        gold_texts = []
        if raw_ex and raw_ex.get("answers"):
            gold_texts = [a["text"] for a in raw_ex["answers"] if a["text"]]

        # Extract best predicted span from all windows
        predicted_text, best_score, null_score = extract_best_span(chunk_results)

        # Jaccard against each gold answer; take the max
        if gold_texts and predicted_text:
            pred_words = normalize_text(predicted_text)
            jaccard = max(
                jaccard_similarity(pred_words, normalize_text(g))
                for g in gold_texts
            )
        elif not has_answer and not predicted_text:
            # Correct: model predicts no answer, and there is no answer
            jaccard = 1.0
        else:
            jaccard = 0.0

        # Extract clause_type from the first chunk (all chunks share it)
        clause_type = chunk_results[0]["chunk"].get("clause_type", "unknown")

        per_pair_results.append({
            "example_id":     example_id,
            "clause_type":    clause_type,
            "has_answer":     has_answer,
            "predicted_text": predicted_text,
            "gold_text":      gold_texts[0] if gold_texts else "",
            "jaccard":        jaccard,
            "best_score":     best_score,
            "null_score":     null_score,
            "n_windows":      len(chunk_results),
        })

    # ── Stage 3: Aggregate Metrics ────────────────────────────────────────────
    logger.info("Computing precision-recall metrics ...")

    # Overall metrics
    overall_metrics = compute_pr_metrics(per_pair_results)

    # Per-clause-type metrics
    clause_types = sorted(set(r["clause_type"] for r in per_pair_results))
    per_clause_metrics = {}
    for ct in clause_types:
        ct_results = [r for r in per_pair_results if r["clause_type"] == ct]
        per_clause_metrics[ct] = compute_pr_metrics(ct_results)

    # ── Report ────────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info(f"  EVALUATION RESULTS — {model_name}  seed={args.seed}")
    logger.info("=" * 60)
    logger.info(f"  AUPR                   : {overall_metrics['aupr']:.2f}")
    logger.info(f"  Precision @ 80% Recall : {overall_metrics['precision_at_80_recall']:.2f}")
    logger.info(f"  Precision @ 90% Recall : {overall_metrics['precision_at_90_recall']:.2f}")
    logger.info(f"  QA pairs evaluated     : {overall_metrics['n_total']:,}")
    logger.info(f"  Positive pairs         : {overall_metrics['n_positive']:,}")
    logger.info("=" * 60)

    # Top/bottom 5 clause types by AUPR for quick sanity check
    ct_aupr = [(ct, m["aupr"]) for ct, m in per_clause_metrics.items()]
    ct_aupr.sort(key=lambda x: x[1], reverse=True)
    logger.info("\nTop 5 clause types by AUPR:")
    for ct, aupr in ct_aupr[:5]:
        logger.info(f"  {ct:45s} {aupr:.1f}")
    logger.info("\nBottom 5 clause types by AUPR:")
    for ct, aupr in ct_aupr[-5:]:
        logger.info(f"  {ct:45s} {aupr:.1f}")

    # ── Save Results ──────────────────────────────────────────────────────────
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Per-pair CSV
    results_csv = tables_dir / f"{safe_model}_seed{args.seed}_results.csv"
    df = pd.DataFrame(per_pair_results)
    df = df.drop(columns=["gold_text"], errors="ignore")  # keep file size manageable
    df.to_csv(results_csv, index=False)
    logger.info(f"\nPer-pair results saved to : {results_csv}")

    # Aggregate metrics JSON (exclude raw PR arrays to keep it readable)
    metrics_to_save = {
        "model":       model_name,
        "seed":        args.seed,
        "checkpoint":  args.checkpoint,
        "split":       args.split,
        "overall":     {
            k: v for k, v in overall_metrics.items()
            if k not in ("precisions", "recalls")
        },
        "per_clause":  {
            ct: {k: v for k, v in m.items() if k not in ("precisions", "recalls")}
            for ct, m in per_clause_metrics.items()
        },
    }
    metrics_json = tables_dir / f"{safe_model}_seed{args.seed}_metrics.json"
    with open(metrics_json, "w") as f:
        json.dump(metrics_to_save, f, indent=2)
    logger.info(f"Metrics JSON saved to     : {metrics_json}")

    # ── Log to MLflow ─────────────────────────────────────────────────────────
    mlflow_uri = config.get("mlflow", {}).get("tracking_uri", "mlruns")
    experiment  = config.get("mlflow", {}).get("experiment_name", model_name)
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment)

    run_name = f"{safe_model}_seed{args.seed}_eval_{args.split}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model":      model_name,
            "seed":       args.seed,
            "checkpoint": args.checkpoint,
            "split":      args.split,
        })
        mlflow.log_metrics({
            "aupr":                   overall_metrics["aupr"],
            "precision_at_80_recall": overall_metrics["precision_at_80_recall"],
            "precision_at_90_recall": overall_metrics["precision_at_90_recall"],
        })
        mlflow.log_artifact(str(results_csv))
        mlflow.log_artifact(str(metrics_json))

    logger.info("\nEvaluation complete.")


if __name__ == "__main__":
    main()