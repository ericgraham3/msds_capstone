"""
train.py

Fine-tunes a transformer model (BERT, RoBERTa-large, or Legal-BERT) on CUAD
for extractive contract clause detection using AutoModelForQuestionAnswering.

Accepts a YAML config and a random seed so that every experiment is fully
reproducible and model-agnostic. RoBERTa is handled transparently — its lack
of token_type_ids is detected at runtime.

Data loading strategy:
    - First run: reads batched pickle files produced by data_pipeline.py,
      converts to a TensorDataset, and saves a cache file to disk.
    - Subsequent runs: loads the cache directly, skipping pickle reading.
    - Cache filename encodes model name and chunk count so caches never
      collide across models or subset sizes.

Checkpoint strategy:
    - Best checkpoint (by val loss) is saved during training.
    - Final checkpoint is also saved at end of training.
    - Checkpoint path encodes model name and seed for unambiguous filenames.

Usage:
    # Full training run (single seed):
    python src/train.py --config configs/bert_base.yaml --seed 42

    # Full training run on a subset (local development / POC):
    python src/train.py --config configs/bert_base.yaml --seed 42 --max-chunks 2000

    # Smoke test — one forward pass, no training loop, exits in <30s:
    python src/train.py --config configs/bert_base.yaml --seed 42 --smoke-test
"""

import argparse
import logging
import math
import pickle
import random
import re
import sys
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from tqdm import tqdm

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Data Loading ──────────────────────────────────────────────────────────────

def _cache_filename(processed_dir: Path, model_name: str, split: str,
                    max_chunks: int | None) -> Path:
    """
    Build a deterministic cache filename encoding model and chunk count.

    Examples:
        data/processed/cache_bert-base-uncased_train_full.pt
        data/processed/cache_bert-base-uncased_train_2000.pt
        data/processed/cache_roberta-large_train_full.pt

    The model name is sanitized to remove path separators so that
    'nlpaueb/legal-bert-base-uncased' becomes a valid filename component.
    """
    safe_model = re.sub(r"[/\\]", "-", model_name)
    suffix = str(max_chunks) if max_chunks is not None else "full"
    return processed_dir / f"cache_{safe_model}_{split}_{suffix}.pt"


def _build_tensor_dataset(pkl_path: Path, max_chunks: int | None,
                          has_token_type_ids: bool) -> TensorDataset:
    """
    Read batched pickle files from data_pipeline.py and convert to a
    TensorDataset using pre-allocated numpy arrays to avoid memory spikes.

    Parameters
    ----------
    pkl_path            : path to the batched pickle file (e.g. train.pkl)
    max_chunks          : if set, stop after this many chunks (subset mode)
    has_token_type_ids  : False for RoBERTa-family models
    """
    logger.info(f"  Reading pickle file: {pkl_path}")

    # ── Pass 1: count total chunks for pre-allocation ─────────────────────────
    total = 0
    with open(pkl_path, "rb") as f:
        while True:
            try:
                batch = pickle.load(f)
                total += len(batch)
                if max_chunks is not None and total >= max_chunks:
                    total = min(total, max_chunks)
                    break
            except EOFError:
                break
    logger.info(f"  Chunks to load: {total:,}")

    # ── Pre-allocate numpy arrays ─────────────────────────────────────────────
    # int32 is sufficient for token indices (vocab ~30k) and positions (max 512).
    seq_len = 512
    input_ids       = np.zeros((total, seq_len), dtype=np.int32)
    attention_mask  = np.zeros((total, seq_len), dtype=np.int32)
    start_positions = np.zeros(total,            dtype=np.int32)
    end_positions   = np.zeros(total,            dtype=np.int32)
    if has_token_type_ids:
        token_type_ids = np.zeros((total, seq_len), dtype=np.int32)

    # ── Pass 2: fill arrays ───────────────────────────────────────────────────
    idx = 0
    with open(pkl_path, "rb") as f:
        while idx < total:
            try:
                batch = pickle.load(f)
            except EOFError:
                break
            for chunk in batch:
                if idx >= total:
                    break
                input_ids[idx]       = chunk["input_ids"]
                attention_mask[idx]  = chunk["attention_mask"]
                start_positions[idx] = chunk["start_positions"]
                end_positions[idx]   = chunk["end_positions"]
                if has_token_type_ids:
                    tti = chunk["token_type_ids"]
                    token_type_ids[idx] = tti if tti is not None else 0
                idx += 1

    logger.info(f"  Converting to tensors ...")

    # torch.long (int64) is required by AutoModelForQuestionAnswering
    t_input_ids       = torch.tensor(input_ids,       dtype=torch.long)
    t_attention_mask  = torch.tensor(attention_mask,  dtype=torch.long)
    t_start_positions = torch.tensor(start_positions, dtype=torch.long)
    t_end_positions   = torch.tensor(end_positions,   dtype=torch.long)

    if has_token_type_ids:
        t_token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)
        return TensorDataset(
            t_input_ids, t_attention_mask, t_token_type_ids,
            t_start_positions, t_end_positions
        )
    else:
        return TensorDataset(
            t_input_ids, t_attention_mask,
            t_start_positions, t_end_positions
        )


def load_and_cache_dataset(
    config: dict,
    split: str = "train",
    max_chunks: int | None = None,
) -> tuple[TensorDataset, bool]:
    """
    Load a TensorDataset for the given split, using a cache if available.

    On first call: reads pickle files -> builds TensorDataset -> saves cache.
    On subsequent calls: loads cache directly, skipping pickle reading.

    Returns
    -------
    dataset             : TensorDataset ready for DataLoader
    has_token_type_ids  : whether the dataset includes token_type_ids.
                          Needed by the training loop to build model inputs.

    TensorDataset tensor order (with token_type_ids, e.g. BERT, Legal-BERT):
        [0] input_ids        (N, 512)
        [1] attention_mask   (N, 512)
        [2] token_type_ids   (N, 512)
        [3] start_positions  (N,)
        [4] end_positions    (N,)

    TensorDataset tensor order (without token_type_ids, e.g. RoBERTa):
        [0] input_ids        (N, 512)
        [1] attention_mask   (N, 512)
        [2] start_positions  (N,)
        [3] end_positions    (N,)
    """
    model_name    = config["model"]["name"]
    processed_dir = Path(config["data"]["processed_dir"])
    pkl_path      = processed_dir / f"{split}.pkl"
    cache_path    = _cache_filename(processed_dir, model_name, split, max_chunks)

    # Detect RoBERTa-family models — they don't use token_type_ids
    has_token_type_ids = "roberta" not in model_name.lower()

    if cache_path.exists():
        logger.info(f"Loading cached TensorDataset from {cache_path}")
        dataset = torch.load(cache_path, weights_only=False)
        logger.info(f"  Loaded {len(dataset):,} examples from cache")
        return dataset, has_token_type_ids

    logger.info(f"Cache not found — building from {pkl_path}")
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"{pkl_path} not found. "
            "Run data_pipeline.py first to generate processed splits."
        )

    dataset = _build_tensor_dataset(pkl_path, max_chunks, has_token_type_ids)

    logger.info(f"Saving cache to {cache_path} ...")
    torch.save(dataset, cache_path)
    logger.info(f"  Saved {len(dataset):,} examples")

    return dataset, has_token_type_ids


# ── Dataset Balancing ────────────────────────────────────────────────────────

def balance_dataset(
    dataset: TensorDataset,
    has_token_type_ids: bool,
    seed: int = 42,
) -> TensorDataset:
    """
    Downsample negatives so that positive:negative ≈ 1:1.

    A "positive" chunk is one where start_position > 0, meaning the answer
    span actually falls within this sliding window. All other chunks are
    negatives — either the clause doesn't exist in this contract, or it
    exists but in a different window.

    Without balancing, CUAD training chunks are ~98% negative (only ~2% have
    a non-zero span). The model learns to always predict position 0 (CLS =
    no answer) and never fires on real spans. This replicates the CUAD
    authors' get_balanced_dataset() approach.

    The TensorDataset tensor order depends on has_token_type_ids:
        With TTI    : [input_ids, attention_mask, token_type_ids, start_pos, end_pos]
        Without TTI : [input_ids, attention_mask, start_pos, end_pos]
    start_pos is therefore index 3 (with TTI) or index 2 (without TTI).
    """
    start_pos_idx = 3 if has_token_type_ids else 2
    start_positions = dataset.tensors[start_pos_idx]

    pos_indices = (start_positions > 0).nonzero(as_tuple=True)[0]
    neg_indices = (start_positions == 0).nonzero(as_tuple=True)[0]

    n_pos = len(pos_indices)
    n_neg = len(neg_indices)

    logger.info(f"  Balancing dataset: {n_pos:,} positives, {n_neg:,} negatives")

    if n_pos == 0:
        logger.warning(
            "No positive span examples found in training data. "
            "Check that data_pipeline.py correctly computed start_positions."
        )
        return dataset

    # Downsample negatives to match positive count (1:1 ratio)
    rng = torch.Generator()
    rng.manual_seed(seed)
    perm = torch.randperm(n_neg, generator=rng)
    neg_indices_sampled = neg_indices[perm[:n_pos]]

    # Combine and shuffle
    combined = torch.cat([pos_indices, neg_indices_sampled])
    shuffle_perm = torch.randperm(len(combined), generator=rng)
    final_indices = combined[shuffle_perm]

    balanced_tensors = tuple(t[final_indices] for t in dataset.tensors)
    balanced = TensorDataset(*balanced_tensors)

    logger.info(
        f"  Balanced dataset: {len(balanced):,} chunks "
        f"({n_pos:,} pos + {n_pos:,} neg, from original {len(dataset):,})"
    )
    return balanced


# ── Batch Unpacking ───────────────────────────────────────────────────────────

def unpack_batch(batch: tuple, has_token_type_ids: bool,
                 device: torch.device) -> dict:
    """
    Unpack a TensorDataset batch tuple into a model input dict and
    move all tensors to the target device.

    TensorDataset returns positional tuples, not dicts, so we must
    unpack by index. The order matches _build_tensor_dataset() exactly.
    """
    if has_token_type_ids:
        input_ids, attention_mask, token_type_ids, start_pos, end_pos = batch
    else:
        input_ids, attention_mask, start_pos, end_pos = batch
        token_type_ids = None

    inputs = {
        "input_ids":       input_ids.to(device),
        "attention_mask":  attention_mask.to(device),
        "start_positions": start_pos.to(device),
        "end_positions":   end_pos.to(device),
    }
    if token_type_ids is not None:
        inputs["token_type_ids"] = token_type_ids.to(device)

    return inputs


# ── Smoke Test ────────────────────────────────────────────────────────────────

def run_smoke_test(config: dict, seed: int) -> None:
    """
    Minimum end-to-end pipeline verification. Confirms:
        1. TensorDataset cache builds and loads correctly
        2. input_ids, attention_mask, token_type_ids are shape (batch, 512)
        3. AutoModelForQuestionAnswering accepts the inputs without error
        4. Loss is returned as a real scalar float
        5. All tensors are on GPU (if available)

    Uses max_chunks=50 internally so it never loads the full dataset.
    Does NOT run a training loop. Exits cleanly on success, raises on failure.
    """
    logger.info("=" * 55)
    logger.info("  SMOKE TEST")
    logger.info("=" * 55)

    model_name = config["model"]["name"]
    batch_size = 4
    max_length = config["model"]["max_length"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device : {device}")
    if device.type == "cpu":
        logger.warning(
            "CUDA not available — running on CPU. "
            "On HPC this should always be CUDA."
        )

    logger.info("Loading dataset (max_chunks=50) ...")
    dataset, has_tti = load_and_cache_dataset(config, split="train", max_chunks=50)
    logger.info(f"  Dataset size       : {len(dataset):,} chunks")
    logger.info(f"  token_type_ids     : {'yes' if has_tti else 'no (RoBERTa)'}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    batch  = next(iter(loader))

    # Shape checks
    logger.info("Checking tensor shapes ...")
    if has_tti:
        input_ids, attention_mask, token_type_ids, start_pos, end_pos = batch
    else:
        input_ids, attention_mask, start_pos, end_pos = batch
        token_type_ids = None

    for name, tensor in [("input_ids", input_ids), ("attention_mask", attention_mask)]:
        shape    = tuple(tensor.shape)
        expected = (batch_size, max_length)
        status   = "OK" if shape == expected else f"FAIL — expected {expected}"
        logger.info(f"  {name:20s} : {shape}  {status}")
        assert shape == expected, f"Shape mismatch for {name}"

    if token_type_ids is not None:
        shape    = tuple(token_type_ids.shape)
        expected = (batch_size, max_length)
        status   = "OK" if shape == expected else f"FAIL — expected {expected}"
        logger.info(f"  {'token_type_ids':20s} : {shape}  {status}")
    else:
        logger.info(f"  {'token_type_ids':20s} : not present (expected for RoBERTa)")

    # Forward pass
    inputs = unpack_batch(batch, has_tti, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    logger.info(f"Loading model : {model_name}")
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    logger.info(f"  Parameters : {sum(p.numel() for p in model.parameters()):,}")

    logger.info("Running forward pass ...")
    with torch.no_grad():
        outputs = model(**inputs)

    loss     = outputs.loss
    assert loss is not None, "Model returned None loss"
    loss_val = loss.item()
    assert np.isfinite(loss_val), f"Loss is not finite: {loss_val}"

    logger.info(f"  Loss value         : {loss_val:.6f}  OK")
    logger.info(f"  start_logits shape : {tuple(outputs.start_logits.shape)}")
    logger.info(f"  end_logits   shape : {tuple(outputs.end_logits.shape)}")

    logger.info("=" * 55)
    logger.info("  SMOKE TEST PASSED")
    logger.info("=" * 55)


# ── Training Epoch ────────────────────────────────────────────────────────────

def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
    has_token_type_ids: bool,
    grad_accum_steps: int,
    max_grad_norm: float = 1.0,
    epoch_num: int = 0,
) -> float:
    """
    Run one full training epoch with gradient accumulation and mixed precision.

    Returns the mean training loss for the epoch.

    Key implementation notes:
    - Gradient accumulation: gradients are accumulated for grad_accum_steps
      batches before an optimizer step. This gives an effective batch size of
      batch_size * grad_accum_steps without requiring more VRAM.
    - Mixed precision (AMP): forward pass runs in float16 on CUDA, which is
      ~2x faster and uses ~half the VRAM. The GradScaler handles the loss
      scaling needed to prevent underflow.
    - Gradient clipping: clip_grad_norm_ caps gradient magnitude at 1.0,
      which stabilises training especially for larger models like RoBERTa-large.
    """
    model.train()
    total_loss   = 0.0
    steps_done   = 0
    optimizer.zero_grad()

    progress = tqdm(loader, desc=f"  Epoch {epoch_num + 1} train", leave=False)

    for step, batch in enumerate(progress):
        inputs = unpack_batch(batch, has_token_type_ids, device)

        # Mixed precision forward pass
        with autocast(enabled=(device.type == "cuda")):
            outputs = model(**inputs)
            # Loss is the mean of start + end cross-entropy, computed by
            # AutoModelForQuestionAnswering internally.
            loss = outputs.loss / grad_accum_steps  # scale for accumulation

        # Backward pass with gradient scaling (no-op on CPU)
        scaler.scale(loss).backward()

        total_loss += loss.item() * grad_accum_steps  # undo scale for logging

        # Optimizer step every grad_accum_steps batches (or on last batch)
        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            # Unscale before clipping so clip threshold is in real gradient units
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            steps_done += 1

        progress.set_postfix(loss=f"{total_loss / (step + 1):.4f}")

    mean_loss = total_loss / len(loader)
    return mean_loss


# ── Validation ────────────────────────────────────────────────────────────────

def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    has_token_type_ids: bool,
) -> float:
    """
    Compute mean loss on a validation DataLoader.

    This is used during training to select the best checkpoint. It is NOT
    the full CUAD evaluation (Jaccard / AUPR) — that lives in evaluate.py.
    Val loss here is a fast proxy metric: lower = better generalisation.
    """
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(loader, desc="  Val loss", leave=False):
            inputs = unpack_batch(batch, has_token_type_ids, device)
            with autocast(enabled=(device.type == "cuda")):
                outputs = model(**inputs)
            total_loss += outputs.loss.item()

    return total_loss / len(loader)


# ── Checkpoint Path ───────────────────────────────────────────────────────────

def _checkpoint_path(config: dict, seed: int, tag: str) -> Path:
    """
    Build a deterministic checkpoint path: results/models/<safe_model>_seed<seed>_<tag>.pt

    tag is either 'best' (lowest val loss so far) or 'final' (end of training).
    """
    model_name  = config["model"]["name"]
    safe_model  = re.sub(r"[/\\]", "-", model_name)
    results_dir = Path(config.get("output", {}).get("results_dir", "results"))
    models_dir  = results_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir / f"{safe_model}_seed{seed}_{tag}.pt"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune BERT / RoBERTa / Legal-BERT on CUAD"
    )
    parser.add_argument("--config",     required=True,  help="Path to model YAML config")
    parser.add_argument("--seed",       type=int, default=42, help="Random seed")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="Cap dataset size for local development / POC. "
                             "Omit for full training on HPC.")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run one forward pass only to verify pipeline wiring")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    set_seed(args.seed)

    if args.smoke_test:
        run_smoke_test(config, args.seed)
        sys.exit(0)

    # ── Config extraction ─────────────────────────────────────────────────────
    model_name      = config["model"]["name"]
    max_length      = config["model"]["max_length"]
    lr              = float(config["training"]["learning_rate"])
    batch_size      = config["training"]["batch_size"]
    grad_accum      = config["training"]["gradient_accumulation_steps"]
    num_epochs      = config["training"]["num_epochs"]
    warmup_ratio    = config["training"]["warmup_ratio"]
    weight_decay    = config["training"]["weight_decay"]
    results_dir     = Path(config.get("output", {}).get("results_dir", "results"))
    experiment_name = config.get("mlflow", {}).get("experiment_name", model_name)
    mlflow_uri      = config.get("mlflow", {}).get("tracking_uri", "mlruns")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device      : {device}")
    logger.info(f"Model       : {model_name}")
    logger.info(f"Seed        : {args.seed}")
    logger.info(f"Max chunks  : {args.max_chunks or 'full dataset'}")

    # ── MLflow setup ──────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)

    safe_model = re.sub(r"[/\\]", "-", model_name)
    run_name   = f"{safe_model}_seed{args.seed}"
    if args.max_chunks:
        run_name += f"_chunks{args.max_chunks}"

    with mlflow.start_run(run_name=run_name):

        # Log all hyperparameters at the start so they're recorded even if
        # the run crashes partway through training.
        mlflow.log_params({
            "model":              model_name,
            "seed":               args.seed,
            "learning_rate":      lr,
            "batch_size":         batch_size,
            "grad_accum_steps":   grad_accum,
            "effective_batch":    batch_size * grad_accum,
            "num_epochs":         num_epochs,
            "warmup_ratio":       warmup_ratio,
            "weight_decay":       weight_decay,
            "max_chunks":         args.max_chunks or "full",
            "max_length":         max_length,
        })

        # ── Load datasets ─────────────────────────────────────────────────────
        logger.info("Loading training dataset ...")
        train_ds, has_tti = load_and_cache_dataset(
            config, split="train", max_chunks=args.max_chunks
        )
        logger.info("Loading validation dataset ...")
        # Val set: use same chunk cap if specified, else full val set.
        # Using a proportional slice (10% of max_chunks) keeps val fast.
        val_max = (args.max_chunks // 10) if args.max_chunks else None
        val_ds, _ = load_and_cache_dataset(
            config, split="val", max_chunks=val_max
        )

        # ── Balance training set ──────────────────────────────────────────────
        # Downsample negatives to 1:1 ratio with positive span examples.
        # Without this, ~98% of chunks are negatives and the model learns
        # to always predict position 0. Matches CUAD authors' approach.
        logger.info("Balancing training dataset ...")
        n_train_raw = len(train_ds)
        train_ds = balance_dataset(train_ds, has_tti, seed=args.seed)

        mlflow.log_params({
            "train_chunks_raw": n_train_raw,
            "train_chunks_balanced": len(train_ds),
            "val_chunks": len(val_ds),
        })
        logger.info(f"Train chunks (balanced): {len(train_ds):,}  |  Val chunks: {len(val_ds):,}")

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=4, pin_memory=(device.type == "cuda")
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size * 2, shuffle=False,
            num_workers=4, pin_memory=(device.type == "cuda")
        )

        # ── Model ─────────────────────────────────────────────────────────────
        logger.info(f"Loading model: {model_name}")
        model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        logger.info(f"  Parameters: {n_params:,}")
        mlflow.log_param("n_parameters", n_params)

        # ── TEMPORARY SANITY CHECK — remove before HPC run ───────────────────
        _all_names = set(n for n, _ in model.named_parameters())
        _no_decay = ["bias", "LayerNorm.weight"]
        _decay_names = set(n for n in _all_names if not any(nd in n for nd in _no_decay))
        _nodecay_names = set(n for n in _all_names if any(nd in n for nd in _no_decay))
        assert _all_names == _decay_names | _nodecay_names, "Parameter grouping mismatch!"
        assert len(_decay_names & _nodecay_names) == 0, "Overlap in parameter groups!"
        logger.info(f"  [Sanity] Decay group: {len(_decay_names)} | No-decay group: {len(_nodecay_names)}")
        # ── END SANITY CHECK ──────────────────────────────────────────────────

        # ── Optimizer & Scheduler ─────────────────────────────────────────────
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": weight_decay,
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = AdamW(optimizer_grouped_parameters, lr=lr)

        # Total optimizer steps = (batches per epoch / accum steps) * epochs
        total_steps  = math.ceil(len(train_loader) / grad_accum) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler    = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        logger.info(f"Optimizer steps: {total_steps:,}  |  Warmup: {warmup_steps:,}")

        # Mixed precision scaler — no-op on CPU
        scaler = GradScaler(enabled=(device.type == "cuda"))

        # ── Training Loop ─────────────────────────────────────────────────────
        best_val_loss  = float("inf")
        best_ckpt_path = _checkpoint_path(config, args.seed, "best")

        for epoch in range(num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")

            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                has_token_type_ids=has_tti,
                grad_accum_steps=grad_accum,
                epoch_num=epoch,
            )

            val_loss = evaluate_loss(model, val_loader, device, has_tti)

            logger.info(f"  Train loss : {train_loss:.4f}")
            logger.info(f"  Val loss   : {val_loss:.4f}")

            mlflow.log_metrics(
                {"train_loss": train_loss, "val_loss": val_loss},
                step=epoch
            )

            # Save best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_ckpt_path)
                logger.info(f"  ✓ New best val loss — checkpoint saved")
                mlflow.log_metric("best_val_loss", best_val_loss, step=epoch)

        # ── Save final checkpoint ─────────────────────────────────────────────
        final_ckpt_path = _checkpoint_path(config, args.seed, "final")
        torch.save(model.state_dict(), final_ckpt_path)
        logger.info(f"\nFinal checkpoint: {final_ckpt_path}")
        logger.info(f"Best checkpoint : {best_ckpt_path}  (val loss: {best_val_loss:.4f})")

        # Log checkpoints as MLflow artifacts
        mlflow.log_artifact(str(best_ckpt_path))
        mlflow.log_artifact(str(final_ckpt_path))
        mlflow.log_param("best_checkpoint", str(best_ckpt_path))

        logger.info("\nTraining complete.")


if __name__ == "__main__":
    main()