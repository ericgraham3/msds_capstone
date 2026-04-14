"""
shap_analysis.py

Token-level SHAP attribution comparing BERT-base, Legal-BERT, and RoBERTa-large
on six curated CUAD contract clause types. Produces per-model HTML heatmap
visualizations and cross-model bar chart figures for the paper's explainability
section.

Research question
-----------------
The aggregate finding across seeds is that BERT-base outperforms Legal-BERT on
CUAD AUPR despite Legal-BERT's domain pretraining, which is counterintuitive.
SHAP attribution is used here to qualitatively explain *why*:
  - Legal-BERT should attend precisely to formulaic legal boilerplate
    (Anti-Assignment, Cap On Liability).
  - BERT-base should handle contextually varied language better
    (Audit Rights, Non-Compete).
  - Post-Termination Services is a diffuse failure case included as a contrast:
    attribution should be spread broadly (no clear signal) for all models.

Methodology
-----------
We use Partition SHAP (shap.Explainer with shap.maskers.Text), which treats
the model as a black box and estimates Shapley values by marginalising out
subsets of context words. The masker splits the context on non-word characters
(whitespace and punctuation) and removes masked words from the string; the
scoring function re-tokenizes the degraded context from scratch each call.

The scoring function returns max(start_logits) + max(end_logits), the same
confidence metric used in evaluate.py. The question is fixed in the closure;
only the context is attributed. Attributions are therefore at the word level
over the contract context only — the more informative dimension for the paper.

Why Partition SHAP over KernelSHAP?
  Partition SHAP exploits the hierarchical structure of text to budget
  max_evals model calls efficiently. KernelSHAP requires O(2^N) coalitions
  to be sampled for N tokens, making it prohibitively slow on 300-500 token
  contexts. Partition SHAP is the recommended approach for transformer text
  attribution in the SHAP documentation (Lundberg & Lee, 2017).

Selected clause types (hard-coded — do not substitute):
  Governing Law              baseline: all models succeed (~85% AUPR)
  Anti-Assignment            Legal-BERT domain pretraining win
  Cap On Liability           Legal-BERT win, larger AUPR delta
  Audit Rights               BERT-base contextual reasoning win
  Non-Compete                BERT-base win; Legal-BERT near-zero AUPR
  Post-Termination Services  failure case: all models ~2% AUPR

Usage:
    python src/shap_analysis.py --seed 42
    python src/shap_analysis.py --seed 42 --max-evals 100   # faster, less accurate

Outputs (all in results/shap/):
    {safe_model}_seed{seed}_{safe_clause}_{safe_contract}.html  -- per-model text heatmap
    combined_{safe_clause}_{safe_contract}.png                  -- 3-model bar chart
    selected_examples.csv                                       -- selection audit trail
"""

import argparse
import logging
import pickle
import re
import time
from pathlib import Path
from typing import Any

# matplotlib.use must be called before pyplot is imported anywhere in the process.
# "Agg" is a non-interactive raster backend — the only safe choice in scripts
# running outside a display server (HPC, SSH sessions).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import shap
import torch
from tqdm import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_NAMES: list[str] = [
    "bert-base-uncased",
    "nlpaueb/legal-bert-base-uncased",
    "roberta-large",
]

# Finalized clause types for the explainability section.
# Selected based on cross-seed mean AUPR, n_pos sufficiency, and narrative balance.
# Do not substitute — see project specification for the rationale behind each.
CLAUSE_TYPES: list[str] = [
    "Governing Law",             # high-confidence baseline — all models succeed
    "Anti-Assignment",           # Legal-BERT domain pretraining win
    "Cap On Liability",          # Legal-BERT win, larger AUPR delta
    "Audit Rights",              # BERT-base contextual reasoning win
    "Non-Compete",               # BERT-base win; Legal-BERT near-zero AUPR
    "Post-Termination Services", # failure case — all models struggle (~2% AUPR)
]

# For Post-Termination, filtering by jaccard >= 0.5 yields very few results
# given the near-zero AUPR; we use has_answer == True instead to find any
# contract that contains the clause in the gold annotation.
POST_TERM_CLAUSE = "Post-Termination Services"

MAX_EXAMPLES_PER_CLAUSE = 2

# Number of model forward passes per batch inside the SHAP scoring function.
# SHAP passes all perturbed inputs at once; we chunk to avoid OOM.
# 8 fits comfortably on a 12 GB GPU; reduce to 4 if you see OOM.
SHAP_BATCH_SIZE = 8

# Number of top tokens (by absolute SHAP value) to show in the combined figure.
TOP_K_TOKENS = 15

# Context window size (words) passed to SHAP. Full contracts can exceed 20 000
# words, but the HuggingFace tokenizer truncates to 512 tokens on every scoring
# call, so any words beyond the truncation boundary are invisible to the model
# and waste SHAP evaluations. 450 words fits comfortably within the 512-token
# budget after the question (~15-20 tokens) and special tokens are prepended.
SHAP_WINDOW_WORDS = 450


# ── Context Windowing ─────────────────────────────────────────────────────────

def extract_centered_window(
    context: str,
    predicted_text: str,
    window_words: int = SHAP_WINDOW_WORDS,
) -> tuple[str, bool]:
    """
    Extract a window of `window_words` whitespace-split words from `context`,
    centered on the predicted answer span where possible.

    SHAP's Partition explainer builds its partition tree over every word in the
    string passed to run_shap(). For long contracts the scoring function still
    truncates to 512 tokens on every call, so words beyond the truncation
    boundary are invisible to the model but still consume SHAP evaluations.
    Windowing eliminates those dead evaluations and makes --max-evals 500
    feasible within a 4-hour SLURM wall clock.

    Algorithm
    ---------
    1. If context is already within budget (len(words) <= window_words), return
       it unchanged. was_centered = True (no-op, counts as "centered").
    2. If predicted_text is non-empty and found in context via str.find():
       a. Count whitespace-delimited words in the prefix up to the match start
          to get center_word_idx.
       b. Take window_words // 2 words before and after; clamp to [0, len(words)]
          and slide start back if the right edge was clamped, so the window is
          always exactly window_words wide (or smaller only at document start).
       was_centered = True.
    3. Otherwise (empty/whitespace predicted_text, or str.find() returned -1):
       return the first window_words words.
       was_centered = False.

    Parameters
    ----------
    context        : full contract context string
    predicted_text : model's predicted answer span (from the results CSV);
                     may be empty string or NaN-coerced string — both treated
                     as missing
    window_words   : target window size in whitespace-split words

    Returns
    -------
    (window_text, was_centered)
        window_text  : extracted substring (words rejoined with single spaces)
        was_centered : True if the window is centered on predicted_text or no
                       truncation was needed; False if fallback to start was used
    """
    words = context.split()

    # Fast path: context already fits in the SHAP budget
    if len(words) <= window_words:
        return context, True

    # Try to center on the predicted answer span
    if predicted_text and predicted_text.strip():
        char_pos = context.find(predicted_text)
        if char_pos >= 0:
            # Count words in the prefix to locate the match in word-index space.
            # split() on the prefix is O(N) but C-speed; a character-walk would
            # be the same complexity with more Python overhead.
            prefix = context[:char_pos]
            center_word_idx = len(prefix.split())

            half  = window_words // 2
            start = max(0, center_word_idx - half)
            end   = min(len(words), start + window_words)
            # If the right edge was clamped, slide start back so the window
            # stays window_words wide rather than silently shrinking.
            start = max(0, end - window_words)

            return " ".join(words[start:end]), True

    # Fallback: predicted_text absent or not found — use document start
    return " ".join(words[:window_words]), False


# ── Path / Name Helpers ───────────────────────────────────────────────────────

def _safe(s: str) -> str:
    """Replace filesystem-unsafe characters with underscores for filenames."""
    return re.sub(r"[/\\:\s]+", "_", s)


def _checkpoint_path(model_name: str, seed: int, results_dir: Path) -> Path:
    """
    Build the 'best' checkpoint path following train.py / evaluate.py convention:
        results/models/<safe_model>_seed<seed>_best.pt
    """
    safe_model = re.sub(r"[/\\]", "-", model_name)
    return results_dir / "models" / f"{safe_model}_seed{seed}_best.pt"


# ── Model & Data Loading ──────────────────────────────────────────────────────

def load_model_and_tokenizer(
    model_name: str,
    seed: int,
    results_dir: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, Any]:
    """
    Load a fine-tuned AutoModelForQuestionAnswering checkpoint and its tokenizer.

    Mirrors evaluate.py exactly: from_pretrained supplies the architecture and
    default weights, then load_state_dict overwrites them with the fine-tuned
    'best' checkpoint (lowest validation loss during training).

    Returns (model, tokenizer) with the model in eval mode on device.
    """
    ckpt_path = _checkpoint_path(model_name, seed, results_dir)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run train.py + evaluate.py for all three models before shap_analysis.py."
        )

    logger.info(f"  {model_name}  <-  {ckpt_path}")
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


def load_raw_examples(pkl_path: Path) -> dict[str, dict]:
    """
    Load raw QA examples saved by data_pipeline.py.

    Mirrors evaluate.py's load_raw_examples(). Raw examples are stored as a
    single pickle.dump of a list (not batched like the chunk files), so one
    load call is sufficient.

    The key field is 'id', which matches the 'example_id' column in the results
    CSVs. example_id encodes both the contract and the clause type:
        example_id = "{contract_title}__{clause_type}"

    Returns dict: example_id -> raw example dict with 'context', 'question', etc.
    """
    logger.info(f"Loading raw QA examples from {pkl_path} ...")
    with open(pkl_path, "rb") as f:
        examples = pickle.load(f)
    index = {ex["id"]: ex for ex in examples}
    logger.info(f"  Loaded {len(index):,} raw QA pairs")
    return index


def load_results_csvs(results_dir: Path, seed: int) -> dict[str, pd.DataFrame]:
    """
    Load per-QA-pair results CSVs for all three models and derive contract_id.

    CSV columns (from evaluate.py): example_id, clause_type, has_answer,
    predicted_text, jaccard, best_score, null_score, n_windows.

    contract_id is not saved directly by evaluate.py, but can be recovered
    from example_id because data_pipeline.py constructs example_id as:
        "{contract_title}__{clause_type}"
    using a double-underscore separator. Splitting on the last __ (rsplit n=1)
    gives the contract title as the cross-clause contract identifier.

    Returns dict: model_name -> DataFrame with contract_id column added.
    """
    dfs: dict[str, pd.DataFrame] = {}
    for model_name in MODEL_NAMES:
        safe_model = re.sub(r"[/\\]", "-", model_name)
        csv_path   = results_dir / "tables" / f"{safe_model}_seed{seed}_results.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Results CSV not found: {csv_path}\n"
                "Run evaluate.py for all three models before shap_analysis.py."
            )
        df = pd.read_csv(csv_path)
        # Derive contract_id by stripping the clause-type suffix.
        # rsplit with n=1 splits only on the rightmost __, preserving any __
        # that may appear inside contract titles themselves.
        df["contract_id"] = df["example_id"].str.rsplit("__", n=1).str[0]
        dfs[model_name]   = df
        logger.info(f"  Loaded {len(df):,} rows -- {csv_path.name}")
    return dfs


# ── Example Selection ─────────────────────────────────────────────────────────

def select_examples(result_dfs: dict[str, pd.DataFrame]) -> list[dict]:
    """
    Select up to MAX_EXAMPLES_PER_CLAUSE contract examples per clause type.

    Strategy:
      1. For each clause type, filter each model's results:
           - Standard clauses       -> jaccard >= 0.5  (confirmed correct prediction)
           - Post-Termination Svcs  -> has_answer == True  (any gold-positive example)
             Reason: with ~2% AUPR across all models, jaccard >= 0.5 yields very few
             contracts shared across all three models. The Post-Termination case is
             included to show diffuse, low-signal attribution as a contrast — we care
             that the gold clause exists, not that any model predicted it well.
      2. Find contract_ids present in all three models' filtered results,
         enabling a true side-by-side attribution comparison on identical text.
      3. Sort by mean best_score (averaged across models) descending.
         Averaging across models gives a balanced ranking that does not favour
         the contract that one model happens to score highest.
      4. Take up to MAX_EXAMPLES_PER_CLAUSE contracts.

    Returns a list of dicts, one per selected (clause_type, contract_id):
        {
            "clause_type": str,
            "contract_id": str,
            "example_id":  str,   # identical across models for same (contract, clause)
            "rows":        {model_name: row_dict, ...},
            "mean_score":  float,
        }
    """
    selected: list[dict] = []

    for clause in CLAUSE_TYPES:

        # ── Filter each model's rows for this clause ──────────────────────────
        filtered: dict[str, pd.DataFrame] = {}
        for model_name, df in result_dfs.items():
            ct_df = df[df["clause_type"] == clause].copy()
            if clause == POST_TERM_CLAUSE:
                # Filter by gold label only — jaccard threshold too strict here
                ct_df = ct_df[ct_df["has_answer"] == True]
            else:
                ct_df = ct_df[ct_df["jaccard"] >= 0.5]
            filtered[model_name] = ct_df

        # ── Find contracts common to all three filtered sets ──────────────────
        contract_sets = [set(df["contract_id"].tolist()) for df in filtered.values()]
        common = contract_sets[0]
        for s in contract_sets[1:]:
            common = common & s

        n_per_model = [len(df) for df in filtered.values()]
        logger.info(
            f"  {clause:35s}  per-model filtered={n_per_model}  "
            f"common_contracts={len(common)}"
        )

        if not common:
            logger.warning(
                f"    No contract_id found in all three models' filtered results "
                f"for '{clause}' -- skipping."
            )
            continue

        # ── Rank by mean best_score across models ─────────────────────────────
        ranked: list[tuple[str, float]] = []
        for cid in common:
            scores = []
            for df in filtered.values():
                row = df[df["contract_id"] == cid]
                if not row.empty:
                    scores.append(float(row.iloc[0]["best_score"]))
            if scores:
                ranked.append((cid, float(np.mean(scores))))

        ranked.sort(key=lambda x: x[1], reverse=True)
        top = ranked[:MAX_EXAMPLES_PER_CLAUSE]

        for contract_id, mean_score in top:
            # example_id is the same across models for the same (contract, clause).
            # Use BERT's row as the canonical source since it always has token_type_ids
            # and therefore the most straightforward encoding.
            bert_df   = filtered["bert-base-uncased"]
            bert_rows = bert_df[bert_df["contract_id"] == contract_id]
            if bert_rows.empty:
                # Shouldn't happen given the set-intersection guarantee above,
                # but guard defensively in case of floating-point contract_id keys.
                continue
            example_id = str(bert_rows.iloc[0]["example_id"])

            rows: dict[str, dict] = {}
            for model_name, df in filtered.items():
                model_row = df[df["contract_id"] == contract_id]
                if not model_row.empty:
                    rows[model_name] = model_row.iloc[0].to_dict()

            selected.append({
                "clause_type": clause,
                "contract_id": contract_id,
                "example_id":  example_id,
                "rows":        rows,
                "mean_score":  mean_score,
            })

    return selected


# ── SHAP Scoring Function ─────────────────────────────────────────────────────

def make_scoring_fn(
    model: torch.nn.Module,
    tokenizer: Any,
    question: str,
    has_tti: bool,
    device: torch.device,
):
    """
    Build the SHAP scoring function for one QA model on one example.

    The returned function accepts a list (or numpy array) of context strings --
    each a masked version of the original context produced by shap.maskers.Text
    -- and returns a 1-D numpy array of scalar scores.

    Score = max(start_logits) + max(end_logits)
    -----------------------------------------------
    This is identical to evaluate.py's best_score metric. It captures the
    model's peak confidence for the most-likely start and end positions.

    Why this score for SHAP?
      We need a single real-valued scalar that increases when the model believes
      the target clause is present. The max(start) + max(end) sum satisfies this:
      when the model is confident, both maxima are large; when the context is
      masked into noise, they shrink toward the null score (logit at CLS position).
      SHAP then measures how much each context word contributes to this confidence.

    Limitation:
      The start and end maxima may occur at different token positions, so the
      score does not correspond to a single coherent span. An alternative is to
      iterate candidate (start, end) pairs to return the best valid span score
      (as extract_best_span() does in evaluate.py), but this adds overhead and
      does not meaningfully change token attributions in practice: the same
      high-signal tokens that drive max(start) tend to also drive the best
      valid span score.

    The function processes inputs in batches of SHAP_BATCH_SIZE. SHAP's Partition
    explainer passes all perturbed inputs at once; batching prevents OOM on GPU
    and reduces Python/tokenizer overhead from O(max_evals) to O(max_evals /
    SHAP_BATCH_SIZE) tokenizer calls.
    """
    def _score(texts) -> np.ndarray:
        # Normalise input — SHAP may pass a numpy array of strings or a plain list
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        if isinstance(texts, str):
            texts = [texts]

        all_scores: list[float] = []

        for i in range(0, len(texts), SHAP_BATCH_SIZE):
            batch = texts[i : i + SHAP_BATCH_SIZE]

            # Re-tokenize each masked context with the fixed question prepended.
            # truncation="only_second" preserves the full question and truncates
            # only the context if the combined length exceeds 512 tokens.
            # This matches the truncation strategy used by data_pipeline.py.
            encoding = tokenizer(
                [question] * len(batch),
                list(batch),
                max_length=512,
                truncation="only_second",
                padding="max_length",
                return_tensors="pt",
            )

            inputs = {k: v.to(device) for k, v in encoding.items()}

            # RoBERTa does not use token_type_ids; omit it to avoid a model error.
            # Mirrors the has_tti guard in evaluate.py's run_inference().
            if not has_tti:
                inputs.pop("token_type_ids", None)

            with torch.no_grad():
                outputs = model(**inputs)

            # max over sequence-length dim for each item in the batch
            batch_scores = (
                outputs.start_logits.max(dim=-1).values
                + outputs.end_logits.max(dim=-1).values
            ).cpu().numpy()

            all_scores.extend(batch_scores.tolist())

        return np.array(all_scores, dtype=np.float64)

    return _score


# ── SHAP Execution ────────────────────────────────────────────────────────────

def run_shap(
    model: torch.nn.Module,
    tokenizer: Any,
    context: str,
    question: str,
    has_tti: bool,
    device: torch.device,
    max_evals: int,
) -> shap.Explanation:
    """
    Run Partition SHAP on a single contract context for one model.

    Setup
    -----
    masker = shap.maskers.Text(r"\W+")
        Splits the context on non-word characters (whitespace and punctuation),
        giving one mask unit per word. When a word is masked, it is removed from
        the string. The scoring function then re-tokenizes the modified context
        with the model's native HuggingFace tokenizer, so the model always sees
        a properly tokenized input regardless of which words are absent.

        Why regex instead of passing the HuggingFace tokenizer directly?
        shap.maskers.Text(tokenizer) is supported but uses the tokenizer to
        produce subword mask units, which can interact poorly with the masker's
        internal string-reassembly logic across SHAP versions. The regex approach
        is the canonical example in the SHAP documentation for transformer models,
        gives interpretable word-level attributions, and is version-robust.

    explainer = shap.Explainer(scoring_fn, masker)
        Dispatches to shap.explainers.Partition (the default for Text maskers).
        Partition SHAP walks the partition tree and estimates Shapley values by
        measuring the score change when each word is added to a growing coalition
        of unmasked words.

    Why Partition SHAP over KernelSHAP?
        KernelSHAP samples random coalitions and requires O(max_evals) calls
        regardless, but converges slowly without exploiting input structure.
        Partition SHAP uses the hierarchical tree to achieve structured coverage
        of the input space, giving better attribution quality per model call.
        It is the standard recommendation for HuggingFace transformer attribution
        in the SHAP documentation.

    Parameters
    ----------
    max_evals : int
        Number of model calls SHAP may make per (example, model) pair.
        Higher = more accurate Shapley values, proportionally slower.
        200 gives illustration-quality results; 500+ for publication-quality.

    Returns
    -------
    shap.Explanation with:
        .values      -- 1-D array of Shapley values, one per masked token unit
        .data        -- tuple of token strings corresponding to .values
        .base_values -- expected score when the full context is masked (baseline)
    """
    scoring_fn = make_scoring_fn(model, tokenizer, question, has_tti, device)
    # r"\W+" splits on non-word characters (whitespace + punctuation), giving
    # word-level attribution units. See docstring above for why we use the
    # regex masker rather than passing the HuggingFace tokenizer directly.
    masker    = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(scoring_fn, masker, seed=42)

    # Pass context as a length-1 list; result has shape (1, num_tokens).
    # Index [0] extracts the Explanation for the single input.
    shap_values = explainer([context], max_evals=max_evals)
    return shap_values[0]


# ── Visualisation ─────────────────────────────────────────────────────────────

def save_text_html(shap_val: shap.Explanation, out_path: Path) -> None:
    """
    Save a shap.plots.text() token heatmap to an HTML file.

    shap.plots.text() produces an interactive visualisation where:
      - Red tokens pushed the model's confidence score up (evidence of clause).
      - Blue tokens pushed the score down (evidence against or noise).

    In a script context (non-notebook), display=False prevents a GUI popup.
    The return value is either a raw HTML string or an IPython HTML wrapper
    object; both cases are handled for robustness across SHAP versions.
    """
    result = shap.plots.text(shap_val, display=False)

    # IPython wraps the raw HTML string in an HTML object; unwrap if needed
    if hasattr(result, "data"):
        html_str = result.data
    elif isinstance(result, str):
        html_str = result
    else:
        html_str = str(result)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_str)


def save_combined_figure(
    shap_values: dict[str, shap.Explanation],
    clause_type: str,
    contract_id: str,
    out_path: Path,
    top_k: int = TOP_K_TOKENS,
) -> None:
    """
    Create and save a combined matplotlib figure comparing all three models
    on the same contract example.

    Layout: 1 row x 3 columns (one subplot per model).
    Each cell is a horizontal bar chart of the top-k tokens by absolute SHAP
    value, coloured by sign (red = positive, blue = negative).

    Scale note:
      Because all three models use the same scoring function
      (max(start_logits) + max(end_logits)), the SHAP values share the same
      units and can be meaningfully compared across subplots. Wider bars =
      stronger influence. Concentrated positive attribution = the model found
      a clear clause signal. Diffuse spread = low-signal / uncertain.

    This produces a static figure suitable for inclusion in the paper (150 dpi).
    """
    n_models   = len(MODEL_NAMES)
    fig_height = max(5, top_k * 0.38)
    fig, axes  = plt.subplots(1, n_models, figsize=(6 * n_models, fig_height))

    short_cid = contract_id[:65] + ("..." if len(contract_id) > 65 else "")
    fig.suptitle(
        f"SHAP Attribution  --  {clause_type}\n{short_cid}",
        fontsize=12, y=1.02,
    )

    for ax, model_name in zip(axes, MODEL_NAMES):
        display_name = model_name.split("/")[-1]

        if model_name not in shap_values:
            ax.set_title(display_name, fontsize=10)
            ax.text(0.5, 0.5, "SHAP not available", ha="center", va="center",
                    transform=ax.transAxes, color="grey")
            ax.axis("off")
            continue

        sv     = shap_values[model_name]
        values = np.asarray(sv.values)
        # Cast to str: sv.data can be a tuple, list, or numpy array of objects
        # depending on SHAP version; str() ensures clean string labels in the plot.
        tokens = [str(t) for t in sv.data]

        if values.ndim > 1:
            # Defensive: flatten in case SHAP returns a 2D array for multi-output
            values = values.ravel()[: len(tokens)]

        # Pick top-k by absolute value, then re-sort ascending for display
        # (most positive bar at the top of the chart)
        pairs = sorted(zip(tokens, values), key=lambda x: abs(x[1]), reverse=True)
        pairs = pairs[:top_k]
        pairs.sort(key=lambda x: x[1])

        words  = [p[0] for p in pairs]
        vals   = [p[1] for p in pairs]
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in vals]

        ax.barh(range(len(words)), vals, color=colors, edgecolor="none", height=0.72)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=8)
        ax.axvline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.6)
        ax.set_xlabel("SHAP value", fontsize=8)
        ax.set_title(display_name, fontsize=10)

        # Base value annotation: the expected score when the entire context is
        # masked. A higher base value means the question alone already drives
        # confidence — typical for Governing Law where the question text is
        # highly distinctive.
        ax.text(
            0.97, 0.02,
            f"base={float(sv.base_values):.2f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="grey",
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved combined figure: {out_path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Token-level SHAP attribution for CUAD clause classification"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Seed used to select the checkpoint (must match an evaluated seed, default: 42)",
    )
    parser.add_argument(
        "--max-evals", type=int, default=200,
        dest="max_evals",
        help=(
            "SHAP model evaluations per (example, model) pair. "
            "Higher = more accurate but proportionally slower. "
            "200 gives illustration-quality results; 500+ for publication-quality. "
            "(default: 200)"
        ),
    )
    parser.add_argument(
        "--results-dir", default="results", dest="results_dir",
        help="Root results directory containing models/ and tables/ (default: results)",
    )
    parser.add_argument(
        "--data-dir", default="data/processed", dest="data_dir",
        help="Directory containing test_raw.pkl (default: data/processed)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    data_dir    = Path(args.data_dir)
    shap_dir    = results_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device      : {device}")
    logger.info(f"Seed        : {args.seed}")
    logger.info(f"Max evals   : {args.max_evals}")
    logger.info(f"Output dir  : {shap_dir}")

    # ── Timing estimate ───────────────────────────────────────────────────────
    # RoBERTa-large is ~3-4x slower per forward pass than BERT-base / Legal-BERT
    # (~400ms vs ~100ms per batch of 8 on a modern GPU). The estimate below
    # accounts for this. Pad your SLURM request to at least 2x the GPU estimate.
    n_ex      = len(CLAUSE_TYPES) * MAX_EXAMPLES_PER_CLAUSE   # worst case
    n_fwd     = n_ex * args.max_evals / SHAP_BATCH_SIZE        # per model
    # Small models (BERT-base, Legal-BERT): ~100ms/batch GPU, ~2s/batch CPU
    # Large model  (RoBERTa-large):         ~400ms/batch GPU, ~8s/batch CPU
    est_gpu_min = (n_fwd * 0.10 + n_fwd * 0.10 + n_fwd * 0.40) / 60
    est_cpu_min = (n_fwd * 2.0  + n_fwd * 2.0  + n_fwd * 8.0 ) / 60
    slurm_min   = max(est_gpu_min * 2.5, 45)   # at least 45 min for safety
    logger.warning(
        "\n%s\n"
        "  SHAP TIMING ESTIMATE (worst case)\n"
        "  Max examples    : %d  (%d/clause x %d clauses)\n"
        "  Scoring calls   : ~%s total  (%d/run x %d models)\n"
        "  Fwd passes/model: ~%.0f  (batched, batch_size=%d)\n"
        "  Est. GPU time   : ~%.0f min  (small ~100ms/batch, RoBERTa ~400ms)\n"
        "  Est. CPU time   : ~%.0f min  (small ~2s/batch, RoBERTa ~8s)\n"
        "  SLURM request   : at least %.0f min on GPU to be safe.\n"
        "  Pass --max-evals 100 to cut runtime ~2x.\n"
        "%s",
        "=" * 62,
        n_ex, MAX_EXAMPLES_PER_CLAUSE, len(CLAUSE_TYPES),
        f"{n_ex * len(MODEL_NAMES) * args.max_evals:,}", args.max_evals, len(MODEL_NAMES),
        n_fwd, SHAP_BATCH_SIZE,
        est_gpu_min, est_cpu_min, slurm_min,
        "=" * 62,
    )

    # ── Load results CSVs ─────────────────────────────────────────────────────
    logger.info("\nLoading evaluation results ...")
    result_dfs = load_results_csvs(results_dir, args.seed)

    # ── Select examples ───────────────────────────────────────────────────────
    logger.info("\nSelecting examples ...")
    selected = select_examples(result_dfs)

    if not selected:
        logger.error(
            "No examples could be selected. Verify that:\n"
            "  1. evaluate.py was run for all three models with --seed %d\n"
            "  2. Results CSVs contain predictions for the target clause types\n"
            "  3. At least one contract appears in all three models' filtered results",
            args.seed,
        )
        return

    # ── Log and save selection table ──────────────────────────────────────────
    selection_records: list[dict] = []
    for ex in selected:
        for model_name, row in ex["rows"].items():
            selection_records.append({
                "clause_type":    ex["clause_type"],
                "contract_id":    str(ex["contract_id"])[:70],
                "example_id":     str(ex["example_id"])[:70],
                "model":          model_name,
                "jaccard":        round(float(row.get("jaccard", 0.0)), 3),
                "best_score":     round(float(row.get("best_score", 0.0)), 3),
                "predicted_text": str(row.get("predicted_text", ""))[:70],
            })

    sel_df  = pd.DataFrame(selection_records)
    sel_csv = shap_dir / "selected_examples.csv"
    sel_df.to_csv(sel_csv, index=False)

    logger.info("\n%s", "-" * 62)
    logger.info("  SELECTED EXAMPLES")
    logger.info("%s", "-" * 62)
    for ex in selected:
        logger.info(
            "  %-35s  |  %s",
            ex["clause_type"],
            str(ex["contract_id"])[:50],
        )
    logger.info("  Total: %d examples across %d clause types", len(selected), len(CLAUSE_TYPES))
    logger.info("  Selection table: %s", sel_csv)
    logger.info("%s\n", "-" * 62)

    # ── Load raw examples ─────────────────────────────────────────────────────
    raw_pkl      = data_dir / "test_raw.pkl"
    raw_examples = load_raw_examples(raw_pkl)

    # ── Pre-fetch context and question for all selected examples ──────────────
    # Validates every example_id against test_raw.pkl before any SHAP run starts,
    # so a missing key doesn't abort the job mid-way through an expensive pass.
    logger.info("Retrieving context and question for selected examples ...")
    examples_ready: list[dict] = []
    for ex in selected:
        raw_ex = raw_examples.get(ex["example_id"])
        if raw_ex is None:
            logger.warning(
                "  example_id '%s...' not found in test_raw.pkl -- skipping.\n"
                "  Verify that test_raw.pkl corresponds to the same data split "
                "used to produce the results CSVs.",
                str(ex["example_id"])[:60],
            )
            continue
        context  = raw_ex["context"]
        question = raw_ex["question"]
        orig_words = len(context.split())
        logger.info(
            "  %-35s  %d words  |  %s ...",
            ex["clause_type"], orig_words, question[:55],
        )

        # ── Window context around predicted answer ────────────────────────────
        # predicted_text is available from the results CSV for any model;
        # BERT's row is the canonical source (same priority as example_id
        # extraction). Fall back to other models if BERT's text is missing/NaN.
        predicted_text = ""
        for _src in MODEL_NAMES:
            _raw_pt = ex["rows"].get(_src, {}).get("predicted_text", "")
            # pandas read_csv can produce float NaN for empty cells; guard both
            if _raw_pt and str(_raw_pt).strip() and str(_raw_pt).lower() != "nan":
                predicted_text = str(_raw_pt).strip()
                break

        context, was_centered = extract_centered_window(context, predicted_text)
        window_words = len(context.split())

        if orig_words <= SHAP_WINDOW_WORDS:
            logger.info(
                "    Context windowed: %d -> %d words (no truncation needed)",
                orig_words, window_words,
            )
        elif was_centered:
            logger.info(
                "    Context windowed: %d -> %d words (answer-centered)",
                orig_words, window_words,
            )
        else:
            logger.info(
                "    Context windowed: %d -> %d words (fallback: predicted_text not found)",
                orig_words, window_words,
            )

        examples_ready.append({**ex, "context": context, "question": question})

    if not examples_ready:
        logger.error("No examples could be matched to test_raw.pkl — aborting.")
        return

    # ── Run SHAP: one model at a time ─────────────────────────────────────────
    # Loading all three models simultaneously would require ~2.3 GB VRAM
    # (BERT-base ~440 MB, Legal-BERT ~440 MB, RoBERTa-large ~1.4 GB), which may
    # exceed the available budget on shared HPC nodes. Loading and unloading one
    # model at a time peaks at ~1.4 GB (RoBERTa's pass) and is always safe.
    # SHAP Explanation objects (.values, .data, .base_values) are numpy arrays
    # and do not hold GPU tensors, so they survive the model unload intact.
    logger.info(
        "\nRunning SHAP on %d example(s) x %d models ...",
        len(examples_ready), len(MODEL_NAMES),
    )
    t_total = time.time()

    # Collects completed SHAP Explanations for combined figure generation.
    # Key: (clause_type, contract_id) -> {model_name: Explanation}
    all_shap: dict[tuple, dict[str, shap.Explanation]] = {}

    for model_name in MODEL_NAMES:
        logger.info("\nLoading %s ...", model_name)
        model, tokenizer = load_model_and_tokenizer(
            model_name, args.seed, results_dir, device
        )
        # RoBERTa does not use token_type_ids — detected by name, matching
        # the has_token_type_ids guard in evaluate.py and train.py.
        has_tti    = "roberta" not in model_name.lower()
        safe_model = re.sub(r"[/\\]", "-", model_name)

        for ex in tqdm(
            examples_ready,
            desc=f"  {model_name.split('/')[-1][:22]}",
            leave=True,
            unit="ex",
        ):
            clause   = ex["clause_type"]
            cid      = ex["contract_id"]
            context  = ex["context"]
            question = ex["question"]
            safe_ct  = _safe(clause)
            safe_cid = _safe(str(cid))[:50]

            t_ex = time.time()
            try:
                sv = run_shap(
                    model=model,
                    tokenizer=tokenizer,
                    context=context,
                    question=question,
                    has_tti=has_tti,
                    device=device,
                    max_evals=args.max_evals,
                )
            except Exception as exc:
                logger.error(
                    "    SHAP failed -- %s / %s: %s",
                    model_name.split("/")[-1], clause, exc,
                )
                continue

            elapsed = time.time() - t_ex
            logger.info(
                "    %-22s  %-30s  %.1fs  (%d tokens)",
                model_name.split("/")[-1], clause, elapsed, len(sv.values),
            )

            # Store for combined figure (all models needed before we can plot)
            key = (clause, str(cid))
            all_shap.setdefault(key, {})[model_name] = sv

            # Save per-model HTML immediately — partial results are preserved
            # even if a later model or example fails.
            html_path = (
                shap_dir / f"{safe_model}_seed{args.seed}_{safe_ct}_{safe_cid}.html"
            )
            try:
                save_text_html(sv, html_path)
            except Exception as exc:
                # Non-fatal: can fail in some SHAP/IPython version combinations.
                logger.warning(
                    "    HTML save failed for %s: %s",
                    model_name.split("/")[-1], exc,
                )

        # Unload before loading the next model to keep GPU memory bounded.
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("  Unloaded %s", model_name)

    # ── Save combined figures ─────────────────────────────────────────────────
    # Done after all models complete so each figure can show all three panels.
    # save_combined_figure handles partially-complete dicts gracefully —
    # any missing model gets a "SHAP not available" panel rather than an error.
    logger.info("\nSaving combined figures ...")
    for ex in examples_ready:
        clause   = ex["clause_type"]
        cid      = ex["contract_id"]
        key      = (clause, str(cid))
        safe_ct  = _safe(clause)
        safe_cid = _safe(str(cid))[:50]

        example_shap = all_shap.get(key, {})
        if not example_shap:
            logger.warning(
                "  No SHAP values for '%s' / '%s' -- skipping combined figure.",
                clause, str(cid)[:50],
            )
            continue

        fig_path = shap_dir / f"combined_{safe_ct}_{safe_cid}.png"
        try:
            save_combined_figure(example_shap, clause, str(cid), fig_path)
            n_panels = len(example_shap)
            if n_panels < len(MODEL_NAMES):
                logger.warning(
                    "  Combined figure for '%s' has only %d/%d model panels.",
                    clause, n_panels, len(MODEL_NAMES),
                )
        except Exception as exc:
            logger.warning("  Combined figure failed for '%s': %s", clause, exc)

    elapsed_total = time.time() - t_total
    logger.info(
        "\nSHAP analysis complete in %.1f min.  All outputs in %s",
        elapsed_total / 60, shap_dir,
    )


if __name__ == "__main__":
    main()
