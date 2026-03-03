"""
Future Lens Experiment: Detecting Non-Compositional Phrases
============================================================
Uses Future Lens linear probing to measure how well hidden states at the
last prefix token predict future continuation tokens across different phrase types.

Approach:
1. Load GPT-J-6B and extract hidden states at all 28 layers
2. For each phrase, measure predictability of continuation from prefix hidden states
3. Compare non-compositional vs compositional phrases
4. Analyze layer-wise patterns

Methods used:
- Logit Lens: Apply unembedding (LayerNorm + LM Head) directly to hidden states
- Linear Probe: Train linear mapping from source layer hidden state to target layer hidden state
- Full Model: Standard next-token prediction as upper bound baseline
"""

import os
import sys
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda:0"
MODEL_NAME = "EleutherAI/gpt-j-6b"
NUM_LAYERS = 28
HIDDEN_DIM = 4096

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
DATASETS_DIR = PROJECT_ROOT / "datasets"


def load_model():
    """Load GPT-J-6B model and tokenizer."""
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Load in float32 to avoid dtype issues with decoder
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Decoder: LayerNorm + LM Head (in float32 since model is float32)
    decoder = torch.nn.Sequential(
        model.transformer.ln_f,
        model.lm_head,
    )
    print(f"Model loaded on {DEVICE}. Params: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B")
    return model, tokenizer, decoder


def get_hidden_states(model, tokenizer, text, device=DEVICE):
    """Extract hidden states from all layers for a given text.

    Returns:
        hidden_states: tensor of shape (num_layers+1, seq_len, hidden_dim)
                       Index 0 = embedding layer, 1-28 = transformer layers
    """
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    # outputs.hidden_states is a tuple of (num_layers+1) tensors, each (1, seq_len, hidden_dim)
    # Index 0 = embedding, 1 = after layer 0, ..., 28 = after layer 27
    hs = torch.stack([h.squeeze(0) for h in outputs.hidden_states])  # (29, seq_len, hidden_dim)
    return hs, inputs["input_ids"].squeeze(0), outputs.logits.squeeze(0)


def logit_lens_predict(decoder, hidden_state, top_k=10):
    """Apply logit lens: decode hidden state to token predictions.

    Args:
        decoder: LayerNorm + LM Head
        hidden_state: tensor of shape (hidden_dim,)
        top_k: number of top predictions to return

    Returns:
        top_tokens: list of (token_id, probability) tuples
    """
    with torch.no_grad():
        logits = decoder(hidden_state.unsqueeze(0).float())  # (1, vocab_size)
        probs = F.softmax(logits, dim=-1).squeeze(0)
        top_probs, top_ids = probs.topk(top_k)
    return list(zip(top_ids.tolist(), top_probs.tolist()))


def compute_phrase_predictability(model, tokenizer, decoder, prefix, continuation,
                                  device=DEVICE):
    """Compute Future Lens predictability for a phrase.

    For each layer, uses the logit lens to predict the continuation token(s)
    from the hidden state at the last prefix token.

    Args:
        prefix: The prefix text (e.g., "kicked the")
        continuation: The continuation text (e.g., "bucket")

    Returns:
        dict with per-layer predictions and metrics
    """
    full_text = prefix + " " + continuation

    # Tokenize separately to find boundary
    prefix_tokens = tokenizer.encode(prefix)
    full_tokens = tokenizer.encode(full_text)
    continuation_tokens = full_tokens[len(prefix_tokens):]

    if len(continuation_tokens) == 0:
        # Sometimes tokenization changes at the boundary; try with space
        prefix_with_space = prefix + " "
        prefix_tokens_sp = tokenizer.encode(prefix_with_space)
        continuation_tokens = full_tokens[len(prefix_tokens_sp):]
        if len(continuation_tokens) == 0:
            return None

    # Get hidden states for full text
    hs, input_ids, full_logits = get_hidden_states(model, tokenizer, full_text, device)

    # Position of last prefix token (0-indexed)
    last_prefix_pos = len(prefix_tokens) - 1

    # Target: first continuation token
    target_token_id = continuation_tokens[0]

    results = {
        "prefix": prefix,
        "continuation": continuation,
        "full_text": full_text,
        "prefix_len_tokens": len(prefix_tokens),
        "continuation_len_tokens": len(continuation_tokens),
        "target_token_id": target_token_id,
        "target_token_str": tokenizer.decode([target_token_id]),
        "layer_results": [],
    }

    # For each layer, predict from hidden state at last prefix position
    for layer_idx in range(NUM_LAYERS + 1):  # 0=embedding, 1-28=layers
        hs_at_pos = hs[layer_idx, last_prefix_pos, :]  # (hidden_dim,)

        top_preds = logit_lens_predict(decoder, hs_at_pos, top_k=10)
        top_token_ids = [t[0] for t in top_preds]
        top_probs = [t[1] for t in top_preds]

        # Check if target is in top-k
        precision_at_1 = 1.0 if top_token_ids[0] == target_token_id else 0.0
        precision_at_5 = 1.0 if target_token_id in top_token_ids[:5] else 0.0
        precision_at_10 = 1.0 if target_token_id in top_token_ids[:10] else 0.0

        # Get probability assigned to target token
        with torch.no_grad():
            logits = decoder(hs_at_pos.unsqueeze(0).float())
            probs = F.softmax(logits, dim=-1).squeeze(0)
            target_prob = probs[target_token_id].item()

        layer_result = {
            "layer": layer_idx,
            "precision_at_1": precision_at_1,
            "precision_at_5": precision_at_5,
            "precision_at_10": precision_at_10,
            "target_prob": target_prob,
            "top1_token": tokenizer.decode([top_token_ids[0]]),
            "top1_prob": top_probs[0],
        }
        results["layer_results"].append(layer_result)

    # Also get full model prediction (standard next-token at last prefix position)
    full_model_logits = full_logits[last_prefix_pos, :]
    full_model_probs = F.softmax(full_model_logits.float(), dim=-1)
    full_model_target_prob = full_model_probs[target_token_id].item()
    full_model_top1 = full_model_probs.argmax().item()
    results["full_model_target_prob"] = full_model_target_prob
    results["full_model_precision_at_1"] = 1.0 if full_model_top1 == target_token_id else 0.0
    results["full_model_top1_token"] = tokenizer.decode([full_model_top1])

    # Future token prediction (N=2, N=3): predict tokens beyond the first continuation token
    for n_ahead in [2, 3]:
        if n_ahead <= len(continuation_tokens):
            future_target_id = continuation_tokens[n_ahead - 1]
            # Use hidden state at position last_prefix_pos to predict token at last_prefix_pos + n_ahead
            # For logit lens, this is the same hidden state but different target
            future_results = []
            for layer_idx in range(NUM_LAYERS + 1):
                hs_at_pos = hs[layer_idx, last_prefix_pos, :]
                with torch.no_grad():
                    logits = decoder(hs_at_pos.unsqueeze(0).float())
                    probs = F.softmax(logits, dim=-1).squeeze(0)
                    top1_id = probs.argmax().item()
                future_results.append({
                    "layer": layer_idx,
                    "precision_at_1": 1.0 if top1_id == future_target_id else 0.0,
                    "target_prob": probs[future_target_id].item(),
                })
            results[f"n{n_ahead}_layer_results"] = future_results
            results[f"n{n_ahead}_target_token"] = tokenizer.decode([future_target_id])

    return results


def compute_future_lens_with_linear_probe(model, tokenizer, decoder, prefix, continuation,
                                           linear_probes, device=DEVICE):
    """Compute Future Lens predictability using trained linear probes.

    Linear probes map: hidden_state[source_layer, last_prefix_pos] -> hidden_state[target_layer, target_pos]
    Then we decode the predicted hidden state with the logit lens.

    Args:
        linear_probes: dict mapping (source_layer, target_offset) -> LinearModel

    Returns:
        dict with per-layer, per-probe predictions
    """
    full_text = prefix + " " + continuation

    prefix_tokens = tokenizer.encode(prefix)
    full_tokens = tokenizer.encode(full_text)
    continuation_tokens = full_tokens[len(prefix_tokens):]

    if len(continuation_tokens) == 0:
        prefix_with_space = prefix + " "
        prefix_tokens_sp = tokenizer.encode(prefix_with_space)
        continuation_tokens = full_tokens[len(prefix_tokens_sp):]
        if len(continuation_tokens) == 0:
            return None

    hs, input_ids, full_logits = get_hidden_states(model, tokenizer, full_text, device)
    last_prefix_pos = len(prefix_tokens) - 1
    target_token_id = continuation_tokens[0]

    results = {
        "prefix": prefix,
        "continuation": continuation,
        "target_token_id": target_token_id,
        "probe_results": {},
    }

    for (src_layer, tgt_offset), probe in linear_probes.items():
        source_hs = hs[src_layer, last_prefix_pos, :].float()  # (hidden_dim,)
        with torch.no_grad():
            predicted_hs = probe(source_hs.unsqueeze(0))  # (1, hidden_dim)
            logits = decoder(predicted_hs)  # (1, vocab_size)
            probs = F.softmax(logits, dim=-1).squeeze(0)
            top1_id = probs.argmax().item()
            target_prob = probs[target_token_id].item()

        results["probe_results"][(src_layer, tgt_offset)] = {
            "precision_at_1": 1.0 if top1_id == target_token_id else 0.0,
            "target_prob": target_prob,
            "top1_token": tokenizer.decode([top1_id]),
        }

    return results


def train_linear_probes(model, tokenizer, training_data_path, layers_to_probe,
                        num_samples=2000, device=DEVICE):
    """Train linear probes that map hidden states from one layer to the last layer.

    For each source layer, trains a linear model:
        h_source[layer_l, pos_t] -> h_target[layer_27, pos_t+1]

    Uses SVD-based closed-form solution (following Future Lens).

    Args:
        training_data_path: Path to CSV with decoded_prefix, decoded_phrase columns
        layers_to_probe: List of source layer indices to train probes for
        num_samples: Number of training samples

    Returns:
        dict mapping source_layer -> trained LinearModel
    """
    print(f"Training linear probes on {num_samples} samples...")
    df = pd.read_csv(training_data_path)
    if len(df) > num_samples:
        df = df.sample(n=num_samples, random_state=SEED)

    # Collect hidden states
    source_hs_by_layer = {l: [] for l in layers_to_probe}
    target_hs_list = []

    skipped = 0
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting hidden states"):
        prefix = str(row.get("decoded_prefix", row.get("prefix", "")))
        phrase = str(row.get("decoded_phrase", row.get("continuation", "")))
        full_text = "<|endoftext|>" + prefix + phrase

        prefix_with_bos = "<|endoftext|>" + prefix
        prefix_tokens = tokenizer.encode(prefix_with_bos)
        full_tokens = tokenizer.encode(full_text)

        if len(full_tokens) > 1024:
            full_text = tokenizer.decode(full_tokens[-1024:])
            prefix_tokens = tokenizer.encode(prefix_with_bos)
            full_tokens = tokenizer.encode(full_text)

        continuation_tokens = full_tokens[len(prefix_tokens):]
        if len(continuation_tokens) == 0:
            skipped += 1
            continue

        last_prefix_pos = len(prefix_tokens) - 1
        # Target: hidden state at first continuation token position, last layer
        target_pos = last_prefix_pos + 1

        try:
            hs, _, _ = get_hidden_states(model, tokenizer, full_text, device)
        except Exception as e:
            skipped += 1
            continue

        if target_pos >= hs.shape[1]:
            skipped += 1
            continue

        for layer in layers_to_probe:
            source_hs_by_layer[layer].append(hs[layer, last_prefix_pos, :].float().cpu())
        target_hs_list.append(hs[NUM_LAYERS, target_pos, :].float().cpu())  # Last layer, next token pos

    print(f"Collected {len(target_hs_list)} samples (skipped {skipped})")

    if len(target_hs_list) < 50:
        print("WARNING: Too few training samples!")
        return {}

    # Train probes using SVD
    Y = torch.stack(target_hs_list).to(device)  # (N, hidden_dim)
    probes = {}

    for layer in layers_to_probe:
        X = torch.stack(source_hs_by_layer[layer]).to(device)  # (N, hidden_dim)

        # Center data
        X_mean = X.mean(dim=0)
        Y_mean = Y.mean(dim=0)
        X_c = X - X_mean
        Y_c = Y - Y_mean

        # SVD solution: A = X_pinv @ Y
        U, S, Vt = torch.linalg.svd(X_c, full_matrices=False)
        S_inv = torch.where(S > 1e-5, 1.0 / S, torch.zeros_like(S))
        X_pinv = Vt.T @ torch.diag(S_inv) @ U.T
        A = X_pinv @ Y_c
        b = Y_mean - X_mean @ A

        # Create linear model with solved weights
        probe = nn.Linear(HIDDEN_DIM, HIDDEN_DIM).to(device)
        with torch.no_grad():
            probe.weight.copy_(A.T)
            probe.bias.copy_(b)
        probe.eval()
        probes[layer] = probe

        # Quick accuracy check on training data
        with torch.no_grad():
            pred_Y = probe(X)
        residual = (pred_Y - Y).norm() / Y.norm()
        print(f"  Layer {layer}: probe trained, relative residual = {residual:.4f}")

    return probes


def load_custom_eval_dataset():
    """Load the custom evaluation dataset (60 phrases, 5 categories)."""
    path = DATASETS_DIR / "noncomp_phrases_eval.json"
    with open(path) as f:
        data = json.load(f)
    return data


def load_idiomem_dataset():
    """Load the IDIOMEM dataset (852 idioms)."""
    path = DATASETS_DIR / "idiomem.jsonl"
    idioms = []
    with open(path) as f:
        for line in f:
            idioms.append(json.loads(line))
    return idioms


def prepare_idiomem_phrases(idioms, tokenizer):
    """Convert IDIOMEM idioms into prefix/continuation pairs.

    For each idiom, split into prefix (all but last word) and continuation (last word).
    """
    phrases = []
    for idiom_data in idioms:
        idiom = idiom_data["idiom"]
        words = idiom.strip().split()
        if len(words) < 2:
            continue
        prefix = " ".join(words[:-1])
        continuation = words[-1]
        phrases.append({
            "prefix": prefix,
            "continuation": continuation,
            "full_phrase": idiom,
            "category": "idiom_idiomem",
            "compositionality": "non-compositional",
            "source": idiom_data.get("source", "unknown"),
            "hard_to_guess": idiom_data.get("hard_to_guess", None),
        })
    return phrases


def run_logit_lens_experiment(model, tokenizer, decoder, phrases, desc=""):
    """Run logit lens experiment on a set of phrases.

    For each phrase, compute per-layer predictability of continuation from prefix hidden states.
    """
    all_results = []
    for phrase in tqdm(phrases, desc=f"Logit lens {desc}"):
        result = compute_phrase_predictability(
            model, tokenizer, decoder,
            phrase["prefix"], phrase["continuation"]
        )
        if result is None:
            continue
        result["category"] = phrase.get("category", "unknown")
        result["compositionality"] = phrase.get("compositionality", "unknown")
        result["full_phrase"] = phrase.get("full_phrase", "")
        all_results.append(result)
    return all_results


def run_probe_experiment(model, tokenizer, decoder, phrases, probes, desc=""):
    """Run linear probe experiment on a set of phrases."""
    linear_probes_dict = {(layer, 1): probe for layer, probe in probes.items()}
    all_results = []
    for phrase in tqdm(phrases, desc=f"Probe {desc}"):
        result = compute_future_lens_with_linear_probe(
            model, tokenizer, decoder,
            phrase["prefix"], phrase["continuation"],
            linear_probes_dict
        )
        if result is None:
            continue
        result["category"] = phrase.get("category", "unknown")
        result["compositionality"] = phrase.get("compositionality", "unknown")
        result["full_phrase"] = phrase.get("full_phrase", "")
        all_results.append(result)
    return all_results


def extract_metrics_from_results(logit_results):
    """Convert raw results into a flat DataFrame for analysis."""
    rows = []
    for result in logit_results:
        base = {
            "prefix": result["prefix"],
            "continuation": result["continuation"],
            "full_phrase": result.get("full_phrase", ""),
            "category": result["category"],
            "compositionality": result["compositionality"],
            "prefix_len_tokens": result["prefix_len_tokens"],
            "continuation_len_tokens": result["continuation_len_tokens"],
            "target_token": result["target_token_str"],
            "full_model_target_prob": result["full_model_target_prob"],
            "full_model_precision_at_1": result["full_model_precision_at_1"],
        }

        # Per-layer metrics for N=1
        for lr in result["layer_results"]:
            layer = lr["layer"]
            base[f"layer_{layer}_p1"] = lr["precision_at_1"]
            base[f"layer_{layer}_p5"] = lr["precision_at_5"]
            base[f"layer_{layer}_target_prob"] = lr["target_prob"]

        # Aggregate metrics
        p1_values = [lr["precision_at_1"] for lr in result["layer_results"]]
        prob_values = [lr["target_prob"] for lr in result["layer_results"]]

        # Future Predictability Score: max P@1 across layers
        base["max_p1_any_layer"] = max(p1_values)
        # Average P@1 across middle layers (10-20)
        mid_p1 = [result["layer_results"][l]["precision_at_1"] for l in range(10, 21)]
        base["avg_p1_mid_layers"] = np.mean(mid_p1)
        # Peak layer for target probability
        base["peak_prob_layer"] = np.argmax(prob_values)
        base["peak_prob_value"] = max(prob_values)
        # Average target probability across all layers
        base["avg_target_prob"] = np.mean(prob_values)

        rows.append(base)

    return pd.DataFrame(rows)


def extract_probe_metrics(probe_results, layers):
    """Convert probe results into a flat DataFrame."""
    rows = []
    for result in probe_results:
        base = {
            "prefix": result["prefix"],
            "continuation": result["continuation"],
            "full_phrase": result.get("full_phrase", ""),
            "category": result["category"],
            "compositionality": result["compositionality"],
        }
        for (src_layer, tgt_offset), metrics in result["probe_results"].items():
            base[f"probe_layer_{src_layer}_p1"] = metrics["precision_at_1"]
            base[f"probe_layer_{src_layer}_target_prob"] = metrics["target_prob"]

        # Aggregate
        p1_vals = [v["precision_at_1"] for v in result["probe_results"].values()]
        base["probe_max_p1"] = max(p1_vals) if p1_vals else 0.0
        base["probe_avg_p1"] = np.mean(p1_vals) if p1_vals else 0.0

        rows.append(base)

    return pd.DataFrame(rows)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Record config
    config = {
        "seed": SEED,
        "model": MODEL_NAME,
        "device": DEVICE,
        "num_layers": NUM_LAYERS,
        "hidden_dim": HIDDEN_DIM,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Load model
    model, tokenizer, decoder = load_model()

    # =========================================================================
    # Experiment 1: Logit Lens on Custom Evaluation Set
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Logit Lens on Custom Evaluation Set (60 phrases)")
    print("=" * 70)

    custom_phrases = load_custom_eval_dataset()
    print(f"Loaded {len(custom_phrases)} phrases across categories:")
    for cat in set(p["category"] for p in custom_phrases):
        count = sum(1 for p in custom_phrases if p["category"] == cat)
        print(f"  {cat}: {count}")

    logit_results_custom = run_logit_lens_experiment(
        model, tokenizer, decoder, custom_phrases, desc="custom eval"
    )

    df_custom = extract_metrics_from_results(logit_results_custom)
    df_custom.to_csv(RESULTS_DIR / "logit_lens_custom_eval.csv", index=False)
    print(f"Custom eval results saved: {len(df_custom)} phrases analyzed")

    # Save raw results
    with open(RESULTS_DIR / "logit_lens_custom_raw.json", "w") as f:
        json.dump(logit_results_custom, f, indent=2, default=str)

    # =========================================================================
    # Experiment 2: Logit Lens on IDIOMEM Dataset
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Logit Lens on IDIOMEM Dataset (852 idioms)")
    print("=" * 70)

    idiomem_raw = load_idiomem_dataset()
    idiomem_phrases = prepare_idiomem_phrases(idiomem_raw, tokenizer)
    print(f"Prepared {len(idiomem_phrases)} idiom phrases from IDIOMEM")

    logit_results_idiomem = run_logit_lens_experiment(
        model, tokenizer, decoder, idiomem_phrases, desc="IDIOMEM"
    )

    df_idiomem = extract_metrics_from_results(logit_results_idiomem)
    df_idiomem.to_csv(RESULTS_DIR / "logit_lens_idiomem.csv", index=False)
    print(f"IDIOMEM results saved: {len(df_idiomem)} idioms analyzed")

    # =========================================================================
    # Experiment 3: Linear Probe Training and Evaluation
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Linear Probe Training and Evaluation")
    print("=" * 70)

    training_data_path = PROJECT_ROOT / "code" / "future-lens" / "data" / "training_data_teacher_11000.csv"

    if training_data_path.exists():
        layers_to_probe = list(range(0, NUM_LAYERS + 1, 2))  # Every other layer: 0,2,4,...,28
        probes = train_linear_probes(
            model, tokenizer, training_data_path,
            layers_to_probe=layers_to_probe,
            num_samples=1000,  # Use 1000 samples for faster training
            device=DEVICE,
        )

        if probes:
            # Evaluate probes on custom dataset
            probe_results_custom = run_probe_experiment(
                model, tokenizer, decoder, custom_phrases, probes, desc="custom eval"
            )
            df_probe_custom = extract_probe_metrics(probe_results_custom, layers_to_probe)
            df_probe_custom.to_csv(RESULTS_DIR / "probe_custom_eval.csv", index=False)

            # Evaluate probes on IDIOMEM
            probe_results_idiomem = run_probe_experiment(
                model, tokenizer, decoder, idiomem_phrases, probes, desc="IDIOMEM"
            )
            df_probe_idiomem = extract_probe_metrics(probe_results_idiomem, layers_to_probe)
            df_probe_idiomem.to_csv(RESULTS_DIR / "probe_idiomem.csv", index=False)

            print("Probe results saved")
        else:
            print("WARNING: No probes trained successfully")
    else:
        print(f"WARNING: Training data not found at {training_data_path}")
        print("Skipping linear probe experiment")

    # Save config
    config["num_custom_phrases"] = len(df_custom)
    config["num_idiomem_phrases"] = len(df_idiomem)
    config["probes_trained"] = bool(probes) if training_data_path.exists() else False

    with open(RESULTS_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 70)
    print(f"Results saved to {RESULTS_DIR}")

    return {
        "df_custom": df_custom,
        "df_idiomem": df_idiomem,
        "logit_results_custom": logit_results_custom,
        "logit_results_idiomem": logit_results_idiomem,
    }


if __name__ == "__main__":
    main()
