# Finding Non-Compositional Phrases via Future Lens

Using hidden state probing to estimate a lower bound on phrases memorized as non-compositional units by large language models.

## Key Findings

- **77.7% of idioms** (662/852) are detectable from GPT-J-6B hidden states using the logit lens, compared to **71.9%** by standard next-token prediction — identifying 49 additional memorized phrases
- **Memorized idioms emerge gradually** across layers: 15% detectable at layer 10, 47% at layer 18, 86% at layer 25
- **Category effects are significant** (Kruskal-Wallis p < 0.0001): named entities are most predictable, followed by idioms, while single-word-prefix compounds are nearly undetectable
- The logit lens provides a **strictly larger lower bound** on memorized phrases than the model's own top-1 predictions
- The binary non-compositional vs. compositional distinction is confounded by phrase length and frequency; finer-grained category analysis is essential

## Quick Start

```bash
# Setup
source .venv/bin/activate

# Run experiments (requires GPU, ~15 min)
USER=researcher CUDA_VISIBLE_DEVICES=0 python src/future_lens_experiment.py

# Run analysis and generate plots
USER=researcher python src/analysis.py
USER=researcher python src/refined_analysis.py
```

## Project Structure

```
├── REPORT.md                          # Full research report
├── planning.md                        # Research plan and methodology
├── src/
│   ├── future_lens_experiment.py      # Main experiment: logit lens + linear probes
│   ├── analysis.py                    # Statistical analysis and basic plots
│   └── refined_analysis.py            # Refined analysis with memorization focus
├── results/
│   ├── logit_lens_custom_eval.csv     # Results for 60 custom phrases
│   ├── logit_lens_idiomem.csv         # Results for 852 IDIOMEM idioms
│   ├── probe_custom_eval.csv          # Linear probe results (custom)
│   ├── probe_idiomem.csv              # Linear probe results (IDIOMEM)
│   ├── statistical_tests.json         # Statistical test results
│   ├── summary_table.csv             # Summary metrics by category
│   └── plots/                         # 14 visualization files
├── datasets/
│   ├── idiomem.jsonl                  # 852 idioms (Haviv et al., 2023)
│   ├── noncomp_phrases_eval.json      # 60 custom phrases, 5 categories
│   └── noncomp_phrases_eval.csv
├── code/                              # Cloned reference repositories
│   ├── future-lens/                   # Pal et al., 2023
│   ├── idiomem/                       # Haviv et al., 2023
│   └── tuned-lens/                    # Belrose et al., 2023
├── papers/                            # Downloaded research papers
└── literature_review.md               # Comprehensive literature review
```

## Method

1. Load GPT-J-6B (6.1B parameters, 28 layers)
2. For each phrase, extract hidden states at the last prefix token position across all layers
3. Apply the **logit lens** (LayerNorm + LM Head) to decode each layer's hidden state into vocabulary probabilities
4. Train **linear probes** (SVD-based) mapping source layer → final layer for enhanced prediction
5. Measure Precision@1, target probability, onset layer, and peak layer for each phrase
6. Compare across phrase categories and analyze memorization patterns

## Requirements

- Python 3.12+, PyTorch 2.10+, Transformers 5.2+
- NVIDIA GPU with ≥24GB VRAM (tested on RTX A6000)
- ~24GB disk for GPT-J-6B weights

See `pyproject.toml` for full dependency list.

## Citation

See [REPORT.md](REPORT.md) for full details and references.
