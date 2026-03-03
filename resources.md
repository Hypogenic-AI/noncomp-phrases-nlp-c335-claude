# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project on finding non-compositional phrases using Future Lens. The hypothesis is that Future Lens can lower-bound the set of phrases that LLMs have memorized as non-compositional units.

## Papers
Total papers downloaded: 10

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| Future Lens: Anticipating Subsequent Tokens from a Single Hidden State | Pal, Sun, Yuan, Wallace, Bau | 2023 | papers/2311.04897_future_lens.pdf | Core method: predicts future tokens from single hidden state |
| Eliciting Latent Predictions from Transformers with the Tuned Lens | Belrose et al. | 2023 | papers/2303.08112_tuned_lens.pdf | Foundation: affine probes decode hidden states per layer |
| Do Language Models Plan Ahead for Future Tokens? | Wu, Morris, Levine | 2024 | papers/2404.00859_plan_ahead_future_tokens.pdf | Theory: pre-caching vs breadcrumbs explanation |
| From Tokens to Words: On the Inner Lexicon of LLMs | Kaplan, Oren, Reif, Schwartz | 2025 | papers/2410.05864_tokens_to_words.pdf | LLMs internally detokenize sub-words into word representations |
| Anatomy of an Idiom: Tracing Non-Compositionality in Language Models | Gomes | 2025 | papers/2511.16467_anatomy_of_idiom.pdf | Circuit analysis of idiom processing in Gemma 2-2B |
| Understanding Transformer Memorization Recall Through Idioms | Haviv et al. | 2023 | papers/2210.03588_memorization_recall_idioms.pdf | Idioms probe memorization; two-phase recall mechanism |
| SemEval-2022 Task 2: Multilingual Idiomaticity Detection | Tayyar Madabushi et al. | 2022 | papers/2204.10050_semeval2022_idiomaticity.pdf | Shared task overview on idiom detection |
| SemEval-2022 Task 2 (Anthology version) | Tayyar Madabushi et al. | 2022 | papers/semeval2022_task2_overview.pdf | Detailed task description and results |
| Transformer Feed-Forward Layers Are Key-Value Memories | Geva et al. | 2021 | papers/2012.14913_ff_key_value_memories.pdf | FF layers as key-value memories for knowledge storage |
| Automatic Identification of Non-compositional Phrases | Lin | 1999 | papers/lin1999_noncompositional_phrases.pdf | Foundational work on non-compositional phrase detection |
| An Empirical Study on Compositionality in Compound Nouns | Reddy, McCarthy, Manandhar | 2011 | papers/reddy2011_compositionality_compound_nouns.pdf | Compositionality judgments for compound nouns |

See papers/README.md for detailed descriptions.

## Datasets
Total datasets available: 4

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| IDIOMEM | Haviv et al. (2023) | 852 idioms | Memorization probing | datasets/idiomem.jsonl | English idioms with memorization metadata |
| SemEval 2022 Task 2 | Tayyar Madabushi et al. | ~4,500 examples | Idiomaticity detection | code/semeval2022-idiomaticity/ | English + Portuguese, binary classification |
| Non-compositional Phrases Eval | Custom (this project) | 60 phrases | Compositionality evaluation | datasets/noncomp_phrases_eval.json | 5 categories: idioms, named entities, compounds, technical, compositional |

See datasets/README.md for detailed descriptions.

## Code Repositories
Total repositories cloned: 5

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| future-lens | github.com/KoyenaPal/future-lens | Core method implementation | code/future-lens/ | GPT-J-6B probing, linear + causal methods |
| tuned-lens | github.com/AlignmentResearch/tuned-lens | Baseline method | code/tuned-lens/ | Affine probes for hidden state decoding |
| tokens2words | github.com/schwartz-lab-NLP/Tokens2Words | Detokenization analysis | code/tokens2words/ | Inner lexicon of LLMs |
| idiomem | github.com/adihaviv/idiomem | Idiom memorization analysis | code/idiomem/ | Dataset + analysis scripts for idiom recall |
| semeval2022-idiomaticity | github.com/H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity | Idiom detection dataset | code/semeval2022-idiomaticity/ | Multilingual idiomaticity data |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
1. Started with the core paper (Future Lens) and traced related work in both directions.
2. Used paper-finder for broad searches on: future lens/hidden state prediction, non-compositional phrases/MWEs, memorization in LLMs.
3. Used web search to find specific papers, datasets, and code repos.
4. Prioritized papers with code and data availability.

### Selection Criteria
- Papers that directly study hidden state information content (Future Lens, Tuned Lens, Tokens2Words)
- Papers on non-compositional/idiomatic processing in LLMs (Anatomy of an Idiom, IDIOMEM, SemEval)
- Foundational work on both compositionality detection and transformer internals
- Preference for work with available code and datasets

### Challenges Encountered
- The Reddy et al. (2011) compositionality dataset download link was broken; the data structure is documented but direct download was not possible.
- The MAGPIE HuggingFace dataset uses a deprecated loading script and could not be downloaded via the datasets library.
- Some paper-finder searches returned many irrelevant results for this specific niche topic; targeted web searches were more effective.

### Gaps and Workarounds
- **Missing compositionality ratings**: Created a custom evaluation set (60 phrases) with categorical compositionality labels.
- **No existing dataset combining Future Lens with compositionality**: This is exactly the gap our research fills.
- **Limited to GPT-J-6B in Future Lens code**: May need to extend to other models; the Tuned Lens codebase supports many models.

## Recommendations for Experiment Design

### 1. Primary dataset(s)
- **IDIOMEM** (852 idioms) as the main set of non-compositional phrases
- **Custom eval set** (60 phrases) for controlled comparison across categories
- Use the model's own training data (The Pile) for sampling evaluation contexts

### 2. Baseline methods
- **Bigram frequency**: How often does the continuation follow the prefix in a corpus?
- **Logit lens / Tuned lens**: Standard hidden state decoding (predict only N=0)
- **Full model confidence**: The model's own next-token probability

### 3. Evaluation metrics
- **Precision@1 per layer**: Core metric from Future Lens
- **Future predictability score**: Average across N=1,2,3
- **Compositionality gap**: Difference between non-compositional and compositional phrases

### 4. Code to adapt/reuse
- **future-lens** repo: Primary codebase. Adapt the linear model and causal intervention methods.
  - Key entry points: `linear_methods/linear_hs.py` (linear probing), `causal_methods/train.py` (learned prompt)
  - Data format: CSV with columns `decoded_prefix`, `decoded_phrase`, `teacher_phrase`
- **tuned-lens** repo: Baseline and comparison method
- **idiomem** repo: For the IDIOMEM dataset and neuron knockout analysis patterns
