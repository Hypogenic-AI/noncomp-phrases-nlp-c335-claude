# Literature Review: Finding Non-Compositional Phrases via Future Lens

## Research Area Overview

This research sits at the intersection of **mechanistic interpretability**, **multi-token prediction in LLMs**, and **non-compositional semantics**. The core hypothesis is that Future Lens—a technique for predicting subsequent tokens from a single hidden state—can serve as a lower bound on the set of words and phrases that language models have memorized as non-compositional units. When a phrase is highly predictable from a single hidden state, it suggests the model has encoded it as a single unit rather than composing its meaning from parts.

## Key Papers

### 1. Future Lens: Anticipating Subsequent Tokens from a Single Hidden State
- **Authors**: Pal, Sun, Yuan, Wallace, Bau
- **Year**: 2023 (CoNLL)
- **Source**: arXiv:2311.04897
- **Key Contribution**: Demonstrates that hidden states in GPT-J-6B encode information about multiple future tokens, not just the immediate next token.
- **Methodology**: Three methods are used: (1) **Linear model approximation** that maps hidden states to future token logits, (2) **Fixed prompt causal intervention** transplanting hidden states into unrelated contexts, (3) **Learned prompt causal intervention** using optimized soft prompts to maximally extract future token info. Evaluated on The Pile dataset.
- **Datasets Used**: The Pile (825GB), 100K token samples for training, 1K for testing.
- **Key Results**:
  - Learned prompt achieves 48.4% accuracy at N=1 (next-next token), peaking at middle layers (~layer 14 of 28).
  - Accuracy correlates with model confidence: 95% accuracy when model confidence is 90-100%.
  - Multi-token named entities (e.g., "Back to the Future" from "Marty McFly from") are decodable.
  - Predictive accuracy peaks at *middle* layers for future tokens, unlike N=0 which peaks at last layer.
- **Code Available**: https://github.com/KoyenaPal/future-lens
- **Relevance**: The primary methodological tool for our research. If a hidden state at position T encodes future tokens T+1, T+2, ..., this suggests the entire phrase has been memorized as a unit.

### 2. Eliciting Latent Predictions from Transformers with the Tuned Lens
- **Authors**: Belrose, Furman, Smith, Halawi, Ostrovsky, McKinney, Biderman, Steinhardt
- **Year**: 2023
- **Source**: arXiv:2303.08112
- **Key Contribution**: Trains affine probes for each layer to decode hidden states into vocabulary distributions, improving on the logit lens.
- **Methodology**: Affine probes (one per layer) trained on frozen pretrained models, tested on models up to 20B params.
- **Key Results**: More predictive, reliable, and unbiased than the logit lens. Shows iterative refinement of predictions across layers.
- **Code Available**: https://github.com/AlignmentResearch/tuned-lens
- **Relevance**: Provides the foundational technique that Future Lens extends. The tuned lens reveals how predictions evolve layer by layer—we extend this to multi-token phrases.

### 3. Do Language Models Plan Ahead for Future Tokens?
- **Authors**: Wu, Morris, Levine
- **Year**: 2024 (COLM)
- **Source**: arXiv:2404.00859
- **Key Contribution**: Investigates *why* hidden states encode future information—is it deliberate "pre-caching" or incidental "breadcrumbs"?
- **Methodology**: Trains language models with "myopic training" (no gradient propagation to past timesteps) and compares.
- **Key Results**: In natural language settings, evidence is more consistent with the breadcrumbs hypothesis (useful features for current prediction happen to also be useful for future predictions), though pre-caching increases with model scale.
- **Relevance**: Provides theoretical framing for why Future Lens works. For non-compositional phrases, pre-caching is more likely—the model explicitly stores phrase-level information.

### 4. Understanding Transformer Memorization Recall Through Idioms
- **Authors**: Haviv, Cohen, Gidron, Schuster, Goldberg, Geva
- **Year**: 2023 (EACL)
- **Source**: arXiv:2210.03588
- **Key Contribution**: Uses idioms as a probe for understanding memorization in transformers.
- **Methodology**: Constructs IDIOMEM dataset (852 English idioms), analyzes internal prediction construction process by interpreting hidden representations as gradual refinement of output probability distributions.
- **Key Results**:
  - Memorized predictions exhibit two characteristic phases: **candidate promotion** (early layers) and **confidence-boosting** (later layers).
  - Memorized token predictions are promoted in early layers.
  - Idioms serve as ideal inputs for studying memorization because their completions cannot be inferred compositionally.
- **Datasets Used**: IDIOMEM (852 idioms from MAGPIE, LIdiom, EPIC, EF)
- **Code Available**: https://github.com/adihaviv/idiomem
- **Relevance**: Directly relevant—demonstrates that idioms are excellent probes for memorization. Our work extends this by using Future Lens as the probing method.

### 5. Anatomy of an Idiom: Tracing Non-Compositionality in Language Models
- **Authors**: Gomes
- **Year**: 2025
- **Source**: arXiv:2511.16467
- **Key Contribution**: Discovers circuits responsible for idiom processing in Gemma 2-2B using path patching.
- **Methodology**: Modified ACDC framework with path patching to identify minimal computational circuits. Corrupts idiom tokens with semantically similar alternatives and traces information flow.
- **Key Results**:
  - Idioms take on figurative meaning in early layers (0-5), with cross-token attention in layers 0-2 and semantic integration in layers 3-5.
  - Identifies "Idiom Heads"—attention heads that consistently activate across different idioms (e.g., head (2,0) in Gemma 2-2B).
  - No universal "idiom direction" in QK space; each idiom uses distinct QK directions.
  - "Augmented reception"—early idiom processing modifies attention patterns for later layers.
  - Most processing occurs on the **final token** of the idiom.
- **Relevance**: Shows the mechanistic basis for how idioms are processed. The finding that processing occurs early and concentrates on the final token aligns with Future Lens middle-layer peaking.

### 6. From Tokens to Words: On the Inner Lexicon of LLMs
- **Authors**: Kaplan, Oren, Reif, Schwartz
- **Year**: 2025 (ICLR)
- **Source**: arXiv:2410.05864
- **Key Contribution**: Demonstrates that LLMs perform intrinsic "detokenization"—combining sub-word tokens into whole-word representations.
- **Methodology**: Uses logit lens and Patchscopes to analyze how sub-word sequences are combined into coherent whole-word representations at their last token.
- **Key Results**:
  - Detokenization happens in early and middle layers (3-15 layers).
  - 23% of multi-token words are never successfully decoded from last token's hidden states.
  - LLMs maintain a latent vocabulary beyond the tokenizer's scope.
- **Code Available**: https://github.com/schwartz-lab-NLP/Tokens2Words
- **Relevance**: Shows that LLMs internally compose sub-word tokens into word-level representations. Our hypothesis extends this: not just words but entire non-compositional *phrases* may be represented as units.

### 7. Transformer Feed-Forward Layers Are Key-Value Memories
- **Authors**: Geva, Schuster, Berant, Levy
- **Year**: 2021 (EMNLP)
- **Source**: arXiv:2012.14913
- **Key Contribution**: Shows FF layers operate as key-value memories where keys correlate with textual patterns and values induce vocabulary distributions.
- **Relevance**: Provides the mechanistic basis for how phrases might be "stored" in model weights.

### 8. Automatic Identification of Non-compositional Phrases (Lin, 1999)
- **Authors**: Lin
- **Year**: 1999 (ACL)
- **Key Contribution**: Foundational work on detecting non-compositional phrases using mutual information statistics.
- **Relevance**: Historical context for the problem of identifying non-compositional phrases.

### 9. SemEval-2022 Task 2: Multilingual Idiomaticity Detection
- **Authors**: Tayyar Madabushi et al.
- **Year**: 2022
- **Source**: arXiv:2204.10050
- **Key Contribution**: Shared task on idiomaticity detection with subtasks for binary classification and semantic similarity.
- **Datasets Used**: English and Portuguese idiom data with ~4,500 training examples.
- **Relevance**: Provides a benchmark dataset of idioms with literal/figurative annotations.

## Common Methodologies
- **Linear probing of hidden states**: Used in Future Lens, Tuned Lens, and many interpretability works. Train linear models to predict targets from hidden representations.
- **Causal intervention / activation patching**: Transplant hidden states between contexts to test what information they encode. Used in Future Lens (causal intervention) and Anatomy of an Idiom (path patching).
- **Cosine similarity of representations**: Compare hidden state representations across layers to track when semantic meaning is acquired (Anatomy of an Idiom).
- **Logit lens / Tuned lens**: Decode hidden states through the model's unembedding matrix to see evolving predictions.

## Standard Baselines
- **Bigram baseline**: Predicts next token based on previous token frequency (Future Lens: 20.1% at N=1).
- **Logit lens**: Direct application of unembedding matrix to intermediate hidden states.
- **Random baseline**: Chance-level prediction over vocabulary.
- **Full model autoregressive generation**: Upper bound on what the model itself predicts.

## Evaluation Metrics
- **Precision@k**: Whether the target token appears in top-k predictions from the probed hidden state.
- **Surprisal**: Negative log probability of the top predicted token according to the full model.
- **Cosine similarity**: Between hidden state representations of meaning strings vs. idiom/corrupted strings.
- **Performance drop (d)**: Change in metric when patching/ablating circuit components.

## Datasets in the Literature
- **The Pile** (Gao et al., 2020): 825GB diverse text, used to train GPT-J-6B and for Future Lens evaluation.
- **IDIOMEM** (Haviv et al., 2023): 852 English idioms with memorization annotations.
- **SemEval 2022 Task 2**: ~4,500 training examples of idiom detection in English and Portuguese.
- **MAGPIE** (Haagsma et al., 2020): Large sense-annotated corpus of potentially idiomatic expressions from BNC.
- **Reddy et al. (2011)**: 90 compound nouns with compositionality ratings (0-5 scale).
- **Cordeiro et al. (2019)**: Extended multilingual compositionality dataset (English, French, Portuguese).

## Gaps and Opportunities
1. **No work directly connects Future Lens to compositionality detection**: Future Lens shows hidden states encode future tokens; no one has systematically used this to *identify which phrases* are non-compositional.
2. **Idiom memorization studied separately from probing**: Haviv et al. study memorization through idioms, but use logit lens, not Future Lens. Our approach unifies these.
3. **Scale of analysis**: Most mechanistic work uses small sets of idioms (8 in Anatomy of an Idiom). The IDIOMEM dataset with 852 idioms enables larger-scale analysis.
4. **Beyond idioms**: Non-compositional phrases include named entities, technical terms, collocations—not just idioms. This broadening is underexplored.
5. **Comparison to compositional phrases**: Need systematic comparison of Future Lens predictions for compositional vs. non-compositional phrases.

## Recommendations for Our Experiment

### Recommended datasets
1. **IDIOMEM** (852 idioms): Primary dataset for non-compositional phrases.
2. **SemEval 2022 Task 2 data**: Idioms with literal/figurative annotations for controlled experiments.
3. **Custom evaluation set** (created): 60 phrases across 5 categories (idioms, named entities, compounds, technical terms, compositional controls).

### Recommended baselines
1. **Bigram frequency baseline**: How predictable is the next token from the previous token alone?
2. **Logit lens / Tuned lens**: Standard hidden state decoding without Future Lens enhancement.
3. **Full model next-token probability**: The model's own confidence in the next token.

### Recommended metrics
1. **Precision@1 at each layer**: Whether the correct continuation is the top-1 prediction from the hidden state.
2. **Future predictability score**: Average precision across layers for N=1, 2, 3 future tokens.
3. **Compositionality gap**: Difference in predictability between non-compositional and compositional phrases.
4. **Layer of peak predictability**: Which layer best predicts the phrase continuation (should be middle layers for memorized phrases).

### Methodological considerations
- Use GPT-J-6B for compatibility with Future Lens code, or extend to newer models.
- Need to control for phrase frequency—high-frequency compositional phrases may also be highly predictable.
- The linear probing method is simplest to implement; the learned prompt method gives best results but requires more compute.
- Consider using the existing Future Lens code as a starting point and extending the evaluation to our phrase sets.
