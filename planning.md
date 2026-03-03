# Research Plan: Finding Non-Compositional Phrases via Future Lens

## Motivation & Novelty Assessment

### Why This Research Matters
Large language models memorize vast amounts of text, including multi-word phrases that function as single semantic units (idioms, named entities, technical terms). Identifying these memorized non-compositional units is crucial for understanding LLM knowledge representations, detecting memorization for safety/privacy, and advancing our understanding of how neural networks encode language. If we can reliably detect which phrases an LLM treats as atomic units, we gain a window into the model's internal lexicon.

### Gap in Existing Work
Based on the literature review:
- **Future Lens** (Pal et al., 2023) demonstrates that hidden states encode future tokens, but does not systematically test which *types* of phrases are most predictable.
- **IDIOMEM** (Haviv et al., 2023) studies idiom memorization using logit lens, but does not use Future Lens probing or compare across phrase categories.
- **Anatomy of an Idiom** (Gomes, 2025) performs circuit analysis on only 8 idioms.
- **No existing work** connects Future Lens predictability to compositionality detection — i.e., using future-token predictability as a signal for whether a phrase is memorized as a unit.

### Our Novel Contribution
We propose using **Future Lens linear probing** as a compositionality detector: if a hidden state at position T can predict tokens at T+1, T+2, etc. with high accuracy, the entire phrase is likely memorized as a non-compositional unit. We test this across five categories of phrases (idioms, named entities, compounds, technical terms, compositional controls) and compare against baselines (logit lens, full model next-token probability) to establish that Future Lens predictability is a reliable signal for non-compositionality.

### Experiment Justification
- **Experiment 1 (Linear Probing Across Layers)**: Measures how well hidden states at each layer predict future tokens for different phrase categories. Needed to establish the core signal: do non-compositional phrases have higher future predictability?
- **Experiment 2 (Category Comparison)**: Compares Future Lens accuracy across 5 phrase categories. Needed to validate that the signal differentiates non-compositional from compositional phrases.
- **Experiment 3 (Layer Analysis)**: Identifies at which layers future information is most encoded. Prior work suggests middle layers for memorized content — we test if this holds for non-compositional phrases specifically.
- **Experiment 4 (Scale Analysis on IDIOMEM)**: Runs on the full 852-idiom IDIOMEM dataset to establish statistical robustness and analyze factors (frequency, source, guessability) that affect Future Lens detection.

## Research Question
Can Future Lens (linear probing of hidden states for future token prediction) serve as a lower bound estimator for the set of non-compositional phrases memorized by a large language model?

## Background and Motivation
Future Lens demonstrates that a single hidden state in GPT-J-6B encodes information about multiple future tokens. If a phrase is memorized as a unit, the model should encode the entire phrase's continuation from the hidden state at the prefix — meaning future tokens are highly predictable from a single hidden state. For compositional phrases, the model must compute continuations step-by-step, so future tokens should be less predictable from a single prefix hidden state.

## Hypothesis Decomposition
1. **H1**: Non-compositional phrases (idioms, named entities, compounds, technical terms) have significantly higher Future Lens predictability scores than compositional phrases.
2. **H2**: The layer at which Future Lens predictability peaks differs between non-compositional and compositional phrases (middle layers for non-compositional, later layers for compositional).
3. **H3**: Among non-compositional phrases, idioms have the highest Future Lens predictability because their continuations are maximally unpredictable from compositional rules alone.
4. **H4**: Future Lens predictability correlates with the model's own confidence in generating the continuation (but provides additional discriminative power).

## Proposed Methodology

### Approach
We use GPT-J-6B with a **linear probe** trained to map hidden states from one layer to the logit distribution at a later layer (following Future Lens linear method). We then evaluate this probe's accuracy on predicting future tokens (N=1, 2, 3 positions ahead) for different categories of phrases. The linear probe approach is chosen over the causal intervention method because:
1. It's simpler and faster to train
2. It directly measures information content of hidden states
3. It scales well to hundreds of phrases

### Experimental Steps

#### Step 1: Data Preparation
- Load the custom evaluation set (60 phrases across 5 categories)
- Load IDIOMEM dataset (852 idioms)
- For each phrase, construct the input as: `prefix` tokens, and target as `continuation` tokens
- Tokenize using GPT-J tokenizer
- Extract hidden states from all 28 layers

#### Step 2: Hidden State Extraction
- Run GPT-J-6B on each phrase prefix
- Extract hidden states at the last prefix token position for all 28 layers
- Also extract the model's next-token prediction (logits) as baseline

#### Step 3: Linear Probe Training
- Train linear probes (one per source layer) on a general corpus (The Pile subset or the Future Lens training data)
- Probe maps: hidden state at layer L, token position T → logits for token at position T+N

#### Step 4: Evaluation
- For each phrase in our evaluation sets:
  - Apply the linear probe at each layer to predict continuation tokens
  - Compute Precision@1 for N=1, 2, 3 future tokens
  - Record the model's own next-token probability as baseline
- Compare across categories

#### Step 5: Statistical Analysis
- Compare Future Lens accuracy across categories using appropriate tests
- Analyze layer-wise patterns
- Correlate with phrase properties (frequency, length, compositionality)

### Baselines
1. **Full model next-token probability**: The model's own softmax probability for the next token
2. **Logit lens**: Apply unembedding matrix directly to hidden states (no learned probe)
3. **Random baseline**: Expected accuracy from uniform prediction over vocabulary

### Evaluation Metrics
1. **Precision@1**: Whether the correct next token is the top prediction from the probed hidden state
2. **Precision@5**: Whether correct token is in top-5 predictions
3. **Future Predictability Score (FPS)**: Average Precision@1 across layers for a given phrase
4. **Compositionality Gap**: Mean FPS(non-compositional) - Mean FPS(compositional)
5. **Peak Layer**: Layer with highest Precision@1 for each category

### Statistical Analysis Plan
- Mann-Whitney U test comparing FPS distributions between non-compositional and compositional groups
- Kruskal-Wallis test for comparing across all 5 categories
- Effect size: Cohen's d for pairwise comparisons
- Significance level: α = 0.05 with Bonferroni correction for multiple comparisons
- Bootstrap 95% confidence intervals for mean FPS by category

## Expected Outcomes
- **Support for H1**: Non-compositional phrases should have FPS > 0.3, compositional phrases < 0.15
- **Support for H2**: Peak prediction layer for non-compositional phrases at layers 10-18 (middle), compositional at layers 22-27 (late)
- **Support for H3**: Idioms > Named entities > Compounds > Technical > Compositional in FPS
- **Partial support for H4**: Model confidence correlates with FPS (r > 0.5) but FPS has additional discriminative power

## Timeline and Milestones
1. Environment setup & data preparation: 15 min
2. Hidden state extraction pipeline: 30 min
3. Linear probe training: 30 min
4. Evaluation on custom set (60 phrases): 20 min
5. Evaluation on IDIOMEM (852 idioms): 30 min
6. Analysis & visualization: 30 min
7. Documentation: 30 min
8. Buffer for debugging: 30 min

## Potential Challenges
1. **GPU memory**: GPT-J-6B needs ~12GB. We have 4x A6000 (49GB each) — more than sufficient.
2. **Linear probe quality**: If the existing Future Lens training data doesn't generalize well to our phrases, we may need to retrain. Mitigation: use the provided 11K training examples.
3. **Frequency confound**: High-frequency compositional phrases may also have high FPS. Mitigation: control for frequency in analysis.
4. **Tokenization effects**: Multi-token words may complicate analysis. Mitigation: record tokenization for each phrase and analyze by token count.

## Success Criteria
1. Statistically significant difference (p < 0.05) in FPS between non-compositional and compositional phrases
2. Clear layer-wise pattern differences between phrase types
3. Effect size (Cohen's d) > 0.5 for non-compositional vs. compositional comparison
4. Meaningful compositionality gap that could serve as a practical threshold for detection
