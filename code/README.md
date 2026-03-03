# Cloned Repositories

## Repo 1: future-lens
- **URL**: https://github.com/KoyenaPal/future-lens
- **Purpose**: Core method implementation for predicting future tokens from hidden states
- **Location**: code/future-lens/
- **Key files**:
  - `linear_methods/linear_hs.py` - Linear probing of hidden states
  - `causal_methods/train.py` - Train soft prompts for learned prompt method
  - `causal_methods/test.py` - Test trained soft prompts
  - `causal_methods/customized.py` - Custom GPT-J model with intervention
  - `demo/FutureLensDemonstration.ipynb` - Interactive demonstration
  - `data/` - Training data samples (CSV format)
- **Dependencies**: torch, transformers, pytorch-lightning, baukit, nnsight
- **Notes**: Uses GPT-J-6B. Data format is CSV with columns: decoded_prefix, decoded_phrase, teacher_phrase. Can be adapted by providing our own phrase data in same format.

## Repo 2: tuned-lens
- **URL**: https://github.com/AlignmentResearch/tuned-lens
- **Purpose**: Baseline method for hidden state decoding via affine probes
- **Location**: code/tuned-lens/
- **Key files**:
  - `tuned_lens/` - Main package with lens implementations
  - `scripts/` - Training and evaluation scripts
- **Dependencies**: torch, transformers
- **Notes**: Supports multiple models (GPT-2, GPT-Neo, GPT-J, OPT, BLOOM, LLaMA). More robust than logit lens. Good baseline comparison.

## Repo 3: tokens2words
- **URL**: https://github.com/schwartz-lab-NLP/Tokens2Words
- **Purpose**: Analysis of how LLMs internally compose sub-word tokens into word representations
- **Location**: code/tokens2words/
- **Key files**: Analysis scripts for detokenization probing
- **Dependencies**: torch, transformers
- **Notes**: Shows LLMs perform intrinsic detokenization. Relevant methodology for understanding sub-word to phrase composition.

## Repo 4: idiomem
- **URL**: https://github.com/adihaviv/idiomem
- **Purpose**: Dataset and analysis of idiom memorization in transformers
- **Location**: code/idiomem/
- **Key files**:
  - `idiomem.jsonl` - 852 English idioms with metadata
  - `run_experiments.py` - Main experimental pipeline
  - `knockouts.py` - Neuron knockout analysis
  - `idioms_dataset_collector.py` - Dataset construction
- **Dependencies**: torch, transformers
- **Notes**: Directly relevant—provides idiom dataset and memorization analysis framework. The dataset includes metadata on compositionality and prediction difficulty.

## Repo 5: semeval2022-idiomaticity
- **URL**: https://github.com/H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity
- **Purpose**: Multilingual idiomaticity detection dataset and shared task data
- **Location**: code/semeval2022-idiomaticity/
- **Key files**:
  - `SubTaskA/Data/` - Binary idiom detection data (train/dev/eval)
  - `SubTaskB/` - Semantic similarity with idioms
- **Dependencies**: None (data-only repo)
- **Notes**: ~4,500 training examples in English and Portuguese. Includes sentences with idioms labeled as literal or figurative usage.
