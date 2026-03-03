# Downloaded Datasets

This directory contains datasets for the research project on finding non-compositional phrases. Some data files are excluded from git due to size. Follow the download instructions below.

## Dataset 1: IDIOMEM (852 English Idioms)

### Overview
- **Source**: Haviv et al. (2023), https://github.com/adihaviv/idiomem
- **Size**: 852 idioms
- **Format**: JSON Lines (.jsonl)
- **Task**: Memorization probing, non-compositional phrase identification
- **License**: Research use

### Download Instructions

Already included in this repository:
```bash
# File is committed: datasets/idiomem.jsonl
```

Or download from source:
```bash
git clone https://github.com/adihaviv/idiomem.git
cp idiomem/idiomem.jsonl datasets/
```

### Loading the Dataset

```python
import json
idioms = []
with open("datasets/idiomem.jsonl") as f:
    for line in f:
        idioms.append(json.loads(line))
# idioms[0] = {"idiom": "for crying out loud", "id": "...", "source": "MAGPIE", ...}
```

### Fields
- `idiom`: The idiomatic expression text
- `id`: Unique identifier
- `source`: Data source (MAGPIE, LIdiom, EPIC, etc.)
- `prompt_comp_ind`: Whether the prompt is compositional
- `similarity_ind`: Similarity indicator
- `frequent_target_ind`: Whether the target token is frequent
- `hard_to_guess`: Whether the idiom completion is hard to guess

### Notes
- Sources: MAGPIE (511), LIdiom (165), EPIC (81), EF (95)
- Suitable as primary set of non-compositional phrases for Future Lens experiments

---

## Dataset 2: Non-Compositional Phrases Evaluation Set

### Overview
- **Source**: Created for this project
- **Size**: 60 phrases across 5 categories
- **Format**: JSON and CSV
- **Task**: Controlled evaluation of compositionality detection
- **License**: Public domain

### Files
- `noncomp_phrases_eval.json` - JSON format
- `noncomp_phrases_eval.csv` - CSV format

### Loading the Dataset

```python
import json
with open("datasets/noncomp_phrases_eval.json") as f:
    phrases = json.load(f)
# phrases[0] = {"prefix": "kicked the", "continuation": "bucket", "category": "idiom", ...}
```

Or with pandas:
```python
import pandas as pd
df = pd.read_csv("datasets/noncomp_phrases_eval.csv")
```

### Categories
- **idiom** (20): Classic English idioms (e.g., "kicked the bucket", "piece of cake")
- **named_entity** (10): Multi-word named entities (e.g., "New York City", "Silicon Valley")
- **compound** (10): Non-compositional compound words (e.g., "hot dog", "red tape")
- **technical** (10): Technical terms (e.g., "machine learning", "neural network")
- **compositional** (10): Compositional control phrases (e.g., "she opened the door")

### Notes
- Each phrase has a `prefix` and `continuation` field for Future Lens-style evaluation
- The `compositionality` field is binary: "non-compositional" or "compositional"
- Designed for controlled comparison: are non-compositional phrases more predictable from hidden states than compositional ones?

---

## Dataset 3: SemEval 2022 Task 2 - Idiomaticity Detection

### Overview
- **Source**: Tayyar Madabushi et al. (2022)
- **Size**: ~4,500 training examples (SubTask A)
- **Format**: CSV
- **Task**: Binary idiomaticity classification
- **Languages**: English, Portuguese
- **License**: Research use

### Download Instructions

Already cloned in code directory:
```bash
# Located at: code/semeval2022-idiomaticity/
```

### Loading the Dataset

```python
import pandas as pd
train = pd.read_csv("code/semeval2022-idiomaticity/SubTaskA/Data/train_zero_shot.csv")
# Columns: DataID, Language, MWE, Setting, Previous, Target, Next, Label
```

### Fields
- `MWE`: The multiword expression (idiom)
- `Target`: Sentence containing the MWE
- `Label`: 0 (literal use) or 1 (idiomatic/figurative use)
- `Language`: EN or PT

### Notes
- Provides contextualized idiom usage with literal/figurative labels
- Can be used to verify that phrases we identify as non-compositional are indeed used idiomatically in context
