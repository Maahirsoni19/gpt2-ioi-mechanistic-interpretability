# Mechanistic Interpretability of GPT-2 — IOI Circuit Analysis

## Overview

I wanted to understand how GPT-2 arrives at a prediction rather than just looking at its final output.

This project is a small-scale replication and extension of the paper [Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small](https://arxiv.org/abs/2211.00593).

I used activation patching to investigate which internal components of GPT-2 influence its predictions in the Indirect Object Identification (IOI) task.

## Methodology

- Loaded pretrained GPT-2 Small using TransformerLens.
- Created clean and corrupted prompts with contrasting expected predictions.
- Calculated baseline logit differences and cached intermediate activations.
- Performed residual-stream activation patching across 12 layers and 15 token positions.
- Performed attention-head activation patching across all 144 attention heads.
- Compared the results with findings from the original research paper.
- Tested five selected attention heads across two additional prompt pairs.

A total of 334 systematic activation patching interventions were performed without modifying the model's weights.

## Results

### Residual-stream patching

Patching the name positions produced high recovery in earlier layers, while patching the final token position became more influential in later layers.

### Attention-head patching

Head 9.9 produced the highest positive recovery, while heads 10.7 and 11.10 produced the largest negative recovery in the original experiment.

### Generalization experiment

I tested whether the selected heads maintained their recovery directions across different names and sentence templates.

| Head | Original (%) | Experiment A (%) | Experiment B (%) | Mean (%) |
|---|---:|---:|---:|---:|
| 9.6 | 3.49 | 4.99 | 5.23 | 4.57 |
| 9.9 | 22.94 | 28.13 | 21.79 | 24.29 |
| 10.0 | 7.95 | 10.82 | 12.21 | 10.33 |
| 10.7 | -28.85 | -20.94 | -54.86 | -34.88 |
| 11.10 | -22.87 | -25.56 | -26.17 | -24.87 |

All five selected heads maintained their respective recovery directions across the three prompt pairs. These results were qualitatively consistent with the roles reported in the original paper.

## Limitations

- Only three prompt pairs were tested.
- The experiments were limited to GPT-2 Small.
- Activation patching was used instead of the paper's full path-patching methodology.
- Individual head functions were not independently established.
- The results provide preliminary evidence rather than proof of broad generalizability.

## Future Work

- Test a larger and more diverse set of IOI prompts.
- Investigate interactions between attention heads.
- Explore path patching and mean ablation.
- Compare findings across different transformer models.

## Technologies Used

Python, PyTorch, TransformerLens, NumPy, Pandas, Matplotlib, Seaborn and Google Colab.

## Reference

Wang et al. — [Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small](https://arxiv.org/abs/2211.00593).
