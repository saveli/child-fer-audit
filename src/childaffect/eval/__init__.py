"""Baseline evaluation.

Classification: accuracy, macro-F1, balanced accuracy, per-class precision/recall,
confusion matrix. Report per-dataset and pooled. Datasets missing a class are
scored only on classes they contain (restrict the confusion matrix accordingly).

Valence/arousal (datasets with VA, e.g. EmoReact): CCC + RMSE.
"""
