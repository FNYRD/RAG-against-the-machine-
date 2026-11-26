"""Evaluation service: evaluate."""


class EvaluationService:
    """Receives the search results file, the dataset and the report folder,
    computes Recall@N with IoU, delivers the averages, the report path or an
    error.
    """
