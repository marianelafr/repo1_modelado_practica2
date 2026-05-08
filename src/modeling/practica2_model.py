import numpy as np


class Practica2Model:
    """Modelo final de Practica 2 con probabilidad puntual e intervalo local."""

    def __init__(
        self,
        point_model,
        interval_model,
        alpha,
        bin_edges,
        bin_quantiles,
        default_q,
        decision_threshold_interval_width=0.2,
        classification_threshold=0.5,
        metadata=None,
    ):
        self.point_model = point_model
        self.interval_model = interval_model
        self.alpha = alpha
        self.bin_edges = np.asarray(bin_edges, dtype=float)
        self.bin_quantiles = {int(k): float(v) for k, v in bin_quantiles.items()}
        self.default_q = float(default_q)
        self.decision_threshold_interval_width = float(decision_threshold_interval_width)
        self.classification_threshold = float(classification_threshold)
        self.metadata = metadata or {}

    def predict_proba(self, X):
        return self.point_model.predict_proba(X)

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.classification_threshold).astype(int)

    def predict_interval(self, X):
        p = self.interval_model.predict_proba(X)[:, 1]
        bin_ids = np.digitize(p, self.bin_edges[1:-1], right=True)
        q = np.array([self.bin_quantiles.get(int(b), self.default_q) for b in bin_ids])
        p_low = np.clip(p - q, 0.0, 1.0)
        p_high = np.clip(p + q, 0.0, 1.0)
        return np.column_stack([p_low, p_high])

    def decision(self, X):
        intervals = self.predict_interval(X)
        widths = intervals[:, 1] - intervals[:, 0]
        return np.where(widths > self.decision_threshold_interval_width, "agent", "auto")

    def predict_service(self, X):
        proba = self.predict_proba(X)[:, 1]
        intervals = self.predict_interval(X)
        widths = intervals[:, 1] - intervals[:, 0]
        decisions = np.where(widths > self.decision_threshold_interval_width, "agent", "auto")
        preds = (proba >= self.classification_threshold).astype(int)
        return {
            "prediction": preds,
            "probability_default": proba,
            "p_low": intervals[:, 0],
            "p_high": intervals[:, 1],
            "interval_width": widths,
            "decision": decisions,
        }
