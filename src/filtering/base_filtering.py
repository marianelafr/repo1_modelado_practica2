from feature_engine.selection import DropConstantFeatures, DropCorrelatedFeatures, ProbeFeatureSelection
from sklearn.ensemble import RandomForestClassifier


class BaseFiltering:
    def __init__(
        self,
        constant_tol=0.9,
        correlation_threshold=0.8,
        correlation_method="pearson",
        probe_n_probes=10,
        probe_scoring="roc_auc",
        probe_cv=3,
        probe_n_estimators=50,
        probe_max_depth=10,
        random_state=42,
    ):
        self.drop_constant = DropConstantFeatures(tol=constant_tol)
        self.drop_correlated = DropCorrelatedFeatures(
            variables=None,
            method=correlation_method,
            threshold=correlation_threshold,
        )
        self.probe_selection = ProbeFeatureSelection(
            estimator=RandomForestClassifier(
                n_estimators=probe_n_estimators,
                max_depth=probe_max_depth,
                random_state=random_state,
                n_jobs=-1,
            ),
            variables=None,
            scoring=probe_scoring,
            n_probes=probe_n_probes,
            distribution="normal",
            cv=probe_cv,
            random_state=random_state,
            confirm_variables=False,
        )

    def fit(self, x_data, y_data):
        self.drop_constant.fit(x_data)
        x_no_constant = self.drop_constant.transform(x_data)
        self.n_dropped_constant = x_data.shape[1] - x_no_constant.shape[1]

        self.drop_correlated.fit(x_no_constant, y_data)
        x_no_correlated = self.drop_correlated.transform(x_no_constant)
        self.n_dropped_correlated = x_no_constant.shape[1] - x_no_correlated.shape[1]

        self.probe_selection.fit(x_no_correlated, y_data)
        x_final = self.probe_selection.transform(x_no_correlated)
        self.n_dropped_probe = x_no_correlated.shape[1] - x_final.shape[1]
        self.n_features_initial = x_data.shape[1]
        self.n_features_final = x_final.shape[1]
        self.selected_features = x_final.columns.tolist()

    def transform(self, x_data):
        x_out = self.drop_constant.transform(x_data)
        x_out = self.drop_correlated.transform(x_out)
        x_out = self.probe_selection.transform(x_out)
        return x_out

    def print_summary(self):
        print("=" * 60)
        print("RESUMEN DEL PIPELINE DE FILTRADO")
        print("=" * 60)
        print(f"  Features iniciales:              {self.n_features_initial}")
        print(f"  Eliminadas cuasi-constantes:     -{self.n_dropped_constant}")
        print(f"  Eliminadas por correlacion:       -{self.n_dropped_correlated}")
        print(f"  Eliminadas por ProbeFeature:      -{self.n_dropped_probe}")
        print(f"  Features seleccionadas finales:  {self.n_features_final}")
        print("=" * 60)
