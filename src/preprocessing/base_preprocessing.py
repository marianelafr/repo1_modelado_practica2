import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, QuantileTransformer
from skrub import TextEncoder


class BasePreprocess:
    def __init__(self, var_to_process, target):
        self.raw_predictors_vars = pd.read_excel(var_to_process)
        self.raw_predictors_vars = (
            self.raw_predictors_vars.query("posible_predictora == 'si'").variable.tolist()
        )
        self.target_var = target
        self.poly = None

    def fit(self, data):
        df = pd.read_csv(data)
        self.train_X_data = df[self.raw_predictors_vars]
        self.train_y_data = df[[self.target_var]]

        size = self.train_X_data.shape[0]
        self.nulls_vars = (
            (self.train_X_data.isnull().sum() / size)
            .sort_values(ascending=False)
            .to_frame(name="nulls_perc")
            .reset_index()
        )
        self.var_with_most_nulls = (
            self.nulls_vars.query("nulls_perc > 0.98")["index"].tolist()
        )

        self.nulls_10_perc = self.nulls_vars.query("nulls_perc < 0.10")["index"].tolist()
        self.nulls_more_10_perc = (
            self.nulls_vars.query("nulls_perc >= 0.10 and nulls_perc <= 0.98")["index"].tolist()
        )

        self.categoric_vars = (
            self.train_X_data.loc[
                :, ~self.train_X_data.columns.isin(self.var_with_most_nulls)
            ]
            .select_dtypes(include="object")
            .columns.tolist()
        )

        self.train_X_data["earliest_cr_line"] = pd.to_datetime(self.train_X_data["earliest_cr_line"])
        self.train_X_data["earliest_cr_line_year"] = self.train_X_data["earliest_cr_line"].dt.year
        self.train_X_data["earliest_cr_line_month"] = (
            self.train_X_data["earliest_cr_line"].dt.month.astype(str)
        )

        categoric_vars_cardinality = (
            self.train_X_data[self.categoric_vars]
            .nunique()
            .sort_values(ascending=False)
            .to_frame(name="cardinality")
            .reset_index()
        )

        self.ohe_vars_low = (
            categoric_vars_cardinality.query("cardinality <= 50")["index"].tolist()
        )

        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.ohe.fit(self.train_X_data[self.ohe_vars_low])

        self.numeric_vars = (
            self.train_X_data.loc[
                :, ~self.train_X_data.columns.isin(self.var_with_most_nulls)
            ]
            .select_dtypes(include="number")
            .columns.tolist()
        )

        self.quantile_transformer = QuantileTransformer(output_distribution="normal")
        self.quantile_transformer.fit(self.train_X_data[self.numeric_vars])

        self.text_enc_title = TextEncoder(model_name="intfloat/e5-small-v2", n_components=20)
        self.text_enc_title.fit(self.train_X_data["emp_title"])

        self.train_X_data["desc_formated"] = np.where(
            self.train_X_data["desc"] == "DESCONOCIDO",
            "DESCONOCIDO",
            self.train_X_data["desc"].str.split("> ").str[1].str.split("<br>").str[0],
        )

        self.text_enc_desc = TextEncoder(model_name="intfloat/e5-small-v2", n_components=20)
        self.text_enc_desc.fit(self.train_X_data["desc_formated"])

    def transform(self, data):
        df = pd.read_csv(data)
        x_data = df[self.raw_predictors_vars]
        y_data = df[[self.target_var]]

        x_data = x_data.drop(columns=self.var_with_most_nulls)

        for var in self.nulls_10_perc:
            if var in self.categoric_vars:
                x_data[var] = x_data[var].fillna(x_data[var].mode()[0])
            else:
                x_data[var] = x_data[var].fillna(x_data[var].median())

        for var in self.nulls_more_10_perc:
            if var in self.categoric_vars:
                x_data[var] = x_data[var].fillna("DESCONOCIDO")
            else:
                x_data[var] = x_data[var].fillna(-1)

        x_data["earliest_cr_line"] = pd.to_datetime(x_data["earliest_cr_line"])
        x_data["earliest_cr_line_year"] = x_data["earliest_cr_line"].dt.year
        x_data["earliest_cr_line_month"] = x_data["earliest_cr_line"].dt.month.astype(str)

        x_ohe_data = self.ohe.transform(x_data[self.ohe_vars_low])
        x_ohe_data = pd.DataFrame(
            x_ohe_data,
            columns=self.ohe.get_feature_names_out(self.ohe_vars_low),
        )

        x_text_title = self.text_enc_title.transform(x_data["emp_title"])

        x_data["desc_formated"] = np.where(
            x_data["desc"] == "DESCONOCIDO",
            "DESCONOCIDO",
            x_data["desc"].str.split("> ").str[1].str.split("<br>").str[0],
        )

        x_text_desc = self.text_enc_desc.transform(x_data["desc_formated"])

        x_num_data = self.quantile_transformer.transform(x_data[self.numeric_vars])
        x_num_data = pd.DataFrame(x_num_data, columns=self.numeric_vars)

        if self.poly is None:
            self.poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
            self.poly.fit(x_num_data)

        x_cross_data = self.poly.transform(x_num_data)
        x_cross_data = pd.DataFrame(
            x_cross_data,
            columns=self.poly.get_feature_names_out(x_num_data.columns),
        )

        x_data_output = pd.concat(
            [x_ohe_data, x_text_title, x_text_desc, x_cross_data],
            axis=1,
        )

        y_data_out = y_data != "Fully Paid"
        return x_data_output, y_data_out
