
# streamlit_pmc_void_surrogate_app.py
# ------------------------------------------------------------
# Streamlit web GUI for PMC Void Surrogate Model
#
# 실행:
#   pip install -r requirements.txt
#   streamlit run streamlit_pmc_void_surrogate_app.py
# ------------------------------------------------------------

import os
import io
import joblib
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from scipy.optimize import differential_evolution
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
N_CASES = 1201

INPUT_COLS = ["Btm", "Bow", "Top", "Height", "Subloss", "alpha"]
OUTPUT_COLS = ["void_Height", "Void_Width", "Area", "Volume", "Void_start_z", "Void_end_z"]

SLIDER_RANGES = {
    "Btm": (20.0, 200.0),
    "Bow": (50.0, 350.0),
    "Top": (80.0, 450.0),
    "Height": (250.0, 900.0),
    "Subloss": (0.0, 250.0),
    "alpha": (0.2, 1.8),
}

DEFAULT_INPUT = {
    "Btm": 80.0,
    "Bow": 180.0,
    "Top": 240.0,
    "Height": 600.0,
    "Subloss": 80.0,
    "alpha": 1.1,
}

REFERENCE_INPUT = DEFAULT_INPUT.copy()


def make_synthetic_pmc_data(n_cases=N_CASES, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)

    doe_id = np.arange(n_cases)

    Height = rng.uniform(250, 900, n_cases)
    Btm = rng.uniform(25, 180, n_cases)
    Bow = Btm + rng.uniform(20, 180, n_cases)
    Top = Bow + rng.uniform(10, 180, n_cases)
    Subloss = rng.uniform(0, 220, n_cases)
    alpha = rng.uniform(0.2, 1.8, n_cases)

    taper = (Top - Btm) / Height
    bow_ratio = Bow / np.maximum(Btm, 1e-6)
    sub_ratio = Subloss / np.maximum(Height, 1e-6)

    score = (
        0.95 * taper
        + 0.22 * np.log1p(bow_ratio)
        + 0.35 * alpha
        + 0.75 * sub_ratio
        - 0.004 * Btm
        + rng.normal(0, 0.08, n_cases)
    )

    tendency = 1 / (1 + np.exp(-3.0 * (score - np.median(score))))

    void_Height = Height * (0.05 + 0.42 * tendency) + rng.normal(0, 10, n_cases)
    Void_Width = (0.08 * Bow + 0.22 * (Bow - Btm) + 18 * alpha) * tendency + rng.normal(0, 4, n_cases)

    Void_start_z = Height * (0.01 + 0.20 * tendency) + 0.18 * Subloss + rng.normal(0, 8, n_cases)
    Void_end_z = Void_start_z + void_Height + rng.normal(0, 8, n_cases)

    void_Height = np.clip(void_Height, 0, Height * 0.80)
    Void_Width = np.clip(Void_Width, 0, Bow * 0.90)

    Void_start_z = np.clip(Void_start_z, Height * 0.01, Height * 0.75)
    Void_end_z = np.clip(Void_end_z, Void_start_z + 1e-3, Height * 0.80)

    void_Height = np.minimum(void_Height, Void_end_z - Void_start_z)
    void_Height = np.clip(void_Height, 0, None)

    Area = 0.75 * void_Height * Void_Width + rng.normal(0, 80, n_cases)
    Area = np.clip(Area, 0, None)

    Volume = Area * (0.5 * Void_Width + 0.08 * Bow) + rng.normal(0, 1500, n_cases)
    Volume = np.clip(Volume, 0, None)

    return pd.DataFrame({
        "doe_id": doe_id,
        "Btm": Btm,
        "Bow": Bow,
        "Top": Top,
        "Height": Height,
        "Subloss": Subloss,
        "alpha": alpha,
        "void_Height": void_Height,
        "Void_Width": Void_Width,
        "Area": Area,
        "Volume": Volume,
        "Void_start_z": Void_start_z,
        "Void_end_z": Void_end_z,
    })


def get_candidate_models():
    models = {}

    for degree in [1, 2, 3]:
        models[f"Polynomial_Ridge_deg{degree}"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ])

    models["LinearRegression"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])

    models["Lasso"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=0.001, max_iter=20000, random_state=RANDOM_STATE)),
    ])

    models["ElasticNet"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", ElasticNet(alpha=0.001, l1_ratio=0.3, max_iter=20000, random_state=RANDOM_STATE)),
    ])

    models["RandomForest"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    models["ExtraTrees"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    models["GradientBoosting"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])

    models["HistGradientBoosting"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])

    models["SVR_RBF"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=30, epsilon=0.05, gamma="scale")),
    ])

    models["KNN"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=12, weights="distance")),
    ])

    return models


@st.cache_resource(show_spinner=True)
def train_or_load_bundle(uploaded_csv_bytes=None):
    if uploaded_csv_bytes is not None:
        df = pd.read_csv(io.BytesIO(uploaded_csv_bytes))
    else:
        df = make_synthetic_pmc_data()

    X = df[INPUT_COLS].copy()

    bundle = {
        "input_cols": INPUT_COLS,
        "output_cols": OUTPUT_COLS,
        "best_models": {},
        "best_model_names": {},
        "metrics": {},
        "parity_data": {},
        "data": df.copy(),
    }

    for output_name in OUTPUT_COLS:
        y = df[output_name].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=RANDOM_STATE
        )

        candidate_models = get_candidate_models()
        rows = []
        fitted = {}

        for name, model in candidate_models.items():
            model.fit(X_train, y_train)
            pred_train = model.predict(X_train)
            pred_test = model.predict(X_test)

            rows.append({
                "model": name,
                "train_RMSE": np.sqrt(mean_squared_error(y_train, pred_train)),
                "test_RMSE": np.sqrt(mean_squared_error(y_test, pred_test)),
                "test_MAE": mean_absolute_error(y_test, pred_test),
                "train_R2": r2_score(y_train, pred_train),
                "test_R2": r2_score(y_test, pred_test),
            })
            fitted[name] = model

        result_df = pd.DataFrame(rows).sort_values("test_RMSE")
        best_name = result_df.iloc[0]["model"]
        best_model = fitted[best_name]

        bundle["best_models"][output_name] = best_model
        bundle["best_model_names"][output_name] = best_name
        bundle["metrics"][output_name] = result_df.iloc[0].to_dict()
        bundle["parity_data"][output_name] = {
            "y_train_real": y_train.to_numpy(),
            "y_train_pred": best_model.predict(X_train),
            "y_test_real": y_test.to_numpy(),
            "y_test_pred": best_model.predict(X_test),
        }

    return bundle


def predict_bundle(case, bundle):
    x = pd.DataFrame([case])[INPUT_COLS]
    return {o: float(bundle["best_models"][o].predict(x)[0]) for o in OUTPUT_COLS}


def fig_validation(bundle):
    r2_df = pd.DataFrame({
        "Output": OUTPUT_COLS,
        "Test R2": [bundle["metrics"][o]["test_R2"] for o in OUTPUT_COLS],
        "Best model": [bundle["best_model_names"][o] for o in OUTPUT_COLS],
    })
    fig = px.bar(r2_df, x="Output", y="Test R2", text="Test R2", hover_data=["Best model"])
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(title="Final Test R² by Output Parameter", yaxis_range=[0, 1.05])
    return fig


def fig_parity(bundle, output):
    p = bundle["parity_data"][output]
    df_train = pd.DataFrame({"Real": p["y_train_real"], "Predicted": p["y_train_pred"], "Set": "Train"})
    df_test = pd.DataFrame({"Real": p["y_test_real"], "Predicted": p["y_test_pred"], "Set": "Test"})
    df = pd.concat([df_train, df_test], ignore_index=True)

    fig = px.scatter(df, x="Real", y="Predicted", color="Set", opacity=0.65)
    min_v = min(df["Real"].min(), df["Predicted"].min())
    max_v = max(df["Real"].max(), df["Predicted"].max())
    fig.add_trace(go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines", name="y=x", line=dict(dash="dash")))
    fig.update_layout(
        title=f"{output} parity plot / {bundle['best_model_names'][output]} / Test R²={bundle['metrics'][output]['test_R2']:.3f}",
        height=450,
    )
    return fig


def fig_trench_void(case, pred, show_ref=False, bundle=None):
    fig = go.Figure()

    def add_shape(inp, pr, name, line_color=None, dash=None, fill_void=True):
        Btm, Bow, Top, Height, Subloss = inp["Btm"], inp["Bow"], inp["Top"], inp["Height"], inp["Subloss"]
        z_line = np.array([-Subloss, 0.0, 0.80 * Height, Height])
        left_x = np.array([-Btm * 0.4 / 2, -Btm / 2, -Bow / 2, -Top / 2])
        right_x = -left_x

        fig.add_trace(go.Scatter(x=left_x, y=z_line, mode="lines", name=f"{name} left", line=dict(color=line_color, dash=dash)))
        fig.add_trace(go.Scatter(x=right_x, y=z_line, mode="lines", name=f"{name} right", line=dict(color=line_color, dash=dash), showlegend=False))

        # width guide
        for half_w, z, label in [(Top/2, Height, "Top"), (Bow/2, 0.8*Height, "Bow"), (Btm/2, 0, "Btm"), (Btm*0.4/2, -Subloss, "Subloss bottom")]:
            fig.add_trace(go.Scatter(
                x=[-half_w, half_w], y=[z, z], mode="lines",
                name=f"{name} {label}", line=dict(color=line_color, dash=dash), showlegend=False
            ))

        vh = max(0.0, pr["void_Height"])
        vw = max(0.0, pr["Void_Width"])
        vs = max(0.0, pr["Void_start_z"])

        if vh > 0 and vw > 0:
            t = np.linspace(0, 2*np.pi, 200)
            x = (vw/2) * np.cos(t)
            y = vs + vh/2 + (vh/2) * np.sin(t)
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines",
                fill="toself" if fill_void else None,
                name=f"{name} void",
                line=dict(color=line_color, dash=dash),
                opacity=0.65,
            ))

    add_shape(case, pred, "Current", line_color="royalblue", dash=None, fill_void=True)

    if show_ref and bundle is not None:
        ref_pred = predict_bundle(REFERENCE_INPUT, bundle)
        add_shape(REFERENCE_INPUT, ref_pred, "Reference", line_color="gray", dash="dash", fill_void=False)

    width_max = max(case["Top"], case["Bow"], case["Btm"], pred["Void_Width"], REFERENCE_INPUT["Top"]) * 0.9
    z_min = -max(case["Subloss"], REFERENCE_INPUT["Subloss"]) - 50
    z_max = max(case["Height"], REFERENCE_INPUT["Height"]) + 50

    fig.update_layout(
        title="2D Trench Profile and Predicted Void Shape",
        xaxis_title="x position [nm]",
        yaxis_title="z position [nm]",
        xaxis=dict(range=[-width_max, width_max], scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[z_min, z_max]),
        height=680,
    )
    return fig


def grid_prediction(x_param, y_param, output, bundle, n=45):
    base = DEFAULT_INPUT.copy()
    x_min, x_max = SLIDER_RANGES[x_param]
    y_min, y_max = SLIDER_RANGES[y_param]
    xs = np.linspace(x_min, x_max, n)
    ys = np.linspace(y_min, y_max, n)
    Xg, Yg = np.meshgrid(xs, ys)

    cases = []
    for xv, yv in zip(Xg.ravel(), Yg.ravel()):
        c = base.copy()
        c[x_param] = float(xv)
        c[y_param] = float(yv)
        if c["Bow"] < c["Btm"]:
            c["Bow"] = c["Btm"]
        if c["Top"] < c["Bow"]:
            c["Top"] = c["Bow"]
        cases.append(c)

    X_df = pd.DataFrame(cases)[INPUT_COLS]
    Z = bundle["best_models"][output].predict(X_df).reshape(Xg.shape)
    return Xg, Yg, Z


st.set_page_config(page_title="PMC Void Surrogate Model", layout="wide")
st.title("PMC Void Surrogate Model GUI")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload real PMC CSV", type=["csv"])
    uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
    if uploaded is None:
        st.info("No CSV uploaded. Synthetic dummy data is used.")

bundle = train_or_load_bundle(uploaded_bytes)

tabs = st.tabs([
    "1. Model Validation",
    "2. Void Shape Visualization",
    "3. Sensitivity",
    "4. DOE / Contour / 3D",
    "5. Process Window / Optimizer",
])

with tabs[0]:
    st.subheader("Model Validation")
    st.plotly_chart(fig_validation(bundle), use_container_width=True)

    selected = st.selectbox("Parity plot output", OUTPUT_COLS, index=0)
    st.plotly_chart(fig_parity(bundle, selected), use_container_width=True)

    summary = pd.DataFrame([
        {
            "Output": o,
            "Best model": bundle["best_model_names"][o],
            "Test R2": bundle["metrics"][o]["test_R2"],
            "Test RMSE": bundle["metrics"][o]["test_RMSE"],
            "Test MAE": bundle["metrics"][o]["test_MAE"],
        }
        for o in OUTPUT_COLS
    ])
    st.dataframe(summary, use_container_width=True)

with tabs[1]:
    st.subheader("Void Shape Visualization")

    c1, c2 = st.columns([1, 2])

    with c1:
        case = {}
        for p in INPUT_COLS:
            lo, hi = SLIDER_RANGES[p]
            case[p] = st.slider(p, lo, hi, DEFAULT_INPUT[p], step=0.1 if p == "alpha" else 1.0)

        show_ref = st.toggle("Show reference", value=False)
        pred = predict_bundle(case, bundle)

        st.write("Predicted outputs")
        st.dataframe(pd.DataFrame([pred]).T.rename(columns={0: "Predicted"}))

    with c2:
        st.plotly_chart(fig_trench_void(case, pred, show_ref, bundle), use_container_width=True)

with tabs[2]:
    st.subheader("Sensitivity and DOE Correlation")

    output = st.selectbox("Output parameter", OUTPUT_COLS, index=3, key="sens_output")
    delta_pct = st.slider("Perturbation [%]", 1.0, 30.0, 5.0, 0.5) / 100.0
    base_case = DEFAULT_INPUT.copy()
    base_pred = predict_bundle(base_case, bundle)[output]

    sens_rows = []
    for p in INPUT_COLS:
        step = abs(base_case[p]) * delta_pct
        lo = base_case.copy()
        hi = base_case.copy()
        lo[p] = max(SLIDER_RANGES[p][0], base_case[p] - step)
        hi[p] = min(SLIDER_RANGES[p][1], base_case[p] + step)
        lo_pred = predict_bundle(lo, bundle)[output]
        hi_pred = predict_bundle(hi, bundle)[output]
        denom = (hi[p] - lo[p]) / max(abs(base_case[p]), 1e-12)
        numer = (hi_pred - lo_pred) / max(abs(base_pred), 1e-12)
        sens_rows.append({"Input": p, "Sensitivity": numer / max(abs(denom), 1e-12)})

    sens_df = pd.DataFrame(sens_rows).sort_values("Sensitivity", key=lambda s: abs(s), ascending=False)
    fig = px.bar(sens_df, x="Input", y="Sensitivity", text="Sensitivity")
    fig.update_traces(marker_color="orange", texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(title=f"Local sensitivity for {output}")
    st.plotly_chart(fig, use_container_width=True)

    df = bundle["data"]
    corr_df = pd.DataFrame({
        "Input": INPUT_COLS,
        "Correlation": [df[p].corr(df[output]) for p in INPUT_COLS],
    }).sort_values("Correlation", key=lambda s: abs(s), ascending=False)
    st.dataframe(corr_df, use_container_width=True)

    cols = st.columns(3)
    for i, p in enumerate(INPUT_COLS):
        with cols[i % 3]:
            corr = df[p].corr(df[output])
            scatter = px.scatter(df, x=p, y=output, opacity=0.55, trendline="ols", title=f"{output} vs {p} / corr={corr:.3f}")
            st.plotly_chart(scatter, use_container_width=True)

with tabs[3]:
    st.subheader("DOE Explorer / Contour / 3D Surface")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x_param = st.selectbox("X parameter", INPUT_COLS, index=1)
    with c2:
        y_param = st.selectbox("Y parameter", INPUT_COLS, index=3)
    with c3:
        output = st.selectbox("Output", OUTPUT_COLS, index=2, key="contour_output")
    with c4:
        mode = st.selectbox("Mode", ["Contour", "3D Surface"], index=0)

    show_doe = st.toggle("Show DOE", value=False, key="show_doe_contour")

    if x_param == y_param:
        st.warning("X parameter and Y parameter must be different.")
    else:
        Xg, Yg, Z = grid_prediction(x_param, y_param, output, bundle, n=55)
        df = bundle["data"]

        if mode == "Contour":
            fig = go.Figure()
            fig.add_trace(go.Contour(x=Xg[0], y=Yg[:, 0], z=Z, contours_coloring="heatmap", colorbar=dict(title=output)))
            if show_doe:
                fig.add_trace(go.Scatter(
                    x=df[x_param], y=df[y_param],
                    mode="markers",
                    marker=dict(size=5, color="black", opacity=0.35),
                    name="DOE data",
                ))
            fig.update_layout(title=f"Contour: {output}=f({x_param}, {y_param})", xaxis_title=x_param, yaxis_title=y_param, height=700)
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig = go.Figure()
            fig.add_trace(go.Surface(x=Xg, y=Yg, z=Z, opacity=0.85, colorbar=dict(title=output)))
            if show_doe:
                fig.add_trace(go.Scatter3d(
                    x=df[x_param], y=df[y_param], z=df[output],
                    mode="markers",
                    marker=dict(size=2, color="black", opacity=0.35),
                    name="DOE data",
                ))
            fig.update_layout(
                title=f"3D Surface: {output}=f({x_param}, {y_param})",
                scene=dict(xaxis_title=x_param, yaxis_title=y_param, zaxis_title=output),
                height=700,
            )
            st.plotly_chart(fig, use_container_width=True)

with tabs[4]:
    st.subheader("Process Window / Optimizer")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x_param = st.selectbox("X parameter", INPUT_COLS, index=1, key="proc_x")
    with c2:
        y_param = st.selectbox("Y parameter", INPUT_COLS, index=3, key="proc_y")
    with c3:
        output = st.selectbox("Constraint output", OUTPUT_COLS, index=2, key="proc_output")
    with c4:
        threshold = st.number_input("GOOD: output ≤ threshold", value=2000.0)

    if x_param != y_param:
        Xg, Yg, Z = grid_prediction(x_param, y_param, output, bundle, n=55)
        good = Z <= threshold

        fig = go.Figure()
        fig.add_trace(go.Contour(x=Xg[0], y=Yg[:, 0], z=good.astype(float), contours_coloring="heatmap", colorbar=dict(title="GOOD=1")))
        fig.add_trace(go.Contour(x=Xg[0], y=Yg[:, 0], z=Z, contours_coloring="lines", showscale=False, line=dict(width=1)))
        fig.update_layout(title=f"Process Window: {output} ≤ {threshold}", xaxis_title=x_param, yaxis_title=y_param, height=650)
        st.plotly_chart(fig, use_container_width=True)

        st.write(f"GOOD ratio: {100*np.mean(good):.2f}%")

    if st.button("Find recommended condition"):
        bounds = [SLIDER_RANGES[p] for p in INPUT_COLS]

        def objective(x):
            case = {p: float(v) for p, v in zip(INPUT_COLS, x)}
            penalty = 0
            if case["Bow"] < case["Btm"]:
                penalty += (case["Btm"] - case["Bow"]) ** 2
            if case["Top"] < case["Bow"]:
                penalty += (case["Bow"] - case["Top"]) ** 2
            pred = predict_bundle(case, bundle)
            target = pred[output]
            violation = max(0.0, target - threshold)
            return target + 10.0 * violation + penalty

        if SCIPY_AVAILABLE:
            result = differential_evolution(objective, bounds=bounds, seed=RANDOM_STATE, maxiter=80, popsize=10, polish=True)
            x_best = result.x
        else:
            rng = np.random.default_rng(RANDOM_STATE)
            best_val = np.inf
            x_best = None
            for _ in range(5000):
                x = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
                val = objective(x)
                if val < best_val:
                    best_val = val
                    x_best = x

        best_case = {p: float(v) for p, v in zip(INPUT_COLS, x_best)}
        best_case["Bow"] = max(best_case["Bow"], best_case["Btm"])
        best_case["Top"] = max(best_case["Top"], best_case["Bow"])
        pred = predict_bundle(best_case, bundle)

        st.write("Recommended condition")
        st.dataframe(pd.DataFrame([best_case]), use_container_width=True)
        st.write("Predicted outputs")
        st.dataframe(pd.DataFrame([pred]).T.rename(columns={0: "Predicted"}), use_container_width=True)
