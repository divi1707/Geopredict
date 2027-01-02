"""GeoPredict dashboard. Run with: streamlit run app.py"""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from geopredict.config import FACIES, MODEL_DIR, REPORT_DIR, ROOT, STEP_FT
from geopredict.data import load_blind
from geopredict.interpret import beds, explain, prediction_table
from geopredict.las_io import ALIASES, LABELS, UnusableLog, detect_curves, read_las, standardise
from geopredict.model import FaciesModel

TRAINED_THICKNESS_FT = 250
LOW_CONFIDENCE = 0.4
SAMPLE_LAS = ROOT / "sample data" / "1055846634.las"

st.set_page_config(page_title="GeoPredict", page_icon="🪨", layout="wide")


@st.cache_resource(show_spinner="Loading models")
def get_model(name: str) -> FaciesModel:
    return FaciesModel.load(MODEL_DIR / f"{name}.joblib")


def choose_model(variant: str, blind: bool) -> str:
    """Uploads use the retrained model if one passed the gate. The blind wells never do, because
    that model may have learned from them."""
    production = f"production/{variant}"
    exists = (MODEL_DIR / f"{production}.joblib").exists()
    return production if exists and not blind else variant


@st.cache_data(show_spinner="Downloading the blind wells")
def get_blind() -> pd.DataFrame:
    return load_blind()


@st.cache_data
def parse(content: bytes):
    return read_las(content)


@st.cache_data(show_spinner="Predicting facies")
def predict(name: str, df: pd.DataFrame) -> pd.DataFrame:
    return prediction_table(get_model(name), df)


@st.cache_data
def get_metrics() -> dict:
    return json.loads((REPORT_DIR / "metrics.json").read_text())


def label(i: int) -> str:
    return f"{FACIES[i][0]}: {FACIES[i][1]}"


def log_plot(result: pd.DataFrame, show_core: bool) -> go.Figure:
    tracks = ["Gamma ray", "Resistivity", "Porosity", "PE"]
    tracks += (["Core"] if show_core else []) + ["Predicted", "Confidence"]
    widths = [1.3, 1.2, 1.2, 0.9] + ([0.5] if show_core else []) + [0.5, 0.9]
    fig = make_subplots(
        1, len(tracks), shared_yaxes=True, column_widths=widths, horizontal_spacing=0.012,
        subplot_titles=tracks,
    )
    # Blank rows break the lines where logs are missing.
    depth = result["Depth"]
    breaks = result.loc[depth.diff().shift(-1) > STEP_FT * 1.5, ["Depth"]] + STEP_FT / 2
    curves = pd.concat([result, breaks]).sort_values("Depth")

    def line(x, col, name, color, legend=False):
        fig.add_scatter(
            x=x, y=curves["Depth"], mode="lines", name=name, showlegend=legend,
            line={"color": color, "width": 1.4}, row=1, col=col,
            hovertemplate=f"{name}: %{{x:.2f}}<br>%{{y:.1f}} ft<extra></extra>",
        )

    line(curves["GR"], 1, "GR (API)", "#2a78d6")
    line(10 ** curves["ILD_log10"], 2, "Deep resistivity (ohm-m)", "#2a78d6")
    line(curves["PHIND"] + curves["DeltaPHI"] / 2, 3, "Neutron (%)", "#2a78d6", True)
    line(curves["PHIND"] - curves["DeltaPHI"] / 2, 3, "Density (%)", "#eb6834", True)
    line(curves["PE"], 4, "PE (b/e)", "#2a78d6")

    def strip(column, col):
        for i in FACIES:
            rows = result[result[column] == i]
            if rows.empty:
                continue
            fig.add_bar(
                x=[1] * len(rows), y=rows["Depth"], orientation="h", width=STEP_FT,
                marker={"color": FACIES[i][2], "line": {"width": 0}}, name=label(i),
                showlegend=False, row=1, col=col,
                hovertemplate=f"{label(i)}<br>%{{y:.1f}} ft<extra>{column}</extra>",
            )

    if show_core:
        strip("Facies", 5)
    pred_col = 6 if show_core else 5
    strip("Predicted", pred_col)
    present = set(result["Predicted"]) | (set(result["Facies"]) if show_core else set())
    for i in FACIES:
        if i in present:
            fig.add_scatter(
                x=[None], y=[None], mode="markers", name=label(i), row=1, col=pred_col,
                marker={"symbol": "square", "size": 11, "color": FACIES[i][2]},
            )
    line(100 * curves["Confidence"], pred_col + 1, "Confidence (%)", "#6b6a64")

    fig.update_yaxes(range=[depth.max() + 1, depth.min() - 1], showgrid=True)
    fig.update_yaxes(title_text="Depth (ft)", row=1, col=1)
    fig.update_xaxes(title_text="API", row=1, col=1)
    fig.update_xaxes(type="log", title_text="ohm-m", row=1, col=2)
    fig.update_xaxes(title_text="%", autorange="reversed", row=1, col=3)
    fig.update_xaxes(title_text="b/e", row=1, col=4)
    for col in range(5, pred_col + 1):
        fig.update_xaxes(range=[0, 1], showticklabels=False, showgrid=False, row=1, col=col)
    fig.update_xaxes(range=[0, 100], title_text="%", row=1, col=pred_col + 1)
    fig.update_layout(
        height=820, barmode="overlay", bargap=0, margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend={"orientation": "h", "y": -0.09, "itemclick": False, "itemdoubleclick": False},
    )
    return fig


def choose_well():
    """Return (samples, notes, is a blind well) for the selected source, or stop the page."""
    source = st.sidebar.radio("Data", ["Blind test well", "Upload LAS files"])
    if source == "Blind test well":
        name = st.sidebar.selectbox("Well", ["STUART", "CRAWFORD"])
        st.sidebar.caption(
            "Kansas wells the model never trained on. Core descriptions are shown for comparison."
        )
        try:
            blind = get_blind()
        except Exception as error:
            st.warning(
                f"The blind wells could not be downloaded from the SEG repository ({error}), so "
                "this is a sample well without a core description."
            )
            raw, units, sample = parse(SAMPLE_LAS.read_bytes())
            well = standardise(raw, units, detect_curves(raw.columns), sample)
            return well.data, well.notes, False
        return blind[blind["Well"] == name].reset_index(drop=True), [], True

    files = st.sidebar.file_uploader("LAS files", type=["las"], accept_multiple_files=True)
    if not files:
        st.info(
            "Upload one or more LAS files in the sidebar. Each needs gamma ray, deep resistivity, "
            "neutron and density curves. Units and mnemonics are worked out for you."
        )
        st.stop()
    file = files[0]
    if len(files) > 1:
        position = st.sidebar.selectbox(
            "Well", range(len(files)), format_func=lambda i: files[i].name
        )
        file = files[position]
    try:
        raw, units, name = parse(file.getvalue())
    except Exception as error:
        st.error(f"{file.name} could not be read as a LAS file: {error}")
        st.stop()

    curves = detect_curves(raw.columns)
    with st.sidebar.expander("Curve mapping"):
        for role in ALIASES:
            options = [None, *[c for c in raw.columns if c != "Depth"]]
            choice = st.selectbox(
                LABELS[role].capitalize(), options, index=options.index(curves.get(role)),
                format_func=lambda c: "Not available" if c is None else c,
                key=f"{file.name}-{role}",
            )
            curves.pop(role, None)
            if choice is not None:
                curves[role] = choice
    try:
        well = standardise(raw, units, curves, name)
    except UnusableLog as error:
        st.error(str(error))
        st.stop()
    return well.data, well.notes, False


st.title("GeoPredict")
st.caption("Rock facies from wireline logs, tested on wells the model has never seen.")

data, notes, is_blind = choose_well()
if data["Depth"].max() - data["Depth"].min() > 1:
    low, high = float(data["Depth"].min()), float(data["Depth"].max())
    top, base = st.sidebar.slider(
        "Interval to interpret (ft)", low, high, (low, high), step=STEP_FT,
        key=f"depth-{data['Well'][0]}",
        help="Set this to the Council Grove Group. The model compares each log with the rest of "
        "this interval, so changing it can change predictions. To look closer, zoom the plot.",
    )
    data = data[data["Depth"].between(top, base)].reset_index(drop=True)
if len(data) < 20:
    st.warning("Choose an interval of at least 10 ft.")
    st.stop()

variant = "full" if {"NM_M", "RELPOS"} <= set(data) else "logs_only"
model_name = choose_model(variant, is_blind)
result = predict(model_name, data)
metrics = get_metrics()
tested = metrics[f"{variant}_blind"]["Ensemble + HMM"]["accuracy"]

view, table_tab, why_tab, performance_tab = st.tabs(
    ["Interpretation", "Beds and export", "Why this facies?", "Model performance"]
)

with view:
    core = data["Facies"].isin(list(FACIES)) if "Facies" in data else pd.Series(False, data.index)
    columns = st.columns(4)
    columns[0].metric("Interval", f"{len(result) * STEP_FT:,.0f} ft")
    columns[1].metric("Mean confidence", f"{result['Confidence'].mean():.0%}")
    columns[2].metric(
        "Looks like training data", f"{result['In_domain'].mean():.0%}",
        help="Share of samples whose logs fall inside the range covered by the training wells.",
    )
    if core.any():
        hit = (result["Predicted"] == data["Facies"])[core].mean()
        columns[3].metric("Agrees with core", f"{hit:.0%}")
    else:
        columns[3].metric(
            "Accuracy on test wells", f"{tested:.0%}",
            help="Measured on two other wells in the Council Grove, Kansas, by a model that had "
            "not seen them. This well has no core description, so its own accuracy is unknown.",
        )

    if variant == "logs_only":
        notes = [*notes, "No marine indicator (NM_M) or relative position (RELPOS) in this file, "
                 "so the logs-only model is used."]
    if len(result) * STEP_FT > 2 * TRAINED_THICKNESS_FT:
        st.warning(
            f"The model learned from about {TRAINED_THICKNESS_FT} ft of the Council Grove Group in "
            "each well. Predictions outside that formation are not reliable, so narrow the depth "
            "interval to it."
        )
    if result["In_domain"].mean() < 0.9:
        st.warning("More than 10% of these samples look unlike the training wells.")
    shifted = get_model(model_name).domain.shifted_curves(data)
    if shifted:
        st.warning(
            f"The typical {' and '.join(shifted)} here is outside the range of every training well. "
            "That usually means a units or calibration problem, or a different formation."
        )
    if (result["Predicted"] == 6).any():
        notes = [*notes, "Read wackestone as wackestone or mudstone: these logs do not separate "
                 "the two reliably."]
    if notes:
        st.caption(" ".join(notes))
    st.plotly_chart(log_plot(result, bool(core.any())), width="stretch")

with table_tab:
    bed_table = beds(result)
    st.subheader("Net thickness")
    thickness = bed_table.groupby("Facies")["Thickness_ft"].sum()
    fig = go.Figure(
        go.Bar(
            x=thickness.values, y=[label(i) for i in thickness.index], orientation="h",
            marker_color=[FACIES[i][2] for i in thickness.index],
            text=[f"{v:.1f} ft" for v in thickness.values], textposition="outside",
            hovertemplate="%{y}<br>%{x:.1f} ft<extra></extra>", cliponaxis=False,
        )
    )
    fig.update_layout(
        height=60 + 38 * len(thickness), margin={"l": 10, "r": 60, "t": 10, "b": 10}, bargap=0.35
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Thickness (ft)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Beds")
    st.dataframe(
        bed_table, hide_index=True, width="stretch",
        column_config={
            "Top_ft": st.column_config.NumberColumn("Top (ft)", format="%.1f"),
            "Base_ft": st.column_config.NumberColumn("Base (ft)", format="%.1f"),
            "Thickness_ft": st.column_config.NumberColumn("Thickness (ft)", format="%.1f"),
            "Confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
        },
    )
    file_stem = str(data["Well"][0]).replace(" ", "_").replace("/", "-")
    left, right = st.columns(2)
    left.download_button(
        "Download every sample (CSV)", result.to_csv(index=False), f"{file_stem}_facies.csv"
    )
    right.download_button(
        "Download beds (CSV)", bed_table.to_csv(index=False), f"{file_stem}_beds.csv"
    )

with why_tab:
    depths = result["Depth"].tolist()
    depth = st.select_slider("Depth (ft)", depths, value=depths[len(depths) // 2])
    row = depths.index(depth)
    sample = result.iloc[row]
    first, second = int(sample["Predicted"]), int(sample["Runner_up"])
    st.markdown(
        f"**{label(first)}** with {sample['Confidence']:.0%} confidence. "
        f"The next most likely is {label(second)} "
        f"at {sample['P_' + FACIES[second][0]]:.0%}."
    )
    if sample["Confidence"] < LOW_CONFIDENCE:
        st.warning("Low confidence. Check this depth by hand.")
    effect = explain(get_model(model_name), data, row, first)
    fig = go.Figure(
        go.Bar(
            x=effect.values, y=effect.index, orientation="h",
            marker_color=["#2a78d6" if v > 0 else "#e34948" for v in effect.values],
            text=[f"{v:+.2f}" for v in effect.values], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>",
        )
    )
    fig.update_layout(height=280, margin={"l": 10, "r": 50, "t": 10, "b": 10}, bargap=0.4)
    fig.update_xaxes(title_text=f"Effect on the {FACIES[first][0]} score (SHAP, log-odds)")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Blue pushed towards this facies and red pushed away. This explains the XGBoost member, "
        "one of the three models that vote."
    )

with performance_tab:
    st.markdown(
        "Random rows put half-foot neighbours of the test samples into training, which inflates "
        "the score. The honest question is how the model does on a **well it has never seen**."
    )
    rows = [
        ("Always the most common facies", "Leave one well out",
         metrics["trivial_unseen_wells"]["most_common_facies"]),
        ("Version 1", "Random rows (inflated)", metrics["v1_random_rows"]),
        ("Version 1", "Leave one well out", metrics["v1_unseen_wells"]),
        ("Version 1", "Blind wells", metrics["v1_blind"]),
        ("Version 3", "Leave one well out", metrics["full_unseen_wells"]["Ensemble + HMM"]),
        ("Version 3", "Blind wells", metrics["full_blind"]["Ensemble + HMM"]),
        ("Version 3, logs only", "Leave one well out",
         metrics["logs_only_unseen_wells"]["Ensemble + HMM"]),
        ("Version 3, logs only", "Blind wells", metrics["logs_only_blind"]["Ensemble + HMM"]),
    ]
    st.dataframe(
        pd.DataFrame(
            [
                {"Model": m, "Test": t, "Accuracy": f"{s['accuracy']:.1%}",
                 "Macro F1": f"{s['macro_f1']:.2f}",
                 "Within adjacent facies": f"{s['adjacent_accuracy']:.1%}"}
                for m, t, s in rows
            ]
        ),
        hide_index=True, width="stretch",
    )
    coverage = metrics[f"{variant}_blind"]["accuracy_at_coverage"]
    st.markdown(
        f"Confidence is informative: on the blind wells, the most confident half of the "
        f"predictions is right {coverage['50%']:.0%} of the time, against {coverage['100%']:.0%} "
        "overall."
    )
    for name in ("validation", "learning_curve", "confusion"):
        st.image(str(REPORT_DIR / "figures" / f"{name}.png"))
