import json

import numpy as np
import pandas as pd
import pytest

from geopredict import cnn
from geopredict.config import MODEL_DIR, REPORT_DIR, ROOT
from geopredict.data import copied_rows, load_blind, load_training
from geopredict.decode import smooth, transition_matrix
from geopredict.features import cnn_features, tree_features
from geopredict.interpret import beds, explain, prediction_table
from geopredict.las_io import UnusableLog, detect_curves, read_las, standardise
from geopredict.metrics import summary
from geopredict.model import FaciesModel
from geopredict.update import RejectedWell, check_new_wells, decide

SAMPLES = ROOT / "sample data"


def synthetic(n=60, well="A", seed=0, geo=True):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Well": well, "Depth": 2800 + 0.5 * np.arange(n), "GR": rng.normal(65, 20, n),
        "ILD_log10": rng.normal(0.65, 0.2, n), "DeltaPHI": rng.normal(4, 3, n),
        "PHIND": rng.normal(13, 4, n), "PE": rng.normal(3.7, 0.5, n),
    })
    if geo:
        df["NM_M"], df["RELPOS"] = np.where(np.arange(n) < n // 2, 1, 2), 0.5
    return df


@pytest.fixture(scope="module", params=["full", "logs_only"])
def model(request):
    return FaciesModel.load(MODEL_DIR / f"{request.param}.joblib")


def contest_wells():
    try:
        return load_training(), load_blind()
    except OSError:
        pytest.skip("SEG data unavailable")


def vendor_log(n=200, **changes):
    """A plain vendor log in percent, feet and ohm-m."""
    rng = np.random.default_rng(0)
    log = pd.DataFrame({
        "Depth": 2800 + 0.5 * np.arange(n), "GR": rng.normal(65, 10, n), "RILD": 5.0,
        "CNPOR": rng.normal(20, 2, n), "DPOR": rng.normal(15, 2, n),
    })
    return log.assign(**changes)


def porosity(raw, units):
    return standardise(raw, units, detect_curves(raw.columns)).data["PHIND"].median()


def load_sample(number):
    raw, units, name = read_las((SAMPLES / f"{number}.las").read_bytes())
    return raw, units, name, detect_curves(raw.columns)


@pytest.mark.parametrize("build", [tree_features, cnn_features])
def test_features_of_one_well_ignore_the_other_wells(build):
    a, b = synthetic(well="A"), synthetic(well="B", seed=1)
    together = build(pd.concat([a, b], ignore_index=True), True)
    pd.testing.assert_frame_equal(together.iloc[: len(a)], build(a, True))


def test_probabilities_are_valid_and_run_without_labels(model):
    proba = model.predict_proba(synthetic())
    assert proba.shape == (60, 9)
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_missing_pe_is_handled(model):
    df = synthetic()
    df["PE"] = np.nan
    assert np.isfinite(model.predict_proba(df)).all()


def test_numpy_cnn_matches_pytorch():
    torch = pytest.importorskip("torch")
    net = cnn.build_network(6).eval()
    x = np.random.default_rng(0).normal(size=(40, 6))
    weights = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    ours = cnn.CNN(np.zeros(6), np.ones(6), [weights]).predict_proba(x, np.array(["A"] * 40))
    theirs = net(torch.tensor(x.T[None], dtype=torch.float32)).softmax(1)[0].T.detach().numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-5)


def test_smoothing_removes_an_isolated_sample_but_weight_zero_does_not():
    facies = np.repeat([1, 2, 1, 2], 25)
    transitions = transition_matrix(facies, np.array(["A"] * 100))
    proba = np.full((11, 9), 0.01)
    proba[:, 0] = 0.9
    proba[5, [0, 1]] = 0.42, 0.5
    np.testing.assert_allclose(smooth(proba, transitions, 0), proba / proba.sum(1, keepdims=True))
    assert (smooth(proba, transitions, 1).argmax(1) == 0).all()


def test_adjacent_accuracy():
    scores = summary([1, 1, 5], [1, 2, 9])
    assert scores["accuracy"] == pytest.approx(1 / 3)
    assert scores["adjacent_accuracy"] == pytest.approx(2 / 3)


def test_fraction_porosity_becomes_percent_and_resistivity_becomes_log10():
    raw, units, name, curves = load_sample("1055846634")
    well = standardise(raw, units, curves, name)
    assert 5 < well.data["PHIND"].median() < 20
    assert well.data["ILD_log10"].median() == pytest.approx(np.log10(raw["RT90"].median()), abs=0.1)
    assert set(well.data["Depth"].diff().dropna().mod(0.5)) == {0}


def test_low_resistivity_is_still_logged():
    raw = pd.DataFrame({
        "Depth": np.arange(100) * 0.5, "GR": 60.0, "RILD": 3.0, "CNPOR": 20.0, "DPOR": 15.0,
    })
    well = standardise(raw, {}, detect_curves(raw.columns))
    assert well.data["ILD_log10"].median() == pytest.approx(np.log10(3))
    assert well.data["DeltaPHI"].median() == pytest.approx(5)
    assert well.data["PHIND"].median() == pytest.approx(17.5)


def test_gamma_ray_only_well_is_refused():
    raw, units, name, curves = load_sample("1055814435")
    with pytest.raises(UnusableLog, match="deep resistivity"):
        standardise(raw, units, curves, name)


def test_contest_style_las_keeps_geology():
    df = synthetic().drop(columns="Well").rename(columns={"ILD_log10": "ILD_LOG10"})
    well = standardise(df, {}, detect_curves(df.columns))
    assert well.has_geology
    assert set(well.data["NM_M"]) == {1, 2}


def test_beds_cover_the_whole_interval(model):
    result = prediction_table(model, synthetic())
    table = beds(result)
    assert table["Thickness_ft"].sum() == pytest.approx(30)
    assert (table["Facies"] != table["Facies"].shift()).all()
    assert np.isfinite(explain(model, synthetic(), 10, 2)).all()


def test_shipped_model_reproduces_the_reported_blind_score(model):
    _, blind = contest_wells()
    name = "full" if model.use_geo else "logs_only"
    expected = json.loads((REPORT_DIR / "metrics.json").read_text())[f"{name}_blind"]
    labelled = blind["Facies"].notna().to_numpy()
    pred = model.predict_proba(blind).argmax(1)[labelled] + 1
    scores = summary(blind["Facies"][labelled], pred)
    assert scores["accuracy"] == pytest.approx(expected["Ensemble + HMM"]["accuracy"], abs=0.005)


@pytest.mark.parametrize("well", ["STUART", "CRAWFORD"])
def test_dashboard_renders(well):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.sidebar.selectbox[0].set_value(well).run()
    assert not app.exception
    assert len(app.metric) == 4


def test_no_training_row_appears_in_a_test_well():
    train, blind = contest_wells()
    assert copied_rows(train, blind) == 0
    for well in set(train["Well"]):
        held_out = train["Well"] == well
        assert copied_rows(train[~held_out], train[held_out]) == 0


def test_porosity_units_follow_the_values_not_the_label():
    percent = vendor_log()
    fraction = vendor_log(CNPOR=percent["CNPOR"] / 100, DPOR=percent["DPOR"] / 100)
    expected = porosity(percent, {})
    for label in ("PU", "V/V", ""):
        units = {"CNPOR": label, "DPOR": label}
        assert porosity(fraction, units) == pytest.approx(expected)
        assert porosity(percent, units) == pytest.approx(expected)


def test_undeclared_nulls_do_not_hide_fractions():
    raw = vendor_log()
    raw[["CNPOR", "DPOR"]] /= 100
    raw.loc[::5, ["CNPOR", "DPOR"]] = -9999
    assert porosity(raw, {}) == pytest.approx(17.5, abs=1)


@pytest.mark.parametrize("unit,scale", [("M", 0.3048), ("MT", 0.3048), ("", 0.3048), (".1IN", 120)])
def test_depth_units(unit, scale):
    raw = vendor_log()
    raw["Depth"] *= scale
    well = standardise(raw, {"Depth": unit}, detect_curves(raw.columns))
    assert well.data["Depth"].iloc[[0, -1]].tolist() == pytest.approx([2800, 2899.5], abs=0.5)


def test_unknown_depth_unit_is_refused():
    with pytest.raises(UnusableLog, match="depth unit"):
        raw = vendor_log()
        standardise(raw, {"Depth": "FATHOM"}, detect_curves(raw.columns))


def test_geology_stays_at_the_right_depth_in_a_metric_file():
    df = synthetic(400).drop(columns="Well")
    boundary = df.loc[df["NM_M"] == 2, "Depth"].min()
    df["Depth"] *= 0.3048
    well = standardise(df, {"Depth": "M"}, detect_curves(df.columns))
    assert well.has_geology and len(well.data) == 400
    found = well.data.loc[well.data["NM_M"] == 2, "Depth"].min()
    assert found == pytest.approx(boundary, abs=0.5)


def test_one_corrupt_depth_is_dropped():
    raw = vendor_log()
    raw.loc[10, "Depth"] = 5e7
    well = standardise(raw, {"Depth": "FT"}, detect_curves(raw.columns))
    assert len(well.data) == 200


def test_density_in_kg_per_m3():
    raw = vendor_log(RHOB=2450.0).drop(columns="DPOR")
    well = standardise(raw, {"Depth": "FT"}, detect_curves(raw.columns))
    assert (well.data["PHIND"] - well.data["DeltaPHI"] / 2).median() == pytest.approx(15.2, abs=0.1)


def test_repeated_mnemonics_use_the_first():
    assert detect_curves(["Depth", "GR:1", "GR:2"])["GR"] == "GR:1"


def test_miscalibrated_well_is_flagged(model):
    _, blind = contest_wells()
    well = blind[blind["Well"] == "STUART"]
    assert model.domain.shifted_curves(well) == []
    assert model.domain.shifted_curves(well.assign(PHIND=well["PHIND"] + 6)) == ["PHIND"]


def test_damaged_model_is_refused(tmp_path):
    for suffix in ("json", "joblib"):
        content = (MODEL_DIR / f"full.{suffix}").read_bytes()
        (tmp_path / f"full.{suffix}").write_bytes(content + b" ")
    with pytest.raises(ValueError, match="checksum"):
        FaciesModel.load(tmp_path / "full.joblib")


def test_new_wells_are_checked_before_training():
    old = synthetic(well="old").assign(Facies=3)
    new = synthetic(well="new", seed=1).assign(Facies=3)
    assert len(check_new_wells(new, old, True)) == len(new)
    for bad, reason in [
        (old, "Already"), (old.assign(Well="renamed"), "copies"), (new.head(20), "needed"),
        (new.drop(columns="GR"), "Missing"), (new.iloc[:, :-1], "Missing"),
        (pd.concat([new] + [synthetic(120, "new2", 2).assign(Facies=3).iloc[::2]]), "sampled"),
    ]:
        with pytest.raises(RejectedWell, match=reason):
            check_new_wells(bad, old, True)


def test_gate():
    champion = {"A": 0.50, "B": 0.60}
    assert decide(champion, {"A": 0.55, "B": 0.58}, {}).promote
    assert not decide(champion, {"A": 0.49, "B": 0.60}, {}).promote
    assert not decide(champion, {"A": 0.70, "B": 0.50}, {}).promote


def test_dashboard_falls_back_when_the_download_fails(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    def offline():
        raise OSError("offline")

    st.cache_data.clear()
    monkeypatch.setattr("geopredict.data.load_blind", offline)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception
    assert "sample well" in app.warning[0].value
