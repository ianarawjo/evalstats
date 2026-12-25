"""Tests for the new compare() / load_from() / EvalResults / ComparisonResult API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import evalstats as es
from evalstats.config import set_alpha_ci, get_alpha_ci
from evalstats.loader import EvalResults, EvalLoadError
from evalstats.api import ComparisonResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def restore_alpha():
    original = get_alpha_ci()
    yield
    set_alpha_ci(original)


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _binary_dict(n: int = 30, seed: int = 0) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    return {
        "A": rng.binomial(1, 0.7, n).astype(float).tolist(),
        "B": rng.binomial(1, 0.4, n).astype(float).tolist(),
    }


def _continuous_dict(n: int = 30, seed: int = 0) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    return {
        "X": rng.uniform(0.6, 0.9, n).tolist(),
        "Y": rng.uniform(0.3, 0.7, n).tolist(),
    }


# ---------------------------------------------------------------------------
# load_from
# ---------------------------------------------------------------------------

def test_load_from_dataframe_basic():
    df = pd.DataFrame({
        "model": ["A", "A", "B", "B"],
        "item": ["q1", "q2", "q1", "q2"],
        "score": [1.0, 0.0, 0.0, 1.0],
    })
    evaldata = es.load_from(df)
    assert isinstance(evaldata, EvalResults)
    assert evaldata.score_type == "binary"


def test_load_from_list_of_dicts():
    records = [
        {"model": "A", "item": "q1", "score": 1},
        {"model": "A", "item": "q2", "score": 0},
        {"model": "B", "item": "q1", "score": 0},
        {"model": "B", "item": "q2", "score": 1},
    ]
    evaldata = es.load_from(records)
    assert isinstance(evaldata, EvalResults)


def test_load_from_col_map():
    df = pd.DataFrame({
        "llm": ["A", "B"],
        "q_id": ["q1", "q1"],
        "result": [1.0, 0.0],
    })
    evaldata = es.load_from(df, col_map={"llm": "model", "q_id": "item", "result": "score"})
    assert isinstance(evaldata, EvalResults)


def test_load_from_raises_on_empty():
    with pytest.raises(EvalLoadError):
        es.load_from(pd.DataFrame())


def test_load_from_raises_on_duplicate_column_names():
    df = pd.DataFrame({
        "model": ["A", "A", "B", "B"],
        "item": ["q1", "q2", "q1", "q2"],
        "score": [1.0, 0.0, 0.0, 1.0],
    })
    df_dup = pd.concat([df, df[["score"]]], axis=1)
    assert list(df_dup.columns) == ["model", "item", "score", "score"]
    with pytest.raises(EvalLoadError, match="[Dd]uplicate column"):
        es.load_from(df_dup)


def test_compare_raises_clear_error_on_nan_in_factor_column():
    df = pd.DataFrame({
        "model": ["A", "A", "B", "B", None],
        "item": ["q1", "q2", "q1", "q2", "q3"],
        "score": [1.0, 0.0, 0.0, 1.0, 0.5],
    })
    evaldata = es.load_from(df)
    with pytest.raises(ValueError, match="factor column 'model' contains 1 missing"):
        es.compare(evaldata, factors="model", metric="score")


# ---------------------------------------------------------------------------
# EvalResults.from_scores
# ---------------------------------------------------------------------------

def test_from_scores_flat_dict():
    scores = _binary_dict(20)
    evaldata = EvalResults.from_scores(scores, factors="model")
    assert isinstance(evaldata, EvalResults)
    assert evaldata.score_type == "binary"


def test_from_scores_2d_array_multirun():
    rng = np.random.default_rng(0)
    scores = {
        "A": rng.binomial(1, 0.7, (10, 3)).astype(float),  # 10 items × 3 runs
        "B": rng.binomial(1, 0.4, (10, 3)).astype(float),
    }
    evaldata = EvalResults.from_scores(scores, factors="model")
    assert isinstance(evaldata, EvalResults)


def test_from_scores_nested_dict():
    scores = {
        "gpt4": {"template_a": [1, 0, 1, 1, 0], "template_b": [0, 1, 1, 0, 1]},
        "claude": {"template_a": [1, 1, 1, 0, 0], "template_b": [0, 0, 1, 1, 0]},
    }
    evaldata = EvalResults.from_scores(scores)
    assert isinstance(evaldata, EvalResults)


# ---------------------------------------------------------------------------
# compare() — input coercion
# ---------------------------------------------------------------------------

def test_compare_accepts_dict_input():
    scores = _binary_dict(30)
    result = es.compare(scores, factors="model", rng=_rng())
    assert isinstance(result, ComparisonResult)


def test_compare_accepts_list_of_dicts():
    records = [
        {"model": "A", "item": str(i), "score": float(i % 2)}
        for i in range(20)
    ] + [
        {"model": "B", "item": str(i), "score": float((i + 1) % 2)}
        for i in range(20)
    ]
    result = es.compare(records, factors="model", rng=_rng())
    assert isinstance(result, ComparisonResult)


def test_compare_accepts_evalresults():
    df = pd.DataFrame({
        "model": ["A"] * 20 + ["B"] * 20,
        "item": [str(i % 20) for i in range(40)],
        "score": [1.0] * 12 + [0.0] * 8 + [0.0] * 14 + [1.0] * 6,
    })
    evaldata = es.load_from(df)
    result = es.compare(evaldata, factors="model", rng=_rng())
    assert isinstance(result, ComparisonResult)


def test_compare_raises_on_bad_input_type():
    with pytest.raises(TypeError, match="compare\\(\\) expects"):
        es.compare(42, factors="model")


# ---------------------------------------------------------------------------
# compare() — factor routing
# ---------------------------------------------------------------------------

def test_compare_model_factor_sets_entity_labels():
    scores = {"model_a": [1, 0, 1, 1, 0] * 6, "model_b": [0, 1, 0, 0, 1] * 6}
    result = es.compare(scores, factors="model", rng=_rng())
    assert set(result.labels) == {"model_a", "model_b"}


def test_compare_prompts_wrapper_returns_comparison_result():
    scores = _binary_dict(30)
    result = es.compare_prompts(scores, rng=_rng())
    assert isinstance(result, ComparisonResult)


def test_compare_models_wrapper_returns_comparison_result():
    scores = _binary_dict(30)
    result = es.compare_models(scores, rng=_rng())
    assert isinstance(result, ComparisonResult)


# ---------------------------------------------------------------------------
# ComparisonResult properties
# ---------------------------------------------------------------------------

def test_comparison_result_alpha_property():
    result = es.compare(_binary_dict(20), factors="model", alpha=0.10, rng=_rng())
    assert result.alpha == pytest.approx(0.10)


def test_comparison_result_alpha_from_global():
    set_alpha_ci(0.01)
    result = es.compare(_binary_dict(20), factors="model", rng=_rng())
    assert result.alpha == pytest.approx(0.01)


def test_comparison_result_labels():
    scores = {"X": [1, 0, 1] * 10, "Y": [0, 1, 0] * 10}
    result = es.compare(scores, factors="model", rng=_rng())
    assert set(result.labels) == {"X", "Y"}


def test_comparison_result_entity_stats_has_mean_and_ci():
    result = es.compare(_binary_dict(30), factors="model", rng=_rng())
    for lbl in result.labels:
        stats = result.entity_stats[lbl]
        assert hasattr(stats, "mean")
        assert hasattr(stats, "ci_low")
        assert hasattr(stats, "ci_high")
        assert 0.0 <= stats.ci_low <= stats.mean <= stats.ci_high <= 1.0


def test_comparison_result_pairwise_has_p_value():
    result = es.compare(_binary_dict(40), factors="model", rng=_rng())
    pair = result.pairwise.get("A", "B")
    assert pair is not None
    assert pair.p_value is not None
    assert 0.0 < pair.p_value <= 1.0


def test_comparison_result_unbeaten_returns_none_when_no_sig_diff():
    # Identical scores → no significant difference → unbeaten should be None
    scores = {"A": [1, 0, 1, 0, 1] * 4, "B": [1, 0, 1, 0, 1] * 4}
    result = es.compare(scores, factors="model", alpha=0.05, rng=_rng())
    assert result.unbeaten is None


def test_comparison_result_full_analysis_is_analysis_bundle():
    from evalstats.core.router import AnalysisBundle
    result = es.compare(_binary_dict(30), factors="model", rng=_rng())
    assert isinstance(result.full_analysis, AnalysisBundle)


# ---------------------------------------------------------------------------
# ComparisonResult.to_dict / to_frame
# ---------------------------------------------------------------------------

def test_to_dict_structure():
    result = es.compare(_binary_dict(20), factors="model", rng=_rng())
    d = result.to_dict()
    assert "entities" in d
    assert "pairwise" in d
    assert "alpha" in d
    assert isinstance(d["entities"], dict)
    assert isinstance(d["pairwise"], list)
    for lbl in result.labels:
        assert lbl in d["entities"]
        assert "mean" in d["entities"][lbl]
        assert "ci_low" in d["entities"][lbl]


def test_to_frame_has_entities_and_pairwise():
    result = es.compare(_binary_dict(20), factors="model", rng=_rng())
    frames = result.to_frame()
    assert "entities" in frames
    assert "pairwise" in frames
    assert "raw" in frames
    assert isinstance(frames["entities"], pd.DataFrame)
    assert "entity" in frames["entities"].columns
    assert "mean" in frames["entities"].columns


# ---------------------------------------------------------------------------
# summary / repr
# ---------------------------------------------------------------------------

def test_comparison_result_summary_runs(capsys):
    result = es.compare(_binary_dict(20), factors="model", rng=_rng())
    result.summary()
    captured = capsys.readouterr()
    assert len(captured.out) > 0


def test_comparison_result_repr():
    result = es.compare(_binary_dict(20), factors="model", rng=_rng())
    r = repr(result)
    assert "ComparisonResult" in r
    assert "model" in r


# ---------------------------------------------------------------------------
# Alpha integration
# ---------------------------------------------------------------------------

def test_explicit_alpha_overrides_global():
    set_alpha_ci(0.01)
    result = es.compare(_binary_dict(20), factors="model", alpha=0.20, rng=_rng())
    assert result.alpha == pytest.approx(0.20)


def test_none_alpha_uses_global():
    set_alpha_ci(0.03)
    result = es.compare(_binary_dict(20), factors="model", rng=_rng())
    assert result.alpha == pytest.approx(0.03)


# ---------------------------------------------------------------------------
# compare() — custom factor column names (non-"model" / non-"prompt")
# ---------------------------------------------------------------------------

def _chunker_scores(n: int = 40, seed: int = 0) -> dict:
    """Flat scores dict keyed by chunker strategy level."""
    rng = np.random.default_rng(seed)
    return {
        "fixed":    rng.binomial(1, 0.50, n).astype(float).tolist(),
        "sliding":  rng.binomial(1, 0.62, n).astype(float).tolist(),
        "semantic": rng.binomial(1, 0.74, n).astype(float).tolist(),
    }


def _retriever_scores(n: int = 40, seed: int = 0) -> dict:
    """Flat scores dict keyed by retriever strategy level."""
    rng = np.random.default_rng(seed)
    return {
        "bm25":  rng.binomial(1, 0.52, n).astype(float).tolist(),
        "dense": rng.binomial(1, 0.64, n).astype(float).tolist(),
        "hybrid":rng.binomial(1, 0.72, n).astype(float).tolist(),
    }


def _chunker_retriever_scores(n: int = 30, seed: int = 0) -> dict:
    """Nested scores dict: outer=chunker, inner=retriever."""
    rng = np.random.default_rng(seed)
    chunkers  = ["fixed", "sliding", "semantic"]
    retrievers = ["bm25", "dense", "hybrid"]
    effects_c = {"fixed": 0.00, "sliding": 0.05, "semantic": 0.10}
    effects_r = {"bm25": 0.00, "dense": 0.07, "hybrid": 0.12}
    return {
        c: {
            r: rng.binomial(1, min(0.55 + effects_c[c] + effects_r[r], 0.95), n)
                   .astype(float).tolist()
            for r in retrievers
        }
        for c in chunkers
    }


class TestCompareCustomFactors:
    """compare() with user-defined factor column names (not 'model' or 'prompt')."""

    def test_single_factor_chunker_labels(self):
        result = es.compare(_chunker_scores(), factors="chunker", rng=_rng())
        assert isinstance(result, ComparisonResult)
        assert set(result.labels) == {"fixed", "sliding", "semantic"}

    def test_single_factor_retriever_labels(self):
        result = es.compare(_retriever_scores(), factors="retriever", rng=_rng())
        assert isinstance(result, ComparisonResult)
        assert set(result.labels) == {"bm25", "dense", "hybrid"}

    def test_single_factor_pairwise_count(self):
        result = es.compare(_chunker_scores(), factors="chunker", rng=_rng())
        # C(3, 2) = 3 pairwise comparisons
        assert len(result.pairwise.results) == 3

    def test_single_factor_to_dict(self):
        result = es.compare(_retriever_scores(), factors="retriever", rng=_rng())
        d = result.to_dict()
        assert set(d["entities"].keys()) == {"bm25", "dense", "hybrid"}
        assert len(d["pairwise"]) == 3

    def test_single_factor_entity_stats_has_ci(self):
        result = es.compare(_chunker_scores(n=50), factors="chunker", rng=_rng())
        for lbl in result.labels:
            stats = result.entity_stats[lbl]
            assert 0.0 <= stats.ci_low <= stats.mean <= stats.ci_high <= 1.0

    def test_single_factor_summary_runs(self, capsys):
        result = es.compare(_chunker_scores(), factors="chunker", rng=_rng())
        result.summary()
        out = capsys.readouterr().out
        assert "fixed" in out
        assert "sliding" in out
        assert "semantic" in out

    def test_single_factor_user_factors_preserved(self):
        # The original factor name should be preserved in the result metadata.
        result = es.compare(_chunker_scores(), factors="chunker", rng=_rng())
        assert result._factors == "chunker"

    def test_factorial_two_custom_factors_returns_result(self):
        result = es.compare(
            _chunker_retriever_scores(), factors=["chunker", "retriever"], rng=_rng()
        )
        assert isinstance(result, ComparisonResult)
        assert result.full_analysis is not None

    def test_factorial_two_custom_factors_label_count(self):
        result = es.compare(
            _chunker_retriever_scores(), factors=["chunker", "retriever"], rng=_rng()
        )
        # 3 chunkers × 3 retrievers = 9 treatment cells
        assert len(result.labels) == 9

    def test_factorial_two_custom_factors_labels_contain_levels(self):
        result = es.compare(
            _chunker_retriever_scores(), factors=["chunker", "retriever"], rng=_rng()
        )
        label_text = " ".join(result.labels)
        for level in ["fixed", "sliding", "semantic", "bm25", "dense", "hybrid"]:
            assert level in label_text

    def test_factorial_summary_runs(self, capsys):
        result = es.compare(
            _chunker_retriever_scores(), factors=["chunker", "retriever"], rng=_rng()
        )
        result.summary()
        assert len(capsys.readouterr().out) > 0

    def test_factorial_user_factors_preserved(self):
        result = es.compare(
            _chunker_retriever_scores(), factors=["chunker", "retriever"], rng=_rng()
        )
        assert result._factors == ["chunker", "retriever"]


# ---------------------------------------------------------------------------
# load_from(factors=...) -- declaring the column that varies the condition
# ---------------------------------------------------------------------------

def _within_subjects_df(n=30, conditions=("baseline", "variant"), seed=0):
    """The same items scored under every condition, with no canonical role
    column. Without factors=, `item` alone is not a unique key."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        {"item": f"i{i}", "condition": c, "score": float(rng.integers(1, 6))}
        for i in range(n) for c in conditions
    ])


def test_load_from_factors_makes_repeated_items_loadable():
    df = _within_subjects_df()
    with pytest.raises(EvalLoadError, match="duplicate"):
        es.load_from(df, metric_cols=["score"])
    ev = es.load_from(df, metric_cols=["score"], factors="condition")
    assert ev._factor_cols == ["condition"]
    assert ev._declared_factors == ["condition"]


def test_load_from_factors_accepts_a_list():
    df = _within_subjects_df()
    ev = es.load_from(df, metric_cols=["score"], factors=["condition"])
    assert ev._declared_factors == ["condition"]


def test_load_from_factors_rejects_a_column_that_is_not_there():
    df = _within_subjects_df()
    with pytest.raises(EvalLoadError, match="not found in the data"):
        es.load_from(df, metric_cols=["score"], factors="nope")


def test_load_from_factors_still_catches_real_duplicates():
    """Declaring a factor widens the key; it must not switch the check off."""
    df = _within_subjects_df()
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(EvalLoadError, match="duplicate"):
        es.load_from(dup, metric_cols=["score"], factors="condition")


def test_load_from_factors_does_not_put_incidental_columns_in_the_key():
    """A per-row column would make every row unique and defeat the check."""
    df = _within_subjects_df()
    df["notes"] = [f"free text {i}" for i in range(len(df))]
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(EvalLoadError, match="duplicate"):
        es.load_from(dup, metric_cols=["score"], factors="condition")


def test_compare_runs_on_a_declared_factor():
    df = _within_subjects_df()
    ev = es.load_from(df, metric_cols=["score"], factors="condition")
    res = es.compare(ev, factors="condition", metric="score",
                     score_range=(1, 5), design="paired")
    assert sorted(res.labels) == ["baseline", "variant"]


def test_judge_alignment_prefers_the_declared_factor():
    """With an incidental column present there are two factor columns; the
    declared one has to win, or alignment cannot tell which to group by."""
    rng = np.random.default_rng(1)
    labeled = set(rng.choice(40, 20, replace=False).tolist())
    rows = []
    for i in range(40):
        for c in ("baseline", "variant"):
            rows.append({"item": f"i{i}", "condition": c, "notes": f"t{i}",
                         "score": float(rng.integers(1, 6)),
                         "human_score": (float(rng.integers(1, 6))
                                         if i in labeled else np.nan)})
    ev = es.load_from(pd.DataFrame(rows), metric_cols=["score", "human_score"],
                      factors="condition")
    ar = es.judge_alignment(ev, llm_metric="score",
                            human_groundtruth="human_score", selection="random")
    assert ar.per_condition_metrics is not None
    assert ar.per_condition_metrics["column"] == "condition"


# ---------------------------------------------------------------------------
# score_type -- declaring what the data is, rather than having it guessed
# ---------------------------------------------------------------------------

def _likert_df(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        {"item": f"i{i}", "condition": c, "score": float(rng.integers(1, 6))}
        for i in range(n) for c in ("a", "b")
    ])


@pytest.mark.parametrize("values,expected", [
    ([0.0, 1.0, 1.0, 0.0], "binary"),
    ([1.0, 2.0, 3.0, 5.0], "likert"),
    ([0.0, 4.0, 10.0], "likert"),          # a scale starting at zero
    ([0.0, 7.0, 18.0, 25.0], "likert"),    # a 0-25 rubric is still discrete
    ([0.0, 45.0, 99.0], "continuous"),     # a 0-100 grade is continuous
    ([-3.0, 0.0, 4.0], "continuous"),      # a rating scale does not go negative
    ([0.12, 0.55, 0.9], "continuous"),
    ([1.0, 1.5, 2.5], "continuous"),       # half points are not whole numbers
])
def test_detect_score_type_covers_the_three_types(values, expected):
    from evalstats.loader import _detect_score_type
    assert _detect_score_type(pd.Series(values)) == expected


def test_load_from_rejects_a_score_type_that_is_not_one_of_the_three():
    df = _likert_df()
    with pytest.raises(EvalLoadError, match="not one of"):
        es.load_from(df, metric_cols={"score": "grade"}, factors="condition")


def test_compare_rejects_a_score_type_that_is_not_one_of_the_three():
    ev = es.load_from(_likert_df(), metric_cols=["score"], factors="condition")
    with pytest.raises(ValueError, match="score_type must be one of"):
        es.compare(ev, factors="condition", metric="score",
                   score_range=(1, 5), design="paired", score_type="grade")


def _paired_ci_method(ev, **kwargs):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        es.compare(ev, factors="condition", metric="score", score_range=(1, 5),
                   design="paired", **kwargs).summary()
    # Both sections state a CI method and the marginal one comes first, so
    # scope to the pairwise block rather than matching on wording.
    pairwise = buf.getvalue().split("Pairwise Comparisons", 1)[1]
    return [ln for ln in pairwise.splitlines() if "CI method:" in ln][0]


def test_compare_score_type_steers_the_paired_ci_method():
    """continuous says the discreteness is incidental, which is the one fork
    the CI selection actually turns on."""
    ev = es.load_from(_likert_df(), metric_cols=["score"], factors="condition")
    assert "NIG" in _paired_ci_method(ev)                              # detected
    assert "NIG" in _paired_ci_method(ev, score_type="likert")
    assert "logit-t" in _paired_ci_method(ev, score_type="continuous")


def test_compare_score_type_steers_the_unpaired_family():
    ev = es.load_from(_likert_df(), metric_cols=["score"], factors="condition")
    base = es.compare(ev, factors="condition", metric="score",
                      score_range=(1, 5), design="unpaired")
    declared = es.compare(ev, factors="condition", metric="score",
                          score_range=(1, 5), design="unpaired", score_type="binary")
    assert base.family == "rank_based"
    assert declared.family == "binary_proportion"


def test_score_type_declared_to_load_from_reaches_compare():
    """The loader's declaration used to be reported and then ignored."""
    df = _likert_df()
    auto = es.load_from(df, metric_cols=["score"], factors="condition")
    declared = es.load_from(df, metric_cols={"score": "continuous"}, factors="condition")
    assert "NIG" in _paired_ci_method(auto)
    assert "logit-t" in _paired_ci_method(declared)


def test_eval_type_still_works_as_an_alias():
    ev = es.load_from(_likert_df(), metric_cols=["score"], factors="condition")
    assert "logit-t" in _paired_ci_method(ev, eval_type="continuous")
    assert "NIG" in _paired_ci_method(ev, eval_type="likert")


def test_explicit_score_type_beats_the_loader_declaration():
    df = _likert_df()
    ev = es.load_from(df, metric_cols={"score": "continuous"}, factors="condition")
    assert "logit-t" in _paired_ci_method(ev)
    assert "NIG" in _paired_ci_method(ev, score_type="likert")


# ---------------------------------------------------------------------------
# model / prompt axes
# ---------------------------------------------------------------------------

def _model_prompt_df(models, prompts, n=30, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        {"model": m, "prompt": p, "item": f"q{i}",
         "score": float(np.clip(rng.normal(0.5 + 0.05 * j, 0.15), 0, 1))}
        for m in models for j, p in enumerate(prompts) for i in range(n)
    ])


def test_prompts_on_a_single_model():
    ev = es.load_from(_model_prompt_df(["gpt"], ["A", "B"]))
    res = es.compare(ev, factors="prompt")
    assert sorted(res.labels) == ["A", "B"]


def test_models_on_a_single_prompt():
    ev = es.load_from(_model_prompt_df(["gpt", "claude"], ["A"]))
    res = es.compare(ev, factors="model")
    assert sorted(res.labels) == ["claude", "gpt"]


def test_model_by_prompt_entities_are_the_cells():
    import warnings
    ev = es.load_from(_model_prompt_df(["gpt", "claude"], ["A", "B"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = es.compare(ev, factors=["model", "prompt"])
    assert not any("only 2 runs" in str(w.message) for w in caught)
    assert len(res.to_frame()["entities"]) == 4
    assert sorted(res.as_view("model").labels) == ["claude", "gpt"]
    assert sorted(res.as_view("prompt").labels) == ["A", "B"]


def test_prompts_across_models_average_over_models():
    df = _model_prompt_df(["m0", "m1", "m2"], ["A", "B"])
    pw = es.compare(es.load_from(df), factors="prompt").pairwise.get("A", "B")
    pooled = df[df.prompt == "A"].score.mean() - df[df.prompt == "B"].score.mean()
    assert pw.point_diff == pytest.approx(pooled)
    assert pw.n_runs == 1


def test_two_custom_factors_do_not_use_the_lmm():
    from evalstats.core.bundles import MultiModelBundle
    df = _model_prompt_df(["m0", "m1"], ["A", "B"]).rename(
        columns={"model": "chunker", "prompt": "retriever"})
    ev = es.load_from(df, metric_cols=["score"], factors=["chunker", "retriever"])
    res = es.compare(ev, factors=["chunker", "retriever"], metric="score")
    assert isinstance(res._analysis, MultiModelBundle)
    assert sorted(res.as_view("retriever").labels) == ["A", "B"]


def test_more_than_two_factors_is_refused():
    df = _model_prompt_df(["m0", "m1"], ["A", "B"])
    df["temp"] = np.where(df["item"].str[1:].astype(int) % 2 == 0, "hot", "cold")
    ev = es.load_from(df, metric_cols=["score"], factors=["model", "prompt", "temp"])
    with pytest.raises(ValueError, match="at most two factors"):
        es.compare(ev, factors=["model", "prompt", "temp"], metric="score")


@pytest.mark.parametrize("kw", [{"method": "lmm"}, {"backend": "lmm"}])
def test_factorial_lmm_is_opt_in(kw):
    ev = es.load_from(_model_prompt_df(["m0", "m1"], ["A", "B"]))
    res = es.compare(ev, factors=["model", "prompt"], **kw)
    assert res._analysis.factorial_lmm_info is not None


def test_model_by_prompt_on_a_single_model_compares_prompts():
    ev = es.load_from(_model_prompt_df(["gpt"], ["A", "B"]))
    with pytest.warns(UserWarning, match="single value"):
        res = es.compare(ev, factors=["model", "prompt"])
    assert sorted(res.labels) == ["A", "B"]


def test_method_and_correction_are_named_parameters():
    import inspect
    params = inspect.signature(es.compare).parameters
    assert "method" in params and "correction" in params
    ev = es.load_from(_model_prompt_df(["gpt"], ["A", "B", "C"]))
    res = es.compare(ev, factors="prompt", method="bootstrap", correction="bonferroni",
                     n_bootstrap=200)
    assert res.pairwise.correction_method == "bonferroni"


# ---------------------------------------------------------------------------
# multi-run binary pairs use every run
# ---------------------------------------------------------------------------

def _binary_runs_df(prompts, n=40, runs=3, seed=101):
    """Run 0's difference is far from the pooled one at this seed."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        {"prompt": p, "item": f"q{i}", "run": r,
         "score": float(rng.random() < 0.3 + 0.2 * r + 0.1 * j)}
        for j, p in enumerate(prompts) for r in range(runs) for i in range(n)
    ])


def _run_matrix(df, prompt):
    return df[df.prompt == prompt].pivot(index="item", columns="run", values="score").to_numpy()


@pytest.mark.parametrize("method", ["auto", "mj_floor", "bootstrap"])
def test_binary_run_counts_preserve_signed_rank_ties(method):
    # 1 - 2/3 and 1/3 - 0 differ in floating point. Both are one success.
    scores = {"A": np.array([[1, 1, 1], [0, 0, 0]] * 11),
              "B": np.array([[1, 1, 0], [1, 0, 0]] * 11)}
    result = es.compare(scores, factors="model", method=method, n_bootstrap=200,
                        pairwise_test="wilcoxon", simultaneous_ci=False)
    pair = result.pairwise.get("A", "B")
    assert pair.rank_biserial == 0.0
    assert pair.p_value == 1.0
    assert [r["band"] for r in result.rank_bands()] == [1, 1]


def test_binary_signed_ranks_use_count_differences_in_both_directions():
    from scipy.stats import rankdata, wilcoxon

    df = _binary_runs_df(["A", "B"], runs=5)
    diff = _run_matrix(df, "A").sum(axis=1) - _run_matrix(df, "B").sum(axis=1)
    ranks = rankdata(abs(diff[diff != 0]))
    expected = np.dot(np.sign(diff[diff != 0]), ranks) / ranks.sum()
    result = es.compare(es.load_from(df), factors="prompt", pairwise_test="wilcoxon")
    assert result.pairwise.get("A", "B").effect_size == pytest.approx(expected)
    assert result.pairwise.get("B", "A").effect_size == pytest.approx(-expected)
    assert result.pairwise.get("A", "B").p_value == pytest.approx(wilcoxon(diff).pvalue)


def test_continuous_runs_keep_distinct_signed_ranks():
    # Genuine small differences must survive even with equal numbers of runs.
    scores = {"A": np.array([[0.2500000000001] * 3, [0.0] * 3] * 11),
              "B": np.array([[0.0] * 3, [0.25] * 3] * 11)}
    result = es.compare(scores, factors="model", method="bootstrap", n_bootstrap=200)
    # Eleven positive ranks average 17, the eleven smaller negative ranks average 6.
    assert result.pairwise.get("A", "B").effect_size == pytest.approx(11 / 23)


def test_multirun_binary_pair_uses_every_run():
    from evalstats.core.resampling import bonett_price_paired_ci_multirun_shrunk
    df = _binary_runs_df(["A", "B"])
    a, b = _run_matrix(df, "A"), _run_matrix(df, "B")
    pw = es.compare(es.load_from(df), factors="prompt").pairwise.get("A", "B")
    assert pw.n_runs == 3
    assert pw.point_diff == pytest.approx(a.mean() - b.mean())
    assert (pw.ci_low, pw.ci_high) == pytest.approx(bonett_price_paired_ci_multirun_shrunk(a, b, 0.05))

    def excludes_zero(alpha):
        lo, hi = bonett_price_paired_ci_multirun_shrunk(a, b, alpha)
        return lo > 0 or hi < 0
    # The p-value is the interval's dual: significant exactly when it excludes 0.
    assert 0 < pw.p_value < 1
    assert excludes_zero(pw.p_value * 1.01) and not excludes_zero(pw.p_value * 0.99)


@pytest.mark.parametrize("kind", ["binary", "constant_offset", "likert"])
def test_two_arms_keep_the_recommended_pairwise_ci(kind):
    """With one comparison there is nothing to adjust for."""
    rng = np.random.default_rng(0)
    n, kw = 30, {}
    if kind == "binary":
        a, b = (rng.random(n) < 0.6).astype(float), (rng.random(n) < 0.4).astype(float)
    elif kind == "constant_offset":
        a, b = np.full(n, 0.9), np.full(n, 0.8)
    else:
        a, b = rng.integers(1, 6, n).astype(float), rng.integers(1, 6, n).astype(float)
        kw = {"score_range": (1, 5)}
    df = pd.DataFrame([{"prompt": p, "item": f"q{i}", "score": v[i]}
                       for p, v in (("A", a), ("B", b)) for i in range(n)])
    on = es.compare(es.load_from(df), factors="prompt", **kw).pairwise
    off = es.compare(es.load_from(df), factors="prompt", simultaneous_ci=False, **kw).pairwise
    assert on.simultaneous_ci_method == "single"
    r_on, r_off = on.get("A", "B"), off.get("A", "B")
    assert (r_on.ci_low, r_on.ci_high) == pytest.approx((r_off.ci_low, r_off.ci_high))


def test_multirun_binary_simultaneous_ci_widens_the_multirun_interval():
    from evalstats.core.resampling import bonett_price_paired_ci_multirun_shrunk
    df = _binary_runs_df(["A", "B", "C"])
    res = es.compare(es.load_from(df), factors="prompt")
    alpha_adj = 1 - 0.95 ** (1 / 3)
    for (x, y), pw in res.pairwise.results.items():
        expected = bonett_price_paired_ci_multirun_shrunk(
            _run_matrix(df, x), _run_matrix(df, y), alpha_adj)
        assert (pw.ci_low, pw.ci_high) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# defaults and refusals that keep compare() on the recommended methods
# ---------------------------------------------------------------------------

def _ppi_evaldata(k=2, n_items=150, n_labels=40, shared=True, seed=5):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame([
        {"prompt": f"P{j}", "item": f"q{i}", "llm_score": float(rng.random() < 0.45 + 0.1 * j)}
        for j in range(k) for i in range(n_items)
    ])
    human = np.full(len(df), np.nan)
    shared_items = rng.choice(n_items, size=n_labels, replace=False)
    for j in range(k):
        items = shared_items if shared else rng.choice(n_items, size=n_labels, replace=False)
        rows = np.where((df.prompt == f"P{j}") & df.item.isin([f"q{i}" for i in items]))[0]
        for t in rows:
            v = df.loc[t, "llm_score"]
            human[t] = v if rng.random() < 0.85 else 1 - v
    df["human_score"] = human
    return es.load_from(df, metric_cols=["llm_score", "human_score"])


def _ppi_compare(ev, **kwargs):
    import warnings
    from evalstats.alignment import judge_alignment
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ar = judge_alignment(ev, llm_metric="llm_score", human_groundtruth="human_score",
                             selection="random")
        return es.compare(ev, factors="prompt", metric="llm_score",
                          alignment={"llm_score": ar}, n_mc=200, **kwargs)


def test_ppi_on_paired_data_refuses_labels_not_shared_across_conditions():
    with pytest.raises(ValueError, match="same items in every condition"):
        _ppi_compare(_ppi_evaldata(shared=False))


def test_ppi_auto_correction_is_shaffer():
    res = _ppi_compare(_ppi_evaldata(k=3, n_items=60))
    assert res.pairwise.correction_method == "shaffer"


@pytest.mark.parametrize("hi,expected", [(25, "nig"), (100, "logit-t")])
def test_integer_scales_above_50_points_are_continuous(hi, expected):
    import warnings
    rng = np.random.default_rng(0)
    df = pd.DataFrame([{"prompt": p, "item": f"q{i}", "score": float(rng.integers(0, hi + 1))}
                       for p in ("A", "B") for i in range(40)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = es.compare(es.load_from(df), factors="prompt", score_range=(0, hi))
    assert expected in res.pairwise.get("A", "B").test_method.lower()


def test_p_values_and_omnibus_are_on_by_default():
    df = _model_prompt_df(["gpt"], ["A", "B", "C"])
    res = es.compare(es.load_from(df), factors="prompt")
    assert res.p_value_method is not None
    assert res.pairwise.friedman is not None


def test_two_runs_are_flagged_at_the_top_of_the_summary(capsys):
    import warnings
    rng = np.random.default_rng(0)
    df = pd.DataFrame([{"prompt": p, "item": f"q{i}", "run": r, "score": float(rng.beta(4, 4))}
                       for p in ("A", "B") for r in range(2) for i in range(30)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es.compare(es.load_from(df), factors="prompt").summary()
    assert "only 2 runs" in capsys.readouterr().out.splitlines()[0]
