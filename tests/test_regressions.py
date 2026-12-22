"""Tests for defects fixed while updating EMAT to current scientific Python packages."""

import asyncio

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.base import is_regressor
from sklearn.linear_model import SGDRegressor

import emat
from emat.learn import boosting, chaining, linear_model, multioutput, stacking
from emat.learn.anisotropic import AnisotropicGaussianProcessRegressor
from emat.model.asynchronous import AsyncExperimentalDesign
from emat.model.core_files import FilesCoreModel
from emat.model.core_python import PythonCoreModel, Road_Capacity_Investment
from emat.util import distributions


@pytest.fixture(scope="module")
def scope():
    return emat.Scope(emat.package_file("model", "tests", "road_test.yaml"))


@pytest.fixture(scope="module")
def model(scope):
    return PythonCoreModel(Road_Capacity_Investment, scope=scope)


@pytest.fixture(scope="module")
def results(model):
    return model.run_experiments(
        model.design_experiments(n_samples=80, sampler="lhs", random_seed=1)
    )


@pytest.fixture(scope="module")
def X(results):
    columns = ["alpha", "beta", "input_flow", "value_of_time", "expand_capacity"]
    return results[columns].astype(float)


@pytest.fixture(scope="module")
def Y(results):
    return results[["net_benefits", "time_savings"]].astype(float)


GPR = dict(n_restarts_optimizer=0, random_state=0)


LEARNERS = {
    "linear": lambda: linear_model.LinearRegression(),
    "linear_kbest_poly": lambda: linear_model.LinearRegression_KBestPoly(k=3),
    "linear_krange_poly": lambda: linear_model.LinearRegression_KRangeBestPoly(k_max=2),
    "gaussian": lambda: boosting.LinearAndGaussian(**GPR),
    "gaussian_cv_predict": lambda: boosting.LinearAndGaussian(use_cv_predict=True, **GPR),
    "gaussian_interact": lambda: boosting.LinearInteractAndGaussian(k=2, **GPR),
    "gaussian_interact_range": lambda: boosting.LinearInteractRangeAndGaussian(
        k_max=1, **GPR
    ),
    "gaussian_possible_interact": lambda: boosting.LinearPossibleInteractAndGaussian(
        cv=2, n_jobs=1, k_search=(1,), degree_search=(2,), **GPR
    ),
    "stacked": lambda: stacking.StackedSingleTargetRegressor(
        linear_model.LinearRegression(), linear_model.LinearRegression(), cv=3
    ),
    "diverse": lambda: multioutput.MultiOutputRegressorDiverse(
        [linear_model.LinearRegression(), linear_model.LinearRegression()]
    ),
    "chain": lambda: chaining.RegressorChain(
        linear_model.LinearRegression(stats_on_fit=False), order=[1, 0]
    ),
    "ensemble_chain": lambda: chaining.EnsembleRegressorChain(
        linear_model.LinearRegression(stats_on_fit=False), 2
    ),
}


@pytest.mark.parametrize("name", LEARNERS)
def test_learners_fit_and_predict(name, X, Y):
    estimator = LEARNERS[name]()
    assert is_regressor(estimator)
    prediction = estimator.fit(X, Y).predict(X)
    assert prediction.shape == Y.shape
    # time savings is easy to approximate, so each of these needs to do
    # far better than predicting the mean.
    residual = np.asarray(prediction)[:, 1] - Y["time_savings"].to_numpy()
    assert residual.var() < 0.5 * Y["time_savings"].var(ddof=0)
    if isinstance(prediction, pd.DataFrame):
        assert list(prediction.columns) == list(Y.columns)
        assert prediction.index.equals(X.index)


def test_diverse_partial_fit(X, Y):
    estimator = multioutput.MultiOutputRegressorDiverse([SGDRegressor(random_state=0)] * 2)
    assert estimator.partial_fit((X - X.mean()) / X.std(), Y) is estimator
    assert estimator.estimators_[0].coef_.shape == (X.shape[1],)
    without = multioutput.MultiOutputRegressorDiverse([linear_model.LinearRegression()] * 2)
    assert not hasattr(without, "partial_fit")


def test_repeated_stratified_cross_validation(X, Y):
    strata = pd.Series(np.arange(len(X)) % 3, index=X.index)
    scores = linear_model.LinearRegression().cross_val_scores(
        X, Y, cv=3, S=strata, n_repeats=2, random_state=1, n_jobs=1
    )
    assert np.isfinite(np.asarray(scores, dtype=float)).all()


def test_gaussian_process_std_is_not_the_mean():
    x = pd.DataFrame({"x": np.linspace(0, 5, 12)})
    y = pd.Series(100 + 10 * np.sin(x["x"]), name="y")
    gpr = AnisotropicGaussianProcessRegressor(**GPR).fit(x, y)
    mean, std = gpr.predict(x, return_std=True)
    np.testing.assert_allclose(mean, y, rtol=1e-3)
    # there is (almost) no uncertainty at the training points ...
    assert (np.asarray(std) < 0.1).all()
    # ... and much more of it far away from them
    _, far = gpr.predict(pd.DataFrame({"x": [500.0]}), return_std=True)
    assert np.asarray(far)[0] > 1


def test_pick_new_experiments(scope, model, results):
    mm = emat.create_metamodel(
        scope,
        results,
        suppress_converge_warnings=True,
        random_state=1,
        regressor=boosting.LinearAndGaussian(**GPR),
    ).function
    scales = mm.get_length_scales()
    assert list(scales.index) == list(mm.input_sample.columns)
    assert list(scales.columns) == list(mm.output_sample.columns)

    candidates = model.design_experiments(n_samples=40, sampler="lhs", random_seed=9)
    candidates.index = candidates.index + 1000
    picks = mm.pick_new_experiments(candidates, 4)
    assert picks.index.nunique() == 4
    pd.testing.assert_frame_equal(
        pd.DataFrame(picks), pd.DataFrame(candidates.loc[picks.index])
    )


def test_truncated_distribution():
    base = distributions.norm(0, 1)
    q = distributions.truncated(base, -1, 2)
    mass = base.cdf(2) - base.cdf(-1)
    x = np.array([-3, -1, 0, 2, 5])
    np.testing.assert_allclose(
        q.cdf(x), [0, 0, (base.cdf(0) - base.cdf(-1)) / mass, 1, 1], atol=1e-12
    )
    np.testing.assert_allclose(q.pdf(x)[[0, 2, 4]], [0, base.pdf(0) / mass, 0])
    np.testing.assert_allclose(q.logpdf(0.5), np.log(q.pdf(0.5)))
    assert q.logpdf(3) == -np.inf
    np.testing.assert_allclose(q.cdf(q.ppf(0.3)), 0.3)


def test_formula_measure_is_stored(scope, results):
    definition = yaml.safe_load(scope.dump())
    definition["scope"]["name"] = "formula"
    definition["outputs"]["doubled"] = {
        "kind": "info",
        "transform": "none",
        "formula": "time_savings * 2",
    }
    formula_scope = emat.Scope("formula.yaml", scope_def=yaml.safe_dump(definition))
    db = emat.SQLiteDB()
    formula_scope.store_scope(db)
    db.write_experiment_parameters("formula", "design", results[scope.get_parameter_names()])
    measures = results[scope.get_measure_names()].copy()
    measures.index = db.read_experiment_parameters("formula", "design").index
    db.write_experiment_measures("formula", 0, measures)
    stored = db.read_experiment_measures("formula", "design")
    np.testing.assert_allclose(stored["doubled"], measures["time_savings"] * 2)


def test_files_model_with_design_that_is_not_in_the_database(tmp_path, scope):
    class Model(FilesCoreModel):
        def setup(self, params):
            super().setup(params)
            self.params = params

        def run(self):
            pass

        def load_measures(self, measure_names=None, **kwargs):
            self.outcomes_output = Road_Capacity_Investment(**self.params)
            return self.outcomes_output

    db = emat.SQLiteDB()
    scope.store_scope(db)
    model = Model(
        {"model_path": str(tmp_path), "model_archive": str(tmp_path / "archive")},
        scope=scope,
        db=db,
    )
    design = pd.DataFrame(scope.design_experiments(n_samples=2, sampler="lhs"))
    design.index.name = None
    results = model.run_experiments(design)
    assert results["net_benefits"].notna().all()
    assert db.read_experiment_parameters(scope.name).empty


def test_parameters_from_csv(tmp_path):
    from emat.workbench.em_framework.parameters import parameters_from_csv

    filename = tmp_path / "parameters.csv"
    filename.write_text(
        "name,type,0,1,2\na_real,real,0,1.1,\nan_int,int,1,9,\na_cat,cat,a,b,c\n"
    )
    real, integer, categorical = parameters_from_csv(str(filename))
    assert (real.lower_bound, real.upper_bound) == (0, 1.1)
    assert (integer.lower_bound, integer.upper_bound) == (1, 9)
    assert [c.value for c in categorical.categories] == ["a", "b", "c"]


def test_prim_and_cart_statistics(scope, results):
    from emat.workbench.analysis import cart, prim

    x = results[scope.get_uncertainty_names() + scope.get_lever_names()]
    y = results["net_benefits"] > 0
    finder = prim.Prim(x, y, threshold=0.4)
    box = finder.find_box()
    assert len(box.peeling_trajectory) > 1
    assert finder.stats_to_dataframe()["coverage"].between(0, 1).all()

    tree = cart.CART(x, y.to_numpy(), mass_min=0.05)
    tree.build_tree()
    assert len(tree.stats_to_dataframe()) == len(tree.boxes)


def test_display_experiments_leaves_data_unchanged(scope, results):
    from emat.analysis.visual_distribution import display_experiments

    abbreviated = emat.Scope("abbreviated.yaml", scope_def=scope.dump())
    abbreviated["debt_type"].abbrev = {"Rev Bond": "RB"}
    before = pd.DataFrame(results).copy()
    before["debt_type"] = before["debt_type"].astype("category")
    data = before.copy()
    figures = display_experiments(
        abbreviated, data, rows=["net_benefits"], return_figures=True
    )
    assert "net_benefits" in figures
    pd.testing.assert_frame_equal(data, before)


def test_asynchronous_experiments(scope):
    db = emat.SQLiteDB()
    scope.store_scope(db)
    model = PythonCoreModel(Road_Capacity_Investment, scope=scope, db=db)
    design = model.design_experiments(n_samples=20, sampler="lhs", design_name="async")
    expected = model.run_experiments(design, db=False)[scope.get_measure_names()]

    async def run():
        background = model.async_experiments(design, max_n_workers=1, batch_size=10)
        try:
            return await asyncio.wait_for(background.final_results(progress_bar=False), 90)
        finally:
            background.client.close()

    actual = asyncio.run(run())[scope.get_measure_names()]
    pd.testing.assert_frame_equal(
        pd.DataFrame(actual).astype(float), pd.DataFrame(expected).astype(float), check_names=False
    )
    stored = db.read_experiment_measures(scope.name, "async")
    assert stored.shape == actual.shape
    assert not stored.isna().any().any()


def test_asynchronous_experiments_failures_do_not_hang(model, results):
    async def run():
        background = AsyncExperimentalDesign(model, results.iloc[:4])
        failed = asyncio.get_running_loop().create_future()
        failed.set_exception(RuntimeError("the core model crashed"))
        background._update_storage(failed, ilocs=[0, 1, 2, 3])
        with pytest.warns(UserWarning, match="4 failed"):
            await asyncio.wait_for(background.final_results(progress_bar=False), 10)

        async def cannot_dispatch():
            raise RuntimeError("no workers")

        background = AsyncExperimentalDesign(model, results.iloc[:4])
        background.task = asyncio.create_task(cannot_dispatch())
        with pytest.raises(RuntimeError, match="no workers"):
            await asyncio.wait_for(background.final_results(progress_bar=False), 10)

    asyncio.run(run())
