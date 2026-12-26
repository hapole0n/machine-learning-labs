"""Own algorithms against scikit-learn, scipy and statsmodels on the data of the labs."""

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.cluster import hierarchy
from sklearn.cluster import KMeans as SkKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa import stattools

from mllabs import data
from mllabs.cluster import cut, kmeans, linkage, pca, spread_start
from mllabs.linear import lasso, ols, outliers, ridge, vif
from mllabs.logistic import Logistic
from mllabs.neighbours import Neighbours
from mllabs.network import Network
from mllabs.prepare import Standardise, one_hot, powers
from mllabs.series import acf, durbin_watson, pacf
from mllabs.svm import SVM
from mllabs.tree import Tree, impurity


def scaled(d):
    return Standardise().fit(d.X).transform(d.X), d.y


def test_scaler_uses_only_what_it_has_seen():
    X = data.wine().X
    s = Standardise().fit(X[:100])
    Z = s.transform(X)
    assert np.allclose(Z[:100].mean(axis=0), 0) and np.allclose(Z[:100].std(axis=0), 1)
    assert abs(Z[100:].mean(axis=0)).max() > 0.1
    assert np.allclose(s.inverse(Z), X)
    assert np.all(Standardise().fit(np.ones((4, 1))).transform(np.ones((4, 1))) == 0)


def test_one_hot_and_powers():
    table, names = one_hot(np.array(["high", "medium", "low"]))
    assert names.tolist() == ["high", "low", "medium"]
    assert table.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert one_hot(np.array(["high", "medium", "low"]), drop_first=True)[0].shape == (3, 2)
    assert powers(np.array([[2.0, 3.0]]), 2).tolist() == [[2, 3, 4, 6, 9]]
    assert powers(np.array([2.0]), 3).tolist() == [[2, 4, 8]]


@pytest.mark.parametrize("constant", [True, False])
def test_least_squares_like_statsmodels(constant):
    d = data.diabetes()
    ours = ols(d.X, d.y, constant)
    theirs = sm.OLS(d.y, sm.add_constant(d.X) if constant else d.X).fit()
    for a, b in [
        (ours.coef, theirs.params),
        (ours.se, theirs.bse),
        (ours.p, theirs.pvalues),
        (ours.r2, theirs.rsquared),
    ]:
        assert np.allclose(a, b, rtol=1e-6)
    influence = theirs.get_influence()
    assert np.allclose(ours.leverage, influence.hat_matrix_diag)
    assert np.allclose(ours.studentised, influence.resid_studentized_external)


def test_outlier_is_found():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 2))
    y = X @ [2, -1] + rng.normal(0, 0.1, 60)
    assert outliers(ols(X, y)).size == 0
    y[17] += 2
    assert outliers(ols(X, y)).tolist() == [17]


def test_vif_like_statsmodels():
    X = data.diabetes().X
    A = sm.add_constant(X)
    assert np.allclose(vif(X), [variance_inflation_factor(A, i, standardize=False) for i in range(1, 11)], rtol=1e-6)


def test_ridge_and_lasso():
    d = data.diabetes()
    X, y = scaled(d)
    for ours, theirs in [
        (ridge(X, y, 10.0), Ridge(alpha=10.0).fit(X, y)),
        (lasso(X, y, 2.0), Lasso(alpha=2.0, tol=1e-12, max_iter=100_000).fit(X, y)),
    ]:
        assert np.allclose(ours[0], theirs.coef_, atol=1e-4)
        assert ours[1] == pytest.approx(theirs.intercept_)
    assert np.sum(lasso(X, y, 2.0)[0] == 0) >= 2


@pytest.mark.parametrize("load", [data.iris, data.cancer])
@pytest.mark.parametrize("C", [0.01, 1.0])
def test_logistic_like_sklearn(load, C):
    X, y = scaled(load())
    theirs = LogisticRegression(C=C, tol=1e-10, max_iter=20_000).fit(X, y)
    ours = Logistic(C).fit(X, y)
    assert np.allclose(ours.probabilities(X), theirs.predict_proba(X), atol=1e-4)
    assert np.all(np.diff(ours.losses) <= 1e-9)


def test_impurity():
    assert impurity(np.array([5, 5])) == pytest.approx(1)
    assert impurity(np.array([5, 0])) == 0
    assert impurity(np.array([1, 1, 1]), "gini") == pytest.approx(2 / 3)


@pytest.mark.parametrize("depth", [1, 2, 3, None])
@pytest.mark.parametrize("criterion", ["entropy", "gini"])
def test_tree_like_sklearn(depth, criterion):
    d = data.cancer()
    ours = Tree(depth, criterion).fit(d.X, d.y)
    theirs = DecisionTreeClassifier(max_depth=depth, criterion=criterion, random_state=0).fit(d.X, d.y)
    assert ours.root.feature == theirs.tree_.feature[0]
    assert ours.root.threshold == pytest.approx(theirs.tree_.threshold[0])
    if depth is None:
        assert np.array_equal(ours.predict(d.X), d.y)
    else:
        assert np.mean(ours.predict(d.X) == theirs.predict(d.X)) > 0.99


def test_tree_of_lab_5():
    """The first questions of the drawing coursework/lab5/Iris.pdf, on the same 105 flowers."""
    from sklearn.model_selection import train_test_split

    d = data.iris()
    X, _, y, _ = train_test_split(d.X, d.y, test_size=0.3, random_state=0)
    root = Tree().fit(X, y).root
    assert root.counts.tolist() == [34, 32, 39]
    assert root.impurity == pytest.approx(1.58, abs=0.005)
    assert root.left.impurity == 0 and root.left.counts.tolist() == [34, 0, 0]
    assert root.right.impurity == pytest.approx(0.993, abs=0.0005)


@pytest.mark.parametrize("k", [1, 5, 8])
def test_neighbours_like_sklearn(k):
    X, y = scaled(data.cancer())
    a, b = np.arange(0, 569, 2), np.arange(1, 569, 2)
    assert np.array_equal(
        Neighbours(k).fit(X[a], y[a]).predict(X[b]), KNeighborsClassifier(k).fit(X[a], y[a]).predict(X[b])
    )


@pytest.mark.parametrize(("kernel", "C"), [("linear", 1.0), ("rbf", 1.0), ("rbf", 100.0)])
def test_svm_like_sklearn(kernel, C):
    X, y = scaled(data.iris(petals=True))
    ours = SVM(C, kernel).fit(X, y)
    theirs = SVC(C=C, kernel=kernel, decision_function_shape="ovo", tol=1e-6).fit(X, y)
    assert np.allclose(ours.decision(X), theirs.decision_function(X), atol=0.02)
    assert np.mean(ours.predict(X) == theirs.predict(X)) >= 149 / 150
    X, y = scaled(data.cancer())
    assert np.array_equal(SVM(1.0).fit(X, y).predict(X), SVC().fit(X, y).predict(X))


def test_kmeans_like_sklearn():
    X, _ = scaled(data.iris())
    start = spread_start(X, 3, np.random.default_rng(3))
    ours = kmeans(X, start)
    theirs = SkKMeans(3, init=start, n_init=1, tol=0).fit(X)
    assert np.array_equal(ours.labels, theirs.labels_)
    assert ours.wcss == pytest.approx(theirs.inertia_)


@pytest.mark.parametrize("method", ["ward", "complete", "average", "single"])
def test_linkage_like_scipy(method):
    X = data.wine().X
    X = Standardise().fit(X).transform(X)
    ours, theirs = linkage(X, method), hierarchy.linkage(X, method)
    assert np.allclose(ours[:, 2:], theirs[:, 2:])
    labels = hierarchy.fcluster(theirs, 3, "maxclust")
    mine = cut(ours, 3)
    assert len(set(zip(mine.tolist(), labels.tolist(), strict=True))) == 3


def test_components_like_sklearn():
    X, _ = scaled(data.iris())
    ours, theirs = pca(X), PCA().fit(X)
    assert np.allclose(ours.share, theirs.explained_variance_ratio_)
    assert np.allclose(np.abs(np.sum(ours.axes * theirs.components_, axis=1)), 1)
    assert np.allclose(ours.share[:2].sum(), 0.958132, atol=1e-6)  # the number of lab 7


def test_autocorrelation_like_statsmodels():
    x = np.diff(np.log(data.co2()))
    assert np.allclose(acf(x, 20), stattools.acf(x, nlags=20))
    assert np.allclose(pacf(x, 20), stattools.pacf(x, nlags=20, method="ywm"))
    assert durbin_watson(x) == pytest.approx(sm.stats.durbin_watson(x))


@pytest.mark.parametrize("map_layer", [False, True])
def test_backpropagation_against_differences(map_layer):
    rng = np.random.default_rng(0)
    X, target = rng.normal(size=(12, 5)), np.eye(3)[rng.integers(3, size=12)]
    net = Network((6, 4), decay=0.01, map_layer=map_layer)
    net.start(5, 3, rng)
    _, dW, db = net.loss_and_gradient(X, target)
    for weights, gradients in ((net.W, dW), (net.b, db)):
        for w, g in zip(weights, gradients, strict=True):
            for index in list(np.ndindex(w.shape))[:15]:
                old = w[index]
                w[index] = old + 1e-6
                high = net.loss_and_gradient(X, target)[0]
                w[index] = old - 1e-6
                low = net.loss_and_gradient(X, target)[0]
                w[index] = old
                assert (high - low) / 2e-6 == pytest.approx(g[index], abs=1e-7)


def test_network_answers_like_sklearn_with_the_same_weights():
    X, y = scaled(data.iris())
    net = Network((8,), epochs=100).fit(X, y)
    theirs = MLPClassifier((8,), activation="tanh", max_iter=1).fit(X, y)
    theirs.coefs_, theirs.intercepts_ = net.W, net.b
    assert np.allclose(net.probabilities(X), theirs.predict_proba(X))
    assert np.mean(net.predict(X) == y) > 0.95
