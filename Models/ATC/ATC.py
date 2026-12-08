# ATC.py
# -------------------- 即插即用模块：ATC for SefMIC --------------------
# Fixed: dynamic K + avoid empty cluster align + no IDE warning for linear_sum_assignment

import numpy as np
from scipy.stats.contingency import crosstab
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans


def reshape_if_needed(X):
    return X if X.ndim > 1 else X.reshape(-1, 1)


def align_labels(Z, Z_benchmark):
    from scipy.optimize import linear_sum_assignment  # ✅ 内部导入，避免 IDE 提示
    cost = - crosstab(Z, Z_benchmark)[1]
    _, map_class = linear_sum_assignment(cost)
    Z_aligned = np.array([map_class[_] for _ in Z])
    err = len(Z) + np.trace(cost[:, map_class])
    return [Z_aligned, map_class, err]


def align_paras(type_model, paras, Z_benchmark, K):
    if len(np.unique(paras['labels'])) < K or len(np.unique(Z_benchmark)) < K:
        return paras

    [Z_aligned, map_class, _] = align_labels(paras['labels'], Z_benchmark)
    inv_map = np.arange(K)
    for (j, k) in enumerate(map_class):
        if j < K and k < K:
            inv_map[k] = j

    ans = {'labels': Z_aligned, 'weights': paras['weights'][inv_map]}
    if type_model == 'GMM':
        ans['means'] = paras['means'][inv_map]
        ans['covariances'] = paras['covariances'][inv_map]
    return ans


def fit_GMM(X, K, spectral=False):
    X = reshape_if_needed(X)
    if not spectral:
        gmm = GaussianMixture(n_components=K, covariance_type='full', n_init=10, random_state=0)
        labels = gmm.fit_predict(X)
        ans = {'labels': labels, 'means': gmm.means_, 'covariances': gmm.covariances_, 'weights': gmm.weights_}
    else:
        svd = TruncatedSVD(n_components=K, random_state=0)
        svd.fit(X.T)
        ebd = svd.components_.T[:, 0:K]
        kmeans = KMeans(n_clusters=K, n_init=10, random_state=0)
        kmeans.fit(ebd)
        labels = kmeans.labels_
        uni_labels = np.unique(labels)
        means = np.zeros((len(uni_labels), X.shape[1]))
        covariances = np.zeros((len(uni_labels), X.shape[1], X.shape[1]))
        for idx, label in enumerate(uni_labels):
            X_label = X[labels == label]
            means[idx, :] = np.mean(X_label, axis=0)
            covariances[idx, :, :] = np.cov(X_label, rowvar=False)
        weights = np.array((1-np.mean(labels), np.mean(labels)))
        ans = {'labels': labels, 'means': means, 'covariances': covariances, 'weights': weights}
    return ans


def NLL_GMM(X, paras):
    n = len(X)
    pi = paras['weights']
    K = len(pi)
    ans = np.zeros((n, K)) - np.log(pi)
    for k in range(K):
        mu, Sigma = paras['means'][k], paras['covariances'][k]
        from scipy.stats import multivariate_normal
        ans[:, k] -= multivariate_normal.logpdf(X, mean=mu, cov=Sigma, allow_singular=False)
    return ans


def NLL_2GMM(X0, X1, paras):
    tmp1, tmp2 = NLL_GMM(X0, paras['X0']), NLL_GMM(X1, paras['X1'])
    return {'target': tmp1, 'source': tmp2}


def TL_given_NLL(NLL, lbd):
    n, K = NLL['target'].shape
    Z_hat_lbd = []
    for i in range(n):
        tmp = np.zeros((K, K))
        for u in range(K):
            for v in range(K):
                tmp[u, v] = NLL['target'][i, u] + NLL['source'][i, v] + lbd * (u != v)
        tmp_min = np.min(tmp, axis=1)
        Z_hat_lbd.append(np.argmin(tmp_min))
    return np.array(Z_hat_lbd)


def DP_given_NLL(NLL):
    return np.argmin(NLL['target'] + NLL['source'], axis=1)


def fit_2GMM(X0, X1, K, align=True):
    ans = dict()
    ans['X0'] = fit_GMM(X0, K=K)
    tmp = fit_GMM(X1, K=K)

    if align:
        ans['X1'] = align_paras('GMM', tmp, ans['X0']['labels'], K)
    else:
        ans['X1'] = tmp
    return ans


def TL_candidates(X0, X1, K, list_lbd):
    pars_hat = fit_2GMM(X0, X1, K=K)
    NLL = NLL_2GMM(X0, X1, pars_hat)
    list_Z_hat = []
    for lbd in list_lbd:
        Z_hat_lbd = TL_given_NLL(NLL=NLL, lbd=lbd)
        list_Z_hat.append(Z_hat_lbd)
    Z_hat_inf = DP_given_NLL(NLL)
    list_Z_hat.append(Z_hat_inf)
    return [pars_hat, list_Z_hat]


class ATCAdapter:
    def __init__(self, K=3, list_lbd=None):
        self.K = K
        self.list_lbd = list_lbd if list_lbd is not None else np.arange(0, 3.0, 0.2)
        self.paras_hat = None
        self.list_Z_hat = None

    def fit(self, X_target, X_source):
        K_dynamic = min(self.K, X_target.shape[0], X_source.shape[0])
        if K_dynamic < 2:
            self.paras_hat = None
            self.list_Z_hat = [np.zeros((X_target.shape[0],), dtype=int)]
            return
        self.paras_hat, self.list_Z_hat = TL_candidates(X_target, X_source, K_dynamic, self.list_lbd)

    def predict(self, lbd_index=-1):
        if self.list_Z_hat is None:
            raise RuntimeError("ATCAdapter not fitted yet. Call fit() first.")
        return self.list_Z_hat[lbd_index]

    def refine(self, X_target, X_source, lbd_index=-1):
        if self.list_Z_hat is None:
            self.fit(X_target, X_source)
        Z_hat = self.predict(lbd_index)
        n = len(Z_hat)
        K = max(Z_hat) + 1
        weights = np.zeros((n, K))
        for i in range(n):
            weights[i, Z_hat[i]] = 1
        return weights
