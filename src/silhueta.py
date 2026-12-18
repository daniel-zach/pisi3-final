"""Silhueta por hora e curva do cotovelo dos regimes do Recife.

Refaz o mesmo espaço do PCA da clusterização (versão final, só com o treino)
e, para cada número de grupos:
  - guarda a silhueta de cada hora de uma amostra do treino, no K-Means e no GMM
  - guarda a inércia do K-Means e o BIC/AIC do GMM, para a curva do cotovelo

Os grupos são renumerados do mais seco para o mais úmido, e os do GMM casados
com os do K-Means, como na clusterização. Assim, no k escolhido, os números
são os mesmos dos regimes do resto do projeto.

Uso: python -m src.silhueta   (depois de src.clustering)
"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.clustering import (AMOSTRA_SILHUETA, FISICAS, K_CANDIDATOS, SEED, VARIANCIA_MINIMA, VERSAO_FINAL,
                            VERSOES, alinhar, carregar_recife, medias_hora_mes, ordenar_por_umidade, preparar)
from src.config import ARTEFATOS_DIR
from src.figuras import cotovelo

K_COTOVELO = range(1, 11)


def espaco_pca(df: pd.DataFrame, treino: np.ndarray) -> np.ndarray:
    # Mesmos passos da clusterização: desvio do normal, padronização e PCA até 90% da variância
    versao = VERSOES[VERSAO_FINAL]
    medias = medias_hora_mes(df, treino, FISICAS) if versao["anomalia"] else None
    X = preparar(df, versao, medias)
    Z = StandardScaler().fit(X[treino]).transform(X[treino])
    acumulada = np.cumsum(PCA(random_state=SEED).fit(Z).explained_variance_ratio_)
    n_comp = int(np.searchsorted(acumulada, VARIANCIA_MINIMA) + 1)
    return PCA(n_comp, random_state=SEED).fit_transform(Z)


def curva_cotovelo(P: np.ndarray, cov: str) -> pd.DataFrame:
    linhas = []
    for k in K_COTOVELO:
        km = KMeans(k, n_init=10, random_state=SEED).fit(P)
        gmm = GaussianMixture(k, covariance_type=cov, n_init=3, random_state=SEED).fit(P)
        linhas.append({"k": k, "kmeans_inercia": km.inertia_, "gmm_bic": gmm.bic(P), "gmm_aic": gmm.aic(P)})
    return pd.DataFrame(linhas)


def silhuetas(P: np.ndarray, umidade: np.ndarray, cov: str) -> pd.DataFrame:
    # Mesma amostra que a clusterização usa para a silhueta média
    amostra = np.random.RandomState(SEED).choice(len(P), min(AMOSTRA_SILHUETA, len(P)), replace=False)
    partes = []
    for k in K_CANDIDATOS:
        km = KMeans(k, n_init=10, random_state=SEED).fit(P)
        mapa_km = ordenar_por_umidade(km.labels_, umidade, k)
        rot_km = mapa_km[km.labels_]
        gmm = GaussianMixture(k, covariance_type=cov, n_init=3, random_state=SEED).fit(P)
        bruto = gmm.predict(P)
        rot_gmm = alinhar(rot_km, bruto, k)[bruto]
        for modelo, rot in [("kmeans", rot_km), ("gmm", rot_gmm)]:
            partes.append(pd.DataFrame({"modelo": modelo, "k": k, "grupo": rot[amostra],
                                        "silhueta": silhouette_samples(P[amostra], rot[amostra])}))
    return pd.concat(partes, ignore_index=True)


def main():
    df = carregar_recife()
    treino = (df["divisao"] == "treino").values
    resumo = json.loads((ARTEFATOS_DIR / "clusters_resumo.json").read_text(encoding="utf-8"))
    cov = resumo["gmm_covariancia"]

    P = espaco_pca(df, treino)
    curva = curva_cotovelo(P, cov)
    sil = silhuetas(P, df.loc[treino, "umid_pct"].values, cov)

    curva.round(2).to_csv(ARTEFATOS_DIR / "clusters_cotovelo.csv", index=False)
    sil["silhueta"] = sil["silhueta"].astype("float32")
    sil.to_parquet(ARTEFATOS_DIR / "clusters_silhueta_amostras.parquet", index=False)

    print(f"Curva do cotovelo (GMM {cov}):\n{curva.round(1).to_string(index=False)}")
    print(f"\nCotovelo da inércia: k = {cotovelo(curva['k'], curva['kmeans_inercia'])}")
    print(f"Cotovelo do BIC: k = {cotovelo(curva['k'], curva['gmm_bic'])}")
    media = sil.groupby(["k", "modelo"])["silhueta"].mean().unstack().round(4)
    negativas = sil.assign(neg=sil["silhueta"] < 0).groupby(["k", "modelo"])["neg"].mean().unstack().round(3)
    print(f"\nSilhueta média:\n{media.to_string()}\n\nFração de horas com silhueta negativa:\n{negativas.to_string()}")


if __name__ == "__main__":
    main()
