"""Redução de dimensionalidade (PCA) e clusterização dos dados do Recife.

Roda três versões e compara:
  - original: variáveis brutas, com a chuva dentro da clusterização
  - anomalias: cada variável física vira desvio em relação à média daquela
    hora e mês no treino, e a chuva fica de fora (só descreve os grupos)
  - anomalias_sem_radiacao: igual à anterior, sem a radiação

Em todas, scaler, PCA e clusters são ajustados só com o treino (2018-19) e
depois aplicados em validação e teste.

Uso: python -m src.clustering
"""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.avaliacao import ic_bootstrap, marcar_episodios
from src.config import ARTEFATOS_DIR, MODELS_DIR, PE_FEATURES_PARQUET

CHUVA = ["precip_mm", "precip_3h", "precip_6h", "precip_24h"]
FISICAS = ["pressao_anom", "pressao_tend_3h", "temp_c", "orvalho_c", "deficit_orvalho",
           "umid_pct", "umid_tend_3h", "radiacao_kjm2"]

VERSOES = {
    "original": {"variaveis": CHUVA + FISICAS, "anomalia": False},
    "anomalias": {"variaveis": FISICAS, "anomalia": True},
    "anomalias_sem_radiacao": {"variaveis": [v for v in FISICAS if v != "radiacao_kjm2"],
                               "anomalia": True},
}
VERSAO_FINAL = "anomalias_sem_radiacao"

VARIANCIA_MINIMA = 0.90   # componentes do PCA até explicar 90% da variância
K_CANDIDATOS = range(2, 9)
AMOSTRA_SILHUETA = 8000   # a silhueta é cara; usa uma amostra do treino
REAMOSTRAGENS = 10        # subamostras para medir a estabilidade dos grupos
FRACAO_REAMOSTRA = 0.8
COVARIANCIAS = ["full", "diag"]
SEED = 42


def carregar_recife() -> pd.DataFrame:
    df = pd.read_parquet(PE_FEATURES_PARQUET)
    return df[df["recife"] & df["completa"]].reset_index(drop=True)


def medias_hora_mes(df: pd.DataFrame, treino: np.ndarray, colunas: list) -> pd.DataFrame:
    # Média de cada variável para cada combinação (mês, hora) no treino
    return df[treino].groupby(["mes", "hora_local"])[colunas].mean()


def desvio_hora_mes(df: pd.DataFrame, medias: pd.DataFrame) -> pd.DataFrame:
    # Valor medido menos o "normal" daquela hora e mês.
    # Ex.: 30 °C numa tarde de março, cuja média é 29 °C, vira +1.
    chave = pd.MultiIndex.from_frame(df[["mes", "hora_local"]])
    normal = medias.reindex(chave).values
    return pd.DataFrame(df[medias.columns].values - normal, columns=medias.columns, index=df.index)


def preparar(df: pd.DataFrame, versao: dict, medias: pd.DataFrame | None) -> pd.DataFrame:
    X = df[versao["variaveis"]].copy()
    if versao["anomalia"]:
        X = desvio_hora_mes(df, medias[versao["variaveis"]])
    chuva = [c for c in CHUVA if c in X]
    # A chuva é muito assimétrica (quase sempre zero), o log suaviza isso
    X[chuva] = np.log1p(X[chuva])
    return X


def estabilidade(P: np.ndarray, k: int, rotulos: np.ndarray) -> float:
    # Refaz o K-Means em subamostras do treino e mede o quanto os grupos
    # se repetem (ARI contra o ajuste com o treino inteiro)
    rng = np.random.RandomState(SEED)
    aris = []
    for _ in range(REAMOSTRAGENS):
        idx = rng.choice(len(P), int(FRACAO_REAMOSTRA * len(P)), replace=False)
        km = KMeans(k, n_init=3, random_state=rng.randint(10**6)).fit(P[idx])
        aris.append(adjusted_rand_score(rotulos, km.predict(P)))
    return float(np.mean(aris))


def avaliar_k(P: np.ndarray) -> pd.DataFrame:
    amostra = np.random.RandomState(SEED).choice(len(P), min(AMOSTRA_SILHUETA, len(P)), replace=False)
    linhas = []
    for k in K_CANDIDATOS:
        km = KMeans(k, n_init=10, random_state=SEED).fit(P)
        linha = {
            "k": k,
            "kmeans_silhueta": silhouette_score(P[amostra], km.labels_[amostra]),
            "kmeans_davies_bouldin": davies_bouldin_score(P, km.labels_),
            "kmeans_estabilidade": estabilidade(P, k, km.labels_),
            "kmeans_inercia": km.inertia_,
        }
        for cov in COVARIANCIAS:
            gmm = GaussianMixture(k, covariance_type=cov, n_init=3, random_state=SEED).fit(P)
            lg = gmm.predict(P)
            linha[f"gmm_{cov}_silhueta"] = silhouette_score(P[amostra], lg[amostra])
            linha[f"gmm_{cov}_bic"] = gmm.bic(P)
            linha[f"gmm_{cov}_ari_kmeans"] = adjusted_rand_score(km.labels_, lg)
        linhas.append(linha)
    escolha = pd.DataFrame(linhas)
    # Cada critério vira uma posição (1 = melhor); o k escolhido é o de menor
    # posição média, e no empate fica o menor k
    escolha["posicao_media"] = (escolha["kmeans_silhueta"].rank(ascending=False)
                                + escolha["kmeans_davies_bouldin"].rank()
                                + escolha["kmeans_estabilidade"].rank(ascending=False)) / 3
    return escolha.round(4)


def escolher(escolha: pd.DataFrame) -> tuple[int, str]:
    linha = escolha.sort_values(["posicao_media", "k"]).iloc[0]
    # Entre covariância completa e diagonal, fica a de menor BIC no k escolhido
    cov = min(COVARIANCIAS, key=lambda c: linha[f"gmm_{c}_bic"])
    return int(linha["k"]), cov


def ordenar_por_umidade(rotulos: np.ndarray, umidade: np.ndarray, k: int) -> np.ndarray:
    # Renumera os grupos do mais seco (0) para o mais úmido, só para facilitar a leitura
    medias = [umidade[rotulos == c].mean() for c in range(k)]
    nova_ordem = {antigo: novo for novo, antigo in enumerate(np.argsort(medias))}
    return np.array([nova_ordem[c] for c in range(k)])


def alinhar(ref: np.ndarray, outro: np.ndarray, k: int) -> np.ndarray:
    # Troca os números dos grupos do GMM para casar com os do K-Means,
    # maximizando a sobreposição (assim o grupo 0 de um é comparável ao 0 do outro)
    tabela = pd.crosstab(outro, ref).reindex(index=range(k), columns=range(k), fill_value=0).values
    linhas, colunas = linear_sum_assignment(-tabela)
    mapa = np.empty(k, dtype=int)
    mapa[linhas] = colunas
    return mapa


def v_de_cramer(a: pd.Series, b: pd.Series) -> float:
    # 0 = grupos independentes da outra variável, 1 = um determina o outro
    tabela = pd.crosstab(a, b)
    chi2 = chi2_contingency(tabela, correction=False)[0]
    return float(np.sqrt(chi2 / (tabela.values.sum() * (min(tabela.shape) - 1))))


def ajustar(df: pd.DataFrame, treino: np.ndarray, nome: str) -> dict:
    versao = VERSOES[nome]
    medias = medias_hora_mes(df, treino, FISICAS) if versao["anomalia"] else None
    X = preparar(df, versao, medias)

    scaler = StandardScaler().fit(X[treino])
    Z = scaler.transform(X)
    pca_completo = PCA(random_state=SEED).fit(Z[treino])
    acumulada = np.cumsum(pca_completo.explained_variance_ratio_)
    n_comp = int(np.searchsorted(acumulada, VARIANCIA_MINIMA) + 1)
    pca = PCA(n_comp, random_state=SEED).fit(Z[treino])
    P = pca.transform(Z)

    escolha = avaliar_k(P[treino])
    # O GMM usa o mesmo k do K-Means para que os dois possam ser comparados grupo a grupo
    k, cov = escolher(escolha)

    kmeans = KMeans(k, n_init=10, random_state=SEED).fit(P[treino])
    gmm = GaussianMixture(k, covariance_type=cov, n_init=3, random_state=SEED).fit(P[treino])
    mapa_km = ordenar_por_umidade(kmeans.labels_, df.loc[treino, "umid_pct"].values, k)
    mapa_gmm = alinhar(mapa_km[kmeans.labels_], gmm.predict(P[treino]), k)

    print(f"\n[{nome}] PCA: {n_comp} componentes ({acumulada[n_comp - 1]:.1%}), k = {k}, GMM {cov}")
    print(escolha[["k", "kmeans_silhueta", "kmeans_davies_bouldin", "kmeans_estabilidade",
                   "posicao_media", "gmm_full_bic", "gmm_diag_bic"]].to_string(index=False))
    return {"nome": nome, "versao": versao, "medias": medias, "X": X, "scaler": scaler,
            "pca": pca, "pca_completo": pca_completo, "acumulada": acumulada, "n_comp": n_comp,
            "P": P, "escolha": escolha, "k": k, "cov": cov, "kmeans": kmeans, "gmm": gmm,
            "mapa_km": mapa_km, "mapa_gmm": mapa_gmm,
            "cluster_kmeans": mapa_km[kmeans.predict(P)],
            "cluster_gmm": mapa_gmm[gmm.predict(P)],
            "gmm_confianca": gmm.predict_proba(P).max(axis=1)}


def comparar(df: pd.DataFrame, r: dict) -> tuple[dict, pd.DataFrame]:
    d = df[["divisao", "periodo_dia", "epoca", "alvo", "precip_3h"]].copy()
    d["regime"] = r["cluster_kmeans"]
    t = d[d["divisao"] == "treino"]
    linha_k = r["escolha"].set_index("k").loc[r["k"]]

    # Taxa de evento por regime em cada divisão, e separada por "já chovia nas
    # 3 h anteriores" para ver se o regime diz algo além da chuva recente
    d["chovia_3h"] = d["precip_3h"] > 0
    perfil = (d.groupby(["regime", "divisao"], observed=True)["alvo"].agg(horas="size", taxa_evento="mean")
              .unstack("divisao"))
    perfil.columns = [f"{a}_{b}" for a, b in perfil.columns]
    por_chuva = (d[d["divisao"] == "treino"].groupby(["regime", "chovia_3h"])["alvo"].mean()
                 .unstack("chovia_3h").rename(columns={False: "taxa_treino_sem_chuva_3h",
                                                        True: "taxa_treino_com_chuva_3h"}))
    periodo = pd.crosstab(t["regime"], t["periodo_dia"], normalize="index")
    periodo.columns = [f"pct_{c}" for c in periodo.columns]
    perfil = perfil.join(por_chuva).join(periodo).reset_index()
    perfil.insert(0, "versao", r["nome"])

    taxas = perfil["taxa_evento_treino"]
    resumo = {
        "versao": r["nome"],
        "variaveis": len(r["versao"]["variaveis"]),
        "componentes_pca": r["n_comp"],
        "k": r["k"],
        "silhueta_kmeans": linha_k["kmeans_silhueta"],
        "davies_bouldin": linha_k["kmeans_davies_bouldin"],
        "estabilidade_kmeans": linha_k["kmeans_estabilidade"],
        "gmm_covariancia": r["cov"],
        "ari_kmeans_gmm": linha_k[f"gmm_{r['cov']}_ari_kmeans"],
        "gmm_confianca_mediana": round(float(np.median(r["gmm_confianca"][(df["divisao"] == "treino").values])), 4),
        "cramer_periodo_dia": round(v_de_cramer(t["regime"], t["periodo_dia"]), 4),
        "cramer_epoca": round(v_de_cramer(t["regime"], t["epoca"]), 4),
        "taxa_evento_min_treino": round(float(taxas.min()), 4),
        "taxa_evento_max_treino": round(float(taxas.max()), 4),
    }
    return resumo, perfil


def salvar_final(df: pd.DataFrame, treino: np.ndarray, r: dict):
    variaveis = r["versao"]["variaveis"]
    df = df.copy()
    df["cluster_kmeans"] = r["cluster_kmeans"]
    df["cluster_gmm"] = r["cluster_gmm"]
    df["gmm_confianca"] = r["gmm_confianca"]
    n_pc = min(3, r["n_comp"])
    for i in range(n_pc):
        df[f"PC{i + 1}"] = r["P"][:, i]
    desvios = []
    if r["versao"]["anomalia"]:
        desvios = [f"{v}_desvio" for v in variaveis]
        df[desvios] = r["X"][variaveis].values

    joblib.dump({"versao": r["nome"], "variaveis": variaveis, "anomalia": r["versao"]["anomalia"],
                 "medias_hora_mes": r["medias"], "scaler": r["scaler"], "pca": r["pca"],
                 "kmeans": r["kmeans"], "gmm": r["gmm"],
                 "mapa_kmeans": r["mapa_km"], "mapa_gmm": r["mapa_gmm"]},
                MODELS_DIR / "recife_clusterizacao.joblib")

    r["escolha"].to_csv(ARTEFATOS_DIR / "clusters_escolha_k.csv", index=False)
    acumulada, var = r["acumulada"], r["pca_completo"].explained_variance_ratio_
    pd.DataFrame({"componente": [f"PC{i + 1}" for i in range(len(acumulada))],
                  "variancia": var.round(4), "acumulada": acumulada.round(4),
                  "usada": np.arange(len(acumulada)) < r["n_comp"]}
                 ).to_csv(ARTEFATOS_DIR / "pca_variancia.csv", index=False)
    pd.DataFrame(r["pca"].components_.T, index=variaveis,
                 columns=[f"PC{i + 1}" for i in range(r["n_comp"])]
                 ).round(4).rename_axis("variavel").to_csv(ARTEFATOS_DIR / "pca_cargas.csv")

    colunas = (["datahora_local", "ano", "mes", "hora_local", "epoca", "periodo_dia", "divisao"]
               + CHUVA + FISICAS + desvios
               + ["chuva_prox_3h", "alvo", "cluster_kmeans", "cluster_gmm", "gmm_confianca"]
               + [f"PC{i + 1}" for i in range(n_pc)])
    df[colunas].to_parquet(ARTEFATOS_DIR / "recife_regimes.parquet", index=False)

    em_treino = df[treino]
    resumo = {
        "versao": r["nome"],
        "k": r["k"],
        "gmm_covariancia": r["cov"],
        "componentes_pca": r["n_comp"],
        "variancia_explicada": round(float(acumulada[r["n_comp"] - 1]), 4),
        "ari_treino": round(adjusted_rand_score(em_treino["cluster_kmeans"], em_treino["cluster_gmm"]), 4),
        "nmi_treino": round(normalized_mutual_info_score(em_treino["cluster_kmeans"], em_treino["cluster_gmm"]), 4),
        "concordancia_treino": round(float((em_treino["cluster_kmeans"] == em_treino["cluster_gmm"]).mean()), 4),
        "linhas": int(len(df)),
    }
    (ARTEFATOS_DIR / "clusters_resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    pd.crosstab(em_treino["cluster_kmeans"], em_treino["cluster_gmm"]).to_csv(
        ARTEFATOS_DIR / "clusters_kmeans_vs_gmm.csv")

    perfil = (em_treino.groupby("cluster_kmeans")
              .agg(horas=("alvo", "size"), taxa_evento_pct=("alvo", "mean"),
                   chuva_6h=("precip_6h", "mean"), umid=("umid_pct", "mean"),
                   temp=("temp_c", "mean"), radiacao=("radiacao_kjm2", "mean"),
                   pressao_anom=("pressao_anom", "mean")))
    perfil["taxa_evento_pct"] *= 100
    if desvios:
        perfil = perfil.join(em_treino.groupby("cluster_kmeans")[desvios].mean())
    # Taxa de evento por regime com intervalo de 95% (bootstrap por blocos de dias)
    ic = []
    for (regime, div), g in df.groupby(["cluster_kmeans", "divisao"], observed=True):
        res = ic_bootstrap(g, lambda x: x["alvo"].mean())
        ep = marcar_episodios(g)
        ic.append({"regime": regime, "divisao": div, "horas": len(g),
                   "episodios": int(ep[ep >= 0].nunique()), **res})
    ic = pd.DataFrame(ic).round(4)
    ic.to_csv(ARTEFATOS_DIR / "regimes_taxa_evento_ic.csv", index=False)

    print(f"\nVersão final: {r['nome']}")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(f"\nPerfil no treino (K-Means):\n{perfil.round(2).T.to_string()}")
    print(f"\nTaxa de evento por regime (IC 95%, bootstrap por dias):\n{ic.to_string(index=False)}")


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTEFATOS_DIR.mkdir(parents=True, exist_ok=True)

    df = carregar_recife()
    treino = (df["divisao"] == "treino").values

    resultados = {nome: ajustar(df, treino, nome) for nome in VERSOES}

    resumos, perfis = zip(*(comparar(df, r) for r in resultados.values()))
    comparacao = pd.DataFrame(resumos)
    perfis = pd.concat(perfis, ignore_index=True)
    comparacao.to_csv(ARTEFATOS_DIR / "clusters_comparacao_versoes.csv", index=False)
    perfis.round(4).to_csv(ARTEFATOS_DIR / "clusters_perfil_versoes.csv", index=False)

    print("\nComparação das versões:")
    print(comparacao.set_index("versao").T.to_string())
    pd.set_option("display.width", 200)
    print("\nPerfil por regime (taxas em fração):")
    print(perfis.drop(columns=[c for c in perfis if c.startswith("horas_")]).round(3).to_string(index=False))

    salvar_final(df, treino, resultados[VERSAO_FINAL])


if __name__ == "__main__":
    main()
