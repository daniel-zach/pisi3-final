"""Análise exploratória dos regimes do Recife e dos outliers.

Parte 1, regimes: perfil, taxa de chuva forte com intervalo de 95%, relação
com época, hora e chuva recente, persistência e mudança entre os anos.

Parte 2, outliers: univariados (valor bruto e desvio da média de hora e mês),
picos isolados, multivariados (três métodos no espaço do PCA), quem são esses
pontos, a deriva do sensor de umidade em 2021 e o quanto os regimes dependem
das horas mais raras.

Uso: python -m src.eda   (depois de src.clustering)
"""
import json
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score

from src.avaliacao import ic_bootstrap, marcar_episodios
from src.clustering import alinhar, carregar_recife
from src.config import ARTEFATOS_DIR, MODELS_DIR, PE_FEATURES_PARQUET, RECIFE

SEED = 42
QUANTIL_OUTLIER = 0.99 # limite = 1% mais extremo do treino
IQR_VEZES = 3 # outlier univariado: além de 3 IQR dos quartis
REMOCOES = [0.005, 0.01, 0.02, 0.05]
REPETICOES_ALEATORIAS = 5

# Diferença para os dois vizinhos que conta como pico isolado
PICO = {"pressao_mb": 2.0, "temp_c": 4.0, "orvalho_c": 4.0, "umid_pct": 20.0}

pd.set_option("display.width", 200)


def carregar() -> tuple[pd.DataFrame, dict, np.ndarray]:
    df = carregar_recife()
    regimes = pd.read_parquet(ARTEFATOS_DIR / "recife_regimes.parquet")
    novas = [c for c in regimes if c not in df.columns]
    df = df.merge(regimes[["datahora_local"] + novas], on="datahora_local", how="inner", validate="1:1")
    if len(df) != len(regimes):
        raise ValueError("recife_regimes.parquet não bate com pe_features; rode src.clustering de novo")
    df["regime"] = df["cluster_kmeans"]
    df["chovia_3h"] = np.where(df["precip_3h"] > 0, "com chuva nas 3 h anteriores", "sem chuva nas 3 h anteriores")

    modelo = joblib.load(MODELS_DIR / "recife_clusterizacao.joblib")
    variaveis = modelo["variaveis"]
    X = df[[f"{v}_desvio" for v in variaveis]].set_axis(variaveis, axis=1)
    P = modelo["pca"].transform(modelo["scaler"].transform(X))
    return df, modelo, P


def taxa(g: pd.DataFrame) -> float:
    return g["alvo"].mean()


def taxa_com_ic(df: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    # Taxa de chuva forte por grupo, com IC por bootstrap de dias
    linhas = []
    for chave, g in df.groupby(por, observed=True):
        chave = chave if isinstance(chave, tuple) else (chave,)
        ep = marcar_episodios(g)
        res = ic_bootstrap(g, taxa)
        linhas.append({**dict(zip(por, chave)), "horas": len(g), "horas_evento": int(g["alvo"].sum()),
                       "episodios": int(ep[ep >= 0].nunique()),
                       "taxa": res["valor"], "ic_inf": res["ic_inf"], "ic_sup": res["ic_sup"]})
    return pd.DataFrame(linhas)


# Parte 1: regimes

def perfil_regimes(df: pd.DataFrame, variaveis: list[str]) -> pd.DataFrame:
    treino = df[df["divisao"] == "treino"]
    brutas = variaveis + ["radiacao_kjm2", "precip_3h", "chuva_prox_3h"]
    medias = treino.groupby("regime")[[f"{v}_desvio" for v in variaveis] + brutas].mean()
    medias.insert(0, "horas", treino.groupby("regime").size())
    medias.insert(1, "pct_horas", medias["horas"] / medias["horas"].sum())
    medias["pct_chovendo_3h"] = treino.groupby("regime")["precip_3h"].apply(lambda s: (s > 0).mean())
    return medias.reset_index()


def proporcao_por(df: pd.DataFrame, coluna: str) -> pd.DataFrame:
    t = df[df["divisao"] == "treino"]
    p = pd.crosstab(t[coluna], t["regime"], normalize="index")
    p.columns = [f"regime_{c}" for c in p.columns]
    return p.reset_index()


def persistencia(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.sort_values("datahora_local")
    seguida = d["datahora_local"].diff().eq(pd.Timedelta(hours=1))
    # Matriz de transição: de qual regime para qual, de uma hora para a seguinte
    trans = pd.crosstab(d["regime"].shift()[seguida].astype(int), d["regime"][seguida], normalize="index")
    trans.index.name, trans.columns.name = "de", "para"
    trans = trans.reset_index().melt(id_vars="de", var_name="para", value_name="prob")

    # Duração de cada sequência ininterrupta no mesmo regime
    nova = ~seguida | d["regime"].ne(d["regime"].shift())
    blocos = d.assign(bloco=nova.cumsum()).groupby("bloco").agg(regime=("regime", "first"), horas=("regime", "size"))
    dur = blocos.groupby("regime")["horas"].describe(percentiles=[0.5, 0.9])[["count", "mean", "50%", "90%", "max"]]
    dur.columns = ["sequencias", "media_h", "mediana_h", "p90_h", "max_h"]
    return trans, dur.reset_index()


def regimes_por_ano(df: pd.DataFrame) -> pd.DataFrame:
    p = pd.crosstab([df["ano"], df["divisao"]], df["regime"], normalize="index")
    p.columns = [f"regime_{c}" for c in p.columns]
    p["taxa_evento"] = df.groupby(["ano", "divisao"], observed=True)["alvo"].mean()
    return p.reset_index()


# Parte 2: outliers

def limites_iqr(s: pd.Series) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - IQR_VEZES * (q3 - q1), q3 + IQR_VEZES * (q3 - q1)


def outliers_univariados(df: pd.DataFrame, variaveis: list[str]) -> pd.DataFrame:
    # Os limites saem do treino. Compara o valor bruto com o desvio da média de
    # hora e mês: no bruto, o ciclo do dia e do ano esconde o que é incomum.
    treino = df["divisao"] == "treino"
    linhas = []
    for v in variaveis:
        for escala, col in [("bruto", v), ("desvio", f"{v}_desvio")]:
            inf, sup = limites_iqr(df.loc[treino, col])
            fora = (df[col] < inf) | (df[col] > sup)
            linha = {"variavel": v, "escala": escala, "limite_inf": inf, "limite_sup": sup}
            for div, g in fora.groupby(df["divisao"], observed=True):
                linha[f"pct_{div}"] = g.mean()
            linha["taxa_evento_fora"] = df.loc[fora, "alvo"].mean() if fora.any() else np.nan
            linhas.append(linha)
    return pd.DataFrame(linhas)


def picos_isolados() -> pd.DataFrame:
    # Um pico isolado é um valor que foge dos dois vizinhos no mesmo sentido
    # enquanto os vizinhos concordam entre si (típico de erro de leitura).
    todas = pd.read_parquet(PE_FEATURES_PARQUET, columns=["codigo", "datahora_local"] + list(PICO))
    r = todas[todas["codigo"] == RECIFE].sort_values("datahora_local").set_index("datahora_local")
    linhas = []
    for v, lim in PICO.items():
        x, antes, depois = r[v], r[v].shift(1), r[v].shift(-1)
        pico = ((x - antes).abs() > lim) & ((x - depois).abs() > lim) \
            & (np.sign(x - antes) == np.sign(x - depois)) & ((antes - depois).abs() < lim / 2)
        linhas.append({"variavel": v, "limite": lim, "horas_validas": int(x.notna().sum()),
                       "picos": int(pico.sum()),
                       "exemplos": ", ".join(str(t) for t in r.index[pico][:5])})
    return pd.DataFrame(linhas)


def scores_multivariados(df: pd.DataFrame, modelo: dict, P: np.ndarray) -> pd.DataFrame:
    # Três jeitos de medir o quanto uma hora é rara, todos no espaço do PCA,
    # que é o que a clusterização enxerga. Fiz no PCA porque nas 7 variáveis a
    # covariância é singular (déficit = temperatura - orvalho), e a distância
    # de Mahalanobis fica instável.
    treino = (df["divisao"] == "treino").values
    centro, var = P[treino].mean(axis=0), P[treino].var(axis=0)
    scores = pd.DataFrame({
        "mahalanobis": ((P - centro) ** 2 / var).sum(axis=1),
        "gmm": -modelo["gmm"].score_samples(P),
        "isolation_forest": -IsolationForest(n_estimators=300, random_state=SEED)
                            .fit(P[treino]).score_samples(P),
    }, index=df.index)
    metodos = list(scores.columns)
    limites = scores[treino].quantile(QUANTIL_OUTLIER)
    for m in metodos:
        scores[f"{m}_fora"] = scores[m] > limites[m]
    # Fica como outlier a hora apontada por pelo menos dois dos três métodos
    scores["outlier"] = scores[[f"{m}_fora" for m in metodos]].sum(axis=1) >= 2
    return scores


def concordancia(scores: pd.DataFrame) -> pd.DataFrame:
    metodos = ["mahalanobis", "gmm", "isolation_forest"]
    linhas = []
    for a, b in combinations(metodos, 2):
        fa, fb = scores[f"{a}_fora"], scores[f"{b}_fora"]
        linhas.append({"metodo_a": a, "metodo_b": b,
                       "jaccard": (fa & fb).sum() / (fa | fb).sum(),
                       "spearman": spearmanr(scores[a], scores[b])[0]})
    return pd.DataFrame(linhas)


def perfil_outliers(df: pd.DataFrame, variaveis: list[str]) -> pd.DataFrame:
    grupo = np.where(df["outlier"], "outlier", "demais")
    desvios = [f"{v}_desvio" for v in variaveis]
    p = df.groupby(grupo)[desvios + ["precip_3h", "chuva_prox_3h", "gmm_confianca"]].mean()
    p.insert(0, "horas", df.groupby(grupo).size())
    p["pct_chovendo_3h"] = df.groupby(grupo)["precip_3h"].apply(lambda s: (s > 0).mean())
    for col, prefixo in [("periodo_dia", "pct"), ("regime", "pct_regime")]:
        tab = pd.crosstab(grupo, df[col], normalize="index")
        tab.columns = [f"{prefixo}_{c}" for c in tab.columns]
        p = p.join(tab)
    return p.rename_axis("grupo").reset_index()


def deriva_umidade(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Acha quando a umidade do Recife passou a subir acima de tudo que tinha
    marcado em 2018-2020 e compara a mesma época do ano antes e depois."""
    todas = pd.read_parquet(PE_FEATURES_PARQUET, columns=["codigo", "datahora_local", "umid_pct", "precip_mm"])
    r = todas[todas["codigo"] == RECIFE].set_index("datahora_local").sort_index()
    seca = r["umid_pct"].where(r["precip_mm"] == 0)
    diaria = pd.DataFrame({"umid_max": r["umid_pct"].resample("D").max(),
                           "umid_media_sem_chuva": seca.resample("D").mean(),
                           "chuva_mm": r["precip_mm"].resample("D").sum(min_count=1)})

    teto = float(diaria.loc[:"2020-12-31", "umid_max"].max())
    acima = (diaria["umid_max"] > teto).astype(float).where(diaria["umid_max"].notna())
    # Início: primeiro dia acima do teto a partir do qual mais da metade dos
    # 30 dias seguintes também passa do teto
    seguinte = acima[::-1].rolling(30, min_periods=20).mean()[::-1]
    candidato = seguinte[seguinte > 0.5].index.min()
    inicio = acima[(acima.index >= candidato) & (acima == 1)].index.min()

    d = df.copy()
    dia_do_ano = d["datahora_local"].dt.strftime("%m-%d")
    d["janela"] = np.where(dia_do_ano >= inicio.strftime("%m-%d"),
                           f"de {inicio:%d/%m} em diante", f"antes de {inicio:%d/%m}")
    d["anos"] = np.where(d["ano"] >= inicio.year, str(inicio.year), f"2018-{inicio.year - 1}")
    linhas = []
    for (janela, anos), g in d.groupby(["janela", "anos"]):
        res = ic_bootstrap(g, taxa)
        linha = {"janela": janela, "anos": anos, "horas": len(g),
                 "umid_media_sem_chuva": g.loc[g["precip_mm"] == 0, "umid_pct"].mean(),
                 "pct_horas_acima_teto": (g["umid_pct"] > teto).mean(),
                 "chuva_mm_dia": g["precip_mm"].mean() * 24,
                 "pct_outlier": g["outlier"].mean(),
                 "taxa_evento": res["valor"], "ic_inf": res["ic_inf"], "ic_sup": res["ic_sup"]}
        for c in range(3):
            linha[f"pct_regime_{c}"] = (g["regime"] == c).mean()
        linhas.append(linha)
    comparacao = pd.DataFrame(linhas)

    resumo = {"teto_umidade_2018_2020": teto, "inicio_deriva": f"{inicio:%Y-%m-%d}",
              "pct_horas_acima_teto_apos": round(float((r.loc[inicio:, "umid_pct"] > teto).mean()), 4)}
    return resumo, diaria.reset_index().rename(columns={"datahora_local": "data"}), comparacao


def umidade_por_hora(df: pd.DataFrame, inicio: str, teto: float) -> pd.DataFrame:
    # Mostra por que quase não há outlier de madrugada: à noite a umidade já
    # fica perto do teto do sensor, então não tem como subir muito acima do normal
    grupo = np.select([df["datahora_local"] >= inicio, df["ano"] < 2021],
                      ["2021 após a deriva", "2018-2020"], "2021 antes da deriva")
    return (df.assign(grupo=grupo)
              .groupby(["grupo", "hora_local"])
              .agg(umid_media=("umid_pct", "mean"), umid_p99=("umid_pct", lambda s: s.quantile(0.99)),
                   pct_no_teto=("umid_pct", lambda s: (s >= teto).mean()),
                   pct_outlier=("outlier", "mean"))
              .reset_index())


def umidade_estacoes(inicio: str) -> pd.DataFrame:
    # Desvio mensal da umidade de cada estação em relação à média do mesmo mês
    # em 2018-2020. Se fosse tempo úmido, as vizinhas também subiriam.
    cols = ["codigo", "estacao", "ano", "mes", "umid_pct", "precip_mm"]
    todas = pd.read_parquet(PE_FEATURES_PARQUET, columns=cols)
    todas["estacao"] = todas["estacao"].astype(str).str.title()
    normal = todas[todas["ano"] <= 2020].groupby(["codigo", "mes"]).agg(
        umid_normal=("umid_pct", "mean"), chuva_normal=("precip_mm", "mean"))
    mensal = (todas[todas["ano"] == int(inicio[:4])]
              .groupby(["codigo", "estacao", "mes"], observed=True)
              .agg(horas=("umid_pct", "count"), umid=("umid_pct", "mean"), chuva=("precip_mm", "mean"))
              .join(normal).reset_index())
    mensal = mensal[mensal["horas"] >= 300]   # meses com pelo menos ~40% das horas
    mensal["umid_desvio"] = mensal["umid"] - mensal["umid_normal"]
    mensal["chuva_razao"] = mensal["chuva"] / mensal["chuva_normal"]
    return mensal[["codigo", "estacao", "mes", "horas", "umid_desvio", "chuva_razao"]]


def pressao_estacoes() -> dict:
    # Se os extremos de pressão do Recife forem tempo de verdade, as outras
    # estações devem subir e descer junto
    todas = pd.read_parquet(PE_FEATURES_PARQUET, columns=["codigo", "datahora_local", "pressao_anom"])
    diaria = (todas.set_index("datahora_local").groupby("codigo")["pressao_anom"]
              .resample("D").mean().unstack(0))
    outras = diaria.drop(columns=RECIFE)
    return {"corr_pressao_diaria_recife_vs_media_outras": round(float(diaria[RECIFE].corr(outras.mean(axis=1))), 3),
            "corr_pressao_diaria_recife_vs_palmares": round(float(diaria[RECIFE].corr(diaria["A357"])), 3)}


def sensibilidade(df: pd.DataFrame, modelo: dict, P: np.ndarray, scores: pd.DataFrame) -> pd.DataFrame:
    """Refaz o K-Means tirando do treino as horas mais raras (maior score do
    GMM) e compara com tirar a mesma quantidade ao acaso."""
    treino = (df["divisao"] == "treino").values
    k = modelo["kmeans"].n_clusters
    original = df["regime"].values
    idx_treino = np.flatnonzero(treino)
    rng = np.random.RandomState(SEED)

    def refazer(fora: np.ndarray) -> dict:
        manter = treino.copy()
        manter[fora] = False
        novo = KMeans(k, n_init=10, random_state=SEED).fit(P[manter]).predict(P)
        mapa = alinhar(original, novo, k)
        novo = mapa[novo]
        return {"ari": adjusted_rand_score(original, novo), "pct_mudou": float((novo != original).mean()),
                **{f"pct_regime_{c}": float((novo[treino] == c).mean()) for c in range(k)}}

    linhas = []
    score = scores["gmm"].values
    for frac in REMOCOES:
        n = int(round(frac * treino.sum()))
        mais_raras = idx_treino[np.argsort(score[treino])[::-1][:n]]
        linhas.append({"fracao_removida": frac, "criterio": "mais raras", "repeticoes": 1, **refazer(mais_raras)})
        aleatorias = pd.DataFrame([refazer(rng.choice(idx_treino, n, replace=False))
                                   for _ in range(REPETICOES_ALEATORIAS)])
        linhas.append({"fracao_removida": frac, "criterio": "ao acaso", "repeticoes": REPETICOES_ALEATORIAS,
                       **aleatorias.mean().to_dict(), "ari_min": aleatorias["ari"].min()})
    return pd.DataFrame(linhas)


def main():
    df, modelo, P = carregar()
    variaveis = modelo["variaveis"]
    out = ARTEFATOS_DIR

    # Parte 1
    perfil = perfil_regimes(df, variaveis)
    perfil.round(4).to_csv(out / "eda_regimes_perfil.csv", index=False)
    taxa_chuva = taxa_com_ic(df, ["regime", "divisao", "chovia_3h"])
    taxa_chuva.round(4).to_csv(out / "eda_regimes_taxa_chuva_recente.csv", index=False)
    treino = df[df["divisao"] == "treino"]
    taxa_epoca = taxa_com_ic(treino, ["regime", "epoca"])
    taxa_epoca.round(4).to_csv(out / "eda_regimes_taxa_epoca.csv", index=False)
    taxa_periodo = taxa_com_ic(treino, ["regime", "periodo_dia"])
    taxa_periodo.round(4).to_csv(out / "eda_regimes_taxa_periodo.csv", index=False)
    proporcao_por(df, "mes").round(4).to_csv(out / "eda_regimes_por_mes.csv", index=False)
    proporcao_por(df, "hora_local").round(4).to_csv(out / "eda_regimes_por_hora.csv", index=False)
    trans, dur = persistencia(df)
    trans.round(4).to_csv(out / "eda_regimes_transicoes.csv", index=False)
    dur.round(2).to_csv(out / "eda_regimes_duracao.csv", index=False)
    por_ano = regimes_por_ano(df)
    por_ano.round(4).to_csv(out / "eda_regimes_por_ano.csv", index=False)

    # Parte 2
    univ = outliers_univariados(df, variaveis)
    univ.round(4).to_csv(out / "eda_outliers_univariados.csv", index=False)
    picos = picos_isolados()
    picos.to_csv(out / "eda_outliers_picos.csv", index=False)

    scores = scores_multivariados(df, modelo, P)
    df["outlier"] = scores["outlier"]
    (pd.concat([df[["datahora_local", "divisao", "regime", "alvo"]], scores], axis=1)
       .to_parquet(out / "eda_outliers_scores.parquet", index=False))
    conc = concordancia(scores)
    conc.round(4).to_csv(out / "eda_outliers_concordancia.csv", index=False)
    taxa_div = (scores.filter(like="_fora").join(df[["divisao"]])
                .groupby("divisao", observed=True).mean().join(
                    scores["outlier"].groupby(df["divisao"], observed=True).mean()))
    taxa_div.round(4).reset_index().to_csv(out / "eda_outliers_por_divisao.csv", index=False)
    perfil_out = perfil_outliers(df, variaveis)
    perfil_out.round(4).to_csv(out / "eda_outliers_perfil.csv", index=False)
    taxa_out = taxa_com_ic(df.assign(grupo=np.where(df["outlier"], "outlier", "demais")), ["grupo", "divisao"])
    taxa_out.round(4).to_csv(out / "eda_outliers_taxa_evento.csv", index=False)
    mensal = (df.groupby(df["datahora_local"].dt.to_period("M"))
                .agg(horas=("outlier", "size"), pct_outlier=("outlier", "mean")))
    mensal.index = mensal.index.astype(str)
    mensal.rename_axis("mes").reset_index().round(4).to_csv(out / "eda_outliers_por_mes.csv", index=False)

    resumo_deriva, diaria, comp_deriva = deriva_umidade(df)
    diaria.round(2).to_csv(out / "eda_umidade_diaria.csv", index=False)
    comp_deriva.round(4).to_csv(out / "eda_deriva_comparacao.csv", index=False)
    por_hora = umidade_por_hora(df, resumo_deriva["inicio_deriva"], resumo_deriva["teto_umidade_2018_2020"])
    por_hora.round(4).to_csv(out / "eda_umidade_por_hora.csv", index=False)
    estacoes = umidade_estacoes(resumo_deriva["inicio_deriva"])
    estacoes.round(3).to_csv(out / "eda_umidade_estacoes.csv", index=False)
    resumo_deriva.update(pressao_estacoes())
    (out / "eda_deriva_resumo.json").write_text(json.dumps(resumo_deriva, indent=2, ensure_ascii=False))

    sens = sensibilidade(df, modelo, P, scores)
    sens.round(4).to_csv(out / "eda_sensibilidade_regimes.csv", index=False)

    # Resumo no terminal
    print("Perfil dos regimes (treino):")
    print(perfil.round(2).set_index("regime").T.to_string())
    print("\nTaxa de chuva forte por regime e chuva recente (IC 95%):")
    print(taxa_chuva.round(4).to_string(index=False))
    print("\nTaxa por regime e época (treino):")
    print(taxa_epoca.round(4).to_string(index=False))
    print("\nTaxa por regime e período do dia (treino):")
    print(taxa_periodo.round(4).to_string(index=False))
    print("\nDuração das sequências no mesmo regime (horas):")
    print(dur.round(1).to_string(index=False))
    print("\nRegimes por ano:")
    print(por_ano.round(3).to_string(index=False))
    print("\nOutliers univariados (% das horas além de 3 IQR):")
    print(univ.round(4).to_string(index=False))
    print("\nPicos isolados:")
    print(picos[["variavel", "limite", "horas_validas", "picos"]].to_string(index=False))
    print("\nOutliers multivariados por divisão:")
    print(taxa_div.round(4).to_string())
    print("\nConcordância entre os métodos:")
    print(conc.round(3).to_string(index=False))
    print("\nOutliers x demais:")
    print(perfil_out.round(3).set_index("grupo").T.to_string())
    print("\nTaxa de chuva forte, outliers x demais (IC 95%):")
    print(taxa_out.round(4).to_string(index=False))
    print("\nDeriva da umidade:")
    print(json.dumps(resumo_deriva, indent=2, ensure_ascii=False))
    print(comp_deriva.round(4).to_string(index=False))
    print("\nDesvio de umidade por estação em", resumo_deriva["inicio_deriva"][:4])
    print(estacoes.pivot(index="mes", columns="estacao", values="umid_desvio").round(1).to_string())
    print("\nSensibilidade dos regimes às horas mais raras:")
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
