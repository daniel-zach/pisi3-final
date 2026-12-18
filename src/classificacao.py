"""Classificação de chuva forte no Recife (>= 10 mm nas próximas 3h).

Regressão Logística e XGBoost, cada um com quatro conjuntos de variáveis:
  - sem_regime:    variáveis meteorológicas, hora e mês
  - regime_kmeans: as mesmas, mais o regime do K-Means (uma coluna por regime)
  - prob_gmm:      as mesmas, mais a probabilidade de cada regime no GMM
  - sem_umidade:   sem umidade, ponto de orvalho e déficit de orvalho, para medir
                   o efeito da deriva do sensor de umidade em 2021. Fica sem
                   regime também, porque os regimes são calculados com essas variáveis.
Referências simples:
  - climatologia: frequência de chuva forte por mês e período do dia no treino
  - persistência: alerta quando a chuva das últimas 3h chega a x mm
  - só chuva recente: regressão logística com a chuva da última hora, 3h e 6h

Treino em 2018-19. Na validação (2020) são escolhidos os hiperparâmetros, o
limiar de alerta e a calibração das probabilidades. O peso dado à classe rara
é o mesmo em todos os conjuntos de um algoritmo, e o XGBoost é a média de 10
sementes.

Uso: python -m src.classificacao
"""
import inspect
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.avaliacao import marcar_episodios, reamostras
from src.clustering import CHUVA, carregar_recife, preparar
from src.config import ARTEFATOS_DIR, MODELS_DIR
from src.preprocess import FEATURES

UMIDADE = ["umid_pct", "umid_tend_3h", "orvalho_c", "deficit_orvalho"]
CONJUNTOS_PRINCIPAIS = ["sem_regime", "regime_kmeans", "prob_gmm"]  # sem_umidade é sensibilidade
SEMENTES = range(10)
N_BOOTSTRAP = 1000
NIVEL = 0.95
# Alerta até 3h antes da primeira hora positiva conta como antecipado
ANTECEDENCIA_H = 3
FAIXAS_CALIBRACAO = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1]

# Peso da classe rara: uma opção por algoritmo, a mesma para todos os conjuntos
PESO = {"logistica": ("class_weight", [None, "balanced"]),
        "xgboost": ("scale_pos_weight", [1, 10])}
GRADE = {
    # alpha é a força da regularização (alpha = 1/C)
    "logistica": [{"alpha": a} for a in (1000, 100, 10, 1, 0.1)],
    "xgboost": [{"max_depth": d, "min_child_weight": m} for d in (2, 3, 4) for m in (1, 5)],
}
METRICAS_HORA = ["pr_auc", "roc_auc", "brier", "precisao", "recall", "f1", "csi", "alertas_pct"]
METRICAS_EPISODIO = ["episodios_detectados", "episodios_antecipados", "atraso_mediano_h"]
RECORTES = ["todas as horas", "sem chuva nas últimas 3h", "chovendo nas últimas 3h"]


# ---------- dados ----------

def regimes(df: pd.DataFrame) -> pd.DataFrame:
    """Regime do K-Means e probabilidades do GMM, com os modelos ajustados no treino."""
    c = joblib.load(MODELS_DIR / "recife_clusterizacao.joblib")
    X = preparar(df, {"variaveis": c["variaveis"], "anomalia": c["anomalia"]}, c["medias_hora_mes"])
    P = c["pca"].transform(c["scaler"].transform(X))
    k = len(c["mapa_kmeans"])
    regime = c["mapa_kmeans"][c["kmeans"].predict(P)]
    prob = np.zeros((len(df), k))
    prob[:, c["mapa_gmm"]] = c["gmm"].predict_proba(P)  # mesma numeração do K-Means

    saida = pd.DataFrame(index=df.index)
    saida["regime"] = regime
    for r in range(k):
        saida[f"regime_{r}"] = (regime == r).astype(float)
        saida[f"prob_gmm_{r}"] = prob[:, r]
    return saida


def conjuntos(k: int) -> dict:
    return {
        "sem_regime": FEATURES,
        "regime_kmeans": FEATURES + [f"regime_{r}" for r in range(k)],
        "prob_gmm": FEATURES + [f"prob_gmm_{r}" for r in range(k)],
        "sem_umidade": [f for f in FEATURES if f not in UMIDADE],
    }


def matriz(df: pd.DataFrame, colunas: list) -> pd.DataFrame:
    X = df[colunas].astype(float).copy()
    chuva = [c for c in CHUVA if c in X]
    # A chuva é quase sempre zero e tem cauda longa; o log ajuda a regressão
    # logística e não muda nada para as árvores
    X[chuva] = np.log1p(X[chuva])
    return X


def horas_utc(df: pd.DataFrame) -> np.ndarray:
    return df["datahora_utc"].dt.tz_convert(None).to_numpy()


# ---------- métricas ----------
# Em numpy puro, porque rodam milhares de vezes no bootstrap. Dão os mesmos
# valores que average_precision_score e roc_auc_score do sklearn.

def pr_roc(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    positivos = y.sum()
    negativos = len(y) - positivos
    if positivos == 0 or negativos == 0:
        return np.nan, np.nan
    ordem = np.argsort(-s, kind="mergesort")
    ys, ss = y[ordem], s[ordem]
    cortes = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]  # empates viram um ponto só
    vp = np.cumsum(ys)[cortes]
    fp = cortes + 1 - vp
    recall = vp / positivos
    pr = np.sum(np.diff(np.r_[0, recall]) * vp / (cortes + 1))
    tpr, fpr = np.r_[0, recall], np.r_[0, fp / negativos]
    roc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    return float(pr), float(roc)


def razao(a, b):
    return a / b if b else np.nan


def metricas_hora(y: np.ndarray, s: np.ndarray, limiar: float, probabilidade: bool) -> list:
    if len(y) == 0:
        return [np.nan] * len(METRICAS_HORA)
    pr, roc = pr_roc(y, s)
    alerta = s >= limiar
    vp = int(np.count_nonzero(alerta & (y == 1)))
    fp = int(np.count_nonzero(alerta)) - vp
    fn = int(y.sum()) - vp
    brier = float(np.mean((s - y) ** 2)) if probabilidade else np.nan
    return [pr, roc, brier, razao(vp, vp + fp), razao(vp, vp + fn), razao(2 * vp, 2 * vp + fp + fn),
            razao(vp, vp + fp + fn), float(alerta.mean())]


def mediana_ponderada(v: np.ndarray, w: np.ndarray) -> float:
    ok = ~np.isnan(v) & (w > 0)
    if not ok.any():
        return np.nan
    v, w = v[ok], w[ok]
    ordem = np.argsort(v)
    acumulado = np.cumsum(w[ordem])
    return float(v[ordem][np.searchsorted(acumulado, acumulado[-1] / 2)])


def metricas_episodio(atraso: np.ndarray, peso: np.ndarray) -> list:
    """Peso = quantas vezes o episódio entrou na reamostra (1 no valor original)."""
    if peso.sum() == 0:
        return [np.nan] * len(METRICAS_EPISODIO)
    detectado = ~np.isnan(atraso)
    antecipado = detectado & (np.nan_to_num(atraso, nan=1) <= 0)
    return [float((peso * detectado).sum() / peso.sum()),
            float((peso * antecipado).sum() / peso.sum()),
            mediana_ponderada(atraso, peso)]


def limiar_f1(y: np.ndarray, s: np.ndarray) -> float:
    # Limiar que dá o maior F1 (é o mesmo que maximiza o CSI)
    precisao, recall, limiares = precision_recall_curve(y, s)
    with np.errstate(invalid="ignore"):
        f1 = np.nan_to_num(2 * precisao * recall / (precisao + recall))
    return float(limiares[np.argmax(f1[:-1])])


# ---------- episódios ----------

def episodios(d: pd.DataFrame) -> pd.DataFrame:
    """Início, fim e primeira linha de cada episódio (d em ordem de tempo, índice 0..n-1)."""
    ep = marcar_episodios(d).to_numpy()
    pos = np.flatnonzero(ep >= 0)
    t = pd.DataFrame({"episodio": ep[pos], "hora": horas_utc(d)[pos], "linha": pos,
                      "chuva": d["chuva_prox_3h"].to_numpy()[pos],
                      "chuva_antes": d["precip_3h"].to_numpy()[pos]})
    return (t.groupby("episodio")
             .agg(inicio=("hora", "min"), fim=("hora", "max"), linha=("linha", "min"),
                  horas_positivas=("hora", "size"), chuva_max_3h=("chuva", "max"),
                  chuva_3h_no_inicio=("chuva_antes", "first"))
             .reset_index())


def atrasos(d: pd.DataFrame, eps: pd.DataFrame, S: np.ndarray, limiares: list) -> np.ndarray:
    """Horas entre a primeira hora positiva e o primeiro alerta, para cada
    episódio e modelo. Negativo = alerta antes; NaN = nenhum alerta. Contam os
    alertas de 3h antes do início até a última hora positiva."""
    tempos = horas_utc(d)
    inicio, fim = eps["inicio"].to_numpy(), eps["fim"].to_numpy()
    saida = np.full((len(eps), S.shape[1]), np.nan)
    for j, limiar in enumerate(limiares):
        alertas = tempos[S[:, j] >= limiar]
        if not len(alertas):
            continue
        i = np.searchsorted(alertas, inicio - np.timedelta64(ANTECEDENCIA_H, "h"))
        primeiro = alertas[np.minimum(i, len(alertas) - 1)]
        valido = (i < len(alertas)) & (primeiro <= fim)
        saida[valido, j] = (primeiro[valido] - inicio[valido]) / np.timedelta64(1, "h")
    return saida


# ---------- modelos ----------

# O sklearn 1.10 trocou o parâmetro C da regressão logística por alpha = 1/C.
# Versões anteriores só aceitam C.
ACEITA_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def logistica(alpha: float = 1.0, **params) -> LogisticRegression:
    forca = {"alpha": alpha} if ACEITA_ALPHA else {"C": 1 / alpha}
    return LogisticRegression(**forca, **params, max_iter=5000)


def ajustar(algoritmo, params, Xtr, ytr, Xva, yva) -> tuple[list, dict]:
    if algoritmo == "logistica":
        return [make_pipeline(StandardScaler(), logistica(**params)).fit(Xtr, ytr)], {}
    # XGBoost: o mesmo modelo com 10 sementes; a previsão é a média delas.
    # O número de árvores de cada um sai da parada antecipada na validação.
    modelos = []
    for semente in SEMENTES:
        m = XGBClassifier(n_estimators=2000, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr",
                          early_stopping_rounds=100, random_state=semente, n_jobs=-1, **params)
        modelos.append(m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False))
    return modelos, {"arvores_mediana": int(np.median([m.best_iteration + 1 for m in modelos]))}


def media_proba(modelos: list, X: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict_proba(X)[:, 1] for m in modelos], axis=0)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ajustar_calibracao(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    # Calibração de Platt: uma regressão logística no logit da probabilidade.
    # Com só dois parâmetros, é estável mesmo com poucos eventos na validação.
    lr = logistica(alpha=1e-6).fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibrar(p: np.ndarray, cal: tuple[float, float] | None) -> np.ndarray:
    if cal is None:
        return p
    return 1 / (1 + np.exp(-(cal[0] * logit(p) + cal[1])))


def prever(info: dict, d: pd.DataFrame, calibrada: bool = True) -> np.ndarray:
    bruta = info["prever_bruto"](d)
    return calibrar(bruta, info["calibracao"]) if calibrada else bruta


def rodar_grade(df, treino, validacao, conjs: dict):
    yva = df.loc[validacao, "alvo"].to_numpy()
    ytr = df.loc[treino, "alvo"].to_numpy()
    linhas, candidatos = [], {}
    for conjunto, colunas in conjs.items():
        Xtr, Xva = matriz(df[treino], colunas), matriz(df[validacao], colunas)
        for algoritmo, grade in GRADE.items():
            nome_peso, opcoes = PESO[algoritmo]
            for peso in opcoes:
                for params in grade:
                    completo = {**params, nome_peso: peso}
                    modelos, extra = ajustar(algoritmo, completo, Xtr, ytr, Xva, yva)
                    p_va = media_proba(modelos, Xva)
                    pr, roc = pr_roc(yva, p_va)
                    chave = (algoritmo, conjunto, str(peso), json.dumps(params))
                    candidatos[chave] = (modelos, {**completo, **extra})
                    linhas.append({"algoritmo": algoritmo, "conjunto": conjunto, "peso": str(peso),
                                   "params": json.dumps(params), **extra,
                                   "pr_auc_validacao": pr, "roc_auc_validacao": roc})
    return pd.DataFrame(linhas), candidatos


def escolher_pesos(grade: pd.DataFrame) -> dict:
    """Para cada algoritmo, o peso com a maior média (nos conjuntos principais)
    do melhor PR-AUC na validação. Fica o mesmo em todos os conjuntos."""
    escolha = {}
    for algoritmo in PESO:
        g = grade[(grade["algoritmo"] == algoritmo) & grade["conjunto"].isin(CONJUNTOS_PRINCIPAIS)]
        media = g.groupby(["peso", "conjunto"])["pr_auc_validacao"].max().groupby("peso").mean()
        escolha[algoritmo] = media.idxmax()
    return escolha


def montar_modelos(df, validacao, grade, candidatos, pesos, conjs) -> tuple[dict, pd.DataFrame]:
    yva = df.loc[validacao, "alvo"].to_numpy()
    modelos = {}
    grade = grade.copy()
    grade["escolhido"] = False
    for conjunto, colunas in conjs.items():
        for algoritmo in GRADE:
            g = grade[(grade["algoritmo"] == algoritmo) & (grade["conjunto"] == conjunto)
                      & (grade["peso"] == pesos[algoritmo])]
            melhor = g["pr_auc_validacao"].idxmax()
            grade.loc[melhor, "escolhido"] = True
            lista, params = candidatos[(algoritmo, conjunto, pesos[algoritmo], grade.loc[melhor, "params"])]
            info = {"algoritmo": algoritmo, "conjunto": conjunto, "colunas": colunas,
                    "params": params, "modelos": lista, "probabilidade": True,
                    "prever_bruto": (lambda l, c: lambda d: media_proba(l, matriz(d, c)))(lista, colunas)}
            modelos[f"{algoritmo}__{conjunto}"] = finalizar(info, df[validacao], yva)
    return modelos, grade


def finalizar(info: dict, dva: pd.DataFrame, yva: np.ndarray, calibrar_prob: bool = True) -> dict:
    """Calibração e limiar de alerta, os dois escolhidos na validação."""
    bruta = info["prever_bruto"](dva)
    info["calibracao"] = ajustar_calibracao(bruta, yva) if calibrar_prob else None
    p_va = calibrar(bruta, info["calibracao"])
    info["limiar"] = limiar_f1(yva, p_va)
    info["pr_auc_validacao"] = pr_roc(yva, p_va)[0]
    info.setdefault("coluna", f"prob_{info['algoritmo']}__{info['conjunto']}")
    return info


def referencias(df, treino, validacao) -> dict:
    dtr, dva = df[treino], df[validacao]
    yva = dva["alvo"].to_numpy()
    taxa = dtr.groupby(["mes", "periodo_dia"], observed=True)["alvo"].mean()
    geral = dtr["alvo"].mean()

    def climatologia(d):
        chave = pd.MultiIndex.from_frame(d[["mes", "periodo_dia"]].astype({"periodo_dia": str}))
        return taxa.reindex(chave).fillna(geral).to_numpy()

    chuva = ["precip_mm", "precip_3h", "precip_6h"]
    so_chuva = make_pipeline(StandardScaler(), logistica()).fit(matriz(dtr, chuva), dtr["alvo"])

    ref = {
        # A climatologia já é uma frequência observada, não precisa de calibração
        "referencia__climatologia": finalizar(
            {"algoritmo": "referencia", "conjunto": "climatologia", "colunas": ["mes", "periodo_dia"],
             "params": {}, "probabilidade": True, "prever_bruto": climatologia}, dva, yva, False),
        "referencia__so_chuva_recente": finalizar(
            {"algoritmo": "referencia", "conjunto": "so_chuva_recente", "colunas": chuva,
             "params": {}, "modelos": [so_chuva], "probabilidade": True,
             "prever_bruto": lambda d: so_chuva.predict_proba(matriz(d, chuva))[:, 1]}, dva, yva),
        # Persistência: o "escore" é a própria chuva das últimas 3h, e o limiar
        # em mm sai da validação como nos outros modelos
        "referencia__persistencia": finalizar(
            {"algoritmo": "referencia", "conjunto": "persistencia", "colunas": ["precip_3h"],
             "params": {}, "probabilidade": False, "coluna": "precip_3h",
             "prever_bruto": lambda d: d["precip_3h"].to_numpy(float)}, dva, yva, False),
    }
    return ref


# ---------- avaliação ----------

def comparacoes() -> dict:
    """Pares de modelos cuja diferença de PR-AUC e ROC-AUC é medida de forma pareada."""
    pares = {}
    for alg, rotulo in [("logistica", "logística"), ("xgboost", "XGBoost")]:
        base = f"{alg}__sem_regime"
        pares[f"{rotulo}: regime K-Means − sem regime"] = (f"{alg}__regime_kmeans", base)
        pares[f"{rotulo}: probabilidades GMM − sem regime"] = (f"{alg}__prob_gmm", base)
        pares[f"{rotulo}: sem umidade − sem regime"] = (f"{alg}__sem_umidade", base)
        pares[f"{rotulo} sem regime − persistência"] = (base, "referencia__persistencia")
        pares[f"{rotulo} sem regime − só chuva recente"] = (base, "referencia__so_chuva_recente")
    for conj in CONJUNTOS_PRINCIPAIS + ["sem_umidade"]:
        pares[f"{conj}: XGBoost − logística"] = (f"xgboost__{conj}", f"logistica__{conj}")
    return pares


def avaliar_periodo(d: pd.DataFrame, modelos: dict, com_recortes: bool, n: int):
    d = d.sort_values("datahora_utc").reset_index(drop=True)
    nomes = list(modelos)
    y = d["alvo"].to_numpy().astype(np.int64)
    S = np.column_stack([d[modelos[m]["coluna"]].to_numpy(float) for m in nomes])
    limiares = [modelos[m]["limiar"] for m in nomes]
    prob = [modelos[m]["probabilidade"] for m in nomes]
    chuva = d["precip_3h"].to_numpy()
    recortes = {RECORTES[0]: np.ones(len(d), bool)}
    if com_recortes:
        recortes[RECORTES[1]] = chuva == 0
        recortes[RECORTES[2]] = chuva > 0

    eps = episodios(d)
    atraso = atrasos(d, eps, S, limiares)
    linhas_por_bloco, sorteios = reamostras(d, n)
    bloco = np.empty(len(d), dtype=int)
    for b, linhas in enumerate(linhas_por_bloco):
        bloco[linhas] = b
    bloco_do_episodio = bloco[eps["linha"].to_numpy()]

    chaves = ([(r, m, nome) for r in recortes for m in nomes for nome in METRICAS_HORA]
              + [(RECORTES[0], m, nome) for m in nomes for nome in METRICAS_EPISODIO])

    def calcular(linhas, peso):
        v = []
        for mascara in recortes.values():
            sel = linhas[mascara[linhas]]
            for j in range(len(nomes)):
                v += metricas_hora(y[sel], S[sel, j], limiares[j], prob[j])
        for j in range(len(nomes)):
            v += metricas_episodio(atraso[:, j], peso)
        return v

    valor = np.array(calcular(np.arange(len(d)), np.ones(len(eps))))
    amostras = np.array([
        calcular(np.concatenate([linhas_por_bloco[b] for b in sorteio]),
                 np.bincount(sorteio, minlength=len(linhas_por_bloco))[bloco_do_episodio].astype(float))
        for sorteio in sorteios])

    ep = marcar_episodios(d).to_numpy()
    contexto = {r: {"horas": int(m.sum()), "horas_evento": int(y[m].sum()),
                    "episodios": int(np.unique(ep[m & (ep >= 0)]).size)}
                for r, m in recortes.items()}
    return chaves, valor, amostras, contexto, eps, atraso, nomes


def intervalo(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    alfa = (1 - NIVEL) / 2
    return tuple(np.quantile(v, [alfa, 1 - alfa]))


def avaliar(previsoes: pd.DataFrame, modelos: dict, periodos: list, n: int):
    metricas, diferencas, tabela_eps = [], [], []
    for periodo, filtro, com_recortes in periodos:
        t0 = time.time()
        chaves, valor, amostras, contexto, eps, atraso, nomes = avaliar_periodo(
            previsoes[filtro], modelos, com_recortes, n)
        posicao = {c: i for i, c in enumerate(chaves)}
        for i, (recorte, m, nome) in enumerate(chaves):
            inf, sup = intervalo(amostras[:, i])
            metricas.append({"periodo": periodo, "recorte": recorte,
                             "algoritmo": modelos[m]["algoritmo"], "conjunto": modelos[m]["conjunto"],
                             "metrica": nome, "valor": valor[i], "ic_inf": inf, "ic_sup": sup,
                             **contexto[recorte], "limiar": modelos[m]["limiar"]})
        for rotulo, (a, b) in comparacoes().items():
            for recorte in contexto:
                for nome in ["pr_auc", "roc_auc"]:
                    ia, ib = posicao[(recorte, a, nome)], posicao[(recorte, b, nome)]
                    inf, sup = intervalo(amostras[:, ia] - amostras[:, ib])
                    diferencas.append({"periodo": periodo, "recorte": recorte, "comparacao": rotulo,
                                       "metrica": nome, "valor": valor[ia] - valor[ib],
                                       "ic_inf": inf, "ic_sup": sup})
        if com_recortes:
            for j, m in enumerate(nomes):
                tabela_eps.append(eps.assign(periodo=periodo, algoritmo=modelos[m]["algoritmo"],
                                             conjunto=modelos[m]["conjunto"], atraso_h=atraso[:, j]))
        print(f"  bootstrap {periodo}: {time.time() - t0:.0f} s")
    return pd.DataFrame(metricas), pd.DataFrame(diferencas), pd.concat(tabela_eps, ignore_index=True)


def metricas_treino(d: pd.DataFrame, modelos: dict) -> pd.DataFrame:
    """Métricas de cada modelo no próprio treino, sem bootstrap. Servem para
    comparar com a validação e o teste e ver se o modelo decorou o treino."""
    y = d["alvo"].to_numpy()
    linhas = []
    for info in modelos.values():
        valores = metricas_hora(y, prever(info, d), info["limiar"], info["probabilidade"])
        for nome, v in zip(METRICAS_HORA, valores):
            linhas.append({"periodo": "treino 2018-2019", "recorte": RECORTES[0],
                           "algoritmo": info["algoritmo"], "conjunto": info["conjunto"],
                           "metrica": nome, "valor": v, "horas": len(y), "horas_evento": int(y.sum())})
    return pd.DataFrame(linhas)


def comparar_treino(treino: pd.DataFrame, metricas: pd.DataFrame, nome: str) -> pd.DataFrame:
    """Uma métrica no treino, na validação e no teste, e a queda do treino para a validação."""
    t = treino[treino["metrica"] == nome].set_index(["algoritmo", "conjunto"])["valor"].rename("treino")
    m = metricas[(metricas["recorte"] == RECORTES[0]) & (metricas["metrica"] == nome)
                 & metricas["periodo"].isin(["validação 2020", "teste 2021"])]
    m = m.pivot(index=["algoritmo", "conjunto"], columns="periodo", values="valor")
    tabela = pd.concat([t, m], axis=1)
    tabela["treino − validação"] = tabela["treino"] - tabela["validação 2020"]
    return tabela.round(3)


def variacao_sementes(modelos, df, validacao, teste) -> pd.DataFrame:
    """PR-AUC de cada semente do XGBoost sozinha e da média das 10."""
    linhas = []
    for nome, info in modelos.items():
        if info["algoritmo"] != "xgboost":
            continue
        for rotulo, filtro in [("validação 2020", validacao), ("teste 2021", teste)]:
            d = df[filtro]
            X, y = matriz(d, info["colunas"]), d["alvo"].to_numpy()
            for semente, m in zip(SEMENTES, info["modelos"]):
                pr, roc = pr_roc(y, m.predict_proba(X)[:, 1])
                linhas.append({"conjunto": info["conjunto"], "periodo": rotulo, "semente": str(semente),
                               "pr_auc": pr, "roc_auc": roc})
            pr, roc = pr_roc(y, prever(info, d))
            linhas.append({"conjunto": info["conjunto"], "periodo": rotulo, "semente": "média",
                           "pr_auc": pr, "roc_auc": roc})
    return pd.DataFrame(linhas)


def tabela_calibracao(previsoes, modelos) -> pd.DataFrame:
    partes = []
    for periodo, filtro in [("validação 2020", previsoes["divisao"] == "validacao"),
                            ("teste 2021", previsoes["divisao"] == "teste")]:
        d = previsoes[filtro]
        for m, info in modelos.items():
            if not info["probabilidade"]:
                continue
            faixa = pd.cut(d[info["coluna"]], FAIXAS_CALIBRACAO, include_lowest=True)
            g = (d.groupby(faixa, observed=True)
                  .agg(horas=("alvo", "size"), prob_media=(info["coluna"], "mean"),
                       freq_observada=("alvo", "mean"))
                  .reset_index().rename(columns={info["coluna"]: "faixa"}))
            g["faixa"] = g["faixa"].astype(str)
            partes.append(g.assign(periodo=periodo, algoritmo=info["algoritmo"], conjunto=info["conjunto"]))
    return pd.concat(partes, ignore_index=True)


def controle_deriva(metricas: pd.DataFrame, diferencas: pd.DataFrame) -> pd.DataFrame:
    """Efeito de tirar a umidade antes e depois do corte, em 2021 (deriva) e em
    2020 (controle: mesmo corte, sem deriva). Se a diferença muda do mesmo jeito
    em 2020, a mudança vem da época do ano e não do sensor."""
    linhas = []
    for periodo in metricas["periodo"].unique():
        if "·" not in periodo:
            continue
        for algoritmo, rotulo in [("logistica", "logística"), ("xgboost", "XGBoost")]:
            for nome in ["pr_auc", "roc_auc"]:
                m = metricas[(metricas["periodo"] == periodo) & (metricas["recorte"] == RECORTES[0])
                             & (metricas["algoritmo"] == algoritmo) & (metricas["metrica"] == nome)]
                com = m[m["conjunto"] == "sem_regime"].iloc[0]
                sem = m[m["conjunto"] == "sem_umidade"].iloc[0]
                d = diferencas[(diferencas["periodo"] == periodo) & (diferencas["recorte"] == RECORTES[0])
                               & (diferencas["comparacao"] == f"{rotulo}: sem umidade − sem regime")
                               & (diferencas["metrica"] == nome)].iloc[0]
                linhas.append({"ano": periodo[periodo.index("20"):][:4],
                               "trecho": periodo.split("· ")[1], "algoritmo": algoritmo, "metrica": nome,
                               "horas": com["horas"], "horas_evento": com["horas_evento"],
                               "episodios": com["episodios"], "com_umidade": com["valor"],
                               "sem_umidade": sem["valor"], "diferenca": d["valor"],
                               "dif_ic_inf": d["ic_inf"], "dif_ic_sup": d["ic_sup"]})
    return pd.DataFrame(linhas)


def mostrar(metricas, diferencas, controle, sementes, pesos):
    pd.set_option("display.width", 240)

    def fmt(t):
        return [f"{v:.3f} ({a:.3f}–{b:.3f})" if np.isfinite(v) else "—"
                for v, a, b in t[["valor", "ic_inf", "ic_sup"]].values]

    print(f"\nPeso da classe rara escolhido: {pesos}")
    for periodo in ["teste 2021"]:
        for recorte in RECORTES:
            t = metricas[(metricas["periodo"] == periodo) & (metricas["recorte"] == recorte)]
            t = t.assign(texto=fmt(t))
            c = t.iloc[0]
            print(f"\n{periodo} · {recorte} ({c['horas']}h, {c['horas_evento']}h com evento, "
                  f"{c['episodios']} episódios); IC 95%:")
            colunas = ["pr_auc", "roc_auc", "precisao", "recall", "alertas_pct"]
            if recorte == RECORTES[0]:
                colunas += ["brier", "episodios_detectados", "episodios_antecipados", "atraso_mediano_h"]
            print(t.pivot(index=["algoritmo", "conjunto"], columns="metrica", values="texto")[colunas].to_string())

    def tabela_dif(filtro, titulo):
        d = diferencas[filtro & (diferencas["metrica"] == "pr_auc")]
        d = d.assign(texto=[f"{v:+.3f} ({a:+.3f} a {b:+.3f})" for v, a, b in d[["valor", "ic_inf", "ic_sup"]].values],
                     coluna=d["periodo"] + " · " + d["recorte"].str.replace("nas últimas 3h", ""))
        print(f"\n{titulo}")
        print(d.pivot(index="comparacao", columns="coluna", values="texto").to_string())

    tabela_dif(diferencas["periodo"] == "teste 2021", "Diferenças pareadas de PR-AUC no teste (IC 95%):")
    c = controle[controle["metrica"] == "pr_auc"].copy()
    c["diferença (IC 95%)"] = [f"{v:+.3f} ({a:+.3f} a {b:+.3f})" for v, a, b in c[["diferenca", "dif_ic_inf", "dif_ic_sup"]].values]
    print("\nDeriva: PR-AUC sem umidade − com umidade, antes e depois do corte (2020 = controle):")
    print(c[["algoritmo", "ano", "trecho", "episodios", "com_umidade", "sem_umidade", "diferença (IC 95%)"]]
          .round(3).to_string(index=False))
    s = sementes[sementes["semente"] != "média"].groupby(["conjunto", "periodo"])["pr_auc"].agg(["min", "max"])
    s["média das 10"] = sementes[sementes["semente"] == "média"].set_index(["conjunto", "periodo"])["pr_auc"]
    print(f"\nXGBoost: PR-AUC de cada semente sozinha (mín–máx) e da média:\n{s.round(3).to_string()}")


def main():
    t0 = time.time()
    inicio_deriva = pd.Timestamp(json.loads(
        (ARTEFATOS_DIR / "eda_deriva_resumo.json").read_text(encoding="utf-8"))["inicio_deriva"])

    df = carregar_recife()
    reg = regimes(df)
    k = int(reg["regime"].max()) + 1
    # Conferência: os regimes têm que ser os mesmos salvos na clusterização
    salvos = pd.read_parquet(ARTEFATOS_DIR / "recife_regimes.parquet", columns=["cluster_kmeans"])
    if len(salvos) != len(df) or (salvos["cluster_kmeans"].to_numpy() != reg["regime"].to_numpy()).any():
        raise RuntimeError("Regimes diferentes dos de artefatos/recife_regimes.parquet; "
                           "rode src.clustering de novo")
    df = pd.concat([df, reg], axis=1)
    treino = (df["divisao"] == "treino").to_numpy()
    validacao = (df["divisao"] == "validacao").to_numpy()
    teste = (df["divisao"] == "teste").to_numpy()

    conjs = conjuntos(k)
    grade, candidatos = rodar_grade(df, treino, validacao, conjs)
    pesos = escolher_pesos(grade)
    modelos, grade = montar_modelos(df, validacao, grade, candidatos, pesos, conjs)
    del candidatos
    modelos.update(referencias(df, treino, validacao))
    print(f"Grade: {len(grade)} combinações em {time.time() - t0:.0f} s")

    # Previsões de validação e teste (o treino fica de fora)
    fora = df[~treino].reset_index(drop=True)
    previsoes = fora[["datahora_utc", "datahora_local", "codigo", "ano", "mes", "hora_local", "epoca",
                      "periodo_dia", "divisao", "regime", "precip_3h", "chuva_prox_3h", "alvo"]].copy()
    previsoes["divisao"] = previsoes["divisao"].astype(str)
    # O mesmo dia do ano do início da deriva serve de corte em 2020 e em 2021
    dia = previsoes["datahora_local"].dt.month * 100 + previsoes["datahora_local"].dt.day
    previsoes["apos_corte"] = dia >= inicio_deriva.month * 100 + inicio_deriva.day
    for info in modelos.values():
        if info["coluna"] not in previsoes:
            previsoes[info["coluna"]] = prever(info, fora)

    val, tst, apos = (previsoes["divisao"] == "validacao"), (previsoes["divisao"] == "teste"), previsoes["apos_corte"]
    corte = f"{inicio_deriva:%d/%m}"
    periodos = [("validação 2020", val, True),
                (f"validação 2020 · antes de {corte}", val & ~apos, False),
                (f"validação 2020 · a partir de {corte}", val & apos, False),
                ("teste 2021", tst, True),
                (f"teste 2021 · antes de {corte}", tst & ~apos, False),
                (f"teste 2021 · a partir de {corte}", tst & apos, False)]
    print("Bootstrap por blocos de dias:")
    metricas, diferencas, tabela_eps = avaliar(previsoes, modelos, periodos, N_BOOTSTRAP)

    sementes = variacao_sementes(modelos, df, validacao, teste)
    calibracao = tabela_calibracao(previsoes, modelos)
    controle = controle_deriva(metricas, diferencas)
    treino_metricas = metricas_treino(df[treino], modelos)

    principais = [m for m in modelos.values() if m["conjunto"] in CONJUNTOS_PRINCIPAIS]
    melhor = max(principais, key=lambda m: m["pr_auc_validacao"])
    resumo = {
        "inicio_deriva": str(inicio_deriva.date()),
        "melhor_na_validacao": f"{melhor['algoritmo']}__{melhor['conjunto']}",
        "criterio_escolha": ("peso da classe rara fixo por algoritmo (maior PR-AUC médio na validação); "
                             "hiperparâmetros pelo maior PR-AUC na validação; calibração de Platt e "
                             "limiar de maior F1 na validação"),
        "pesos": pesos,
        "sementes_xgboost": len(SEMENTES),
        "antecedencia_h": ANTECEDENCIA_H,
        "modelos": {nome: {"algoritmo": m["algoritmo"], "conjunto": m["conjunto"], "coluna": m["coluna"],
                           "variaveis": m["colunas"], "params": m["params"],
                           "calibracao": m["calibracao"], "limiar": round(m["limiar"], 5),
                           "pr_auc_validacao": round(m["pr_auc_validacao"], 4)}
                    for nome, m in modelos.items()},
    }

    ARTEFATOS_DIR.mkdir(parents=True, exist_ok=True)
    grade.round(4).to_csv(ARTEFATOS_DIR / "classif_grade.csv", index=False)
    metricas.round(4).to_csv(ARTEFATOS_DIR / "classif_metricas.csv", index=False)
    diferencas.round(4).to_csv(ARTEFATOS_DIR / "classif_diferencas.csv", index=False)
    controle.round(4).to_csv(
        ARTEFATOS_DIR / "classif_deriva_controle.csv", index=False)
    sementes.round(4).to_csv(ARTEFATOS_DIR / "classif_sementes.csv", index=False)
    treino_metricas.round(4).to_csv(ARTEFATOS_DIR / "classif_treino.csv", index=False)
    calibracao.round(5).to_csv(ARTEFATOS_DIR / "classif_calibracao.csv", index=False)
    tabela_eps["inicio_local"] = (pd.to_datetime(tabela_eps["inicio"]).dt.tz_localize("UTC")
                                  .dt.tz_convert("America/Recife").dt.tz_localize(None))
    tabela_eps.drop(columns=["inicio", "fim", "linha"]).round(3).to_csv(
        ARTEFATOS_DIR / "classif_episodios.csv", index=False)
    prob = [m["coluna"] for m in modelos.values() if m["probabilidade"]]
    previsoes[prob] = previsoes[prob].astype("float32")
    previsoes.to_parquet(ARTEFATOS_DIR / "classif_previsoes.parquet", index=False)
    (ARTEFATOS_DIR / "classif_resumo.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    # Modelos treinados, para o SHAP
    joblib.dump({nome: {c: m[c] for c in ["algoritmo", "conjunto", "colunas", "params", "modelos",
                                          "calibracao", "limiar"]}
                 for nome, m in modelos.items() if m["algoritmo"] in GRADE},
                MODELS_DIR / "recife_classificadores.joblib")

    mostrar(metricas, diferencas, controle, sementes, pesos)
    for nome in ["pr_auc", "roc_auc", "recall"]:
        print(f"\n{nome} no treino, na validação e no teste (todas as horas):")
        print(comparar_treino(treino_metricas, metricas, nome).to_string())
    print(f"\nMelhor na validação: {resumo['melhor_na_validacao']}. Tempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
