"""Explicação dos classificadores do Recife com SHAP.

Regressão logística: o SHAP de um modelo linear é exato, coeficiente vezes
(valor padronizado − média do treino). XGBoost: TreeExplainer em cada uma das
10 sementes e média dos valores. Os dois ficam na escala de log-odds do modelo
antes da calibração; a calibração de Platt é monótona e não muda a ordem das
variáveis nem das horas.

Saídas em artefatos/shap_*:
  - valores por hora (validação 2020 e teste 2021) para os modelos sem regime
  - importância por variável e por grupo, em todas as horas, horas secas e chuvosas
  - o que separa as horas com evento das sem evento, com IC por bootstrap de dias
  - peso do regime no conjunto com K-Means
  - contribuição da umidade antes e depois do início da deriva (2020 como controle)
  - dois episódios do teste, um detectado e um perdido

Uso: python -m src.shap_recife   (depois de src.classificacao)
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from src.avaliacao import marcar_episodios, reamostras
from src.classificacao import calibrar, logit, matriz, regimes
from src.clustering import carregar_recife
from src.config import ARTEFATOS_DIR, MODELS_DIR

N_BOOTSTRAP = 1000
NIVEL = 0.95
CONJUNTOS = ["sem_regime", "regime_kmeans"]
ALGORITMOS = ["logistica", "xgboost"]
# Janela das linhas do tempo dos episódios
HORAS_ANTES, HORAS_DEPOIS = 12, 3

# hora_sin e hora_cos são uma variável só (a hora); o mesmo vale para o mês.
# Como o SHAP é aditivo, somar as partes dá a contribuição da variável inteira.
VARIAVEL = {
    "precip_mm": "chuva 1 h", "precip_3h": "chuva 3 h", "precip_6h": "chuva 6 h",
    "precip_24h": "chuva 24 h", "pressao_anom": "pressão", "pressao_tend_3h": "tendência da pressão",
    "temp_c": "temperatura", "orvalho_c": "ponto de orvalho", "deficit_orvalho": "déficit de orvalho",
    "umid_pct": "umidade", "umid_tend_3h": "tendência da umidade", "radiacao_kjm2": "radiação",
    "hora_sin": "hora", "hora_cos": "hora", "mes_sin": "mês", "mes_cos": "mês",
    "regime_0": "regime", "regime_1": "regime", "regime_2": "regime",
}
GRUPO = {
    "chuva 1 h": "chuva recente (1 a 6 h)", "chuva 3 h": "chuva recente (1 a 6 h)",
    "chuva 6 h": "chuva recente (1 a 6 h)", "chuva 24 h": "chuva em 24 h",
    "umidade": "umidade", "tendência da umidade": "umidade", "ponto de orvalho": "umidade",
    "déficit de orvalho": "umidade", "pressão": "pressão", "tendência da pressão": "pressão",
    "temperatura": "temperatura", "radiação": "radiação",
    "hora": "hora do dia", "mês": "época do ano", "regime": "regime",
}
UMIDADE = ["umidade", "tendência da umidade", "ponto de orvalho", "déficit de orvalho"]
RECORTES = {"todas as horas": None, "sem chuva nas últimas 3h": True, "chovendo nas últimas 3h": False}


# ---------- cálculo ----------

def shap_logistica(pipe, X: pd.DataFrame, Xtr: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Valores exatos para o modelo linear, tomando o treino como referência
    (é o que o shap.LinearExplainer faz com variáveis independentes)."""
    escala, lr = pipe[0], pipe[-1]
    w = lr.coef_[0]
    media = escala.transform(Xtr).mean(axis=0)
    valores = (escala.transform(X) - media) * w
    base = float(lr.intercept_[0] + media @ w)
    return valores, base


def shap_xgboost(modelos: list, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Média dos valores do TreeExplainer nas 10 sementes. Cada modelo é cortado
    na árvore escolhida pela parada antecipada, a mesma que o predict_proba usa."""
    valores, bases = [], []
    for m in modelos:
        arvores = m.get_booster()[: m.best_iteration + 1]
        explicador = shap.TreeExplainer(arvores)
        v = explicador.shap_values(X)
        base = float(np.ravel(explicador.expected_value)[0])
        # Conferência: base + soma dos valores tem que dar o escore do modelo
        escore = logit(m.predict_proba(X)[:, 1])
        erro = np.abs(base + v.sum(axis=1) - escore).max()
        if erro > 1e-3:
            raise RuntimeError(f"SHAP do XGBoost não soma o escore (erro {erro:.2g})")
        valores.append(v)
        bases.append(base)
    return np.mean(valores, axis=0), float(np.mean(bases))


def agrupar(valores: np.ndarray, colunas: list, mapa: dict) -> pd.DataFrame:
    """Soma as colunas de SHAP que pertencem ao mesmo nome (variável ou grupo)."""
    v = pd.DataFrame(valores, columns=[mapa.get(c, c) for c in colunas])
    return v.T.groupby(level=0, sort=False).sum().T


def explicar(info: dict, d: pd.DataFrame, Xtr: pd.DataFrame) -> dict:
    X = matriz(d, info["colunas"])
    if info["algoritmo"] == "logistica":
        valores, base = shap_logistica(info["modelos"][0], X, Xtr)
        prob_bruta = info["modelos"][0].predict_proba(X)[:, 1]
    else:
        valores, base = shap_xgboost(info["modelos"], X)
        prob_bruta = np.mean([m.predict_proba(X)[:, 1] for m in info["modelos"]], axis=0)
    por_variavel = agrupar(valores, info["colunas"], VARIAVEL)
    return {"variavel": por_variavel, "grupo": agrupar(por_variavel.to_numpy(), list(por_variavel), GRUPO),
            "algoritmo": info["algoritmo"], "conjunto": info["conjunto"],
            "base": base, "escore": base + valores.sum(axis=1),
            "prob": calibrar(prob_bruta, info["calibracao"]), "limiar": info["limiar"]}


# ---------- bootstrap ----------

def preparar_bootstrap(d: pd.DataFrame, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Bloco (dia) de cada linha e quantas vezes cada bloco entra em cada reamostra."""
    linhas_por_bloco, sorteios = reamostras(d, n)
    bloco = np.empty(len(d), dtype=int)
    for b, linhas in enumerate(linhas_por_bloco):
        bloco[linhas] = b
    contagens = np.stack([np.bincount(s, minlength=len(linhas_por_bloco)) for s in sorteios])
    return bloco, contagens


def medias(valores: np.ndarray, mascara: np.ndarray, bloco: np.ndarray, contagens: np.ndarray):
    """Média de cada coluna nas linhas marcadas: valor original e uma linha por reamostra.
    As somas por bloco evitam remontar os dados a cada reamostra."""
    n_blocos = contagens.shape[1]
    somas = np.zeros((n_blocos, valores.shape[1]))
    np.add.at(somas, bloco[mascara], valores[mascara])
    horas = np.bincount(bloco[mascara], minlength=n_blocos).astype(float)
    valor = somas.sum(axis=0) / max(horas.sum(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        amostras = (contagens @ somas) / (contagens @ horas)[:, None]
    return valor, amostras


def intervalo(amostras: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alfa = (1 - NIVEL) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(amostras, alfa, axis=0), np.nanquantile(amostras, 1 - alfa, axis=0)


def diferenca(valores, mascara_a, mascara_b, bloco, contagens) -> dict:
    """Média em A, média em B e A − B com IC (as duas médias vêm das mesmas reamostras)."""
    va, aa = medias(valores, mascara_a, bloco, contagens)
    vb, ab = medias(valores, mascara_b, bloco, contagens)
    inf, sup = intervalo(aa - ab)
    return {"media_a": va, "media_b": vb, "diferenca": va - vb, "ic_inf": inf, "ic_sup": sup,
            "amostras": aa - ab}


# ---------- análises ----------

def recorte(d: pd.DataFrame, nome: str) -> np.ndarray:
    seca = RECORTES[nome]
    if seca is None:
        return np.ones(len(d), bool)
    return (d["precip_3h"].to_numpy() == 0) == seca


def importancia(exp: dict, periodos: dict) -> pd.DataFrame:
    """Média do |SHAP|: quanto cada variável afasta o escore da hora média.
    A participação é a fração da soma, para comparar modelos de escalas diferentes."""
    linhas = []
    for (algoritmo, conjunto), por_periodo in exp.items():
        for periodo, d in periodos.items():
            e = por_periodo[periodo]
            for nome_recorte in RECORTES:
                m = recorte(d, nome_recorte)
                for nivel in ["variavel", "grupo"]:
                    v = e[nivel][m]
                    absoluto = v.abs().mean()
                    posicao = absoluto.rank(ascending=False, method="min").astype(int)
                    for nome in v.columns:
                        linhas.append({"periodo": periodo, "recorte": nome_recorte, "algoritmo": algoritmo,
                                       "conjunto": conjunto, "nivel": nivel, "nome": nome,
                                       "media_abs": absoluto[nome], "participacao": absoluto[nome] / absoluto.sum(),
                                       "posicao": posicao[nome], "media": v[nome].mean(), "horas": int(m.sum())})
    return pd.DataFrame(linhas)


def concordancia(imp: pd.DataFrame) -> pd.DataFrame:
    """Correlação de Spearman entre a ordem das variáveis (e dos grupos) na
    logística e no XGBoost."""
    linhas = []
    t = imp[imp["conjunto"] == "sem_regime"]
    for (nivel, periodo, nome_recorte), g in t.groupby(["nivel", "periodo", "recorte"], sort=False):
        p = g.pivot(index="nome", columns="algoritmo", values="media_abs")
        rho = spearmanr(p["logistica"], p["xgboost"]).statistic
        top = {a: list(p[a].sort_values(ascending=False).index[:3]) for a in ALGORITMOS}
        linhas.append({"nivel": nivel, "periodo": periodo, "recorte": nome_recorte, "spearman": rho,
                       "top3_logistica": ", ".join(top["logistica"]), "top3_xgboost": ", ".join(top["xgboost"]),
                       "em_comum_top3": len(set(top["logistica"]) & set(top["xgboost"]))})
    return pd.DataFrame(linhas)


def separacao(exp: dict, periodos: dict, boot: dict) -> pd.DataFrame:
    """Média do SHAP nas horas com evento menos nas horas sem evento. A soma das
    diferenças é a diferença de escore entre as duas: mostra o que o modelo usa
    para separar, ao contrário do |SHAP|, que também cresce com o que não separa."""
    linhas = []
    for (algoritmo, conjunto), por_periodo in exp.items():
        if conjunto != "sem_regime":
            continue
        for periodo, d in periodos.items():
            e = por_periodo[periodo]
            bloco, contagens = boot[periodo]
            y = d["alvo"].to_numpy() == 1
            for nome_recorte in RECORTES:
                m = recorte(d, nome_recorte)
                for nivel in ["variavel", "grupo"]:
                    v = e[nivel]
                    valores = np.column_stack([v.to_numpy(), e["escore"] - e["base"]])
                    nomes = list(v.columns) + ["total (escore)"]
                    r = diferenca(valores, m & y, m & ~y, bloco, contagens)
                    for i, nome in enumerate(nomes):
                        linhas.append({"periodo": periodo, "recorte": nome_recorte, "algoritmo": algoritmo,
                                       "nivel": nivel, "nome": nome, "media_evento": r["media_a"][i],
                                       "media_sem_evento": r["media_b"][i], "diferenca": r["diferenca"][i],
                                       "ic_inf": r["ic_inf"][i], "ic_sup": r["ic_sup"][i],
                                       "horas_evento": int((m & y).sum()), "horas": int(m.sum())})
    return pd.DataFrame(linhas)


def horas_secas(exp: dict, periodos: dict) -> pd.DataFrame:
    """Por que o sinal das horas secas não vira alerta: a maior probabilidade
    que o modelo dá nessas horas, o limiar e o peso da chuva zero no escore."""
    linhas = []
    for (algoritmo, conjunto), por_periodo in exp.items():
        if conjunto != "sem_regime":
            continue
        for periodo, d in periodos.items():
            e = por_periodo[periodo]
            seca = d["precip_3h"].to_numpy() == 0
            y = d["alvo"].to_numpy() == 1
            prob = e["prob"]
            chuva = e["grupo"][["chuva recente (1 a 6 h)", "chuva em 24 h"]].sum(axis=1).to_numpy()
            linhas.append({
                "periodo": periodo, "algoritmo": algoritmo, "limiar": e["limiar"],
                "horas_secas": int(seca.sum()), "horas_secas_evento": int((seca & y).sum()),
                "alertas_secas": int((prob[seca] >= e["limiar"]).sum()),
                "prob_max_secas": prob[seca].max(), "prob_max_secas_evento": prob[seca & y].max(),
                "prob_mediana_secas_evento": np.median(prob[seca & y]),
                "prob_mediana_secas_sem_evento": np.median(prob[seca & ~y]),
                "chuva_secas": chuva[seca].mean(), "chuva_chovendo": chuva[~seca].mean(),
                "escore_max_secas": e["escore"][seca].max(),
                "escore_mediano_alertas": np.median(e["escore"][prob >= e["limiar"]]),
            })
    return pd.DataFrame(linhas)


def peso_regime(imp: pd.DataFrame) -> pd.DataFrame:
    """Participação de cada grupo com e sem o regime, lado a lado. Se o regime
    for redundante, ele pesa pouco e o resto quase não muda."""
    t = imp[(imp["nivel"] == "grupo") & (imp["recorte"] == "todas as horas")]
    p = t.pivot_table(index=["periodo", "algoritmo", "nome"], columns="conjunto",
                      values="participacao").reset_index()
    pos = t[t["conjunto"] == "regime_kmeans"].set_index(["periodo", "algoritmo", "nome"])["posicao"]
    p["posicao_com_regime"] = pos.reindex(pd.MultiIndex.from_frame(p[["periodo", "algoritmo", "nome"]])).to_numpy()
    return p.rename(columns={"sem_regime": "participacao_sem_regime",
                             "regime_kmeans": "participacao_com_regime"})


def umidade_deriva(exp: dict, periodos: dict, boot: dict) -> pd.DataFrame:
    """Contribuição média (com sinal) da umidade depois do corte menos antes.
    Em 2021 o sensor passou a medir umidade alta demais; 2020, com o mesmo corte
    no calendário, mostra quanto muda só pela época do ano. A linha "2021 − 2020"
    desconta a época: se for positiva, a deriva empurra o escore para cima."""
    linhas = []
    nomes = ["umidade (4 variáveis)"] + UMIDADE + ["total (escore)"]
    for (algoritmo, conjunto), por_periodo in exp.items():
        if conjunto != "sem_regime":
            continue
        amostras = {}
        for periodo, d in periodos.items():
            e = por_periodo[periodo]
            bloco, contagens = boot[periodo]
            apos = d["apos_corte"].to_numpy()
            subconjuntos = {"todas as horas": np.ones(len(d), bool),
                            "secas sem evento": (d["precip_3h"].to_numpy() == 0) & (d["alvo"].to_numpy() == 0)}
            v = e["variavel"]
            valores = np.column_stack([v[UMIDADE].sum(axis=1), v[UMIDADE].to_numpy(), e["escore"] - e["base"]])
            for sub, m in subconjuntos.items():
                r = diferenca(valores, m & apos, m & ~apos, bloco, contagens)
                amostras[(periodo, sub)] = (r["diferenca"], r["amostras"])
                for i, nome in enumerate(nomes):
                    linhas.append({"periodo": periodo, "horas": sub, "algoritmo": algoritmo, "nome": nome,
                                   "antes": r["media_b"][i], "depois": r["media_a"][i],
                                   "diferenca": r["diferenca"][i], "ic_inf": r["ic_inf"][i],
                                   "ic_sup": r["ic_sup"][i], "horas_antes": int((m & ~apos).sum()),
                                   "horas_depois": int((m & apos).sum())})
        # Os dois anos têm reamostras independentes, então a diferença entre eles
        # pode ser tirada reamostra a reamostra
        for sub in ["todas as horas", "secas sem evento"]:
            v21, a21 = amostras[("teste 2021", sub)]
            v20, a20 = amostras[("validação 2020", sub)]
            inf, sup = intervalo(a21 - a20)
            for i, nome in enumerate(nomes):
                linhas.append({"periodo": "2021 − 2020", "horas": sub, "algoritmo": algoritmo, "nome": nome,
                               "diferenca": v21[i] - v20[i], "ic_inf": inf[i], "ic_sup": sup[i]})
    return pd.DataFrame(linhas)


def escolher_episodios() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Um episódio do teste detectado pelos dois algoritmos (o de alerta mais cedo)
    e um perdido pelos dois (o de mais chuva)."""
    eps = pd.read_csv(ARTEFATOS_DIR / "classif_episodios.csv", parse_dates=["inicio_local"])
    eps = eps[(eps["periodo"] == "teste 2021") & (eps["conjunto"] == "sem_regime")]
    info = eps.groupby("episodio")[["inicio_local", "horas_positivas", "chuva_max_3h", "chuva_3h_no_inicio"]].first()
    t = info.join(eps.pivot(index="episodio", columns="algoritmo", values="atraso_h")[ALGORITMOS]).reset_index(drop=True)
    detectados = t[t[ALGORITMOS].notna().all(axis=1)]
    perdidos = t[t[ALGORITMOS].isna().all(axis=1)]
    det = (detectados.assign(m=detectados[ALGORITMOS].mean(axis=1))
           .sort_values(["m", "chuva_max_3h"], ascending=[True, False]).iloc[0].drop("m"))
    per = perdidos.sort_values("chuva_max_3h", ascending=False).iloc[0]
    escolha = pd.DataFrame([det, per])
    escolha.insert(0, "tipo", ["detectado", "perdido"])
    return escolha.reset_index(drop=True), t


def episodios(exp: dict, d: pd.DataFrame, escolha: pd.DataFrame):
    """Linha do tempo de cada episódio escolhido (contribuição dos grupos hora a
    hora) e a decomposição por variável na hora principal: o primeiro alerta, no
    detectado; a hora de maior probabilidade, no perdido."""
    tempo = d["datahora_local"].dt.tz_localize(None) if d["datahora_local"].dt.tz else d["datahora_local"]
    tempo = tempo.to_numpy()
    linhas, cascatas = [], []
    numero = marcar_episodios(d).to_numpy()
    for _, ep in escolha.iterrows():
        inicio = np.datetime64(ep["inicio_local"])
        # Um episódio pode ter intervalos de até 6 h sem evento no meio
        fim = tempo[numero == numero[np.flatnonzero(tempo == inicio)[0]]].max()
        janela = (tempo >= inicio - np.timedelta64(HORAS_ANTES, "h")) & (tempo <= fim + np.timedelta64(HORAS_DEPOIS, "h"))
        for algoritmo in ALGORITMOS:
            e = exp[(algoritmo, "sem_regime")]["teste 2021"]
            g = e["grupo"][janela]
            prob = e["prob"][janela]
            base = pd.DataFrame({"tipo": ep["tipo"], "inicio_episodio": ep["inicio_local"], "algoritmo": algoritmo,
                                 "datahora_local": tempo[janela], "prob": prob, "limiar": e["limiar"],
                                 "alvo": d["alvo"].to_numpy()[janela], "precip_mm": d["precip_mm"].to_numpy()[janela],
                                 "chuva_prox_3h": d["chuva_prox_3h"].to_numpy()[janela],
                                 "escore": e["escore"][janela], "base": e["base"]})
            linhas.append(pd.concat([base, g.reset_index(drop=True).add_prefix("shap_")], axis=1))

            # Hora principal
            dentro = janela & (tempo >= inicio - np.timedelta64(3, "h")) & (tempo <= fim)
            p_todas = e["prob"]
            if ep["tipo"] == "detectado":
                alertas = np.flatnonzero(dentro & (p_todas >= e["limiar"]))
                i = alertas[0]
            else:
                i = np.flatnonzero(dentro)[np.argmax(p_todas[dentro])]
            v = e["variavel"].iloc[i]
            brutos = valores_brutos(d.iloc[i])
            for nome, valor in v.items():
                cascatas.append({"tipo": ep["tipo"], "inicio_episodio": ep["inicio_local"], "algoritmo": algoritmo,
                                 "datahora_local": tempo[i], "variavel": nome, "valor": brutos.get(nome, np.nan),
                                 "shap": valor, "base": e["base"], "escore": e["escore"][i],
                                 "prob": p_todas[i], "limiar": e["limiar"]})
    return pd.concat(linhas, ignore_index=True), pd.DataFrame(cascatas)


def valores_brutos(linha: pd.Series) -> dict:
    """Valor medido de cada variável, na unidade original (para os textos)."""
    v = {VARIAVEL[c]: linha[c] for c in VARIAVEL if c in linha and not c.endswith(("_sin", "_cos"))}
    v["hora"], v["mês"] = linha["hora_local"], linha["mes"]
    return v


def tabela_por_hora(exp: dict, periodos: dict) -> pd.DataFrame:
    """SHAP por hora e por variável dos dois modelos sem regime, com os valores
    medidos ao lado (para os gráficos de dependência no dashboard)."""
    partes = []
    for periodo, d in periodos.items():
        t = d[["datahora_local", "divisao", "apos_corte", "alvo", "hora_local", "mes", "precip_mm", "precip_3h",
               "precip_6h", "precip_24h", "pressao_anom", "pressao_tend_3h", "temp_c", "orvalho_c",
               "deficit_orvalho", "umid_pct", "umid_tend_3h", "radiacao_kjm2"]].copy()
        for algoritmo in ALGORITMOS:
            e = exp[(algoritmo, "sem_regime")][periodo]
            v = e["variavel"].add_prefix(f"shap_{algoritmo}__")
            t = pd.concat([t.reset_index(drop=True), v], axis=1)
            t[f"prob_{algoritmo}"] = e["prob"]
        partes.append(t)
    saida = pd.concat(partes, ignore_index=True)
    numericas = saida.select_dtypes("float64").columns
    saida[numericas] = saida[numericas].astype("float32")
    return saida


# ---------- execução ----------

def arredondar(t: pd.DataFrame, casas: int) -> pd.DataFrame:
    # Resolver um warn no pandas
    t = t.copy()
    numericas = t.select_dtypes("number").columns
    t[numericas] = t[numericas].round(casas)
    return t


def mostrar(imp, conc, sep, secas, regime, umid, escolha, todos_eps):
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 20)
    teste = "teste 2021"

    print("\nParticipação de cada grupo no |SHAP| (teste 2021, modelos sem regime):")
    t = imp[(imp["periodo"] == teste) & (imp["nivel"] == "grupo") & (imp["conjunto"] == "sem_regime")]
    print(t.pivot_table(index="nome", columns=["algoritmo", "recorte"], values="participacao")
           .sort_values(("logistica", "todas as horas"), ascending=False).map("{:.0%}".format).to_string())

    print("\nOrdem das variáveis (média do |SHAP|, teste 2021, todas as horas):")
    t = imp[(imp["periodo"] == teste) & (imp["nivel"] == "variavel") & (imp["conjunto"] == "sem_regime")
            & (imp["recorte"] == "todas as horas")]
    print(t.pivot_table(index="nome", columns="algoritmo", values="posicao").sort_values("logistica")
           .astype(int).to_string())
    print("\nConcordância entre os algoritmos (Spearman da média do |SHAP|):")
    print(conc.round(2).to_string(index=False))

    print("\nO que separa horas com evento das sem evento (diferença média de SHAP, log-odds, IC 95%):")
    t = sep[(sep["periodo"] == teste) & (sep["nivel"] == "grupo")].copy()
    t["texto"] = [f"{v:+.2f} ({a:+.2f} a {b:+.2f})" for v, a, b in t[["diferenca", "ic_inf", "ic_sup"]].values]
    ordem = (t[(t["recorte"] == "todas as horas") & (t["algoritmo"] == "logistica")]
             .set_index("nome")["diferenca"].sort_values(ascending=False).index)
    print(t.pivot_table(index="nome", columns=["recorte", "algoritmo"], values="texto", aggfunc="first")
           .reindex(ordem).to_string())

    print("\nHoras secas: maior probabilidade, limiar e peso da chuva zero no escore:")
    print(secas.round(3).to_string(index=False))

    print("\nPeso do regime (participação no |SHAP|, todas as horas):")
    t = regime[regime["periodo"] == teste]
    print(t.round(3).to_string(index=False))

    print("\nUmidade: contribuição média depois do corte − antes (log-odds, IC 95%):")
    t = umid[umid["nome"].isin(["umidade (4 variáveis)", "umidade", "total (escore)"])].copy()
    t["texto"] = [f"{v:+.2f} ({a:+.2f} a {b:+.2f})" for v, a, b in t[["diferenca", "ic_inf", "ic_sup"]].values]
    print(t.pivot_table(index=["horas", "nome"], columns=["algoritmo", "periodo"], values="texto",
                        aggfunc="first").to_string())

    print("\nEpisódios do teste (atraso do primeiro alerta em horas; vazio = perdido):")
    print(arredondar(todos_eps, 1).to_string(index=False))
    print("\nEscolhidos:")
    print(arredondar(escolha, 1).to_string(index=False))


def main():
    t0 = time.time()
    modelos = joblib.load(MODELS_DIR / "recife_classificadores.joblib")
    resumo_classif = json.loads((ARTEFATOS_DIR / "classif_resumo.json").read_text(encoding="utf-8"))
    inicio_deriva = pd.Timestamp(resumo_classif["inicio_deriva"])

    df = carregar_recife()
    df = pd.concat([df, regimes(df)], axis=1)
    dia = df["datahora_local"].dt.month * 100 + df["datahora_local"].dt.day
    df["apos_corte"] = dia >= inicio_deriva.month * 100 + inicio_deriva.day
    treino = df[df["divisao"] == "treino"]
    periodos = {
        "validação 2020": df[df["divisao"] == "validacao"].sort_values("datahora_utc").reset_index(drop=True),
        "teste 2021": df[df["divisao"] == "teste"].sort_values("datahora_utc").reset_index(drop=True),
    }
    exp = {}
    for algoritmo in ALGORITMOS:
        for conjunto in CONJUNTOS:
            info = modelos[f"{algoritmo}__{conjunto}"]
            Xtr = matriz(treino, info["colunas"])
            exp[(algoritmo, conjunto)] = {p: explicar(info, d, Xtr) for p, d in periodos.items()}
            print(f"SHAP {algoritmo} · {conjunto}: {time.time() - t0:.0f} s")

    boot = {p: preparar_bootstrap(d, N_BOOTSTRAP) for p, d in periodos.items()}
    imp = importancia(exp, periodos)
    conc = concordancia(imp)
    sep = separacao(exp, periodos, boot)
    secas = horas_secas(exp, periodos)
    regime = peso_regime(imp)
    umid = umidade_deriva(exp, periodos, boot)
    escolha, todos_eps = escolher_episodios()
    linha_tempo, cascata = episodios(exp, periodos["teste 2021"], escolha)
    por_hora = tabela_por_hora(exp, periodos)

    resumo = {
        "escala": "log-odds do modelo antes da calibração",
        "xgboost": "média dos valores do TreeExplainer nas 10 sementes",
        "inicio_deriva": str(inicio_deriva.date()),
        "bases": {f"{a}__{c}": round(e["teste 2021"]["base"], 4) for (a, c), e in exp.items()},
        "episodios": [{"tipo": r["tipo"], "inicio_local": str(r["inicio_local"]),
                       "horas_positivas": int(r["horas_positivas"]), "chuva_max_3h": float(r["chuva_max_3h"])}
                      for _, r in escolha.iterrows()],
    }

    ARTEFATOS_DIR.mkdir(parents=True, exist_ok=True)
    imp.round(5).to_csv(ARTEFATOS_DIR / "shap_importancia.csv", index=False)
    conc.round(4).to_csv(ARTEFATOS_DIR / "shap_concordancia.csv", index=False)
    sep.round(4).to_csv(ARTEFATOS_DIR / "shap_separacao.csv", index=False)
    secas.round(5).to_csv(ARTEFATOS_DIR / "shap_horas_secas.csv", index=False)
    regime.round(4).to_csv(ARTEFATOS_DIR / "shap_regime.csv", index=False)
    umid.round(4).to_csv(ARTEFATOS_DIR / "shap_umidade_deriva.csv", index=False)
    arredondar(linha_tempo, 4).to_csv(ARTEFATOS_DIR / "shap_episodios_tempo.csv", index=False)
    arredondar(cascata, 4).to_csv(ARTEFATOS_DIR / "shap_episodios_cascata.csv", index=False)
    por_hora.to_parquet(ARTEFATOS_DIR / "shap_por_hora.parquet", index=False)
    (ARTEFATOS_DIR / "shap_resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")

    mostrar(imp, conc, sep, secas, regime, umid, escolha, todos_eps)
    print(f"\nTempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
