"""Figuras Plotly da classificação no Recife, a partir de artefatos/classif_*.

Algumas figuras recalculam as métricas a partir das previsões salvas, para o
dashboard poder mudar o limiar de alerta na hora.

Uso: python -m src.figuras_classificacao   (depois de src.classificacao; HTML em reports/figuras/)
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.avaliacao import marcar_episodios
from src.config import REPORTS_DIR
from src.figuras import CINZA, DESTAQUE, EIXO, TEXTO_2, decimal, estilo, ler, ler_json

COR_ALGORITMO = {"logistica": "#257de0", "xgboost": "#f47230", "referencia": CINZA}
NOME_ALGORITMO = {"logistica": "Regressão logística", "xgboost": "XGBoost", "referencia": "Referência"}
NOME_CONJUNTO = {"sem_regime": "sem regime", "regime_kmeans": "com o regime do K-Means",
                 "prob_gmm": "com as probabilidades do GMM", "sem_umidade": "sem umidade",
                 "climatologia": "climatologia (mês × período do dia)", "so_chuva_recente": "só a chuva recente",
                 "persistencia": "persistência (chuva das últimas 3 h)"}
MODELOS = [f"{a}__{c}" for a in ["logistica", "xgboost"]
           for c in ["sem_regime", "regime_kmeans", "prob_gmm", "sem_umidade"]] + \
          ["referencia__so_chuva_recente", "referencia__persistencia", "referencia__climatologia"]
# Modelos que dão probabilidade (a persistência usa a chuva em mm e fica fora do limiar livre)
NOME_METRICA = {
    "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier (menor é melhor)",
    "recall": "recall (horas com evento com alerta)", "precisao": "precisão (alertas certos)", "f1": "F1",
    "csi": "CSI", "alertas_pct": "horas em alerta", "episodios_detectados": "episódios detectados",
    "episodios_antecipados": "episódios antecipados", "atraso_mediano_h": "atraso mediano do alerta (h)",
}
PORCENTAGEM = {"recall", "precisao", "alertas_pct", "episodios_detectados", "episodios_antecipados"}
METRICAS_EPISODIO = {"episodios_detectados", "episodios_antecipados", "atraso_mediano_h"}
PERIODOS = ["validação 2020", "teste 2021"]
DIVISAO = {"validação 2020": "validacao", "teste 2021": "teste"}
RECORTES = ["todas as horas", "sem chuva nas últimas 3 h", "chovendo nas últimas 3 h"]
ANTECEDENCIA_H = 3
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
# Os limiares foram salvos com 5 casas e as probabilidades em float32; a folga
# evita que a hora exatamente no limiar fique de fora
FOLGA = 6e-6


def nome_modelo(modelo: str) -> str:
    algoritmo, conjunto = modelo.split("__")
    if algoritmo == "referencia":
        return NOME_CONJUNTO[conjunto]
    return f"{NOME_ALGORITMO[algoritmo]} · {NOME_CONJUNTO[conjunto]}"


def formato(metrica: str, v: float) -> str:
    if not np.isfinite(v):
        return "—"
    if metrica in PORCENTAGEM:
        return f"{decimal(100 * v, 1)}%"
    if metrica == "atraso_mediano_h":
        return f"{v:+.0f} h"
    return decimal(v, 3 if metrica == "brier" else 2)


def escala(metrica: str) -> float:
    return 100 if metrica in PORCENTAGEM else 1


def nome_comparacao(texto: str) -> str:
    # "sem_regime: XGBoost − logística" vira "sem regime: XGBoost − logística"
    for chave in ["sem_regime", "regime_kmeans", "prob_gmm", "sem_umidade"]:
        texto = texto.replace(f"{chave}:", f"{NOME_CONJUNTO[chave]}:")
    return texto


def aviso(fig: go.Figure, texto: str) -> go.Figure:
    fig.add_annotation(text=texto, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(color=TEXTO_2, size=14))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


# ---------- métricas salvas ----------

def fig_modelos(metrica: str = "pr_auc", periodo: str = "teste 2021", recorte: str = "todas as horas") -> go.Figure:
    """Uma barra por modelo, com IC 95%."""
    t = ler("classif_metricas.csv")
    t = t[(t["periodo"] == periodo) & (t["recorte"] == recorte) & (t["metrica"] == metrica)]
    t["modelo"] = t["algoritmo"] + "__" + t["conjunto"]
    t = t.set_index("modelo").reindex([m for m in MODELOS if m in set(t["modelo"])])
    titulo = f"{NOME_METRICA[metrica]} de cada modelo · {periodo} · {recorte}"
    if t.empty:
        return estilo(aviso(go.Figure(), "As métricas por episódio só existem para todas as horas"), titulo, "", 300)
    # A primeira linha fica em cima
    t = t.iloc[::-1]
    k = escala(metrica)
    cores = [COR_ALGORITMO[m.split("__")[0]] for m in t.index]
    hover = [f"{nome_modelo(m)}<br>{formato(metrica, v)} (IC 95%: {formato(metrica, a)} a {formato(metrica, b)})"
             + ("<br>nenhum alerta nessas horas" if metrica == "precisao" and not np.isfinite(v) else "")
             for m, v, a, b in zip(t.index, t["valor"], t["ic_inf"], t["ic_sup"])]
    fig = go.Figure(go.Bar(
        y=[nome_modelo(m) for m in t.index], x=t["valor"] * k, orientation="h",
        marker=dict(color=cores, cornerradius=4), customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        error_x=dict(type="data", symmetric=False, array=(t["ic_sup"] - t["valor"]) * k,
                     arrayminus=(t["valor"] - t["ic_inf"]) * k, color=TEXTO_2, thickness=1.2, width=4)))
    linha = t.iloc[0]
    taxa = linha["horas_evento"] / linha["horas"]
    extra = ""
    if metrica == "pr_auc":
        fig.add_vline(x=taxa, line=dict(color=TEXTO_2, width=1, dash="dot"))
        extra = (f" Linha pontilhada: taxa de horas com evento ({decimal(100 * taxa, 1)}%), o PR-AUC de um palpite "
                 "ao acaso.")
    elif metrica == "roc_auc":
        fig.update_xaxes(range=[0.45, 1])
        extra = " 0,5 = não ordena melhor que o acaso."
    if metrica in PORCENTAGEM:
        fig.update_xaxes(ticksuffix="%", rangemode="tozero")
    fig.update_xaxes(title=NOME_METRICA[metrica])
    fig.update_yaxes(tickfont=dict(size=12))
    contagem = (f"{int(linha['horas']):,} horas, {int(linha['horas_evento'])} com evento, "
                f"{int(linha['episodios'])} episódios").replace(",", ".")
    return estilo(fig, titulo,
                  f"{contagem}. Azul: regressão logística; laranja: XGBoost; cinza: referências. IC 95% por "
                  f"bootstrap de blocos de dias.{extra}", 520)


def fig_diferencas(metrica: str = "pr_auc", periodo: str = "teste 2021", recorte: str = "todas as horas") -> go.Figure:
    """Diferenças pareadas entre modelos (mesmas reamostras), com IC 95%."""
    t = ler("classif_diferencas.csv")
    t = t[(t["periodo"] == periodo) & (t["recorte"] == recorte) & (t["metrica"] == metrica)].iloc[::-1]
    claro = (t["ic_inf"] > 0) | (t["ic_sup"] < 0)
    cores = np.where(claro, DESTAQUE, CINZA)
    hover = [f"{nome_comparacao(c)}<br>{v:+.3f} (IC 95%: {a:+.3f} a {b:+.3f})<br>"
             + ("o intervalo não cruza o zero" if f else "o intervalo cruza o zero: diferença incerta")
             for c, v, a, b, f in zip(t["comparacao"], t["valor"], t["ic_inf"], t["ic_sup"], claro)]
    rotulos = [nome_comparacao(c) for c in t["comparacao"]]
    fig = go.Figure(go.Scatter(
        x=t["valor"], y=rotulos, mode="markers", marker=dict(size=11, color=cores),
        error_x=dict(type="data", symmetric=False, array=t["ic_sup"] - t["valor"],
                     arrayminus=t["valor"] - t["ic_inf"], color=TEXTO_2, thickness=1.5, width=0),
        customdata=hover, hovertemplate="%{customdata}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=EIXO, width=1.5))
    fig.update_xaxes(title=f"diferença de {NOME_METRICA[metrica]}")
    fig.update_yaxes(tickfont=dict(size=12))
    return estilo(fig, f"Diferenças entre modelos · {NOME_METRICA[metrica]} · {periodo} · {recorte}",
                  "Diferenças calculadas nas mesmas reamostras (pareadas). Azul: o IC 95% não cruza o zero; cinza: "
                  "diferença incerta. São muitas comparações para poucos episódios: leia como exploratório.", 560)


def fig_episodios(modelo: str = "logistica__sem_regime", periodo: str = "teste 2021") -> go.Figure:
    """Cada episódio de chuva forte: quando começou e quanto tempo o alerta demorou."""
    algoritmo, conjunto = modelo.split("__")
    t = ler("classif_episodios.csv")
    t = t[(t["periodo"] == periodo) & (t["algoritmo"] == algoritmo) & (t["conjunto"] == conjunto)].copy()
    t["inicio_local"] = pd.to_datetime(t["inicio_local"])
    detectado = t["atraso_h"].notna()
    topo = int(np.nanmax(t["atraso_h"])) + 3 if detectado.any() else 4
    t["y"] = t["atraso_h"].fillna(topo)
    seco = t["chuva_3h_no_inicio"] == 0
    fig = go.Figure()
    fig.add_hrect(y0=-ANTECEDENCIA_H - 0.5, y1=0.5, fillcolor="#00b894", opacity=0.12, line_width=0, layer="below")
    fig.add_hrect(y0=topo - 0.7, y1=topo + 0.7, fillcolor=CINZA, opacity=0.12, line_width=0, layer="below")
    for nome, m, cor in [("começou sem chuva nas 3 h anteriores", seco, "#f47230"),
                         ("já chovia nas 3 h anteriores", ~seco, "#257de0")]:
        g = t[m]
        hover = [f"início: {i:%d/%m/%Y %H h}<br>{h} horas positivas · até {decimal(c, 1)} mm em 3 h<br>"
                 f"chuva nas 3 h antes do início: {decimal(a, 1)} mm<br>"
                 + (f"primeiro alerta: {d:+.0f} h em relação ao início" if np.isfinite(d) else "sem alerta")
                 for i, h, c, a, d in zip(g["inicio_local"], g["horas_positivas"], g["chuva_max_3h"],
                                          g["chuva_3h_no_inicio"], g["atraso_h"])]
        fig.add_trace(go.Scatter(
            x=g["inicio_local"], y=g["y"], mode="markers", name=nome,
            marker=dict(color=cor, size=8 + 2.2 * np.sqrt(g["horas_positivas"]), opacity=0.85,
                        symbol=np.where(g["atraso_h"].notna(), "circle", "x"), line=dict(color="white", width=1)),
            customdata=hover, hovertemplate="%{customdata}<extra></extra>"))
    marcas = list(range(-ANTECEDENCIA_H, topo - 2, 2 if topo > 12 else 1))
    fig.update_yaxes(title="primeiro alerta − início do episódio (h)", tickvals=marcas + [topo],
                     ticktext=[f"{m:+d}" if m else "0" for m in marcas] + ["sem alerta"],
                     range=[-ANTECEDENCIA_H - 1, topo + 1], zeroline=False)
    # Meses escritos em português, um traço por mês
    inicio_mes = pd.date_range(t["inicio_local"].min().to_period("M").to_timestamp(),
                               t["inicio_local"].max(), freq="MS")
    fig.update_xaxes(title="início do episódio", tickvals=inicio_mes,
                     ticktext=[MESES[d.month - 1] for d in inicio_mes])
    n = len(t)
    antecipados = int((t["atraso_h"] <= 0).sum())
    return estilo(fig, f"Quando veio o alerta em cada episódio · {nome_modelo(modelo)} · {periodo}",
                  f"{int(detectado.sum())} de {n} episódios com alerta; {antecipados} antecipados (faixa verde: "
                  f"alerta até {ANTECEDENCIA_H} h antes ou na primeira hora). Tamanho do ponto: duração do "
                  "episódio.", 470)


def fig_calibracao(periodo: str = "teste 2021") -> go.Figure:
    t = ler("classif_calibracao.csv")
    t = t[t["periodo"] == periodo]
    modelos = [("logistica", "sem_regime"), ("xgboost", "sem_regime"), ("referencia", "so_chuva_recente"),
               ("referencia", "climatologia")]
    cores = {"logistica": COR_ALGORITMO["logistica"], "xgboost": COR_ALGORITMO["xgboost"],
             "so_chuva_recente": "#00b894", "climatologia": CINZA}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.001, 1], y=[0.001, 1], mode="lines", line=dict(color=EIXO, dash="dot"),
                             name="calibração perfeita", hoverinfo="skip"))
    for a, c in modelos:
        g = t[(t["algoritmo"] == a) & (t["conjunto"] == c) & (t["horas"] >= 20)]
        # Faixas sem nenhuma hora com evento ficam fora do eixo log
        g = g[g["freq_observada"] > 0]
        nome = nome_modelo(f"{a}__{c}")
        hover = [f"{nome}<br>faixa {f}: {h:,} horas".replace(",", ".") + f"<br>previsto {p:.1%} · observado {o:.1%}"
                 for f, h, p, o in zip(g["faixa"], g["horas"], g["prob_media"], g["freq_observada"])]
        fig.add_trace(go.Scatter(x=g["prob_media"], y=g["freq_observada"], mode="lines+markers", name=nome,
                                 line=dict(color=cores[a if a != "referencia" else c], width=2),
                                 marker=dict(size=4 + 3 * np.log10(g["horas"])),
                                 customdata=hover, hovertemplate="%{customdata}<extra></extra>"))
    marcas = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
    texto = ["0,1%", "0,3%", "1%", "3%", "10%", "30%", "100%"]
    fig.update_xaxes(type="log", title="probabilidade prevista (média da faixa)", tickvals=marcas, ticktext=texto,
                     range=[-3, 0])
    fig.update_yaxes(type="log", title="frequência observada de chuva forte", tickvals=marcas, ticktext=texto,
                     range=[-3, 0])
    return estilo(fig, f"As probabilidades batem com o que acontece? · {periodo}",
                  "Horas agrupadas por faixa de probabilidade (só faixas com 20 horas ou mais e algum evento). "
                  "Sobre a diagonal, a probabilidade está certa. As probabilidades foram calibradas na validação "
                  "(Platt); por isso a validação fica perto da diagonal por construção.", 500)


def fig_deriva(metrica: str = "pr_auc") -> go.Figure:
    t = ler("classif_deriva_controle.csv")
    t = t[t["metrica"] == metrica]
    corte = ler_json("classif_resumo.json")["inicio_deriva"]
    corte = f"{corte[8:10]}/{corte[5:7]}"
    fig = make_subplots(rows=1, cols=2, subplot_titles=[NOME_ALGORITMO[a] for a in ["logistica", "xgboost"]],
                        shared_yaxes=True, horizontal_spacing=0.05)
    tons = {2020: CINZA, 2021: DESTAQUE}
    for j, a in enumerate(["logistica", "xgboost"], 1):
        for ano, cor in tons.items():
            g = t[(t["algoritmo"] == a) & (t["ano"] == ano)]
            hover = [f"{ano} · {tr}<br>sem umidade − com umidade: {v:+.3f} (IC 95%: {i:+.3f} a {s:+.3f})<br>"
                     f"{e} episódios" for tr, v, i, s, e in
                     zip(g["trecho"], g["diferenca"], g["dif_ic_inf"], g["dif_ic_sup"], g["episodios"])]
            nome = f"{ano} (sensor bom)" if ano == 2020 else f"{ano} (deriva depois do corte)"
            fig.add_trace(go.Bar(x=g["trecho"], y=g["diferenca"], name=nome,
                                 marker=dict(color=cor, cornerradius=4), showlegend=j == 1, legendgroup=str(ano),
                                 error_y=dict(type="data", symmetric=False, array=g["dif_ic_sup"] - g["diferenca"],
                                              arrayminus=g["diferenca"] - g["dif_ic_inf"], color=TEXTO_2,
                                              thickness=1.2, width=4),
                                 customdata=hover, hovertemplate="%{customdata}<extra></extra>"), 1, j)
    fig.add_hline(y=0, line=dict(color=EIXO, width=1))
    fig.update_layout(barmode="group", bargroupgap=0.1)
    fig.update_yaxes(title_text=f"{NOME_METRICA[metrica]}: sem umidade − com umidade", col=1)
    return estilo(fig, f"Tirar a umidade ajuda depois da deriva do sensor? · {NOME_METRICA[metrica]}",
                  f"Modelos sem regime. Mesmo corte do calendário ({corte}) em 2020, quando o sensor estava bom, e "
                  "em 2021. Se a deriva fosse a causa, 2021 mudaria de sinal depois do corte e 2020 não. "
                  "IC 95% por bootstrap de blocos de dias.", 460, paineis=True)


def fig_sementes() -> go.Figure:
    t = ler("classif_sementes.csv")
    conjuntos = ["sem_regime", "regime_kmeans", "prob_gmm", "sem_umidade"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=PERIODOS, shared_yaxes=True, horizontal_spacing=0.05)
    for j, p in enumerate(PERIODOS, 1):
        g = t[t["periodo"] == p]
        sozinhas = g[g["semente"] != "média"]
        media = g[g["semente"] == "média"]
        fig.add_trace(go.Scatter(x=sozinhas["pr_auc"], y=[NOME_CONJUNTO[c] for c in sozinhas["conjunto"]],
                                 mode="markers", name="cada semente", showlegend=j == 1, legendgroup="s",
                                 marker=dict(color=COR_ALGORITMO["xgboost"], size=8, opacity=0.4),
                                 customdata=sozinhas["semente"],
                                 hovertemplate="semente %{customdata}: %{x:.3f}<extra></extra>"), 1, j)
        fig.add_trace(go.Scatter(x=media["pr_auc"], y=[NOME_CONJUNTO[c] for c in media["conjunto"]],
                                 mode="markers", name="média das 10 (modelo usado)", showlegend=j == 1,
                                 legendgroup="m", marker=dict(color="#191919", size=12, symbol="diamond"),
                                 hovertemplate="média das 10 sementes: %{x:.3f}<extra></extra>"), 1, j)
    fig.update_yaxes(categoryorder="array", categoryarray=[NOME_CONJUNTO[c] for c in conjuntos[::-1]])
    fig.update_xaxes(title_text="PR-AUC")
    return estilo(fig, "XGBoost: quanto o resultado muda com a semente aleatória",
                  "Cada ponto é um XGBoost treinado com uma semente. O modelo usado é a média das 10 previsões, "
                  "que tira a sorte da escolha da semente.", 380, paineis=True)


# ---------- recalculadas a partir das previsões (limiar livre) ----------

@lru_cache(maxsize=None)
def _previsoes(periodo: str) -> pd.DataFrame:
    p = ler("classif_previsoes.parquet")
    p = p[p["divisao"] == DIVISAO[periodo]].sort_values("datahora_utc").reset_index(drop=True)
    p["episodio"] = marcar_episodios(p)
    return p


def escore(modelo: str, periodo: str) -> np.ndarray:
    p = _previsoes(periodo)
    coluna = ler_json("classif_resumo.json")["modelos"][modelo]["coluna"]
    return p[coluna].to_numpy(dtype=float)


def limiar_do_modelo(modelo: str) -> float:
    return float(ler_json("classif_resumo.json")["modelos"][modelo]["limiar"])


def resumo_limiar(modelo: str, periodo: str, limiar: float) -> dict:
    """Métricas de hora e de episódio para um limiar qualquer."""
    p = _previsoes(periodo)
    s = escore(modelo, periodo)
    y = p["alvo"].to_numpy()
    alerta = s >= limiar - FOLGA
    vp = int((alerta & (y == 1)).sum())
    n_alertas = int(alerta.sum())
    seca = p["precip_3h"].to_numpy() == 0
    # Episódio detectado: algum alerta de 3 h antes do início até a última hora positiva
    tempos = p["datahora_utc"].dt.tz_convert(None).to_numpy()
    pos = p[p["episodio"] >= 0]
    eps = pos.groupby("episodio")["datahora_utc"].agg(["min", "max"])
    inicio = eps["min"].dt.tz_convert(None).to_numpy()
    fim = eps["max"].dt.tz_convert(None).to_numpy()
    alertas = tempos[alerta]
    atraso = np.full(len(eps), np.nan)
    if len(alertas):
        i = np.searchsorted(alertas, inicio - np.timedelta64(ANTECEDENCIA_H, "h"))
        primeiro = alertas[np.minimum(i, len(alertas) - 1)]
        ok = (i < len(alertas)) & (primeiro <= fim)
        atraso[ok] = (primeiro[ok] - inicio[ok]) / np.timedelta64(1, "h")
    return {"precisao": vp / n_alertas if n_alertas else np.nan, "recall": vp / y.sum(),
            "alertas_pct": alerta.mean(), "alertas_secos": int((alerta & seca).sum()),
            "episodios": len(eps), "detectados": int(np.isfinite(atraso).sum()),
            "antecipados": int((atraso <= 0).sum()), "falsos": n_alertas - vp}


def fig_curva_pr(modelo: str = "logistica__sem_regime", periodo: str = "teste 2021",
                 limiar: float | None = None) -> go.Figure:
    p = _previsoes(periodo)
    s = escore(modelo, periodo)
    y = p["alvo"].to_numpy()
    escolhido = limiar_do_modelo(modelo)
    limiar = escolhido if limiar is None else limiar
    ordem = np.argsort(-s, kind="mergesort")
    ys, ss = y[ordem], s[ordem]
    cortes = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    vp = np.cumsum(ys)[cortes]
    recall, precisao = vp / y.sum(), vp / (cortes + 1)
    fig = go.Figure(go.Scatter(x=recall * 100, y=precisao * 100, mode="lines", name="todos os limiares",
                               line=dict(color=COR_ALGORITMO[modelo.split("__")[0]], width=2.5),
                               customdata=ss[cortes] * 100,
                               hovertemplate="limiar %{customdata:.1f}%<br>recall %{x:.0f}% · "
                                             "precisão %{y:.0f}%<extra></extra>"))
    for nome, l, cor, simbolo in [("limiar escolhido na validação", escolhido, TEXTO_2, "diamond"),
                                  ("limiar selecionado", limiar, "#191919", "circle")]:
        r = resumo_limiar(modelo, periodo, l)
        fig.add_trace(go.Scatter(x=[r["recall"] * 100], y=[np.nan_to_num(r["precisao"]) * 100], mode="markers",
                                 name=f"{nome} ({decimal(l * 100, 1)}%)",
                                 marker=dict(color=cor, size=14 if simbolo == "circle" else 12, symbol=simbolo,
                                             line=dict(color="white", width=1.5)),
                                 hovertemplate=f"{nome}<br>recall %{{x:.0f}}% · precisão %{{y:.0f}}%<extra></extra>"))
    taxa = y.mean()
    fig.add_hline(y=taxa * 100, line=dict(color=EIXO, width=1, dash="dot"))
    fig.update_xaxes(title="recall: horas com evento que recebem alerta (%)", range=[0, 101], ticksuffix="%")
    fig.update_yaxes(title="precisão: alertas certos (%)", range=[0, 101], ticksuffix="%")
    return estilo(fig, f"Precisão contra recall · {nome_modelo(modelo)} · {periodo}",
                  f"Cada ponto da curva é um limiar de alerta. Baixar o limiar pega mais horas de chuva forte e erra "
                  f"mais. Linha pontilhada: taxa de horas com evento ({decimal(100 * taxa, 1)}%).", 460)


def meses_disponiveis(periodo: str) -> list[str]:
    p = _previsoes(periodo)
    return sorted(p["datahora_local"].dt.strftime("%Y-%m").unique())


def mes_com_mais_eventos(periodo: str) -> str:
    p = _previsoes(periodo)
    return p.groupby(p["datahora_local"].dt.strftime("%Y-%m"))["alvo"].sum().idxmax()


def fig_serie(modelo: str = "logistica__sem_regime", mes: str = "2021-04", limiar: float | None = None) -> go.Figure:
    """Probabilidade hora a hora num mês, com o limiar de alerta e a chuva que veio depois."""
    periodo = "teste 2021" if mes.startswith("2021") else "validação 2020"
    p = _previsoes(periodo)
    s = escore(modelo, periodo)
    m = (p["datahora_local"].dt.strftime("%Y-%m") == mes).to_numpy()
    # Horas que faltam viram buracos na linha, em vez de uma reta ligando os dois lados
    d = p[m].assign(escore=s[m]).set_index("datahora_local")
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h")).rename_axis("datahora_local").reset_index()
    s = d["escore"].to_numpy()
    limiar = limiar_do_modelo(modelo) if limiar is None else limiar
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.1,
                        subplot_titles=["probabilidade de chuva forte nas próximas 3 h",
                                        "chuva que caiu nas 3 h seguintes (mm)"])
    alerta = s >= limiar - FOLGA
    fig.add_trace(go.Scatter(x=d["datahora_local"], y=s * 100, mode="lines", name="probabilidade",
                             line=dict(color=COR_ALGORITMO[modelo.split("__")[0]], width=1.5), showlegend=False,
                             hovertemplate="%{x|%d/%m %H h}<br>%{y:.1f}%<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=d.loc[alerta, "datahora_local"], y=s[alerta] * 100, mode="markers",
                             name="hora em alerta",
                             marker=dict(color="#191919", size=5), hoverinfo="skip"), 1, 1)
    fig.add_hline(y=limiar * 100, line=dict(color=TEXTO_2, width=1.5, dash="dash"), row=1, col=1)
    evento = (d["alvo"] == 1).to_numpy()
    for nome, filtro, cor in [("10 mm ou mais nas 3 h seguintes", evento, "#f47230"),
                              ("menos de 10 mm", ~evento, "#84b9f3")]:
        fig.add_trace(go.Bar(x=d.loc[filtro, "datahora_local"], y=d.loc[filtro, "chuva_prox_3h"], name=nome,
                             marker=dict(color=cor, line_width=0),
                             hovertemplate="%{x|%d/%m %H h}<br>%{y:.1f} mm nas 3 h seguintes<extra></extra>"), 2, 1)
    fig.add_hline(y=10, line=dict(color="#f47230", width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(rangemode="tozero", ticksuffix="%", row=1, col=1)
    fig.update_yaxes(rangemode="tozero", row=2, col=1)
    fig.update_xaxes(tickformat="%d/%m")
    fig.update_layout(bargap=0, barmode="overlay", hovermode="x unified")
    r = resumo_limiar(modelo, periodo, limiar)
    horas_ev = int(evento.sum())
    vp = int((alerta & evento).sum())
    nome_mes = f"{MESES[int(mes[5:]) - 1]}/{mes[:4]}"
    return estilo(fig, f"Hora a hora em {nome_mes} · {nome_modelo(modelo)}",
                  f"Linha tracejada: limiar de alerta ({decimal(limiar * 100, 1)}%). Pontos pretos: horas em "
                  f"alerta ({int(alerta.sum())} no mês, {vp} certas). Barras laranja: as {horas_ev} horas seguidas de "
                  f"chuva forte. No ano inteiro: {r['detectados']} de {r['episodios']} episódios com alerta.", 560,
                  paineis=True)


FIGURAS = {
    "classif_modelos_pr": fig_modelos,
    "classif_modelos_secas": lambda: fig_modelos("roc_auc", recorte="sem chuva nas últimas 3 h"),
    "classif_diferencas": fig_diferencas,
    "classif_episodios": fig_episodios,
    "classif_calibracao": fig_calibracao,
    "classif_deriva": fig_deriva,
    "classif_sementes": fig_sementes,
    "classif_curva_pr": fig_curva_pr,
    "classif_serie": lambda: fig_serie(mes=mes_com_mais_eventos("teste 2021")),
}


def main():
    pasta = REPORTS_DIR / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, funcao in FIGURAS.items():
        funcao().write_html(pasta / f"{nome}.html", include_plotlyjs="cdn")
        print(f"reports/figuras/{nome}.html")


if __name__ == "__main__":
    main()
