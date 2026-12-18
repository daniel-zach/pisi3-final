"""Figuras Plotly da explicação dos classificadores (SHAP), a partir de artefatos/shap_*.

Uso: python -m src.figuras_shap   (depois de src.shap_recife; HTML em reports/figuras/)
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import REPORTS_DIR
from src.figuras import CINZA, EIXO, TEXTO_2, decimal, estilo, ler, ler_json

COR_ALGORITMO = {"logistica": "#257de0", "xgboost": "#f47230"}
NOME_ALGORITMO = {"logistica": "Regressão logística", "xgboost": "XGBoost"}
ALGORITMOS = list(COR_ALGORITMO)
# Grupos na linha do tempo dos episódios: os quatro que mais pesam e o resto somado
COR_GRUPO = {"chuva recente (1 a 6 h)": "#257de0", "umidade": "#f47230", "chuva em 24 h": "#00b894",
             "época do ano": "#f2a600", "outros": "#ee7fac"}
COR_CHUVA = {"sem chuva nas últimas 3 h": "#257de0", "chovendo nas últimas 3 h": "#f47230"}
UNIDADE = {"chuva 1 h": "mm", "chuva 3 h": "mm", "chuva 6 h": "mm", "chuva 24 h": "mm", "pressão": "hPa (desvio)",
           "tendência da pressão": "hPa", "temperatura": "°C", "ponto de orvalho": "°C",
           "déficit de orvalho": "°C", "umidade": "%", "tendência da umidade": "pontos de %",
           "radiação": "kJ/m²", "hora": "hora local", "mês": "mês"}
COLUNA_BRUTA = {"chuva 1 h": "precip_mm", "chuva 3 h": "precip_3h", "chuva 6 h": "precip_6h",
                "chuva 24 h": "precip_24h", "pressão": "pressao_anom", "tendência da pressão": "pressao_tend_3h",
                "temperatura": "temp_c", "ponto de orvalho": "orvalho_c", "déficit de orvalho": "deficit_orvalho",
                "umidade": "umid_pct", "tendência da umidade": "umid_tend_3h", "radiação": "radiacao_kjm2",
                "hora": "hora_local", "mês": "mes"}
VARIAVEIS = list(COLUNA_BRUTA)
RECORTES = ["todas as horas", "sem chuva nas últimas 3h", "chovendo nas últimas 3h"]


def barras_h(y, x, nome, cor, hover, inf=None, sup=None, **kw) -> go.Bar:
    erro = None
    if inf is not None:
        erro = dict(type="data", symmetric=False, array=sup - x, arrayminus=x - inf,
                    color=TEXTO_2, thickness=1.2, width=4)
    return go.Bar(y=y, x=x, orientation="h", name=nome, marker=dict(color=cor, cornerradius=4),
                  error_x=erro, customdata=hover, hovertemplate="%{customdata}<extra></extra>", **kw)


def fig_shap_grupos(recorte: str = "todas as horas") -> go.Figure:
    t = ler("shap_importancia.csv")
    t = t[(t["periodo"] == "teste 2021") & (t["nivel"] == "grupo") & (t["conjunto"] == "sem_regime")
          & (t["recorte"] == recorte)]
    ordem = t.groupby("nome")["participacao"].mean().sort_values().index
    fig = go.Figure()
    for a in ALGORITMOS:
        g = t[t["algoritmo"] == a].set_index("nome").reindex(ordem)
        hover = [f"{NOME_ALGORITMO[a]} · {n}<br>{p:.0%} do SHAP absoluto total<br>SHAP absoluto médio: {decimal(v)} log-odds"
                 for n, p, v in zip(g.index, g["participacao"], g["media_abs"])]
        fig.add_trace(barras_h(list(ordem), g["participacao"] * 100, NOME_ALGORITMO[a], COR_ALGORITMO[a], hover))
    fig.update_layout(barmode="group", bargroupgap=0.1)
    fig.update_xaxes(title="participação na média do SHAP absoluto (%)", ticksuffix="%")
    return estilo(fig, f"Quanto cada grupo de variáveis mexe no escore · {recorte}",
                  "Teste 2021, modelos sem regime. Média do SHAP absoluto de cada grupo dividida pela soma: mede quanto "
                  "o grupo afasta o escore da hora média, inclusive quando isso não ajuda a separar eventos.", 460)


def fig_shap_separacao(recorte: str = "sem chuva nas últimas 3h") -> go.Figure:
    t = ler("shap_separacao.csv")
    t = t[(t["periodo"] == "teste 2021") & (t["nivel"] == "grupo") & (t["recorte"] == recorte)]
    total = t[t["nome"] == "total (escore)"].set_index("algoritmo")
    t = t[t["nome"] != "total (escore)"]
    ordem = t.groupby("nome")["diferenca"].mean().sort_values().index
    fig = go.Figure()
    for a in ALGORITMOS:
        g = t[t["algoritmo"] == a].set_index("nome").reindex(ordem)
        hover = [f"{NOME_ALGORITMO[a]} · {n}<br>{v:+.2f} log-odds (IC 95%: {i:+.2f} a {s:+.2f})"
                 for n, v, i, s in zip(g.index, g["diferenca"], g["ic_inf"], g["ic_sup"])]
        fig.add_trace(barras_h(list(ordem), g["diferenca"], NOME_ALGORITMO[a], COR_ALGORITMO[a], hover,
                               g["ic_inf"], g["ic_sup"]))
    fig.add_vline(x=0, line=dict(color=EIXO, width=1))
    fig.update_layout(barmode="group", bargroupgap=0.1)
    fig.update_xaxes(title="SHAP médio nas horas com evento − nas horas sem evento (log-odds)")
    h = total.iloc[0]
    diferenca = " · ".join(f"{NOME_ALGORITMO[a]}: {total.loc[a, 'diferenca']:+.2f}" for a in ALGORITMOS)
    return estilo(fig, f"O que separa as horas que antecedem chuva forte · {recorte}",
                  f"Teste 2021: {h['horas_evento']} horas com evento de {h['horas']:,}. ".replace(",", ".")
                  + f"As barras somam a diferença de escore entre os dois grupos ({diferenca}). IC 95% por "
                  "bootstrap de blocos de dias.", 460)


def fig_shap_variaveis() -> go.Figure:
    t = ler("shap_importancia.csv")
    t = t[(t["periodo"] == "teste 2021") & (t["nivel"] == "variavel") & (t["conjunto"] == "sem_regime")
          & (t["recorte"] == "todas as horas")]
    ordem = t.groupby("nome")["participacao"].mean().sort_values().index
    conc = ler("shap_concordancia.csv").set_index(["nivel", "periodo", "recorte"])
    rho_v = conc.loc[("variavel", "teste 2021", "todas as horas"), "spearman"]
    rho_g = conc.loc[("grupo", "teste 2021", "todas as horas"), "spearman"]
    fig = go.Figure()
    for a in ALGORITMOS:
        g = t[t["algoritmo"] == a].set_index("nome").reindex(ordem)
        hover = [f"{NOME_ALGORITMO[a]} · {n}<br>{p:.0%} do SHAP absoluto total · {int(r)}º lugar"
                 for n, p, r in zip(g.index, g["participacao"], g["posicao"])]
        fig.add_trace(barras_h(list(ordem), g["participacao"] * 100, NOME_ALGORITMO[a], COR_ALGORITMO[a], hover))
    fig.update_layout(barmode="group", bargroupgap=0.1)
    fig.update_xaxes(title="participação na média do SHAP absoluto (%)", ticksuffix="%")
    return estilo(fig, "Ordem das variáveis na logística e no XGBoost",
                  f"Teste 2021, todas as horas. Spearman entre os dois: {decimal(rho_v)} por variável e "
                  f"{decimal(rho_g)} por grupo. Ponto de orvalho, umidade e déficit são quase a mesma "
                  "informação, e cada modelo reparte o peso entre elas de um jeito.", 560)


def fig_shap_regime() -> go.Figure:
    t = ler("shap_regime.csv")
    t = t[t["periodo"] == "teste 2021"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=[NOME_ALGORITMO[a] for a in ALGORITMOS],
                        shared_yaxes=True, horizontal_spacing=0.04)
    ordem = t.groupby("nome")["participacao_com_regime"].mean().sort_values().index
    for j, a in enumerate(ALGORITMOS, 1):
        g = t[t["algoritmo"] == a].set_index("nome").reindex(ordem)
        for coluna, nome, cor in [("participacao_sem_regime", "sem regime", CINZA),
                                  ("participacao_com_regime", "com o regime do K-Means", COR_ALGORITMO[a])]:
            hover = [f"{NOME_ALGORITMO[a]} · {n} · {nome}<br>{p:.1%} do SHAP absoluto total" if pd.notna(p)
                     else f"{n}: não entra sem regime" for n, p in zip(g.index, g[coluna])]
            fig.add_trace(barras_h(list(ordem), g[coluna] * 100, nome, cor, hover, showlegend=j == 1,
                                   legendgroup=coluna), 1, j)
    fig.update_layout(barmode="group", bargroupgap=0.1)
    fig.update_xaxes(title="participação (%)", ticksuffix="%")
    r = t[t["nome"] == "regime"].set_index("algoritmo")
    texto = " · ".join(f"{NOME_ALGORITMO[a]}: {r.loc[a, 'participacao_com_regime']:.1%}, "
                       f"{int(r.loc[a, 'posicao_com_regime'])}º de 9" for a in ALGORITMOS)
    return estilo(fig, "Quanto o regime pesa quando entra no modelo",
                  f"Teste 2021. Regime: {texto}. Na logística o regime toma o lugar da umidade (com que ele é "
                  "calculado); no XGBoost quase não é usado.", 500, paineis=True)


def fig_shap_umidade(horas: str = "secas sem evento") -> go.Figure:
    t = ler("shap_umidade_deriva.csv")
    t = t[(t["horas"] == horas) & t["nome"].isin(["umidade (4 variáveis)", "umidade", "total (escore)"])]
    corte = ler_json("shap_resumo.json")["inicio_deriva"]
    corte = f"{corte[8:10]}/{corte[5:7]}"
    periodos = ["validação 2020", "teste 2021", "2021 − 2020"]
    rotulo = {"validação 2020": "2020 (sem deriva)", "teste 2021": "2021 (com deriva)",
              "2021 − 2020": "2021 − 2020"}
    nomes = {"umidade (4 variáveis)": "umidade, orvalho, déficit<br>e tendência juntos",
             "umidade": "só a umidade relativa", "total (escore)": "escore inteiro"}
    fig = make_subplots(rows=1, cols=2, subplot_titles=[NOME_ALGORITMO[a] for a in ALGORITMOS],
                        shared_yaxes=True, horizontal_spacing=0.04)
    tons = {"validação 2020": CINZA, "teste 2021": "#84b9f3", "2021 − 2020": "#0e3d7e"}
    for j, a in enumerate(ALGORITMOS, 1):
        g = t[t["algoritmo"] == a]
        for p in periodos:
            h = g[g["periodo"] == p].set_index("nome").reindex(list(nomes))
            hover = [f"{NOME_ALGORITMO[a]} · {nomes[n].replace('<br>', ' ')} · {rotulo[p]}<br>"
                     f"depois − antes de {corte}: {v:+.2f} (IC 95%: {i:+.2f} a {s:+.2f})"
                     for n, v, i, s in zip(h.index, h["diferenca"], h["ic_inf"], h["ic_sup"])]
            fig.add_trace(barras_h([nomes[n] for n in h.index], h["diferenca"], rotulo[p],
                                   tons[p], hover, h["ic_inf"], h["ic_sup"],
                                   showlegend=j == 1, legendgroup=p), 1, j)
    fig.add_vline(x=0, line=dict(color=EIXO, width=1))
    fig.update_layout(barmode="group", bargroupgap=0.1)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="SHAP médio depois − antes (log-odds)")
    return estilo(fig, f"Contribuição da umidade antes e depois de {corte} · horas {horas}",
                  "Mesmo corte no calendário em 2020 e 2021. Em 2020 a contribuição cai com a chegada do "
                  "inverno; em 2021 sobe. A barra 2021 − 2020 desconta a época do ano. IC 95% por bootstrap "
                  "de blocos de dias.", 470, paineis=True)


def fig_shap_dependencia(variavel: str = "chuva 3 h", algoritmo: str = "xgboost") -> go.Figure:
    t = ler("shap_por_hora.parquet")
    t = t[t["divisao"] == "teste"]
    x, y = t[COLUNA_BRUTA[variavel]], t[f"shap_{algoritmo}__{variavel}"]
    chuva = variavel.startswith("chuva")
    if chuva:
        # Escala log para a cauda longa; as horas com 0 mm ficam numa coluna à esquerda
        x = x.where(x > 0, 0.1)
    seca = t["precip_3h"] == 0
    fig = go.Figure()
    for nome, m in [("sem chuva nas últimas 3 h", seca), ("chovendo nas últimas 3 h", ~seca)]:
        evento = np.where(t.loc[m, "alvo"] == 1, "sim", "não")
        fig.add_trace(go.Scattergl(
            x=x[m], y=y[m], mode="markers", name=nome,
            marker=dict(color=COR_CHUVA[nome], size=5, opacity=0.45),
            customdata=np.column_stack([t.loc[m, "datahora_local"].dt.strftime("%d/%m/%Y %H h"), evento,
                                        t.loc[m, COLUNA_BRUTA[variavel]]]),
            hovertemplate=f"%{{customdata[0]}}<br>{variavel}: %{{customdata[2]:.1f}} {UNIDADE[variavel]}<br>"
                          "SHAP: %{y:+.2f}<br>chuva forte depois: %{customdata[1]}<extra></extra>"))
    ev = t["alvo"] == 1
    fig.add_trace(go.Scattergl(x=x[ev], y=y[ev], mode="markers", name="hora com evento",
                               marker=dict(color="rgba(0,0,0,0)", size=8, line=dict(color="#191919", width=1)),
                               hoverinfo="skip"))
    fig.add_hline(y=0, line=dict(color=EIXO, width=1))
    if chuva:
        marcas = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
        fig.update_xaxes(type="log", title=f"{variavel} ({UNIDADE[variavel]}, escala log)", tickvals=marcas,
                         ticktext=["0"] + [decimal(m, 1).replace(",0", "") for m in marcas[1:]])
    else:
        fig.update_xaxes(title=f"{variavel} ({UNIDADE[variavel]})")
    fig.update_yaxes(title="SHAP (log-odds)")
    return estilo(fig, f"Efeito de {variavel} no escore · {NOME_ALGORITMO[algoritmo]}",
                  "Teste 2021, uma bolinha por hora. Acima de zero a variável aumenta a chance de alerta. "
                  "Contorno preto: horas seguidas de chuva forte.", 480)


def espalhar(x: np.ndarray, faixas: int = 80, largura: float = 0.4) -> np.ndarray:
    # Deslocamento vertical do beeswarm: dentro de cada faixa de SHAP os pontos se alternam
    # acima e abaixo da linha, então a altura do "enxame" mostra onde há mais horas
    if len(x) == 0:
        return x
    faixa = np.digitize(x, np.linspace(x.min(), x.max() + 1e-9, faixas))
    ordem = np.argsort(faixa, kind="stable")
    posicao = np.empty(len(x))
    _, inicio, contagem = np.unique(faixa[ordem], return_index=True, return_counts=True)
    for i, n in zip(inicio, contagem):
        j = np.arange(n)
        posicao[ordem[i:i + n]] = np.where(j % 2 == 0, 1, -1) * ((j + 1) // 2)
    maior = max(np.abs(posicao).max(), 1)
    return posicao / maior * largura


def cor_relativa(v: pd.Series) -> np.ndarray:
    # Valor da variável entre 0 (baixo) e 1 (alto), cortando os 5% de cada ponta como o pacote shap faz
    baixo, alto = v.quantile(0.05), v.quantile(0.95)
    if baixo == alto:
        baixo, alto = v.min(), v.max()
    return ((v.clip(baixo, alto) - baixo) / ((alto - baixo) or 1)).to_numpy()


def fig_shap_beeswarm(algoritmo: str = "logistica", recorte: str = "todas as horas") -> go.Figure:
    t = ler("shap_por_hora.parquet")
    t = t[t["divisao"] == "teste"]
    if recorte != "todas as horas":
        seca = t["precip_3h"] == 0
        t = t[seca if recorte.startswith("sem chuva") else ~seca]
    # De cima para baixo, da variável que mais mexe no escore para a que menos mexe
    media_abs = {v: t[f"shap_{algoritmo}__{v}"].abs().mean() for v in VARIAVEIS}
    ordem = sorted(VARIAVEIS, key=media_abs.get)
    data = t["datahora_local"].dt.strftime("%d/%m/%Y %H h").to_numpy()
    xs, ys, cores, hover = [], [], [], []
    for i, v in enumerate(ordem):
        s = t[f"shap_{algoritmo}__{v}"].to_numpy()
        bruto = t[COLUNA_BRUTA[v]]
        xs.append(s)
        ys.append(i + espalhar(s))
        cores.append(cor_relativa(bruto))
        casas = 0 if v in ("hora", "mês") else 1
        valor = [decimal(b, casas) for b in bruto]
        hover.append([f"{d}<br>{v}: {b} {UNIDADE[v]}<br>SHAP: {decimal(x)}" for d, b, x in zip(data, valor, s)])
    fig = go.Figure(go.Scattergl(
        x=np.concatenate(xs), y=np.concatenate(ys), mode="markers", showlegend=False,
        marker=dict(size=4, opacity=0.7, color=np.concatenate(cores), cmin=0, cmax=1,
                    colorscale=[[0, "#1757ac"], [0.5, "#b0b0b0"], [1, "#dc3c3d"]],
                    colorbar=dict(title="valor da<br>variável", thickness=12, tickvals=[0, 1],
                                  ticktext=["baixo", "alto"], len=0.6)),
        text=np.concatenate(hover), hovertemplate="%{text}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=EIXO, width=1))
    fig.update_yaxes(tickvals=list(range(len(ordem))), ticktext=ordem, range=[-0.7, len(ordem) - 0.3],
                     showgrid=False, zeroline=False)
    fig.update_xaxes(title="SHAP (log-odds): à direita aumenta a chance de alerta, à esquerda diminui")
    return estilo(fig, f"Beeswarm do SHAP · {NOME_ALGORITMO[algoritmo]} · {recorte}",
                  "Teste 2021, " + f"{len(t):,} horas".replace(",", ".") + ", um ponto por hora em cada variável. "
                  + "Variáveis em ordem de SHAP absoluto médio. Cor: valor medido naquela hora, do mais baixo (azul) ao "
                  "mais alto (vermelho). Hora e mês são cíclicos: para eles a cor só indica a posição no relógio e no "
                  "calendário.", 680)


def fig_shap_episodio(tipo: str = "perdido", algoritmo: str = "logistica") -> go.Figure:
    t = ler("shap_episodios_tempo.csv")
    t = t[(t["tipo"] == tipo) & (t["algoritmo"] == algoritmo)].copy()
    t["datahora_local"] = pd.to_datetime(t["datahora_local"])
    grupos = [c for c in t if c.startswith("shap_")]
    principais = [f"shap_{g}" for g in COR_GRUPO if g != "outros"]
    t["shap_outros"] = t[[c for c in grupos if c not in principais]].sum(axis=1)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.45, 0.55], vertical_spacing=0.1,
                        subplot_titles=["probabilidade calibrada e limiar de alerta",
                                        "contribuição de cada grupo ao escore (log-odds)"])
    fig.add_trace(go.Scatter(x=t["datahora_local"], y=t["prob"] * 100, mode="lines+markers", name="probabilidade",
                             line=dict(color="#191919", width=2), marker=dict(size=8), showlegend=False,
                             customdata=np.column_stack([t["precip_mm"], t["chuva_prox_3h"]]),
                             hovertemplate="%{x|%d/%m %H h}<br>probabilidade: %{y:.1f}%<br>chuva na hora: "
                                           "%{customdata[0]:.1f} mm<br>chuva nas 3 h seguintes: "
                                           "%{customdata[1]:.1f} mm<extra></extra>"), 1, 1)
    limiar = t["limiar"].iloc[0] * 100
    fig.add_hline(y=limiar, line=dict(color=TEXTO_2, width=1.5, dash="dash"), row=1, col=1)
    for g, cor in COR_GRUPO.items():
        fig.add_trace(go.Scatter(x=t["datahora_local"], y=t[f"shap_{g}"], mode="lines", name=g,
                                 line=dict(color=cor, width=2),
                                 hovertemplate=f"{g}: %{{y:+.2f}}<extra></extra>"), 2, 1)
    fig.add_hline(y=0, line=dict(color=EIXO, width=1), row=2, col=1)
    for x in t.loc[t["alvo"] == 1, "datahora_local"]:
        fig.add_vrect(x0=x - pd.Timedelta(minutes=30), x1=x + pd.Timedelta(minutes=30), row="all", col=1,
                      fillcolor="#f2a600", opacity=0.25, line_width=0, layer="below")
    fig.update_yaxes(title="%", rangemode="tozero", row=1, col=1)
    fig.update_xaxes(tickformat="%d/%m %H h")
    fig.update_layout(hovermode="x unified")
    ep = t.iloc[0]
    inicio = pd.Timestamp(ep["inicio_episodio"])
    horas = int(t["alvo"].sum())
    return estilo(fig, f"Episódio {tipo} de {inicio:%d/%m/%Y} · {NOME_ALGORITMO[algoritmo]}",
                  f"Faixas amarelas: as {horas} horas seguidas de ≥ 10 mm em 3 h (início às {inicio:%H h}). "
                  f"Linha tracejada: limiar de alerta ({decimal(limiar, 1)}%).", 620, paineis=True)


def fig_shap_cascata(tipo: str = "perdido", algoritmo: str = "logistica") -> go.Figure:
    t = ler("shap_episodios_cascata.csv")
    t = t[(t["tipo"] == tipo) & (t["algoritmo"] == algoritmo)].copy()
    t = t.reindex(t["shap"].abs().sort_values(ascending=False).index)
    # As oito variáveis de maior efeito e o resto somado
    topo, resto = t.iloc[:8], t.iloc[8:]
    r = t.iloc[0]
    rotulos = ["referência (hora média)"] + [
        f"{v} = {decimal(x, 1)} {UNIDADE[v]}" if v not in ("hora", "mês") else f"{v} = {int(x)}"
        for v, x in zip(topo["variavel"], topo["valor"])] + ["outras variáveis", "escore da hora"]
    valores = [r["base"]] + list(topo["shap"]) + [resto["shap"].sum(), r["escore"]]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=rotulos, x=valores, measure=["absolute"] + ["relative"] * (len(topo) + 1) + ["total"],
        increasing=dict(marker=dict(color="#f47230")), decreasing=dict(marker=dict(color="#257de0")),
        totals=dict(marker=dict(color="#191919")), connector=dict(line=dict(color=EIXO, width=1)),
        hovertemplate="%{y}<br>%{x:+.2f} log-odds<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="escore do modelo (log-odds, antes da calibração)")
    momento = pd.Timestamp(r["datahora_local"])
    hora = "primeiro alerta" if tipo == "detectado" else "hora de maior probabilidade"
    return estilo(fig, f"Por que o modelo deu {decimal(r['prob'] * 100, 1)}% às {momento:%H h de %d/%m/%Y} "
                       f"· {NOME_ALGORITMO[algoritmo]}",
                  f"Episódio {tipo}, {hora}. Limiar de alerta: {decimal(r['limiar'] * 100, 1)}%. "
                  "Laranja aumenta a chance de chuva forte; azul diminui.", 520)


FIGURAS = {
    "shap_grupos": fig_shap_grupos,
    "shap_separacao_secas": fig_shap_separacao,
    "shap_separacao_todas": lambda: fig_shap_separacao("todas as horas"),
    "shap_variaveis": fig_shap_variaveis,
    "shap_beeswarm_logistica": fig_shap_beeswarm,
    "shap_beeswarm_xgboost": lambda: fig_shap_beeswarm("xgboost"),
    "shap_regime": fig_shap_regime,
    "shap_umidade_deriva": fig_shap_umidade,
    "shap_dependencia_chuva3h": fig_shap_dependencia,
    "shap_dependencia_orvalho": lambda: fig_shap_dependencia("ponto de orvalho", "logistica"),
    "shap_episodio_perdido": fig_shap_episodio,
    "shap_episodio_detectado": lambda: fig_shap_episodio("detectado", "xgboost"),
    "shap_cascata_perdido": fig_shap_cascata,
    "shap_cascata_detectado": lambda: fig_shap_cascata("detectado", "xgboost"),
}


def main():
    pasta = REPORTS_DIR / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, funcao in FIGURAS.items():
        funcao().write_html(pasta / f"{nome}.html", include_plotlyjs="cdn")
        print(f"reports/figuras/{nome}.html")


if __name__ == "__main__":
    main()
