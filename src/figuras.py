"""Figuras Plotly da análise exploratória, montadas a partir dos artefatos.

As funções devolvem figuras prontas para o dashboard. Rodando o módulo,
todas são salvas em HTML em reports/figuras/.

Uso: python -m src.figuras   (depois de src.eda)
"""
import json
import textwrap
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import ARTEFATOS_DIR, REPORTS_DIR

# Cores fixas por regime: seco = laranja, normal = verde-água, úmido = azul
COR_REGIME = {0: "#f47230", 1: "#00b894", 2: "#257de0"}
NOME_REGIME = {0: "0 · mais seco", 1: "1 · próximo do normal", 2: "2 · mais úmido"}
EIXO_REGIME = {0: "0<br>mais seco", 1: "1<br>próximo do normal", 2: "2<br>mais úmido"}
TEXTO, TEXTO_2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CINZA, DESTAQUE = "#9c9c9c", "#1757ac"
DIVERGENTE = [[0, "#1757ac"], [0.5, "#efefef"], [1, "#dc3c3d"]]
SEQUENCIAL = [[0, "#f4f8fd"], [1, "#0e3d7e"]]

NOMES_VARIAVEIS = {
    "pressao_anom": "pressão", "pressao_tend_3h": "tendência da pressão (3 h)",
    "temp_c": "temperatura", "orvalho_c": "ponto de orvalho", "deficit_orvalho": "déficit de orvalho",
    "umid_pct": "umidade", "umid_tend_3h": "tendência da umidade (3 h)",
}
NOME_DIVISAO = {"treino": "treino (2018-19)", "validacao": "validação (2020)", "teste": "teste (2021)"}
ORDEM_DIVISAO = ["treino", "validacao", "teste"]


@lru_cache(maxsize=None)
def _ler(nome: str) -> pd.DataFrame:
    caminho = ARTEFATOS_DIR / nome
    return pd.read_parquet(caminho) if caminho.suffix == ".parquet" else pd.read_csv(caminho)


def ler(nome: str) -> pd.DataFrame:
    # Cada arquivo é lido uma vez só; a cópia evita que uma figura altere a tabela da outra
    return _ler(nome).copy()


def decimal(valor: float, casas: int = 2) -> str:
    # Número com vírgula decimal, para os textos
    return f"{valor:.{casas}f}".replace(".", ",")


def ler_json(nome: str) -> dict:
    return json.loads((ARTEFATOS_DIR / nome).read_text(encoding="utf-8"))


def quebrar(texto: str, largura: int) -> list[str]:
    # Quebra o texto em linhas, porque o Plotly não faz isso no título
    return textwrap.wrap(texto, largura) or [""]


def estilo(fig: go.Figure, titulo: str, subtitulo: str = "", altura: int = 460,
           paineis: bool = False) -> go.Figure:
    # De cima para baixo: título, subtítulo, legenda e títulos dos painéis. Cada faixa tem a altura
    # contada em pixels, para que uma não invada a outra.
    linhas_titulo = quebrar(titulo, 90)
    linhas_sub = quebrar(subtitulo, 140) if subtitulo else []
    texto = "<b>" + "<br>".join(linhas_titulo) + "</b>"
    if linhas_sub:
        texto += "<br>" + "<br>".join(f"<span style='font-size:13px;color:{TEXTO_2}'>{l}</span>"
                                      for l in linhas_sub)
    topo = 12 + 22 * len(linhas_titulo) + 18 * len(linhas_sub) + 8
    tem_legenda = fig.layout.showlegend is not False and sum(
        1 for t in fig.data if getattr(t, "showlegend", None) is not False and t.name) >= 2
    margem_topo = topo + (28 if tem_legenda else 0) + (34 if paineis else 14)
    # Linhas a mais no título ou no subtítulo aumentam a figura, para o gráfico não encolher
    altura += 22 * (len(linhas_titulo) - 1) + 18 * max(len(linhas_sub) - 1, 0)
    fig.update_layout(
        title=dict(text=texto, x=0, xanchor="left", y=1 - 14 / altura, yref="container", yanchor="top",
                   pad=dict(l=2), font=dict(size=17, color=TEXTO)),
        template="plotly_white", height=altura,
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", size=13, color=TEXTO),
        margin=dict(l=60, r=30, t=margem_topo, b=50),
        legend=dict(orientation="h", yref="container", y=1 - topo / altura, yanchor="top", x=0,
                    title_text="", font=dict(color=TEXTO_2)),
        hoverlabel=dict(bgcolor="white", font_size=13), bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRADE, linecolor=EIXO, tickfont=dict(color=TEXTO_2), title_font=dict(color=TEXTO_2))
    fig.update_yaxes(gridcolor=GRADE, linecolor=EIXO, tickfont=dict(color=TEXTO_2), title_font=dict(color=TEXTO_2),
                     zerolinecolor=EIXO)
    return fig


def barras_ic(x, y, inf, sup, nome, cor, texto_hover, **kw) -> go.Bar:
    # Barra com intervalo de 95%; valores em porcentagem
    return go.Bar(x=x, y=y * 100, name=nome, marker=dict(color=cor, cornerradius=4),
                  error_y=dict(type="data", symmetric=False, array=(sup - y) * 100,
                               arrayminus=(y - inf) * 100, color=TEXTO_2, thickness=1.2, width=4),
                  customdata=texto_hover, hovertemplate="%{customdata}<extra></extra>", **kw)


def hover_taxa(d: pd.DataFrame) -> list[str]:
    return [f"{t:.2%} (IC 95%: {a:.2%} a {b:.2%})<br>{h:,} horas · {e} episódios".replace(",", ".")
            for t, a, b, h, e in zip(d["taxa"], d["ic_inf"], d["ic_sup"], d["horas"], d["episodios"])]


# Regimes

def fig_perfil_regimes() -> go.Figure:
    p = ler("eda_regimes_perfil.csv").set_index("regime")
    pontos = ler("recife_regimes.parquet")
    pontos = pontos[pontos["divisao"] == "treino"]
    variaveis = list(NOMES_VARIAVEIS)
    desvios = p[[f"{v}_desvio" for v in variaveis]]
    # Cor em unidades de desvio-padrão, para comparar variáveis de escalas diferentes
    escala = pontos[[f"{v}_desvio" for v in variaveis]].std()
    z = (desvios / escala).T.values
    texto = [[f"{v:+.1f}" for v in linha] for linha in desvios.T.values]
    fig = go.Figure(go.Heatmap(
        z=z, x=[NOME_REGIME[r] for r in desvios.index], y=[NOMES_VARIAVEIS[v] for v in variaveis],
        text=texto, texttemplate="%{text}", colorscale=DIVERGENTE, zmid=0, zmin=-1.6, zmax=1.6,
        colorbar=dict(title="desvios-<br>padrão", thickness=12),
        hovertemplate="%{y}<br>%{x}<br>desvio médio: %{text} (%{z:.2f} DP)<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    horas = " · ".join(f"regime {r}: {p.loc[r, 'pct_horas']:.0%} das horas" for r in p.index)
    return estilo(fig, "Perfil dos regimes: desvio médio em relação ao normal da hora e do mês",
                  f"Treino 2018-19. Números nas unidades de cada variável (°C, hPa, pontos de %). {horas}.")


def fig_taxa_chuva_recente() -> go.Figure:
    d = ler("eda_regimes_taxa_chuva_recente.csv")
    fig = make_subplots(1, 3, shared_yaxes=True, subplot_titles=[NOME_DIVISAO[x] for x in ORDEM_DIVISAO],
                        horizontal_spacing=0.04)
    cores = {"sem chuva nas 3 h anteriores": CINZA, "com chuva nas 3 h anteriores": DESTAQUE}
    for i, div in enumerate(ORDEM_DIVISAO, start=1):
        for cond, cor in cores.items():
            g = d[(d["divisao"] == div) & (d["chovia_3h"] == cond)].sort_values("regime")
            fig.add_trace(barras_ic([EIXO_REGIME[r] for r in g["regime"]], g["taxa"], g["ic_inf"], g["ic_sup"],
                                    cond, cor, hover_taxa(g), showlegend=i == 1, legendgroup=cond), 1, i)
    fig.update_yaxes(title_text="horas com chuva forte a seguir (%)", col=1)
    fig.update_xaxes(tickangle=0)
    return estilo(fig, "Chance de chuva forte nas próximas 3 h por regime",
                  "Separando as horas em que já chovia. Barras: intervalo de 95% por bootstrap de dias.", 500,
                  paineis=True)


def fig_taxa_epoca_periodo() -> go.Figure:
    ep, pe = ler("eda_regimes_taxa_epoca.csv"), ler("eda_regimes_taxa_periodo.csv")
    fig = make_subplots(1, 2, shared_yaxes=True, column_widths=[0.4, 0.6], horizontal_spacing=0.05,
                        subplot_titles=["por época", "por período do dia"])
    ordem_periodo = ["madrugada", "manhã", "tarde", "noite"]
    for r, cor in COR_REGIME.items():
        g = ep[ep["regime"] == r].sort_values("epoca")
        fig.add_trace(barras_ic(g["epoca"], g["taxa"], g["ic_inf"], g["ic_sup"], NOME_REGIME[r], cor,
                                hover_taxa(g), legendgroup=str(r)), 1, 1)
        g = pe[pe["regime"] == r].set_index("periodo_dia").loc[ordem_periodo].reset_index()
        fig.add_trace(barras_ic(g["periodo_dia"], g["taxa"], g["ic_inf"], g["ic_sup"], NOME_REGIME[r], cor,
                                hover_taxa(g), legendgroup=str(r), showlegend=False), 1, 2)
    fig.update_yaxes(title_text="horas com chuva forte a seguir (%)", col=1)
    return estilo(fig, "Chance de chuva forte por regime, época e período do dia",
                  "Treino 2018-19, com intervalo de 95%. Os grupos do regime 0 têm de 0 a 3 episódios.", 480,
                  paineis=True)


def fig_regimes_mes_hora() -> go.Figure:
    mes, hora = ler("eda_regimes_por_mes.csv"), ler("eda_regimes_por_hora.csv")
    fig = make_subplots(1, 2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=["por mês", "por hora local"])
    for r, cor in COR_REGIME.items():
        col = f"regime_{r}"
        for i, (d, x) in enumerate([(mes, "mes"), (hora, "hora_local")], start=1):
            fig.add_trace(go.Bar(x=d[x], y=d[col] * 100, name=NOME_REGIME[r], legendgroup=str(r),
                                 showlegend=i == 1, marker=dict(color=cor, line=dict(color="white", width=1)),
                                 hovertemplate=f"{NOME_REGIME[r]}<br>{x.replace('_local', '')} %{{x}}: "
                                               "%{y:.1f}% das horas<extra></extra>"), 1, i)
    fig.update_layout(barmode="stack", bargap=0.08)
    fig.update_yaxes(title_text="% das horas", range=[0, 100], col=1)
    fig.update_xaxes(dtick=1, col=1)
    fig.update_xaxes(dtick=3, col=2)
    return estilo(fig, "Os regimes aparecem o ano todo e a qualquer hora",
                  "Treino 2018-19. Como os regimes são desvios do normal de cada hora e mês, "
                  "a época e o horário quase não os determinam.", paineis=True)


def fig_transicoes() -> go.Figure:
    t = ler("eda_regimes_transicoes.csv").pivot(index="de", columns="para", values="prob")
    dur = ler("eda_regimes_duracao.csv").set_index("regime")
    rotulo_y = [f"{NOME_REGIME[r]} (dura {dur.loc[r, 'media_h']:.0f} h em média)" for r in t.index]
    fig = go.Figure(go.Heatmap(
        z=t.values * 100, x=[NOME_REGIME[int(c)] for c in t.columns], y=rotulo_y,
        text=[[f"{v:.0%}" for v in linha] for linha in t.values], texttemplate="%{text}",
        colorscale=SEQUENCIAL, zmin=0, zmax=100, showscale=False,
        hovertemplate="de %{y}<br>para %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="regime nesta hora")
    fig.update_xaxes(title_text="regime na hora seguinte", side="bottom")
    return estilo(fig, "Persistência: de um regime para outro na hora seguinte",
                  "Todas as horas consecutivas. Os regimes duram poucas horas: são estados do tempo, "
                  "não padrões de vários dias.", 440)


# Redução de dimensionalidade e clusterização

def fig_pca_cargas() -> go.Figure:
    cargas = ler("pca_cargas.csv").set_index("variavel")
    var = ler("pca_variancia.csv").set_index("componente")["variancia"]
    colunas = [f"{c} ({var[c]:.0%} da variância)" for c in cargas.columns]
    fig = go.Figure(go.Heatmap(
        z=cargas.values, x=colunas, y=[NOMES_VARIAVEIS[v] for v in cargas.index],
        text=[[f"{v:+.2f}" for v in linha] for linha in cargas.values], texttemplate="%{text}",
        colorscale=DIVERGENTE, zmid=0, zmin=-0.8, zmax=0.8, colorbar=dict(title="carga", thickness=12),
        hovertemplate="%{y}<br>carga: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    total = var.iloc[:cargas.shape[1]].sum()
    return estilo(fig, "Cargas das componentes principais",
                  f"{cargas.shape[1]} componentes explicam {total:.0%} da variância dos desvios. PC1 separa "
                  "o ar seco e quente do úmido e frio.", 440)


def fig_escolha_k() -> go.Figure:
    d = ler("clusters_escolha_k.csv")
    k = ler_json("clusters_resumo.json")["k"]
    criterios = [("kmeans_silhueta", "silhueta (maior é melhor)"),
                 ("kmeans_davies_bouldin", "Davies-Bouldin (menor é melhor)"),
                 ("kmeans_estabilidade", "estabilidade, ARI (maior é melhor)")]
    fig = make_subplots(1, 3, subplot_titles=[t for _, t in criterios], horizontal_spacing=0.08)
    for i, (col, titulo) in enumerate(criterios, start=1):
        fig.add_trace(go.Scatter(x=d["k"], y=d[col], mode="lines+markers", line=dict(color=CINZA, width=2),
                                 marker=dict(size=8, color=[DESTAQUE if x == k else CINZA for x in d["k"]]),
                                 showlegend=False, hovertemplate="k = %{x}: %{y:.3f}<extra></extra>"), 1, i)
    fig.update_xaxes(title_text="k", dtick=1)
    return estilo(fig, f"Escolha do número de regimes: k = {k}",
                  "Posição média nos três critérios do K-Means, no treino. As diferenças entre k = 2, 3 e 4 "
                  "são pequenas: a estrutura de grupos é fraca.", 420, paineis=True)


def fig_kmeans_vs_gmm() -> go.Figure:
    t = ler("clusters_kmeans_vs_gmm.csv").set_index("cluster_kmeans")
    resumo = ler_json("clusters_resumo.json")
    prop = t.div(t.sum(axis=1), axis=0)
    fig = go.Figure(go.Heatmap(
        z=prop.values * 100, x=[NOME_REGIME[int(c)] for c in t.columns], y=[NOME_REGIME[r] for r in t.index],
        text=[[f"{p:.0%}<br>({n:,} h)".replace(",", ".") for p, n in zip(lp, ln)]
              for lp, ln in zip(prop.values, t.values)],
        texttemplate="%{text}", colorscale=SEQUENCIAL, zmin=0, zmax=100, showscale=False,
        hovertemplate="K-Means %{y}<br>GMM %{x}<br>%{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="K-Means")
    fig.update_xaxes(title_text="GMM", side="bottom")
    return estilo(fig, "K-Means e GMM encontram quase os mesmos regimes",
                  f"Treino. Concordância de {resumo['concordancia_treino']:.0%}, ARI {decimal(resumo['ari_treino'])}, "
                  f"NMI {decimal(resumo['nmi_treino'])}. A maior troca é na fronteira entre o normal e o úmido.", 440)


NOME_MODELO_CLUSTER = {"kmeans": "K-Means", "gmm": "GMM"}
# Cores dos grupos quando k não é 3: começam pelas dos regimes e seguem numa ordem fixa
CORES_GRUPOS = [COR_REGIME[0], COR_REGIME[1], COR_REGIME[2], "#f2a600", "#ee7fac", "#7a5cd6", "#8c6d3f", "#2fa8b8"]


def cotovelo(k: pd.Series, valor: pd.Series) -> int:
    # Ponto mais distante da reta entre o primeiro e o último k, com os dois eixos entre 0 e 1
    x = (k - k.min()) / (k.max() - k.min())
    y = (valor - valor.min()) / (valor.max() - valor.min())
    distancia = (1 - x) - y if y.iloc[0] > y.iloc[-1] else x - y
    return int(k[distancia.abs().idxmax()])


def fig_cotovelo() -> go.Figure:
    d = ler("clusters_cotovelo.csv")
    resumo = ler_json("clusters_resumo.json")
    k = resumo["k"]
    curvas = [("kmeans_inercia", "K-Means: inércia (soma das distâncias² ao centro)"),
              ("gmm_bic", f"GMM ({resumo['gmm_covariancia']}): BIC")]
    fig = make_subplots(1, 2, subplot_titles=[t for _, t in curvas], horizontal_spacing=0.1)
    joelhos = {}
    for i, (col, _) in enumerate(curvas, start=1):
        joelho = joelhos[col] = cotovelo(d["k"], d[col])
        fig.add_trace(go.Scatter(
            x=d["k"], y=d[col], mode="lines+markers", line=dict(color=CINZA, width=2), showlegend=False,
            marker=dict(size=9, color=[DESTAQUE if x == k else CINZA for x in d["k"]],
                        line=dict(color="white", width=2)),
            hovertemplate="k = %{x}: %{y:,.0f}<extra></extra>"), 1, i)
        y = d.loc[d["k"] == joelho, col].iloc[0]
        fig.add_annotation(x=joelho, y=y, text=f"cotovelo: k = {joelho}", showarrow=True, arrowhead=0,
                           ax=40, ay=-40, font=dict(color=TEXTO_2, size=12), arrowcolor=EIXO, row=1, col=i)
    fig.update_xaxes(title_text="k (número de grupos)", dtick=1)
    fig.update_yaxes(title_text="inércia", col=1)
    fig.update_yaxes(title_text="BIC (menor é melhor)", col=2)
    return estilo(fig, "Curva do cotovelo: inércia do K-Means e BIC do GMM",
                  f"Treino 2018-19, no espaço do PCA. Ponto azul: k = {k}, o escolhido. A inércia sempre cai com mais "
                  f"grupos e não tem uma dobra nítida (o cotovelo calculado fica em k = {joelhos['kmeans_inercia']}); "
                  f"o BIC quase para de cair a partir de k = {joelhos['gmm_bic']}.", 440, paineis=True)


def fig_silhueta(modelo: str = "kmeans", k: int | str | None = None) -> go.Figure:
    k = int(k) if k else ler_json("clusters_resumo.json")["k"]
    d = ler("clusters_silhueta_amostras.parquet")
    d = d[(d["modelo"] == modelo) & (d["k"] == k)]
    media = d["silhueta"].mean()
    fig = go.Figure()
    base, espaco = 0, max(len(d) // 60, 10)
    # Um "faca" por grupo: as horas em ordem de silhueta, do maior para o menor
    for g in sorted(d["grupo"].unique(), reverse=True):
        v = np.sort(d.loc[d["grupo"] == g, "silhueta"].to_numpy())
        nome = NOME_REGIME[g] if k == 3 else f"grupo {g}"
        cor = COR_REGIME[g] if k == 3 else CORES_GRUPOS[g]
        resumo = (f"{nome}<br>{len(v):,} horas da amostra<br>silhueta média {v.mean():.2f}<br>"
                  f"{(v < 0).mean():.0%} com silhueta negativa").replace(",", ".")
        y = np.arange(base, base + len(v))
        fig.add_trace(go.Scatter(x=v, y=y, mode="lines", fill="tozerox", name=nome, line=dict(color=cor, width=0.5),
                                 fillcolor=cor, opacity=0.85, text=[resumo] * len(v),
                                 hovertemplate="%{text}<extra></extra>"))
        fig.add_annotation(x=-0.02, y=base + len(v) / 2, text=str(g), showarrow=False, xanchor="right",
                           font=dict(color=TEXTO_2, size=12))
        base += len(v) + espaco
    fig.add_vline(x=0, line=dict(color=EIXO, width=1))
    fig.add_vline(x=media, line=dict(color=TEXTO, width=1.5, dash="dash"),
                  annotation_text=f"média {decimal(media)}", annotation_position="top right",
                  annotation_font=dict(color=TEXTO_2, size=12))
    fig.update_yaxes(showticklabels=False, showgrid=False, title_text="horas da amostra, por grupo")
    fig.update_xaxes(title_text="silhueta (−1 a 1)", range=[min(-0.25, d["silhueta"].min() - 0.02), 0.8])
    negativas = (d["silhueta"] < 0).mean()
    ordem = "Grupos numerados do mais seco (0) para o mais úmido. " if k != 3 else ""
    return estilo(fig, f"Silhueta de cada hora · {NOME_MODELO_CLUSTER[modelo]} com k = {k}",
                  f"Amostra de {len(d):,} horas do treino. ".replace(",", ".") + ordem
                  + f"Perto de 1, a hora está bem dentro do seu grupo; perto de 0, na fronteira; abaixo de 0, mais "
                  f"perto de outro grupo ({negativas:.0%} das horas).", 520)


# Outliers

METODOS_OUTLIER = {
    "outlier": "consenso (2 de 3 métodos)",
    "mahalanobis_fora": "Mahalanobis",
    "gmm_fora": "GMM (baixa verossimilhança)",
    "isolation_forest_fora": "Isolation Forest",
}
CORES_PCA = {
    "cluster_kmeans": "regime do K-Means",
    "cluster_gmm": "regime do GMM",
    "gmm_confianca": "confiança do GMM",
}


def fig_pca(divisoes: list[str] | None = None, cor: str = "cluster_kmeans", outliers: bool = True) -> go.Figure:
    pontos = ler("recife_regimes.parquet")
    pontos["outlier"] = ler("eda_outliers_scores.parquet")["outlier"].values
    if divisoes:
        pontos = pontos[pontos["divisao"].isin(divisoes)]
    fig = go.Figure()
    if cor == "gmm_confianca":
        fig.add_trace(go.Scattergl(
            x=pontos["PC1"], y=pontos["PC2"], mode="markers", name="horas", showlegend=False,
            marker=dict(color=pontos["gmm_confianca"], colorscale=SEQUENCIAL, cmin=0.3, cmax=1, size=4,
                        opacity=0.6, colorbar=dict(title="confiança", thickness=12)),
            hovertemplate="confiança do GMM: %{marker.color:.2f}<extra></extra>"))
    else:
        for r, c in COR_REGIME.items():
            g = pontos[pontos[cor] == r]
            fig.add_trace(go.Scattergl(x=g["PC1"], y=g["PC2"], mode="markers", name=NOME_REGIME[r],
                                       marker=dict(color=c, size=4, opacity=0.35), hoverinfo="skip"))
    if outliers:
        o = pontos[pontos["outlier"]]
        fig.add_trace(go.Scattergl(
            x=o["PC1"], y=o["PC2"], mode="markers", name=f"outlier ({len(o)} horas)",
            marker=dict(color="rgba(0,0,0,0)", size=8, line=dict(color=TEXTO, width=1.2)),
            customdata=np.stack([o["datahora_local"].dt.strftime("%d/%m/%Y %Hh"), o["umid_pct"], o["temp_c"],
                                 o["precip_3h"], o["divisao"].astype(str)], axis=1),
            hovertemplate="%{customdata[0]} (%{customdata[4]})<br>umidade %{customdata[1]:.0f}% · "
                          "temp. %{customdata[2]:.1f} °C<br>chuva nas 3 h anteriores: %{customdata[3]} mm"
                          "<extra></extra>"))
    fig.update_xaxes(title_text="PC1 (← mais úmido e frio · mais seco e quente →)")
    fig.update_yaxes(title_text="PC2", scaleanchor="x", scaleratio=1)
    quais = ", ".join(NOME_DIVISAO[d] for d in ORDEM_DIVISAO if d in (divisoes or ORDEM_DIVISAO))
    return estilo(fig, f"Horas no plano das duas primeiras componentes ({CORES_PCA[cor]})",
                  f"{quais}. Outlier = apontado por pelo menos 2 de 3 métodos (Mahalanobis, GMM, "
                  "Isolation Forest), com limite no 1% mais extremo do treino.", 560)


def fig_outliers_univariados() -> go.Figure:
    d = ler("eda_outliers_univariados.csv")
    fig = go.Figure()
    for escala, cor, nome in [("bruto", CINZA, "valor medido"),
                              ("desvio", DESTAQUE, "desvio do normal da hora e do mês")]:
        g = d[d["escala"] == escala]
        fig.add_trace(go.Bar(
            y=[NOMES_VARIAVEIS[v] for v in g["variavel"]], x=g["pct_treino"] * 100, name=nome, orientation="h",
            marker=dict(color=cor, cornerradius=4),
            customdata=np.stack([g["pct_validacao"] * 100, g["pct_teste"] * 100], axis=1),
            hovertemplate="%{y}<br>treino %{x:.2f}% · validação %{customdata[0]:.2f}% · "
                          "teste %{customdata[1]:.2f}%<extra>" + nome + "</extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="% das horas do treino além de 3 IQR")
    return estilo(fig, "Outliers de uma variável só: o ciclo do dia esconde o que é incomum",
                  "No valor medido quase nada passa do limite. No desvio aparecem as horas de chuva "
                  "(umidade alta, temperatura baixa).", 440)


def fig_outliers_por_mes(metodo: str = "outlier") -> go.Figure:
    esc = ler("eda_outliers_scores.parquet")
    resumo = ler_json("eda_deriva_resumo.json")
    d = esc.groupby(esc["datahora_local"].dt.to_period("M"))[metodo].mean().reset_index()
    d["data"] = d["datahora_local"].dt.to_timestamp()
    fig = go.Figure(go.Scatter(x=d["data"], y=d[metodo] * 100, mode="lines+markers",
                               name=METODOS_OUTLIER[metodo], line=dict(color=DESTAQUE, width=2),
                               marker=dict(size=6), hovertemplate="%{x|%m/%Y}: %{y:.1f}% das horas<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=CINZA, dash="dot", width=1))
    inicio = pd.Timestamp(resumo["inicio_deriva"])
    fig.add_vline(x=inicio, line=dict(color=TEXTO_2, dash="dash", width=1))
    fig.add_annotation(x=inicio, y=0.8, yref="paper", text=f"deriva da umidade<br>({inicio:%d/%m/%Y})",
                       showarrow=False, xanchor="right", font=dict(color=TEXTO_2, size=12))
    for ini, fim, nome in [("2018-01-01", "2019-12-31", "treino"), ("2020-01-01", "2020-12-31", "validação"),
                           ("2021-01-01", "2021-11-30", "teste")]:
        fig.add_vrect(x0=ini, x1=fim, fillcolor="#f4f4f4" if nome == "validação" else "white", line_width=0,
                      layer="below", annotation_text=nome, annotation_position="top left",
                      annotation_font_color=TEXTO_2)
    fig.update_yaxes(title_text="% das horas do mês", rangemode="tozero")
    return estilo(fig, f"Outliers por mês: {METODOS_OUTLIER[metodo]}",
                  "A linha pontilhada marca o 1% esperado pelo limite do treino. O teste tem cerca do triplo "
                  "disso, e o aumento começa junto com a deriva do sensor de umidade.", 420)


def fig_umidade_diaria() -> go.Figure:
    d = ler("eda_umidade_diaria.csv")
    resumo = ler_json("eda_deriva_resumo.json")
    d["data"] = pd.to_datetime(d["data"])
    teto, inicio = resumo["teto_umidade_2018_2020"], pd.Timestamp(resumo["inicio_deriva"])
    fig = make_subplots(2, 1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=["máximo diário da umidade",
                                        "umidade média nas horas sem chuva (média móvel de 30 dias)"])
    fig.add_trace(go.Scatter(x=d["data"], y=d["umid_max"], mode="lines", name="máximo do dia",
                             line=dict(color=DESTAQUE, width=1), showlegend=False,
                             hovertemplate="%{x|%d/%m/%Y}: %{y:.0f}%<extra></extra>"), 1, 1)
    fig.add_hline(y=teto, line=dict(color="#dc3c3d", dash="dot", width=1), row=1, col=1)
    seca = d.set_index("data")["umid_media_sem_chuva"].rolling(30, min_periods=15).mean()
    fig.add_trace(go.Scatter(x=seca.index, y=seca, mode="lines", line=dict(color=DESTAQUE, width=2),
                             showlegend=False, hovertemplate="%{x|%d/%m/%Y}: %{y:.1f}%<extra></extra>"), 2, 1)
    for linha in (1, 2):
        fig.add_vline(x=inicio, line=dict(color=TEXTO_2, dash="dash", width=1), row=linha, col=1)
    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    return estilo(fig, "Deriva do sensor de umidade do Recife em 2021",
                  f"A partir de {inicio:%d/%m/%Y} o sensor passa do teto que nunca tinha passado em três anos, "
                  f"inclusive em dias secos. A linha vermelha pontilhada marca o maior valor de 2018-2020 "
                  f"({teto:.0f}%).", 560)


def fig_umidade_por_hora() -> go.Figure:
    d = ler("eda_umidade_por_hora.csv")
    resumo = ler_json("eda_deriva_resumo.json")
    cores = {"2018-2020": CINZA, "2021 antes da deriva": "#84b9f3", "2021 após a deriva": DESTAQUE}
    fig = make_subplots(1, 2, horizontal_spacing=0.08,
                        subplot_titles=["umidade: percentil 99 por hora", "% de horas outlier por hora"])
    for grupo, cor in cores.items():
        g = d[d["grupo"] == grupo]
        fig.add_trace(go.Scatter(x=g["hora_local"], y=g["umid_p99"], mode="lines", name=grupo,
                                 line=dict(color=cor, width=2), legendgroup=grupo,
                                 hovertemplate=f"{grupo}<br>%{{x}}h: %{{y:.0f}}%<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=g["hora_local"], y=g["pct_outlier"] * 100, mode="lines", name=grupo,
                                 line=dict(color=cor, width=2), legendgroup=grupo, showlegend=False,
                                 hovertemplate=f"{grupo}<br>%{{x}}h: %{{y:.1f}}%<extra></extra>"), 1, 2)
    fig.add_hline(y=resumo["teto_umidade_2018_2020"], line=dict(color="#dc3c3d", dash="dot", width=1),
                  row=1, col=1)
    fig.update_xaxes(title_text="hora local", dtick=3)
    fig.update_yaxes(title_text="%", col=1)
    return estilo(fig, "Por que quase não há outlier de madrugada",
                  "À noite a umidade normal já encosta no teto do sensor, então não tem como ficar muito "
                  "acima do normal. De dia a chuva leva a umidade de ~65% a ~95%.", 480, paineis=True)


def fig_deriva_regimes() -> go.Figure:
    d = ler("eda_deriva_comparacao.csv")
    d["grupo"] = d["anos"] + "<br>" + d["janela"]
    d = d.sort_values(["janela", "anos"])
    fig = make_subplots(1, 2, horizontal_spacing=0.08,
                        subplot_titles=["regimes (% das horas)", "chuva forte a seguir (% das horas)"])
    for r, cor in COR_REGIME.items():
        fig.add_trace(go.Bar(x=d["grupo"], y=d[f"pct_regime_{r}"] * 100, name=NOME_REGIME[r],
                             marker=dict(color=cor, line=dict(color="white", width=1)),
                             hovertemplate=f"{NOME_REGIME[r]}: %{{y:.1f}}%<extra></extra>"), 1, 1)
    hover = [f"{t:.2%} (IC 95%: {a:.2%} a {b:.2%})<br>chuva média: {c:.1f} mm/dia"
             for t, a, b, c in zip(d["taxa_evento"], d["ic_inf"], d["ic_sup"], d["chuva_mm_dia"])]
    fig.add_trace(barras_ic(d["grupo"], d["taxa_evento"], d["ic_inf"], d["ic_sup"], "chuva forte",
                            [DESTAQUE if a != "2018-2020" else CINZA for a in d["anos"]], hover,
                            showlegend=False), 1, 2)
    fig.update_layout(barmode="stack", legend_traceorder="reversed")
    fig.update_xaxes(tickangle=0, tickfont_size=11)
    return estilo(fig, "Depois da deriva, o regime úmido mais que dobra sem a chuva forte aumentar",
                  "Mesma janela do calendário em 2018-2020 e em 2021. Barras de erro: intervalo de 95%.", 520,
                  paineis=True)


def fig_umidade_estacoes() -> go.Figure:
    d = ler("eda_umidade_estacoes.csv")
    resumo = ler_json("eda_deriva_resumo.json")
    fig = go.Figure()
    for (codigo, nome), g in d.groupby(["codigo", "estacao"]):
        recife = nome == "Recife"
        fig.add_trace(go.Scatter(
            x=g["mes"], y=g["umid_desvio"], mode="lines+markers", name=nome,
            line=dict(color=DESTAQUE if recife else "#c9c9c9", width=3 if recife else 1.5),
            marker=dict(size=7 if recife else 5), customdata=g["chuva_razao"],
            hovertemplate=f"{nome}<br>mês %{{x}}: %{{y:+.1f}} pontos<br>chuva = %{{customdata:.1f}}× o normal"
                          "<extra></extra>"))
        ultimo = g.iloc[-1]
        fig.add_annotation(x=ultimo["mes"], y=ultimo["umid_desvio"], text=nome, showarrow=False, xanchor="left",
                           xshift=6, font=dict(color=TEXTO if recife else TEXTO_2, size=12))
    inicio = pd.Timestamp(resumo["inicio_deriva"])
    fig.add_vline(x=inicio.month + inicio.day / 31, line=dict(color=TEXTO_2, dash="dash", width=1))
    fig.add_hline(y=0, line=dict(color=EIXO, width=1))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text=f"mês de {inicio.year}", dtick=1, range=[0.7, 12.9])
    fig.update_yaxes(title_text="pontos de umidade acima do normal")
    return estilo(fig, f"Umidade de {inicio.year} em relação ao normal, por estação",
                  "Normal = média do mesmo mês em 2018-2020. Só o Recife fica acima do normal todos os meses "
                  "depois da deriva. Meses com menos de 300 horas ficam de fora.", 480)


def fig_sensibilidade() -> go.Figure:
    d = ler("eda_sensibilidade_regimes.csv")
    fig = go.Figure()
    for crit, cor in [("ao acaso", CINZA), ("mais raras", DESTAQUE)]:
        g = d[d["criterio"] == crit]
        fig.add_trace(go.Scatter(
            x=g["fracao_removida"] * 100, y=g["ari"], mode="lines+markers", name=f"tirando as horas {crit}",
            line=dict(color=cor, width=2), marker=dict(size=8), customdata=g["pct_regime_2"] * 100,
            hovertemplate="%{x}% removido<br>ARI %{y:.2f}<br>regime 2 passa a %{customdata:.0f}% "
                          "do treino<extra></extra>"))
    fig.update_xaxes(title_text="% do treino removido antes de refazer o K-Means", ticksuffix="%")
    fig.update_yaxes(title_text="ARI com os regimes originais", range=[0, 1.05])
    return estilo(fig, "Quanto os regimes dependem das horas mais raras",
                  "Até 1% dá no mesmo. A partir de 2%, o centro do regime úmido se desloca e ele "
                  "engole parte do regime normal: o regime 2 é a cauda de um contínuo.", 440)


FIGURAS = {
    "pca_cargas": fig_pca_cargas,
    "clusters_escolha_k": fig_escolha_k,
    "clusters_kmeans_vs_gmm": fig_kmeans_vs_gmm,
    "clusters_cotovelo": fig_cotovelo,
    "clusters_silhueta": fig_silhueta,
    "regimes_perfil": fig_perfil_regimes,
    "regimes_taxa_chuva_recente": fig_taxa_chuva_recente,
    "regimes_taxa_epoca_periodo": fig_taxa_epoca_periodo,
    "regimes_mes_hora": fig_regimes_mes_hora,
    "regimes_transicoes": fig_transicoes,
    "outliers_pca": fig_pca,
    "outliers_univariados": fig_outliers_univariados,
    "outliers_por_mes": fig_outliers_por_mes,
    "outliers_umidade_por_hora": fig_umidade_por_hora,
    "deriva_umidade_diaria": fig_umidade_diaria,
    "deriva_umidade_estacoes": fig_umidade_estacoes,
    "deriva_regimes": fig_deriva_regimes,
    "regimes_sensibilidade": fig_sensibilidade,
}


def main():
    pasta = REPORTS_DIR / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, funcao in FIGURAS.items():
        funcao().write_html(pasta / f"{nome}.html", include_plotlyjs="cdn")
        print(f"reports/figuras/{nome}.html")


if __name__ == "__main__":
    main()
