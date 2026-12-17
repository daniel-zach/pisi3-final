"""Figuras Plotly da análise de Pernambuco, montadas a partir de artefatos/estado_*.

Uso: python -m src.figuras_estado   (depois de src.eda_estado; HTML em reports/figuras/)
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import ARTEFATOS_DIR, REPORTS_DIR
from src.figuras import (CINZA, DESTAQUE, DIVERGENTE, EIXO, GRADE, NOMES_VARIAVEIS, SEQUENCIAL, TEXTO, TEXTO_2,
                         decimal, estilo, ler)

# Cores das regiões (diferentes das cores dos regimes do Recife)
COR_REGIAO = {"Litoral/Mata": "#6a4ce2", "Agreste": "#008a17", "Sertão": "#f2a600"}
REGIOES = list(COR_REGIAO)
PERIODOS = ["2018-2020", "2021-2024"]
NOME_PERIODO = {"2018-2020": "2018-2020 (onde os padrões foram procurados)",
                "2021-2024": "2021-2024 (conferência)"}

NOMES = {
    **NOMES_VARIAVEIS,
    "precip_mm": "chuva na última hora", "precip_3h": "chuva nas últimas 3 h",
    "precip_6h": "chuva nas últimas 6 h", "precip_24h": "chuva nas últimas 24 h",
    "vento_vel_ms": "velocidade do vento",
    "vento_u": "vento leste-oeste (+ = oeste)", "vento_v": "vento norte-sul (+ = sul)",
}
UNIDADES = {"pressao_anom": "hPa", "pressao_tend_3h": "hPa", "temp_c": "°C", "orvalho_c": "°C",
            "deficit_orvalho": "°C", "umid_pct": "pontos", "umid_tend_3h": "pontos", "vento_vel_ms": "m/s",
            "vento_u": "m/s", "vento_v": "m/s", "precip_mm": "mm"}


def nomes_estacao(estacoes: pd.Series) -> pd.Series:
    # Os nomes vêm em maiúsculas e sem acento; aqui voltam à grafia oficial
    return estacoes.str.title().replace({"Cabrobo": "Cabrobó", "Arco Verde": "Arcoverde"})


def nome(v: str) -> str:
    # "orvalho_c_desvio" vira "ponto de orvalho (desvio)"
    if v.endswith("_desvio"):
        return f"{NOMES[v.removesuffix('_desvio')]} (desvio)"
    return f"{NOMES[v]} (medido)" if v in ["orvalho_c", "umid_pct", "temp_c", "vento_u", "vento_v"] else NOMES[v]


def unidade(v: str) -> str:
    return UNIDADES.get(v.removesuffix("_desvio"), "")


def rotulo_no_fim(fig, x, y, texto, cor, **kw):
    # Nome da série escrito na ponta da linha
    fig.add_annotation(x=x, y=y, text=texto, showarrow=False, xanchor="left", xshift=6,
                       font=dict(color=cor if cor != COR_REGIAO["Sertão"] else "#9a6a00", size=12), **kw)


@lru_cache(maxsize=None)
def _malha_pe() -> dict:
    # Contorno do estado e divisas dos municípios, gerados por src.malha_pe
    mapa = json.loads((ARTEFATOS_DIR / "pe_mapa.geojson").read_text(encoding="utf-8"))
    return {f["properties"]["nome"]: f["geometry"] for f in mapa["features"]}


def _tracado(geometria: dict) -> tuple[list, list]:
    # Junta todas as linhas num só traçado; o None levanta a caneta entre uma linha e outra
    if geometria["type"] == "MultiPolygon":
        linhas = [poligono[0] for poligono in geometria["coordinates"]]
    elif geometria["type"] == "MultiLineString":
        linhas = geometria["coordinates"]
    else:
        linhas = [geometria["coordinates"][0]]
    x, y = [], []
    for linha in linhas:
        x += [ponto[0] for ponto in linha] + [None]
        y += [ponto[1] for ponto in linha] + [None]
    return x, y


# Vizinhos e oceano, só para situar o estado (posição aproximada, fora do contorno)
VIZINHOS = [("Ceará", -39.9, -7.08), ("Paraíba", -36.6, -7.08), ("Piauí", -41.85, -8.45),
            ("Bahia", -40.0, -9.8), ("Alagoas", -36.0, -9.8), ("Oceano<br>Atlântico", -34.3, -8.5)]


def fig_mapa_estacoes(periodo: str = "2018-2020") -> go.Figure:
    d = ler("estado_estacoes.csv")
    d = d[d["periodo"] == periodo]
    malha = _malha_pe()
    fig = go.Figure()
    xe, ye = _tracado(malha["estado"])
    xm, ym = _tracado(malha["municipios"])
    fig.add_trace(go.Scatter(x=xe, y=ye, mode="lines", fill="toself", fillcolor="#f2f1ed", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xm, y=ym, mode="lines", line=dict(color="#dcdad3", width=0.6),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xe, y=ye, mode="lines", line=dict(color="#8c8a82", width=1.4),
                             hoverinfo="skip", showlegend=False))
    # Estações cujo nome cairia em cima do círculo vizinho ficam com o nome embaixo
    embaixo = {"CABROBÓ", "CABROBO"}
    # A área do círculo é proporcional aos episódios por ano; o maior círculo tem 34 px de diâmetro
    sizeref = 2 * d["episodios_por_ano"].max() / 34 ** 2
    for regiao, cor in COR_REGIAO.items():
        g = d[d["regiao"] == regiao]
        fig.add_trace(go.Scatter(
            x=g["lon"], y=g["lat"], mode="markers+text", name=regiao,
            text=nomes_estacao(g["estacao"]),
            textposition=["bottom center" if e.upper() in embaixo else "top center" for e in g["estacao"]],
            textfont=dict(size=11, color="#3d3d3d"),
            marker=dict(size=g["episodios_por_ano"], sizemode="area", sizeref=sizeref, sizemin=7, color=cor,
                        opacity=0.85, line=dict(color="white", width=1.5)),
            customdata=np.stack([g["episodios"], g["episodios_por_ano"], g["taxa"] * 100, g["chuva_mm_ano"],
                                 g["anos"]], axis=1),
            hovertemplate="<b>%{text}</b><br>%{customdata[0]:.0f} episódios em %{customdata[4]:.0f} ano(s) "
                          "(%{customdata[1]:.1f} por ano)<br>%{customdata[2]:.2f}% das horas antes de chuva forte"
                          "<br>chuva: ~%{customdata[3]:.0f} mm por ano<extra></extra>"))
    for nome_vizinho, lon, lat in VIZINHOS:
        fig.add_annotation(x=lon, y=lat, text=f"<i>{nome_vizinho}</i>", showarrow=False,
                           font=dict(size=12, color="#a3a3a3"))
    lons, lats = [-41, -40, -39, -38, -37, -36, -35], [-9, -8]
    fig.update_xaxes(range=[-42.1, -34.0], tickvals=lons, ticktext=[f"{-v}°O" for v in lons],
                     showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(range=[-9.85, -7.0], tickvals=lats, ticktext=[f"{-v}°S" for v in lats],
                     scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False, showline=False)
    fig.update_layout(legend_itemsizing="constant")
    return estilo(fig, "Estações automáticas do INMET em Pernambuco",
                  f"{NOME_PERIODO[periodo]}. Área do círculo: episódios de chuva forte por ano de dados. "
                  "Linhas finas: divisas dos municípios.", 540)


def fig_climatologia(periodo: str = "2018-2020") -> go.Figure:
    mes, hora = ler("estado_climatologia_mes.csv"), ler("estado_climatologia_hora.csv")
    mes, hora = mes[mes["periodo"] == periodo], hora[hora["periodo"] == periodo]
    fig = make_subplots(1, 2, horizontal_spacing=0.1, column_widths=[0.5, 0.5],
                        subplot_titles=["por mês", "por hora local (hora da previsão)"])
    for regiao, cor in COR_REGIAO.items():
        for col, (d, x) in enumerate([(mes, "mes"), (hora, "hora_local")], start=1):
            g = d[d["regiao"] == regiao].sort_values(x)
            fig.add_trace(go.Scatter(x=g[x], y=g["taxa"] * 100, mode="lines", name=regiao, legendgroup=regiao,
                                     showlegend=False, line=dict(color=cor, width=2.5),
                                     customdata=g["horas_evento"],
                                     hovertemplate=f"{regiao}<br>{x.replace('_local', '')} %{{x}}: %{{y:.2f}}% "
                                                   "(%{customdata:.0f} horas)<extra></extra>"), 1, col)
            ultimo = g.iloc[-1]
            rotulo_no_fim(fig, ultimo[x], ultimo["taxa"] * 100, regiao, cor, row=1, col=col)
    # Espaço à direita para o nome das regiões, sem marcas além de dezembro e 23 h
    fig.update_xaxes(tickvals=list(range(1, 13)), range=[0.6, 14.2], col=1, title_text="mês")
    fig.update_xaxes(tickvals=list(range(0, 24, 3)), range=[-0.5, 27.5], col=2, title_text="hora")
    fig.update_yaxes(title_text="% das horas antes de chuva forte", rangemode="tozero", col=1)
    fig.update_yaxes(rangemode="tozero", col=2)
    return estilo(fig, "Quando chove forte em cada região",
                  f"{NOME_PERIODO[periodo]}. Litoral: outono e inverno, à noite e de madrugada. "
                  "Sertão: verão, da tarde à noite. Agreste: fim do verão, à tarde.", 460, paineis=True)


def fig_inicio_episodios(periodo: str = "2018-2020") -> go.Figure:
    r = ler("estado_episodios_resumo.csv")
    e = ler("estado_episodios.csv")
    r, e = r[r["periodo"] == periodo].set_index("regiao"), e[e["periodo"] == periodo]
    fig = make_subplots(1, 2, horizontal_spacing=0.12, column_widths=[0.45, 0.55],
                        subplot_titles=["episódios que começam sem chuva nas 6 h anteriores",
                                        "chuva nas 3 h mais fortes do episódio"])
    for regiao, cor in COR_REGIAO.items():
        fig.add_trace(go.Bar(x=[regiao], y=[r.loc[regiao, "pct_comeca_no_seco"] * 100], marker=dict(
            color=cor, cornerradius=4), showlegend=False,
            text=[f"{r.loc[regiao, 'pct_comeca_no_seco']:.0%}"], textposition="outside",
            hovertemplate=f"{regiao}: %{{y:.0f}}% de {int(r.loc[regiao, 'episodios'])} episódios<extra></extra>"),
            1, 1)
        g = e[e["regiao"] == regiao]
        fig.add_trace(go.Box(y=g["max_chuva_3h"], name=regiao, marker=dict(color=cor, size=4),
                             line=dict(color=cor), boxpoints="outliers", showlegend=False,
                             hovertemplate="%{y:.1f} mm<extra></extra>"), 1, 2)
    fig.update_yaxes(title_text="%", range=[0, 100], col=1)
    fig.update_yaxes(title_text="mm em 3 h", rangemode="tozero", col=2)
    return estilo(fig, "Como a chuva forte começa",
                  "No Litoral ela quase sempre vem de uma chuva que já caía; no Sertão aparece de repente e é "
                  "mais intensa. Cada episódio conta uma vez.", 440, paineis=True)


def fig_compostos(variavel: str = "orvalho_c_desvio", periodo: str = "2018-2020") -> go.Figure:
    d = ler("estado_compostos.csv")
    d = d[(d["variavel"] == variavel) & (d["periodo"] == periodo)]
    fig = make_subplots(1, 3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=REGIOES)
    cores = {"forte": DESTAQUE, "fraca": CINZA}
    for col, regiao in enumerate(REGIOES, start=1):
        for classe, cor in cores.items():
            g = d[(d["regiao"] == regiao) & (d["classe"] == classe)].sort_values("defasagem")
            if g.empty:
                continue
            n = int(g["inicios"].iloc[0])
            fig.add_trace(go.Scatter(x=list(g["defasagem"]) + list(g["defasagem"])[::-1],
                                     y=list(g["ic_sup"]) + list(g["ic_inf"])[::-1], fill="toself",
                                     fillcolor="rgba(23,87,172,0.15)" if classe == "forte" else "rgba(156,156,156,0.2)",
                                     line=dict(width=0), hoverinfo="skip", showlegend=False), 1, col)
            fig.add_trace(go.Scatter(x=g["defasagem"], y=g["media"], mode="lines", line=dict(color=cor, width=2.2),
                                     name=f"chuva que vira forte" if classe == "forte" else "chuva que fica fraca",
                                     legendgroup=classe, showlegend=col == 1,
                                     hovertemplate=f"{regiao}, {classe} ({n} inícios)<br>%{{x}} h: %{{y:+.2f}} "
                                                   f"{unidade(variavel)}<extra></extra>"), 1, col)
        fig.add_vline(x=0, line=dict(color=TEXTO_2, dash="dash", width=1), row=1, col=col)
    fig.add_hline(y=0, line=dict(color=EIXO, width=1))
    fig.update_xaxes(title_text="horas em relação ao início", dtick=6)
    # O nome da variável vai no título; no eixo ficam só a escala e a unidade
    escala = "desvio do normal" if variavel.endswith("_desvio") else "valor"
    fig.update_yaxes(title_text=f"{escala} ({unidade(variavel)})" if unidade(variavel) else escala, col=1)
    return estilo(fig, f"Antes da chuva: {nome(variavel)}",
                  f"{NOME_PERIODO[periodo]}. Hora 0: a chuva começa nas 3 h seguintes, depois de 6 h secas. "
                  "Faixa: intervalo de 95%.", 460, paineis=True)


def fig_diferencas(periodo: str = "2018-2020") -> go.Figure:
    d = ler("estado_compostos_diferenca.csv")
    d = d[(d["periodo"] == periodo) & (d["variavel"] != "precip_mm")]
    ordem = (d[d["regiao"] == "Sertão"].sort_values("diferenca_dp")["variavel"].tolist())
    fig = make_subplots(1, 3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=REGIOES)
    for col, regiao in enumerate(REGIOES, start=1):
        g = d[d["regiao"] == regiao].set_index("variavel").loc[ordem].reset_index()
        claro = (g["ic_inf_dp"] > 0) | (g["ic_sup_dp"] < 0)
        fig.add_trace(go.Scatter(
            x=g["diferenca_dp"], y=[nome(v) for v in g["variavel"]], mode="markers", showlegend=False,
            marker=dict(size=10, color=[COR_REGIAO[regiao] if c else "white" for c in claro],
                        line=dict(color=COR_REGIAO[regiao], width=2)),
            error_x=dict(type="data", symmetric=False, array=g["ic_sup_dp"] - g["diferenca_dp"],
                         arrayminus=g["diferenca_dp"] - g["ic_inf_dp"], color=TEXTO_2, thickness=1.2, width=0),
            customdata=np.stack([g["diferenca"], g["ic_inf"], g["ic_sup"], [unidade(v) for v in g["variavel"]],
                                 g["inicios_forte"]], axis=1),
            hovertemplate="%{y}<br>forte − fraca: %{customdata[0]:+.2f} %{customdata[3]} "
                          "(IC 95%: %{customdata[1]:+.2f} a %{customdata[2]:+.2f})<br>"
                          "%{customdata[4]} inícios de chuva forte<extra></extra>"), 1, col)
        fig.add_vline(x=0, line=dict(color=EIXO, width=1), row=1, col=col)
    fig.update_xaxes(title_text="diferença em desvios-padrão", range=[-1.1, 1.1])
    return estilo(fig, "O que diferencia a chuva que vira forte da que fica fraca",
                  f"{NOME_PERIODO[periodo]}. Média das 6 h antes do início. Círculo cheio: o intervalo de 95% "
                  "não inclui zero.", 480, paineis=True)


def fig_auc() -> go.Figure:
    d = ler("estado_auc.csv")
    ordem = (d[(d["regiao"] == "Sertão") & (d["periodo"] == "2018-2020")].sort_values("auc")["variavel"].tolist())
    fig = make_subplots(1, 3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=REGIOES)
    for col, regiao in enumerate(REGIOES, start=1):
        for periodo, cheio in [("2018-2020", True), ("2021-2024", False)]:
            g = d[(d["regiao"] == regiao) & (d["periodo"] == periodo)].set_index("variavel").loc[ordem].reset_index()
            fig.add_trace(go.Scatter(
                x=g["auc"], y=[nome(v) for v in g["variavel"]], mode="markers", name=periodo, legendgroup=periodo,
                showlegend=col == 1,
                marker=dict(size=9, symbol="circle" if cheio else "diamond-open",
                            color=COR_REGIAO[regiao] if cheio else TEXTO_2,
                            line=dict(color=COR_REGIAO[regiao] if cheio else TEXTO_2, width=1.5)),
                error_x=dict(type="data", symmetric=False, array=g["ic_sup"] - g["auc"],
                             arrayminus=g["auc"] - g["ic_inf"], color=TEXTO_2, thickness=1, width=0,
                             visible=cheio),
                customdata=np.stack([g["ic_inf"], g["ic_sup"]], axis=1),
                hovertemplate=f"{periodo}<br>%{{y}}<br>AUC %{{x:.3f}} (IC 95%: %{{customdata[0]:.3f}} a "
                              "%{customdata[1]:.3f})<extra></extra>"), 1, col)
        fig.add_vline(x=0.5, line=dict(color=EIXO, width=1), row=1, col=col)
    fig.update_xaxes(title_text="AUC", range=[0.15, 0.92], dtick=0.1)
    return estilo(fig, "Quais medições separam as horas que antecedem chuva forte",
                  "AUC de cada variável sozinha: 0,5 = não ajuda; perto de 1 = valores altos antecedem chuva forte; "
                  "perto de 0 = valores baixos. Losango: 2021-2024.", 640, paineis=True)


def fig_limiar_orvalho(periodo: str = "2018-2020") -> go.Figure:
    d = ler("estado_limiar_orvalho.csv")
    d = d[d["periodo"] == periodo]
    fig = go.Figure()
    for regiao, cor in COR_REGIAO.items():
        g = d[(d["regiao"] == regiao) & (d["horas"] >= 200)].sort_values("orvalho_min")
        x = g["orvalho_min"] + 0.5
        x = np.where(g["orvalho_min"] < 16, 15.5, np.where(g["orvalho_min"] >= 24, 24.5, x))
        fig.add_trace(go.Scatter(
            x=x, y=g["taxa"] * 100, mode="lines+markers", name=regiao, line=dict(color=cor, width=2.5),
            marker=dict(size=7), showlegend=False,
            error_y=dict(type="data", symmetric=False, array=(g["ic_sup"] - g["taxa"]) * 100,
                         arrayminus=(g["taxa"] - g["ic_inf"]) * 100, color=cor, thickness=1, width=3),
            customdata=np.stack([g["faixa"], g["horas"], g["episodios"]], axis=1),
            hovertemplate=f"{regiao}<br>orvalho %{{customdata[0]}} °C: %{{y:.2f}}%<br>%{{customdata[1]}} horas · "
                          "%{customdata[2]} episódios<extra></extra>"))
        rotulo_no_fim(fig, x[-1], g["taxa"].iloc[-1] * 100, regiao, cor)
    fig.update_xaxes(title_text="ponto de orvalho medido (°C)", dtick=1, range=[15, 26.5])
    fig.update_yaxes(title_text="% das horas antes de chuva forte", rangemode="tozero")
    return estilo(fig, "Sem ar úmido não há chuva forte",
                  f"{NOME_PERIODO[periodo]}. No interior a chance dispara a partir de 19-20 °C; no Litoral, "
                  "onde o ar é sempre úmido, a partir de 21-22 °C. Barras: IC 95%.", 460)


def fig_coocorrencia(periodo: str = "2018-2020", quando: str = "mesmo dia") -> go.Figure:
    d = ler("estado_coocorrencia.csv")
    d = d[(d["periodo"] == periodo) & (d["quando"] == quando)]
    tab = d.pivot(index="regiao_a", columns="regiao_b", values="razao").reindex(index=REGIOES, columns=REGIOES)
    info = d.set_index(["regiao_a", "regiao_b"])
    texto = [[("" if a == b else f"×{decimal(tab.loc[a, b], 1)}<br>{info.loc[(a, b), 'chance_base']:.0%} → "
               f"{info.loc[(a, b), 'chance_dado_a']:.0%}") for b in REGIOES] for a in REGIOES]
    fig = go.Figure(go.Heatmap(z=tab.values, x=REGIOES, y=REGIOES, text=texto, texttemplate="%{text}",
                               colorscale=SEQUENCIAL, zmin=1, zmax=4.5, showscale=False,
                               hovertemplate="chuva forte em %{y}<br>→ chance em %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="se há chuva forte em…")
    fig.update_xaxes(title_text=f"…a chance de chuva forte em ({quando})", side="bottom")
    return estilo(fig, "Chuva forte em várias regiões ao mesmo tempo",
                  f"{NOME_PERIODO[periodo]}. Chance de um dia ter chuva forte na coluna: normal → dado que a "
                  "linha teve. O Agreste liga o Litoral e o Sertão.", 440)


def fig_umidade_sensores() -> go.Figure:
    d = ler("estado_umidade_desvios_mensais.csv")
    est = ler("estado_estacoes.csv").drop_duplicates("codigo").set_index("codigo")["estacao"].pipe(nomes_estacao)
    d["data"] = pd.to_datetime(d["mes"])
    fig = go.Figure()
    suspeitas = d.loc[d["suspeito"], "codigo"].unique()
    meses = pd.date_range(d["data"].min(), d["data"].max(), freq="MS")
    for codigo, g in d.groupby("codigo"):
        # Meses sem dado ficam vazios, para a linha não atravessar os buracos
        g = g.set_index("data").reindex(meses).rename_axis("data").reset_index()
        g["suspeito"] = g["suspeito"].fillna(False).astype(bool)
        destaque = codigo in suspeitas
        fig.add_trace(go.Scatter(x=g["data"], y=g["desvio"], mode="lines", name=est[codigo],
                                 line=dict(color=DESTAQUE if destaque else "#c9c9c9", width=2.5 if destaque else 1),
                                 showlegend=False, connectgaps=False,
                                 hovertemplate=f"{est[codigo]}<br>%{{x|%m/%Y}}: %{{y:+.1f}} pontos<extra></extra>"))
        if destaque:
            s = g[g["suspeito"]]
            fig.add_vrect(x0=s["data"].min(), x1=s["data"].max(), fillcolor="rgba(241,138,89,0.15)", line_width=0,
                          layer="below", annotation_text=f"{est[codigo]}: sensor com falha",
                          annotation_position="top left", annotation_font_color=TEXTO_2)
    for y in (-15, 15):
        fig.add_hline(y=y, line=dict(color=CINZA, dash="dot", width=1))
    fig.update_yaxes(title_text="desvio em relação às vizinhas (pontos)")
    return estilo(fig, "Checagem do sensor de umidade de todas as estações",
                  "Umidade das horas sem chuva menos a mediana das estações a até 200 km, descontada a diferença "
                  "habitual. Só Cabrobó passa de ±15 pontos por meses seguidos.", 460)


FIGURAS = {
    "estado_mapa": fig_mapa_estacoes,
    "estado_climatologia": fig_climatologia,
    "estado_inicio_episodios": fig_inicio_episodios,
    "estado_compostos_orvalho": fig_compostos,
    "estado_compostos_vento_v": lambda: fig_compostos("vento_v_desvio"),
    "estado_diferencas": fig_diferencas,
    "estado_auc": fig_auc,
    "estado_limiar_orvalho": fig_limiar_orvalho,
    "estado_coocorrencia": fig_coocorrencia,
    "estado_umidade_sensores": fig_umidade_sensores,
}


def main():
    pasta = REPORTS_DIR / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    for n, funcao in FIGURAS.items():
        funcao().write_html(pasta / f"{n}.html", include_plotlyjs="cdn")
        print(f"reports/figuras/{n}.html")


if __name__ == "__main__":
    main()
