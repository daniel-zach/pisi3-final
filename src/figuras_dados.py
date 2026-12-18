"""Figuras da tela Dados, calculadas na hora a partir da base horária.

Diferente das outras figuras, estas não leem resultados prontos: filtram
artefatos/base_horaria.parquet (gerada por src.base_app) e agregam a cada
mudança nos controles.

Uso: python -m src.figuras_dados   (salva exemplos em HTML em reports/figuras/)
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import REPORTS_DIR
from src.figuras import DESTAQUE, SEQUENCIAL, TEXTO_2, estilo, ler
from src.figuras_classificacao import MESES, aviso
from src.figuras_estado import COR_REGIAO, REGIOES, VIZINHOS, _malha_pe, _tracado, nomes_estacao

ANOS = (2018, 2024)
MAX_PONTOS = 60_000          # acima disso, a série de hora em hora vira diária
LINHAS_AMOSTRA = 25

# Variável: (nome, unidade, cor do mapa de calor)
VARIAVEIS = {
    "precip_mm": ("chuva", "mm"),
    "chuva_forte": ("horas antes de chuva forte", "% das horas"),
    "temp_c": ("temperatura", "°C"),
    "umid_pct": ("umidade relativa", "%"),
    "orvalho_c": ("ponto de orvalho", "°C"),
    "deficit_orvalho": ("déficit de orvalho", "°C"),
    "pressao_mb": ("pressão", "hPa"),
    "pressao_anom": ("pressão (anomalia da estação)", "hPa"),
    "radiacao_kjm2": ("radiação solar", "kJ/m²"),
    "vento_vel_ms": ("velocidade do vento", "m/s"),
    "vento_rajada_ms": ("rajada de vento", "m/s"),
}
EPOCAS = {"todas": "o ano todo", "chuvosa (mar-ago)": "chuvosa (mar-ago)", "seca (set-fev)": "seca (set-fev)"}
PERIODOS_DIA = {"todos": "o dia todo", "madrugada": "madrugada (0-5 h)", "manhã": "manhã (6-11 h)",
                "tarde": "tarde (12-17 h)", "noite": "noite (18-23 h)"}
AGREGACOES = {"hora": "hora", "dia": "dia", "mes": "mês"}
ORDENS = {"acaso": "ao acaso", "maiores": "maiores valores", "menores": "menores valores"}
# Cores para as estações quando o gráfico separa as estações de uma região
PALETA = ["#257de0", "#f47230", "#00b894", "#9b59b6", "#d1495b", "#7f8c8d", "#c8a200", "#8c564b", "#34495e"]


@lru_cache(maxsize=None)
def estacoes() -> pd.DataFrame:
    e = ler("base_estacoes.csv")
    e["nome"] = nomes_estacao(e["estacao"])
    e["ordem"] = e["regiao"].map({r: i for i, r in enumerate(REGIOES)})
    return e.sort_values(["ordem", "nome"]).reset_index(drop=True)


def locais() -> dict:
    # Pernambuco inteiro, cada região e cada estação
    e = estacoes()
    return ({"PE": "Pernambuco (por região)"} | {r: f"{r} (por estação)" for r in REGIOES}
            | {c: f"{n} · {r}" for c, n, r in zip(e["codigo"], e["nome"], e["regiao"])})


def nome_local(local: str) -> str:
    return locais()[local].split(" (")[0].split(" · ")[0]


@lru_cache(maxsize=None)
def base() -> pd.DataFrame:
    b = ler("base_horaria.parquet")
    e = estacoes().set_index("codigo")
    b["nome"] = b["codigo"].astype(str).map(e["nome"]).astype("category")
    b["regiao"] = b["codigo"].astype(str).map(e["regiao"]).astype("category")
    b["chuva_forte"] = (b["alvo"] * 100).astype("float32")
    return b


def filtrar(local="PE", faixa=ANOS, epoca="todas", periodo_dia="todos") -> pd.DataFrame:
    b = base()
    ok = b["ano"].between(*faixa)
    if local in REGIOES:
        ok &= b["regiao"] == local
    elif local != "PE":
        ok &= b["codigo"] == local
    if epoca != "todas":
        ok &= b["epoca"] == epoca
    if periodo_dia != "todos":
        ok &= b["periodo_dia"] == periodo_dia
    return b[ok]


def grupo(local: str) -> str:
    # Pernambuco separa por região; região e estação separam por estação
    return "regiao" if local == "PE" else "nome"


def cores(local: str, nomes) -> dict:
    if local == "PE":
        return COR_REGIAO
    return {n: PALETA[i % len(PALETA)] for i, n in enumerate(nomes)}


def descricao_filtro(local, faixa, epoca, periodo_dia) -> str:
    anos = f"{faixa[0]}" if faixa[0] == faixa[1] else f"{faixa[0]} a {faixa[1]}"
    partes = [nome_local(local), anos]
    if epoca != "todas":
        partes.append(f"época {epoca}")
    if periodo_dia != "todos":
        partes.append(PERIODOS_DIA[periodo_dia])
    return " · ".join(partes)


def faixa_ok(faixa) -> tuple[int, int]:
    if not faixa or len(faixa) != 2:
        return ANOS
    return int(min(faixa)), int(max(faixa))


# ---------- série no tempo ----------

def agregar(d: pd.DataFrame, variavel: str, agregacao: str, por: str) -> pd.DataFrame:
    """Série de cada grupo: primeiro por estação, depois a média das estações do grupo."""
    d = d[["datahora_local", "codigo", por, variavel]].dropna(subset=[variavel])
    if agregacao == "hora":
        d = d.rename(columns={"datahora_local": "tempo"})
    else:
        d = d.assign(tempo=d["datahora_local"].dt.floor("D"))
        if variavel == "precip_mm":
            # Chuva do dia é a soma; as outras variáveis são a média das horas
            d = d.groupby(["codigo", por, "tempo"], observed=True)[variavel].sum().reset_index()
        else:
            d = d.groupby(["codigo", por, "tempo"], observed=True)[variavel].mean().reset_index()
        if agregacao == "mes":
            d["tempo"] = d["tempo"].dt.to_period("M").dt.to_timestamp()
            d = d.groupby(["codigo", por, "tempo"], observed=True)[variavel].mean().reset_index()
    return d.groupby([por, "tempo"], observed=True)[variavel].mean().reset_index()


def unidade_serie(variavel: str, agregacao: str) -> str:
    if variavel == "precip_mm":
        return {"hora": "mm na hora", "dia": "mm no dia", "mes": "mm por dia (média do mês)"}[agregacao]
    return VARIAVEIS[variavel][1]


@lru_cache(maxsize=64)
def _serie(local, faixa, epoca, periodo_dia, variavel, agregacao) -> go.Figure:
    nome, _ = VARIAVEIS[variavel]
    d = filtrar(local, faixa, epoca, periodo_dia)
    por = grupo(local)
    nota = ""
    if agregacao == "hora" and d[variavel].notna().sum() > MAX_PONTOS:
        agregacao, nota = "dia", " Muitas horas para desenhar uma a uma: a série passou para média diária."
    s = agregar(d, variavel, agregacao, por)
    fig = go.Figure()
    titulo = f"{nome.capitalize()} ao longo do tempo"
    if s.empty:
        return estilo(aviso(fig, "Nenhuma hora medida com esses filtros"), titulo, "", 420)
    unidade = unidade_serie(variavel, agregacao)
    paleta = cores(local, s[por].unique())
    tipo = go.Scattergl if agregacao == "hora" else go.Scatter
    formato = {"hora": "%d/%m/%Y %Hh", "dia": "%d/%m/%Y", "mes": "%m/%Y"}[agregacao]
    # Regiões na ordem fixa (Litoral, Agreste, Sertão); estações na ordem da tabela
    ordem = REGIOES if local == "PE" else list(estacoes()["nome"])
    s[por] = pd.Categorical(s[por].astype(str), categories=ordem)
    for g, linha in s.groupby(por, observed=True):
        # Uma quebra na linha onde faltam dados, em vez de ligar pontos distantes
        passo = {"hora": "h", "dia": "D", "mes": "MS"}[agregacao]
        linha = linha.set_index("tempo")[variavel].asfreq(passo).reset_index()
        fig.add_trace(tipo(x=linha["tempo"], y=linha[variavel], mode="lines", name=str(g),
                           line=dict(color=paleta.get(g, DESTAQUE), width=1.6 if agregacao != "mes" else 2.2),
                           hovertemplate=f"{g}<br>%{{x|{formato}}}: %{{y:.1f}} {unidade}<extra></extra>"))
    fig.update_yaxes(title_text=unidade, rangemode="tozero" if variavel in ("precip_mm", "chuva_forte") else None)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06))
    media = "média das estações de cada região" if local == "PE" else "cada linha é uma estação"
    if local not in REGIOES and local != "PE":
        media = "uma estação"
    sub = (f"{descricao_filtro(local, faixa, epoca, periodo_dia)}. Agregado por {AGREGACOES[agregacao]}; {media}. "
           f"Arraste a barra de baixo para dar zoom.{nota}")
    return estilo(fig, titulo, sub, 480)


def fig_serie(local="PE", faixa=ANOS, epoca="todas", periodo_dia="todos", variavel="precip_mm",
              agregacao="mes") -> go.Figure:
    return _serie(local, faixa_ok(faixa), epoca, periodo_dia, variavel, agregacao)


# ---------- mapa ----------

@lru_cache(maxsize=64)
def _mapa(local, faixa, epoca, periodo_dia) -> go.Figure:
    d = filtrar("PE", faixa, epoca, periodo_dia)
    r = d.groupby("codigo", observed=True).agg(
        horas=("alvo", "size"), horas_evento=("alvo", "sum"), episodios=("inicio_episodio", "sum"),
        chuva=("precip_mm", "sum"), horas_chuva=("precip_mm", "count")).reset_index()
    r["codigo"] = r["codigo"].astype(str)
    e = estacoes().merge(r, on="codigo", how="left").fillna({"horas": 0, "horas_evento": 0, "episodios": 0})
    escolhidas = set(e["codigo"]) if local == "PE" else set(e.loc[e["regiao"] == local, "codigo"]) \
        if local in REGIOES else {local}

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
    # Área do círculo proporcional aos episódios no filtro
    maximo = max(e["episodios"].max(), 1)
    sizeref = 2 * maximo / 36 ** 2
    for regiao, cor in COR_REGIAO.items():
        g = e[e["regiao"] == regiao]
        dentro = g["codigo"].isin(escolhidas)
        chuva_ano = np.where(g["horas_chuva"] > 0, g["chuva"] / g["horas_chuva"] * 8766, np.nan)
        fig.add_trace(go.Scatter(
            x=g["lon"], y=g["lat"], mode="markers+text", name=regiao, text=g["nome"],
            textposition=["bottom center" if n == "Cabrobó" else "top center" for n in g["nome"]],
            textfont=dict(size=11, color=["#3d3d3d" if x else "#b5b5b5" for x in dentro]),
            marker=dict(size=g["episodios"], sizemode="area", sizeref=sizeref, sizemin=6, color=cor,
                        opacity=[0.85 if x else 0.2 for x in dentro], line=dict(color="white", width=1.5)),
            customdata=np.stack([g["episodios"], g["horas"], g["horas_evento"] / g["horas"].clip(lower=1) * 100,
                                 chuva_ano], axis=1),
            hovertemplate="<b>%{text}</b><br>%{customdata[0]:.0f} episódios de chuva forte"
                          "<br>%{customdata[1]:,.0f} horas com dados"
                          "<br>%{customdata[2]:.2f}% das horas antes de chuva forte"
                          "<br>chuva: ~%{customdata[3]:.0f} mm por ano de dados<extra></extra>"))
    for nome_vizinho, lon, lat in VIZINHOS:
        fig.add_annotation(x=lon, y=lat, text=f"<i>{nome_vizinho}</i>", showarrow=False,
                           font=dict(size=12, color="#a3a3a3"))
    lons, lats = [-41, -40, -39, -38, -37, -36, -35], [-9, -8]
    fig.update_xaxes(range=[-42.1, -34.0], tickvals=lons, ticktext=[f"{-v}°O" for v in lons],
                     showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(range=[-9.85, -7.0], tickvals=lats, ticktext=[f"{-v}°S" for v in lats],
                     scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False, showline=False)
    fig.update_layout(legend_itemsizing="constant")
    total = int(e.loc[e["codigo"].isin(escolhidas), "episodios"].sum())
    return estilo(fig, "Episódios de chuva forte em cada estação",
                  f"{descricao_filtro(local, faixa, epoca, periodo_dia)}: {total} episódios. Área do círculo: "
                  "episódios no filtro (as estações têm anos de dados diferentes).", 540)


def fig_mapa(local="PE", faixa=ANOS, epoca="todas", periodo_dia="todos") -> go.Figure:
    return _mapa(local, faixa_ok(faixa), epoca, periodo_dia)


# ---------- hora × mês ----------

@lru_cache(maxsize=64)
def _calor(local, faixa, epoca, periodo_dia, variavel) -> go.Figure:
    nome, unidade = VARIAVEIS[variavel]
    d = filtrar(local, faixa, epoca, periodo_dia)
    t = d.pivot_table(index="hora_local", columns="mes", values=variavel, aggfunc="mean", observed=True)
    t = t.reindex(index=range(24), columns=range(1, 13))
    n = d.pivot_table(index="hora_local", columns="mes", values=variavel, aggfunc="count", observed=True)
    n = n.reindex(index=range(24), columns=range(1, 13)).fillna(0)
    titulo = f"{nome.capitalize()} por hora do dia e mês"
    if t.isna().all().all():
        return estilo(aviso(go.Figure(), "Nenhuma hora medida com esses filtros"), titulo, "", 420)
    unidade = "mm por hora" if variavel == "precip_mm" else unidade
    escala = "RdBu_r" if variavel in ("pressao_anom",) else SEQUENCIAL
    fig = go.Figure(go.Heatmap(
        z=t.values, x=MESES, y=[f"{h} h" for h in t.index], customdata=n.values, colorscale=escala,
        zmid=0 if variavel == "pressao_anom" else None, colorbar=dict(title=unidade, thickness=12),
        hovertemplate="%{x}, %{y}<br>%{z:.2f} " + unidade + "<br>%{customdata:,.0f} horas<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="hora local")
    return estilo(fig, titulo, f"{descricao_filtro(local, faixa, epoca, periodo_dia)}. Média de todas as horas "
                               "de cada célula.", 560)


def fig_calor(local="PE", faixa=ANOS, epoca="todas", periodo_dia="todos", variavel="precip_mm") -> go.Figure:
    return _calor(local, faixa_ok(faixa), epoca, periodo_dia, variavel)


# ---------- cobertura ----------

@lru_cache(maxsize=64)
def _cobertura(faixa, variavel) -> go.Figure:
    nome, _ = VARIAVEIS[variavel]
    b = base()
    b = b[b["ano"].between(*faixa)]
    coluna = "alvo" if variavel == "chuva_forte" else variavel
    medidas = b.groupby(["codigo", "ano"], observed=True)[coluna].count()
    cob = ler("base_cobertura.csv")
    cob = cob[cob["ano"].between(*faixa)].set_index(["codigo", "ano"])
    e = estacoes()
    anos = list(range(faixa[0], faixa[1] + 1))
    z, texto, hover = [], [], []
    for codigo, nome_est in zip(e["codigo"], e["nome"]):
        lz, lt, lh = [], [], []
        for ano in anos:
            horas_ano = 8784 if ano % 4 == 0 else 8760
            if (codigo, ano) in medidas.index and medidas[(codigo, ano)] > 0:
                v = medidas[(codigo, ano)] / horas_ano * 100
                lz.append(v), lt.append(f"{v:.0f}"), lh.append(f"{nome_est} {ano}: {v:.0f}% das horas medidas")
            elif (codigo, ano) in cob.index:
                c = cob.loc[(codigo, ano), "cobertura"] * 100
                lz.append(None), lt.append("fora")
                lh.append(f"{nome_est} {ano}: fora da base (só {c:.0f}% das horas com o alvo; mínimo 60%)")
            else:
                lz.append(None), lt.append(""), lh.append(f"{nome_est} {ano}: sem dados no INMET")
        z.append(lz), texto.append(lt), hover.append(lh)
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(a) for a in anos], y=list(e["nome"]), text=texto, texttemplate="%{text}", customdata=hover,
        colorscale=SEQUENCIAL, zmin=0, zmax=100, colorbar=dict(title="% das horas", thickness=12),
        xgap=2, ygap=2, hovertemplate="%{customdata}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(plot_bgcolor="#f2f2f2")
    medido = "o alvo (chuva nas 3 h seguintes)" if variavel == "chuva_forte" else nome
    return estilo(fig, f"Quanto foi medido, por estação e ano: {medido}",
                  "Porcentagem das horas do ano civil. \"fora\": estação-ano descartada por ter menos de 60% das "
                  "horas com o alvo. Vazio: o INMET não tem dados. 2024 vai só até junho.", 520)


def fig_cobertura(faixa=ANOS, variavel="precip_mm") -> go.Figure:
    return _cobertura(faixa_ok(faixa), variavel)


# ---------- amostra ----------

COLUNAS_AMOSTRA = {
    "nome": "estação", "precip_mm": "chuva (mm)", "precip_3h": "chuva 3 h", "temp_c": "temp. (°C)",
    "umid_pct": "umidade (%)", "orvalho_c": "orvalho (°C)", "pressao_mb": "pressão (hPa)",
    "vento_vel_ms": "vento (m/s)", "chuva_prox_3h": "chuva nas 3 h seguintes", "alvo": "chuva forte a seguir",
}


@lru_cache(maxsize=64)
def _amostra(local, faixa, epoca, periodo_dia, variavel, ordem) -> go.Figure:
    nome, _ = VARIAVEIS[variavel]
    d = filtrar(local, faixa, epoca, periodo_dia)
    coluna = variavel
    if ordem == "acaso":
        d = d.sample(min(LINHAS_AMOSTRA, len(d)), random_state=0).sort_values("datahora_local")
    else:
        d = d.dropna(subset=[coluna])
        d = d.nlargest(LINHAS_AMOSTRA, coluna) if ordem == "maiores" else d.nsmallest(LINHAS_AMOSTRA, coluna)
    colunas = dict(COLUNAS_AMOSTRA)
    if variavel not in colunas and variavel != "chuva_forte":
        colunas = {"nome": "estação", variavel: nome} | {k: v for k, v in colunas.items() if k != "nome"}
    valores = [d["datahora_local"].dt.strftime("%d/%m/%Y %Hh")]
    for c in colunas:
        if c == "alvo":
            valores.append(d[c].map({1: "sim", 0: "não"}))
        elif c == "nome":
            valores.append(d[c].astype(str))
        else:
            valores.append(d[c].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}".replace(".", ",")))
    destaque = ["#eef4fc" if a == 1 else "white" for a in d["alvo"]]
    fig = go.Figure(go.Table(
        header=dict(values=["data e hora (local)"] + list(colunas.values()), fill_color="#f3f3f3",
                    font=dict(color=TEXTO_2, size=12), align="left"),
        cells=dict(values=valores, align="left", height=26, fill_color=[destaque], font=dict(size=12)),
        columnwidth=[1.5, 1.4] + [1] * (len(valores) - 2)))
    fig.update_layout(margin=dict(l=10, r=10, b=10))
    criterio = {"acaso": "sorteadas ao acaso", "maiores": f"com {nome} mais alta",
                "menores": f"com {nome} mais baixa"}[ordem]
    return estilo(fig, f"{len(d)} horas da base, {criterio}",
                  f"{descricao_filtro(local, faixa, epoca, periodo_dia)}. Linhas em azul: chuva forte nas 3 horas "
                  "seguintes. — = não medido.", 170 + 30 * max(len(d), 3))


def fig_amostra(local="PE", faixa=ANOS, epoca="todas", periodo_dia="todos", variavel="precip_mm",
                ordem="acaso") -> go.Figure:
    return _amostra(local, faixa_ok(faixa), epoca, periodo_dia, variavel, ordem)


# ---------- números para o texto ----------

def resumo() -> dict:
    b = base()
    return {"horas": len(b), "estacoes": b["codigo"].nunique(), "episodios": int(b["inicio_episodio"].sum()),
            "estacoes_anos": b.groupby(["codigo", "ano"], observed=True).ngroups,
            "fim": b["datahora_local"].max(), "inicio": b["datahora_local"].min(),
            "completas": b["completa"].mean(),
            "fim_recife": b.loc[b["codigo"] == "A301", "datahora_local"].max()}


def main():
    saida = REPORTS_DIR / "figuras"
    saida.mkdir(parents=True, exist_ok=True)
    figuras = {"dados_serie": fig_serie(), "dados_mapa": fig_mapa(), "dados_calor": fig_calor(),
               "dados_cobertura": fig_cobertura(), "dados_amostra": fig_amostra()}
    for nome, fig in figuras.items():
        fig.write_html(saida / f"{nome}.html", include_plotlyjs="cdn")
    print(f"{len(figuras)} figuras em {saida}")


if __name__ == "__main__":
    main()
