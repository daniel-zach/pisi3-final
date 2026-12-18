"""Painéis do dashboard: um gráfico com os seus controles.

O mesmo painel aparece nos dois modos. Na Pesquisa ele fica no meio do texto,
com poucos controles à vista; no Explorar ele fica numa aba, com todos os
controles, uma tabela com os números e botões para baixar CSV e PNG.

Cada controle tem um id {"tipo": "ctl", "painel", "nome", "modo", "grupo"}.
Um controle "global" (barra lateral do Explorar ou controle do topo de uma
página da Pesquisa) muda todos os controles com o mesmo nome, modo e grupo.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, MATCH, Input, Output, State, callback, clientside_callback, ctx, dash_table, dcc, html

from src.catalogo import CATALOGO, CONTROLES, Controle, Painel
from src.componentes import controle

CONFIG_GRAFICO = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
LINHAS_NA_TABELA = 200


def componente(c: Controle, id: dict, valor, tipo: str | None = None):
    tipo = tipo or c.tipo
    if tipo == "radio":
        return dcc.RadioItems(id=id, value=valor, inline=True,
                              options=[{"label": r, "value": v} for v, r in c.opcoes.items()])
    if tipo == "lista":
        return dcc.Dropdown(id=id, value=valor, clearable=False, style={"width": c.largura, "maxWidth": "100%"},
                            options=[{"label": r, "value": v} for v, r in c.opcoes.items()])
    if tipo == "check":
        return dcc.Checklist(id=id, value=valor, inline=True,
                             options=[{"label": r, "value": v} for v, r in c.opcoes.items()])
    if tipo == "faixa":
        return html.Div(dcc.RangeSlider(id=id, value=valor, min=c.minimo, max=c.maximo, step=c.passo,
                                        allowCross=False,
                                        marks={a: str(a) for a in range(int(c.minimo), int(c.maximo) + 1)}),
                        style={"width": c.largura, "maxWidth": "100%"})
    if tipo == "slider":
        marcas = {v: f"{v:g}" for v in (c.marcas or np.linspace(c.minimo, c.maximo, 7).round())}
        return dcc.Slider(id=id, value=valor, min=c.minimo, max=c.maximo, step=c.passo, marks=marcas,
                          tooltip={"placement": "bottom"})
    return dcc.Input(id=id, value=valor, type="number", min=c.minimo, max=c.maximo, step=c.passo,
                     placeholder=c.dica, debounce=True, className="campo-numero")


# ---------- tabela a partir do gráfico ----------

def _lista(v) -> list | None:
    if v is None or isinstance(v, (str, dict)):
        return None
    return list(np.asarray(v).ravel()) if np.ndim(v) else None


def tabela_da_figura(fig: go.Figure) -> pd.DataFrame:
    """Os números de cada série do gráfico, num formato longo."""
    partes = []
    for t in fig.data:
        nome = t.name or ""
        # Contornos do mapa (linhas com quebras e sem dica) não têm números para mostrar
        if getattr(t, "hoverinfo", None) == "skip" and t.x is not None and None in list(t.x):
            continue
        if t.type == "table":
            # Tabela desenhada: o cabeçalho vira o nome das colunas
            cabecalho = [str(v) for v in t.header.values]
            partes.append(pd.DataFrame({c: list(v) for c, v in zip(cabecalho, t.cells.values)}).assign(serie=nome))
            continue
        if t.type == "heatmap" and t.z is not None:
            z = np.asarray([[np.nan if v is None else v for v in linha] for linha in t.z], dtype=float)
            x = list(t.x) if t.x is not None else list(range(z.shape[1]))
            y = list(t.y) if t.y is not None else list(range(z.shape[0]))
            d = pd.DataFrame(z, index=y, columns=x).stack().reset_index()
            d.columns = ["y", "x", "valor"]
            partes.append(d.assign(serie=nome))
            continue
        colunas = {k: _lista(getattr(t, k, None)) for k in ("x", "y", "lon", "lat", "text")}
        colunas = {k: v for k, v in colunas.items() if v}
        if not colunas:
            continue
        n = max(len(v) for v in colunas.values())
        colunas = {k: v for k, v in colunas.items() if len(v) == n}
        d = pd.DataFrame(colunas)
        # Intervalo de confiança, quando o gráfico tem barras de erro
        for eixo in ("x", "y"):
            erro = getattr(t, f"error_{eixo}", None)
            if erro is not None and erro.array is not None and eixo in d:
                mais = np.asarray(erro.array, dtype=float)
                menos = np.asarray(erro.arrayminus if erro.arrayminus is not None else erro.array, dtype=float)
                if len(mais) == n:
                    valor = pd.to_numeric(d[eixo], errors="coerce")
                    d["ic_inf"], d["ic_sup"] = valor - menos, valor + mais
        partes.append(d.assign(serie=nome))
    if not partes:
        return pd.DataFrame({"aviso": ["este gráfico não tem números para mostrar"]})
    d = pd.concat(partes, ignore_index=True)
    if (d["serie"] == "").all():
        return d.drop(columns="serie")
    return d[["serie"] + [c for c in d.columns if c != "serie"]]


def dados_tabela(fig: go.Figure) -> tuple[list, list]:
    d = tabela_da_figura(fig).head(LINHAS_NA_TABELA)
    d = d.map(lambda v: round(v, 4) if isinstance(v, float) else v)
    return d.astype(object).where(d.notna(), None).to_dict("records"), [{"name": c, "id": c} for c in d.columns]


# ---------- layout ----------

def ids(pid: str, modo: str, grupo: str) -> dict:
    base = {"painel": pid, "modo": modo, "grupo": grupo}
    return {t: {"tipo": t, **base} for t in ("grafico", "extra", "tabela", "csv", "png", "download")}


def painel(pid: str, modo: str = "h", valores: dict | None = None, ocultos=(), grupo: str = "") -> html.Div:
    """Layout do painel. Controles em `ocultos` ficam escondidos e seguem um controle global."""
    p = CATALOGO[pid]
    valores = {c.nome: c.padrao for c in p.controles} | {k: v for k, v in (valores or {}).items()
                                                         if k in {c.nome for c in p.controles}}
    i = ids(pid, modo, grupo)
    visiveis, escondidos = [], []
    for c in p.controles:
        comp = componente(c, {"tipo": "ctl", "painel": pid, "nome": c.nome, "modo": modo, "grupo": grupo},
                          valores[c.nome])
        if c.nome in ocultos:
            escondidos.append(comp)
        else:
            visiveis.append(controle(c.rotulo, comp))
    fig = p.figura(**valores)
    filhos = []
    if modo == "x":
        filhos.append(html.Div(p.titulo, className="painel-titulo"))
    if visiveis:
        filhos.append(html.Div(visiveis, className="controles"))
    if escondidos:
        filhos.append(html.Div(escondidos, style={"display": "none"}))
    if p.extra:
        filhos.append(html.Div(p.extra(**valores), id=i["extra"], className="numeros"))
    filhos.append(dcc.Graph(id=i["grafico"], figure=fig,
                            config=CONFIG_GRAFICO | {"toImageButtonOptions": {"filename": pid, "scale": 2}}))
    if modo == "x":
        dados, colunas = dados_tabela(fig)
        filhos += [
            html.Div(className="painel-botoes", children=[
                html.Button("Baixar CSV", id=i["csv"], className="botao"),
                html.Button("Baixar PNG", id=i["png"], className="botao"),
                dcc.Download(id=i["download"]),
            ]),
            dash_table.DataTable(id=i["tabela"], data=dados, columns=colunas, page_size=10,
                                 style_table={"overflowX": "auto"}, style_as_list_view=True,
                                 style_cell={"fontFamily": "inherit", "fontSize": 13, "padding": "4px 8px"},
                                 style_header={"fontWeight": 600, "color": "#666666"}),
        ]
    return html.Div(filhos, className="cartao painel")


def controle_global(nome: str, modo: str = "h", valor=None, grupo: str = "", tipo: str | None = None,
                    rotulo: str | None = None) -> html.Div:
    """Controle que muda o controle de mesmo nome em todos os painéis do grupo."""
    c = CONTROLES[nome]
    comp = componente(c, {"tipo": "global", "nome": nome, "modo": modo, "grupo": grupo},
                      c.padrao if valor is None else valor, tipo)
    return controle(rotulo or c.rotulo, comp)


# ---------- callbacks ----------

def _registrar(p: Painel):
    m = {"modo": MATCH, "grupo": MATCH}
    entradas = [Input({"tipo": "ctl", "painel": p.id, "nome": c.nome, **m}, "value") for c in p.controles]
    estados = [State({"tipo": "ctl", "painel": p.id, "nome": c.nome, **m}, "value") for c in p.controles]
    nomes = [c.nome for c in p.controles]

    if entradas:
        saidas = [Output({"tipo": "grafico", "painel": p.id, **m}, "figure")]
        if p.extra:
            saidas.append(Output({"tipo": "extra", "painel": p.id, **m}, "children"))

        @callback(*saidas, *entradas, prevent_initial_call=True)
        def atualizar(*valores):
            v = dict(zip(nomes, valores))
            fig = p.figura(**v)
            return (fig, p.extra(**v)) if p.extra else fig

        # A tabela só existe no Explorar
        @callback(Output({"tipo": "tabela", "painel": p.id, **m}, "data"),
                  Output({"tipo": "tabela", "painel": p.id, **m}, "columns"),
                  *entradas, prevent_initial_call=True)
        def atualizar_tabela(*valores):
            return dados_tabela(p.figura(**dict(zip(nomes, valores))))

    @callback(Output({"tipo": "download", "painel": p.id, **m}, "data"),
              Input({"tipo": "csv", "painel": p.id, **m}, "n_clicks"), *estados, prevent_initial_call=True)
    def baixar_csv(_, *valores):
        tabela = tabela_da_figura(p.figura(**dict(zip(nomes, valores))))
        return dcc.send_data_frame(tabela.to_csv, f"{p.id}.csv", index=False)


def _registrar_global(nome: str):
    m = {"modo": MATCH, "grupo": MATCH}

    @callback(Output({"tipo": "ctl", "painel": ALL, "nome": nome, **m}, "value"),
              Input({"tipo": "global", "nome": nome, **m}, "value"), prevent_initial_call=True)
    def seguir(valor):
        return [valor] * len(ctx.outputs_list)


# O PNG é gerado no navegador, com o Plotly que o próprio gráfico já carregou
clientside_callback(
    """function(n, fig, id) {
        if (!n || !fig || !window.Plotly) { return window.dash_clientside.no_update; }
        window.Plotly.downloadImage({data: fig.data, layout: fig.layout},
            {format: 'png', filename: id.painel, width: 1200, height: (fig.layout && fig.layout.height) || 500});
        return '';
    }""",
    Output({"tipo": "png", "painel": MATCH, "modo": MATCH, "grupo": MATCH}, "title"),
    Input({"tipo": "png", "painel": MATCH, "modo": MATCH, "grupo": MATCH}, "n_clicks"),
    State({"tipo": "grafico", "painel": MATCH, "modo": MATCH, "grupo": MATCH}, "figure"),
    State({"tipo": "png", "painel": MATCH, "modo": MATCH, "grupo": MATCH}, "id"),
    prevent_initial_call=True,
)

for _p in CATALOGO.values():
    _registrar(_p)
for _nome in CONTROLES:
    _registrar_global(_nome)
