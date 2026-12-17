"""Pedaços de layout repetidos nas páginas do dashboard."""
import plotly.graph_objects as go
from dash import dcc, html

CONFIG_GRAFICO = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def grafico(fig: go.Figure | None = None, id: str | None = None) -> dcc.Graph:
    kw = {"id": id} if id else {}
    return dcc.Graph(figure=fig, config=CONFIG_GRAFICO, **kw)


def cartao(*filhos) -> html.Div:
    return html.Div(list(filhos), className="cartao")


def leitura(texto) -> html.P:
    return html.P(texto, className="leitura")


def numero(valor: str, rotulo: str) -> html.Div:
    return html.Div([html.Div(valor, className="numero-valor"), html.Div(rotulo, className="numero-rotulo")],
                    className="numero")


def inteiro(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def pct(x: float, casas: int = 0) -> str:
    return f"{x * 100:.{casas}f}%".replace(".", ",")


def tabela(cabecalho: list[str], linhas: list[list]) -> html.Table:
    return html.Table([html.Thead(html.Tr([html.Th(c) for c in cabecalho])),
                       html.Tbody([html.Tr([html.Td(v) for v in linha]) for linha in linhas])],
                      className="tabela")
