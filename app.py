"""Dashboard do projeto: previsão de chuva forte em Pernambuco.

Lê só os artefatos pré-calculados em artefatos/, então não precisa dos dados
brutos nem dos modelos para rodar.

Uso local: python app.py   (abre em http://127.0.0.1:8050)
"""
import dash
from dash import Dash, Input, Output, dcc, html

app = Dash(__name__, use_pages=True, pages_folder="paginas", title="Chuva forte em Pernambuco",
           suppress_callback_exceptions=True)
server = app.server   # usado pelo gunicorn, se o deploy for fora do Plotly Cloud

app.layout = html.Div([
    dcc.Location(id="url"),
    html.Header(className="cabecalho", children=html.Div(className="cabecalho-interno", children=[
        dcc.Link(className="marca", href="/", children=[
            html.Span("Chuva forte em Pernambuco", className="marca-titulo"),
            html.Span("regiões, regimes meteorológicos, outliers e previsão · dados do INMET", className="marca-sub"),
        ]),
        html.Nav(id="menu", className="menu"),
    ])),
    html.Main(dash.page_container, className="conteudo"),
    html.Footer(className="rodape", children=[
        "Dados: estações automáticas do INMET em Pernambuco (2018 a jun/2024). ",
        "Projeto de Machine Learning da disciplina PISI3.",
    ]),
])


@app.callback(Output("menu", "children"), Input("url", "pathname"))
def marcar_pagina_atual(caminho):
    return [dcc.Link(p["name"], href=p["relative_path"],
                     className="menu-link ativo" if p["relative_path"] == caminho else "menu-link")
            for p in dash.page_registry.values()]


if __name__ == "__main__":
    app.run(debug=True)
