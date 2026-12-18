"""Dashboard do projeto: previsão de chuva forte em Pernambuco.

Dois modos: Pesquisa (as páginas em ordem, com texto) e Explorar (abas com
todos os gráficos e controles). Lê só os artefatos pré-calculados em
artefatos/, não precisa dos dados brutos nem dos modelos para rodar.

Uso local: python app.py   (abre em http://127.0.0.1:8050)
"""
import dash
from dash import Dash, Input, Output, ctx, dcc, html, no_update

from src.catalogo import ABAS, abas_existentes
from src.narrativa import ATOS, paginas

app = Dash(__name__, use_pages=True, pages_folder="paginas", title="Chuva forte em Pernambuco",
           suppress_callback_exceptions=True)
server = app.server   # usado pelo gunicorn, se o deploy for fora do Plotly Cloud

app.layout = html.Div(id="corpo", className="modo-pesquisa", children=[
    dcc.Location(id="url", refresh="callback-nav"),
    html.Header(className="cabecalho", children=html.Div(className="cabecalho-interno", children=[
        html.Div(className="cabecalho-topo", children=[
            dcc.Link(className="marca", href="/", children=[
                html.Span("Chuva forte em Pernambuco", className="marca-titulo"),
                html.Span("o que os dados do INMET mostram e até onde dá para prever", className="marca-sub"),
            ]),
            html.Div(className="modo", children=[
                dcc.RadioItems(id="modo", value="pesquisa", inline=True, className="modo-chave",
                               options=[{"label": "Pesquisa", "value": "pesquisa"},
                                        {"label": "Explorar", "value": "explorar"}]),
            ]),
        ]),
        html.Nav(id="menu", className="menu"),
    ])),
    html.Main([dash.page_container, html.Nav(id="navegacao", className="navegacao")], className="conteudo"),
    html.Footer(className="rodape", children=[
        "Dados: estações automáticas do INMET em Pernambuco (2018 a jun/2024). ",
        "Projeto de Machine Learning da disciplina PISI3.",
    ]),
])


def no_explorar(caminho: str | None) -> bool:
    return (dash.strip_relative_path(caminho or "/") or "").startswith("explorar")


def destino(caminho: str | None, modo: str) -> str:
    # Mesmo tema no outro modo: a página Previsão vira a aba Previsão, e vice-versa
    partes = (dash.strip_relative_path(caminho or "/") or "").split("/")
    if modo == "explorar":
        aba = next((a for a, (_, pagina) in ABAS.items() if pagina.strip("/") == partes[0]), None)
        aba = aba if aba in abas_existentes() else abas_existentes()[0]
        return dash.get_relative_path(f"/explorar/{aba}")
    aba = partes[1] if len(partes) > 1 else abas_existentes()[0]
    pagina = ABAS.get(aba, (None, "/"))[1]
    existe = any(p["path"] == pagina for p in dash.page_registry.values())
    return dash.get_relative_path(pagina if existe else "/")


@app.callback(Output("modo", "value"), Output("url", "pathname"), Output("corpo", "className"),
              Input("url", "pathname"), Input("modo", "value"))
def trocar_modo(caminho, modo):
    if ctx.triggered_id == "modo":
        return no_update, destino(caminho, modo), no_update
    atual = "explorar" if no_explorar(caminho) else "pesquisa"
    return atual, no_update, f"modo-{atual}"


def pagina_atual(lista: list[dict], caminho: str) -> int | None:
    return next((i for i, p in enumerate(lista) if p["href"] == caminho), None)


@app.callback(Output("menu", "children"), Input("url", "pathname"))
def montar_menu(caminho):
    # Só a Pesquisa tem os atos; um grupo por ato, e os atos já vistos ficam marcados como progresso
    if no_explorar(caminho):
        return []
    lista = paginas()
    i = pagina_atual(lista, caminho)
    ato_atual = lista[i]["numero_ato"] if i is not None else 0
    grupos = []
    for numero, (ato, _) in enumerate(ATOS, start=1):
        links = [dcc.Link(p["menu"], href=p["href"], title=p["pergunta"],
                          className="menu-link ativo" if j == i else "menu-link")
                 for j, p in enumerate(lista) if p["numero_ato"] == numero]
        if not links:
            continue
        estado = "atual" if numero == ato_atual else "feito" if numero < ato_atual else ""
        grupos.append(html.Div(className=f"ato {estado}", children=[
            html.Div(f"{numero}. {ato}", className="ato-nome"),
            html.Div(links, className="ato-links"),
        ]))
    return grupos


@app.callback(Output("navegacao", "children"), Input("url", "pathname"))
def montar_navegacao(caminho):
    lista = paginas()
    i = pagina_atual(lista, caminho)
    if i is None:
        return []
    anterior = lista[i - 1] if i > 0 else None
    proxima = lista[i + 1] if i + 1 < len(lista) else None
    return [
        dcc.Link(className="nav-card", href=anterior["href"], children=[
            html.Span("← Anterior", className="nav-rotulo"), html.Span(anterior["pergunta"])])
        if anterior else html.Div(),
        dcc.Link(className="nav-card nav-proxima", href=proxima["href"], children=[
            html.Span("Próxima →", className="nav-rotulo"), html.Span(proxima["pergunta"])])
        if proxima else html.Div(),
    ]


if __name__ == "__main__":
    app.run(debug=True)
