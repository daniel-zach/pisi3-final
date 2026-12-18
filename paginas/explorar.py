from urllib.parse import urlencode

import dash
from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, dcc, html

from src.catalogo import ABAS, CATALOGO, CONTROLES, GLOBAIS, abas_existentes
from src.componentes import controle
from src.paineis import componente, painel
from src.simulacao import layout as simulacao

dash.register_page(__name__, path="/explorar", path_template="/explorar/<aba>", name="Explorar",
                   title="Explorar · Chuva forte em Pernambuco")

GLOBAL = {"tipo": "global", "modo": "x", "grupo": ""}
CTL = {"tipo": "ctl", "modo": "x", "grupo": ""}


def consulta(valores: dict) -> str:
    # Só o que difere do padrão vai para o link, para ele ficar curto
    limpos = {}
    for k, v in valores.items():
        nome = k.split(".")[-1]
        if v is None or v == CONTROLES[nome].padrao:
            continue
        limpos[k] = ",".join(map(str, v)) if isinstance(v, list) else v
    return "?" + urlencode(limpos) if limpos else ""


def layout(aba: str | None = None, **query):
    existentes = abas_existentes()
    aba = aba if aba in existentes else existentes[0]
    paineis = [p for p in CATALOGO.values() if p.aba == aba]
    usados = [g for g in GLOBAIS if any(g in {c.nome for c in p.controles} for p in paineis)]
    globais = {g: CONTROLES[g].converter(query[g]) if g in query else CONTROLES[g].padrao for g in GLOBAIS}
    filtros = [controle(CONTROLES[g].rotulo, componente(CONTROLES[g], {**GLOBAL, "nome": g}, globais[g]))
               for g in usados]
    return html.Div(className="explorar", children=[
        html.Aside(className="lateral", children=[
            html.Div("Filtros", className="lateral-titulo"),
            *(filtros or [html.P("Esta aba não tem filtros gerais.", className="nota")]),
            html.Div("Link desta tela", className="lateral-titulo"),
            html.Div(className="link-tela", children=[
                dcc.Clipboard(target_id="x-link-texto", title="copiar"),
                html.Code(id="x-link-texto"),
            ]),
            dcc.Store(id="x-consulta"),
            # Filtros que esta aba não usa, guardados para não se perderem ao trocar de aba
            dcc.Store(id="x-outros-filtros", data={g: globais[g] for g in GLOBAIS if g not in usados}),
        ]),
        html.Div(className="explorar-principal", children=[
            html.Nav(className="abas", children=[
                dcc.Link(ABAS[a][0], id={"tipo": "aba", "aba": a},
                         href=dash.get_relative_path(f"/explorar/{a}") + consulta({g: globais[g] for g in GLOBAIS}),
                         className="aba ativa" if a == aba else "aba")
                for a in existentes
            ]),
            *([simulacao("x")] if aba == "simulacao" else []),
            *[painel(p.id, "x", valores=globais | {c.nome: c.converter(query[f"{p.id}.{c.nome}"])
                                                    for c in p.controles if f"{p.id}.{c.nome}" in query},
                     ocultos=GLOBAIS) for p in paineis],
        ]),
    ])


@callback(Output({"tipo": "aba", "aba": ALL}, "href"), Output("x-consulta", "data"),
          Input({**GLOBAL, "nome": ALL}, "value"), Input({**CTL, "painel": ALL, "nome": ALL}, "value"),
          State("x-outros-filtros", "data"))
def atualizar_links(valores_globais, valores_paineis, outros):
    globais = (outros or {}) | {i["id"]["nome"]: v for i, v in zip(ctx.inputs_list[0], valores_globais)}
    locais = {f"{i['id']['painel']}.{i['id']['nome']}": v for i, v in zip(ctx.inputs_list[1], valores_paineis)
              if i["id"]["nome"] not in GLOBAIS}
    hrefs = [dash.get_relative_path(f"/explorar/{s['id']['aba']}") + consulta(globais) for s in ctx.outputs_list[0]]
    return hrefs, consulta(globais | locais)


# O endereço completo depende de onde o app está publicado, então é montado no navegador
clientside_callback(
    "function(q) { return window.location.origin + window.location.pathname + (q || ''); }",
    Output("x-link-texto", "children"), Input("x-consulta", "data"),
)
