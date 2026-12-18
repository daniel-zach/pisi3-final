"""Simulação de contrafactuais: parte de uma hora real da base, deixa mudar
qualquer variável que entra nos modelos e mostra a previsão antes e depois.

Nada é treinado aqui: os modelos são os exportados por src.exportar_modelos
e rodam pelo src.motor. A mesma tela aparece na Pesquisa (/simulacao) e no
Explorar (aba Simulação); o "modo" no id separa as duas.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, MATCH, Input, Output, State, callback, ctx, dcc, html, no_update

from src import motor
from src.componentes import controle, pct
from src.figuras import CINZA, DESTAQUE, TEXTO, estilo
from src.figuras_dados import base, estacoes

# Variável: (rótulo, unidade). A hora e o mês viram seno e cosseno dentro do motor.
GRUPOS = {
    "Chuva já caída": {
        "precip_mm": ("na última hora", "mm"), "precip_3h": ("nas últimas 3 h", "mm"),
        "precip_6h": ("nas últimas 6 h", "mm"), "precip_24h": ("nas últimas 24 h", "mm"),
    },
    "Umidade e temperatura": {
        "umid_pct": ("umidade relativa", "%"), "umid_tend_3h": ("variação da umidade em 3 h", "pontos"),
        "temp_c": ("temperatura", "°C"), "orvalho_c": ("ponto de orvalho", "°C"),
        "deficit_orvalho": ("déficit de orvalho", "°C"),
    },
    "Pressão e sol": {
        "pressao_anom": ("pressão (desvio da média da estação)", "hPa"),
        "pressao_tend_3h": ("variação da pressão em 3 h", "hPa"),
        "radiacao_kjm2": ("radiação solar na hora", "kJ/m²"),
    },
    "Quando": {"hora_local": ("hora local", "0 a 23"), "mes": ("mês", "1 a 12")},
    "Vento (só no modelo ampliado)": {
        "vento_vel_ms": ("velocidade", "m/s"), "vento_u": ("leste-oeste (+ = de oeste)", "m/s"),
        "vento_v": ("norte-sul (+ = de sul)", "m/s"),
    },
}
NUMERICAS = [v for g in GRUPOS.values() for v in g]
VARIAVEIS = NUMERICAS + ["regiao"]
ROTULO = {v: r for g in GRUPOS.values() for v, (r, _) in g.items()} | {"regiao": "região"}
PADRAO = ("A301", "2021-05-13", 2)   # 2 h antes de um episódio do teste que os modelos alertaram
NOME_ALGORITMO = {"logistica": "logística", "xgboost": "XGBoost"}


def nome_modelo(nome: str, curto: bool = False) -> str:
    m = motor.info(nome)
    variaveis = {"todas": "", "sem umidade": ", sem umidade"}.get(m["variaveis"], ", com vento e região")
    treino = "PE" if curto and m["treino"] == "Pernambuco" else m["treino"]
    return f"{treino} · {NOME_ALGORITMO[m['algoritmo']]}{variaveis}"


# ---------- dados ----------

def hora_real(codigo: str, data: str, hora: int) -> dict | None:
    b = base()
    momento = pd.Timestamp(data) + pd.Timedelta(hours=int(hora))
    linha = b[(b["codigo"] == codigo) & (b["datahora_local"] == momento)]
    if linha.empty:
        return None
    r = linha.iloc[0]
    valores = {v: (None if pd.isna(r[v]) else round(float(r[v]), 2)) for v in NUMERICAS}
    valores["regiao"] = str(r["regiao"])
    valores["alvo"] = int(r["alvo"])
    valores["chuva_prox_3h"] = None if pd.isna(r["chuva_prox_3h"]) else float(r["chuva_prox_3h"])
    return valores


@lru_cache(maxsize=None)
def datas(codigo: str) -> tuple[str, str]:
    d = base().loc[base()["codigo"] == codigo, "datahora_local"]
    return d.min().strftime("%Y-%m-%d"), d.max().strftime("%Y-%m-%d")


@lru_cache(maxsize=None)
def faixas(treino: str) -> pd.DataFrame:
    # 1% e 99% de cada variável nas horas de treino do modelo (2018-19)
    b = base()
    b = b[b["divisao"] == "treino"]
    if treino == "Recife":
        b = b[b["codigo"] == "A301"]
    return b[NUMERICAS].quantile([0.01, 0.99]).T.set_axis(["p01", "p99"], axis=1)


def linha(valores: dict) -> pd.DataFrame:
    d = {v: [np.nan if valores.get(v) is None else valores[v]] for v in NUMERICAS}
    d["regiao"] = [valores.get("regiao") or "Litoral/Mata"]
    return pd.DataFrame(d)


def prever_todos(valores: dict) -> dict:
    d = linha(valores)
    return {n: float(motor.prever(n, d)[0]) for n in motor.modelos()}


# ---------- avisos ----------

def umidade_magnus(temp: float, orvalho: float) -> float:
    a, b = 17.625, 243.04
    return 100 * np.exp(a * orvalho / (b + orvalho)) / np.exp(a * temp / (b + temp))


def avisos(v: dict, principal: str, original: dict) -> list[str]:
    """Combinações que não fecham entre si ou que o treino quase não viu.
    Não impedem a conta: só avisam que o modelo está fora do que conhece."""
    saida = []
    falta = [ROTULO[c] for c in motor.info(principal)["colunas"] if c in NUMERICAS and v.get(c) is None]
    if falta:
        saida.append(f"Sem previsão do modelo escolhido: falta {', '.join(falta)}.")
    chuva = [v.get(c) for c in ["precip_mm", "precip_3h", "precip_6h", "precip_24h"]]
    if None not in chuva and any(a > b + 1e-9 for a, b in zip(chuva, chuva[1:])):
        saida.append("A chuva de uma janela menor passou da de uma janela maior (1 h ≤ 3 h ≤ 6 h ≤ 24 h).")
    t, o, d, u = (v.get(c) for c in ["temp_c", "orvalho_c", "deficit_orvalho", "umid_pct"])
    if None not in (t, o):
        if o > t + 0.05:
            saida.append("O ponto de orvalho está acima da temperatura, o que não acontece no ar.")
        if d is not None and abs((t - o) - d) > 0.15:
            saida.append(f"O déficit de orvalho deveria ser temperatura − orvalho ({t - o:.1f} °C).".replace(".", ",", 1))
        if u is not None and o <= t and abs(umidade_magnus(t, o) - u) > 5:
            saida.append(f"Com essa temperatura e esse ponto de orvalho, a umidade seria ~{umidade_magnus(t, o):.0f}%.")
    f = faixas(motor.info(principal)["treino"])
    # Só nas variáveis mudadas: a hora real pode ter valores raros, e isso não é escolha de quem simula
    fora = [ROTULO[c] for c in motor.info(principal)["colunas"]
            if c in f.index and v.get(c) is not None and v.get(c) != original.get(c)
            and not f.loc[c, "p01"] <= v[c] <= f.loc[c, "p99"]]
    if fora:
        saida.append(f"Fora do que o treino viu em 98% das horas: {', '.join(fora)}.")
    return saida


# ---------- resultado ----------

def figura(original: dict, alterado: dict) -> go.Figure:
    nomes = list(motor.modelos())[::-1]
    y = [nome_modelo(n, curto=True) for n in nomes]
    fig = go.Figure()
    for rotulo, probs, cor in [("hora real", original, CINZA), ("com as mudanças", alterado, DESTAQUE)]:
        x = [probs[n] * 100 if probs[n] == probs[n] else None for n in nomes]
        fig.add_trace(go.Bar(
            y=y, x=x, orientation="h", name=rotulo, marker=dict(color=cor, cornerradius=3),
            text=["sem previsão" if v is None else f"{v:.1f}%".replace(".", ",") for v in x],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>" + rotulo + ": %{x:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(
        y=y, x=[motor.limiar(n) * 100 for n in nomes], mode="markers", name="limiar de alerta",
        marker=dict(symbol="line-ns", size=22, line=dict(width=3, color=TEXTO)),
        hovertemplate="%{y}<br>limiar: %{x:.1f}%<extra></extra>"))
    maximo = max([v * 100 for v in list(original.values()) + list(alterado.values()) if v == v] + [20])
    fig.update_xaxes(title_text="probabilidade (%)", range=[0, maximo * 1.2])
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.05)
    fig.update_layout(margin=dict(r=20))
    return estilo(fig, "Probabilidade de chuva forte nas 3 horas seguintes",
                  "Passou do traço preto (limiar), dá alerta. PE: treinado com as 13 estações.", 560)


def frase(nome: str, antes: float, depois: float) -> list:
    lim = motor.limiar(nome)
    if depois != depois:
        return [html.B(nome_modelo(nome)), ": sem previsão com esses valores (falta alguma variável)."]
    texto_antes = "sem previsão" if antes != antes else pct(antes, 1)
    a, b = antes == antes and antes >= lim, depois >= lim
    efeito = ("o alerta dispara" if b and not a else "o alerta some" if a and not b else
              "continua com alerta" if b else "continua sem alerta")
    return [html.B(nome_modelo(nome)), f": {texto_antes} → ", html.B(pct(depois, 1)),
            f" (limiar {pct(lim, 1)}): {efeito}."]


# ---------- layout ----------

def _id(tipo: str, modo: str, **extra) -> dict:
    return {"tipo": tipo, "modo": modo, **extra}


def campo(var: str, modo: str, valor, rotulo: str, unidade: str) -> html.Div:
    return html.Div(className="sim-campo", children=[
        html.Label([rotulo, html.Span(f" ({unidade})", className="sim-unidade")]),
        dcc.Input(id=_id("sim-var", modo, var=var), type="number", value=valor, step="any", debounce=True,
                  className="campo-numero"),
        html.Div(id=_id("sim-real", modo, var=var), className="sim-real"),
    ])


def layout(modo: str = "h") -> html.Div:
    codigo, data, hora = PADRAO
    valores = hora_real(codigo, data, hora)
    e = estacoes()
    inicio, fim = datas(codigo)
    grupos = []
    for titulo, itens in GRUPOS.items():
        filhos = [campo(v, modo, valores[v], r, u) for v, (r, u) in itens.items()]
        if titulo.startswith("Vento"):
            filhos.append(html.Div(className="sim-campo sim-campo-largo", children=[
                html.Label("região"),
                dcc.Dropdown(id=_id("sim-var", modo, var="regiao"), value=valores["regiao"], clearable=False,
                             options=["Litoral/Mata", "Agreste", "Sertão"]),
                html.Div(id=_id("sim-real", modo, var="regiao"), className="sim-real"),
            ]))
        grupos.append(html.Fieldset([html.Legend(titulo), *filhos], className="sim-grupo"))
    return html.Div(className="simulacao", children=[
        html.Div(className="cartao", children=[
            html.Div("Ponto de partida: uma hora real", className="painel-titulo"),
            html.Div(className="controles", children=[
                controle("Estação", dcc.Dropdown(id=_id("sim-estacao", modo), value=codigo, clearable=False,
                                                 style={"width": 240},
                                                 options=[{"label": f"{n} · {r}", "value": c} for c, n, r in
                                                          zip(e["codigo"], e["nome"], e["regiao"])])),
                controle("Data", dcc.DatePickerSingle(id=_id("sim-data", modo), date=data, min_date_allowed=inicio,
                                                      max_date_allowed=fim, display_format="DD/MM/YYYY")),
                controle("Hora", dcc.Dropdown(id=_id("sim-hora", modo), value=hora, clearable=False,
                                              style={"width": 90}, options=[{"label": f"{h} h", "value": h}
                                                                            for h in range(24)])),
                html.Div(className="sim-botoes", children=[
                    html.Button("Carregar esta hora", id=_id("sim-carregar", modo), className="botao"),
                    html.Button("Voltar aos valores reais", id=_id("sim-restaurar", modo), className="botao"),
                ]),
            ]),
            html.Div(id=_id("sim-origem", modo), className="nota", children=descricao(valores, codigo, data, hora)),
        ]),
        dcc.Store(id=_id("sim-original", modo), data=valores),
        html.Div(className="sim-corpo", children=[
            html.Div(grupos, className="sim-entradas"),
            html.Div(className="sim-saida", children=[
                controle("Modelo em destaque", dcc.Dropdown(
                    id=_id("sim-modelo", modo), value="recife__logistica", clearable=False,
                    options=[{"label": nome_modelo(n), "value": n} for n in motor.modelos()])),
                html.P(id=_id("sim-frase", modo), className="resposta sim-frase"),
                html.Ul(id=_id("sim-avisos", modo), className="sim-avisos"),
                dcc.Graph(id=_id("sim-grafico", modo), config={"displaylogo": False}),
            ]),
        ]),
    ])


def descricao(v: dict | None, codigo: str, data: str, hora: int) -> str:
    nome = estacoes().set_index("codigo").loc[codigo, "nome"]
    quando = f"{pd.Timestamp(data):%d/%m/%Y} às {int(hora)} h"
    if v is None:
        return f"{nome} não tem dados em {quando}. Escolha outra hora."
    chuva = "sem medição" if v["chuva_prox_3h"] is None else f"{v['chuva_prox_3h']:.1f} mm".replace(".", ",")
    veio = "houve chuva forte" if v["alvo"] == 1 else "não houve chuva forte"
    return f"{nome}, {quando}. Nas 3 horas seguintes caíram {chuva}: {veio}."


# ---------- callbacks ----------

@callback(Output(_id("sim-data", MATCH), "min_date_allowed"), Output(_id("sim-data", MATCH), "max_date_allowed"),
          Input(_id("sim-estacao", MATCH), "value"), prevent_initial_call=True)
def limitar_datas(codigo):
    return datas(codigo)


@callback(Output(_id("sim-var", MATCH, var=ALL), "value"), Output(_id("sim-original", MATCH), "data"),
          Output(_id("sim-origem", MATCH), "children"),
          Input(_id("sim-carregar", MATCH), "n_clicks"), Input(_id("sim-restaurar", MATCH), "n_clicks"),
          State(_id("sim-estacao", MATCH), "value"), State(_id("sim-data", MATCH), "date"),
          State(_id("sim-hora", MATCH), "value"), State(_id("sim-original", MATCH), "data"),
          prevent_initial_call=True)
def carregar(_, __, codigo, data, hora, original):
    variaveis = [o["id"]["var"] for o in ctx.outputs_list[0]]
    if ctx.triggered_id["tipo"] == "sim-restaurar":
        return [original.get(v) for v in variaveis], no_update, no_update
    valores = hora_real(codigo, (data or "")[:10], hora) if data else None
    if valores is None:
        return [no_update] * len(variaveis), no_update, descricao(None, codigo, data, hora)
    return [valores.get(v) for v in variaveis], valores, descricao(valores, codigo, data, hora)


@callback(Output(_id("sim-grafico", MATCH), "figure"), Output(_id("sim-frase", MATCH), "children"),
          Output(_id("sim-avisos", MATCH), "children"),
          Output(_id("sim-var", MATCH, var=ALL), "className"), Output(_id("sim-real", MATCH, var=ALL), "children"),
          Input(_id("sim-var", MATCH, var=ALL), "value"), Input(_id("sim-original", MATCH), "data"),
          Input(_id("sim-modelo", MATCH), "value"))
def calcular(valores, original, principal):
    variaveis = [i["id"]["var"] for i in ctx.inputs_list[0]]
    alterado = dict(zip(variaveis, valores))
    antes, depois = prever_todos(original), prever_todos(alterado)
    mudou = [alterado[v] != original.get(v) for v in variaveis]
    classes = ["campo-numero sim-mudou" if m else "campo-numero" for m in mudou]
    reais = [(f"real: {'—' if original.get(v) is None else original[v]}".replace(".", ",") if m else "")
             for v, m in zip(variaveis, mudou)]
    lista = [html.Li(a) for a in avisos(alterado, principal, original)]
    return figura(antes, depois), frase(principal, antes[principal], depois[principal]), lista, classes, reais
