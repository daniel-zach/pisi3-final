import dash
from dash import Input, Output, callback, dcc, html

from src.componentes import cartao, grafico, leitura, pct, tabela
from src.figuras import decimal, ler
from src.figuras_estado import (NOME_PERIODO, PERIODOS, REGIOES, fig_auc, fig_climatologia, fig_compostos,
                                fig_coocorrencia, fig_diferencas, fig_inicio_episodios, fig_limiar_orvalho,
                                fig_mapa_estacoes, fig_umidade_sensores, nome)

dash.register_page(__name__, path="/regioes", name="Estações e regiões", order=2)

resumo_ep = ler("estado_episodios_resumo.csv").set_index(["regiao", "periodo"])
estacoes = ler("estado_estacoes.csv")
aucs = ler("estado_auc.csv")
limiar = ler("estado_limiar_orvalho.csv")
suspeitas = ler("estado_umidade_suspeita.csv")
dif = ler("estado_compostos_diferenca.csv")

VARIAVEIS_COMPOSTOS = ["orvalho_c_desvio", "umid_pct_desvio", "deficit_orvalho_desvio", "temp_c_desvio",
                       "pressao_anom_desvio", "pressao_tend_3h_desvio", "vento_vel_ms_desvio",
                       "vento_u_desvio", "vento_v_desvio", "precip_mm"]


def episodios(periodo: str) -> str:
    return ", ".join(f"{r}: {int(resumo_ep.loc[(r, periodo), 'episodios'])}" for r in REGIOES)


def melhor_auc(regiao: str) -> str:
    g = aucs[(aucs["regiao"] == regiao) & (aucs["periodo"] == "2018-2020")].sort_values("forca", ascending=False)
    linha = g.iloc[0]
    return f"{nome(linha['variavel'])} (AUC {decimal(linha['auc'])})"


def chance_orvalho(regiao: str, abaixo: float, acima: float) -> tuple[str, str]:
    g = limiar[(limiar["regiao"] == regiao) & (limiar["periodo"] == "2018-2020")]
    baixo = g[g["orvalho_min"] < abaixo]
    alto = g[g["orvalho_min"] >= acima]
    return (pct(baixo["horas_evento"].sum() / baixo["horas"].sum(), 2),
            pct(alto["horas_evento"].sum() / alto["horas"].sum(), 1))


# Como dizer cada sinal quando a diferença forte - fraca é positiva ou negativa
SINAIS = {
    "orvalho_c_desvio": ("ar mais úmido (orvalho mais alto)", "ar mais seco (orvalho mais baixo)"),
    "umid_pct_desvio": ("umidade relativa mais alta", "umidade relativa mais baixa"),
    "deficit_orvalho_desvio": ("ar mais longe da saturação", "ar mais perto da saturação"),
    "temp_c_desvio": ("mais quente", "mais frio"),
    "pressao_anom_desvio": ("pressão mais alta", "pressão mais baixa"),
    "pressao_tend_3h_desvio": ("pressão subindo", "pressão caindo"),
    "umid_tend_3h_desvio": ("umidade subindo", "umidade caindo"),
    "vento_vel_ms_desvio": ("vento mais forte", "vento mais fraco"),
    "vento_u_desvio": ("vento menos de leste", "vento mais de leste"),
    "vento_v_desvio": ("vento mais de sul", "vento menos de sul"),
}


def sinais_claros(regiao: str) -> str:
    g = dif[(dif["regiao"] == regiao) & (dif["periodo"] == "2018-2020") & (dif["variavel"] != "precip_mm")]
    g = g[(g["ic_inf"] > 0) | (g["ic_sup"] < 0)].sort_values("diferenca_dp", key=abs, ascending=False)
    return "; ".join(SINAIS[v][0 if d > 0 else 1] for v, d in zip(g["variavel"], g["diferenca"])) or "nenhum"


def mes_ano(texto: str) -> str:
    # "2019-02" vira "fev/2019"
    meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    ano, mes = texto.split("-")
    return f"{meses[int(mes) - 1]}/{ano}"


seco = {r: pct(resumo_ep.loc[(r, "2018-2020"), "pct_comeca_no_seco"]) for r in REGIOES}
orv_interior = chance_orvalho("Sertão", 18, 20)
orv_agreste = chance_orvalho("Agreste", 18, 20)
cabrobo = suspeitas.iloc[0] if len(suspeitas) else None

layout = html.Div([
    html.H1("Chuva forte nas regiões de Pernambuco"),
    html.P("O que acontece antes da chuva forte nas 13 estações do estado, separadas em Litoral/Mata, Agreste e "
           "Sertão. Os padrões foram procurados em 2018-2020 e conferidos em 2021-2024, para que os anos de teste "
           "não influenciem o que foi encontrado.", className="lead"),
    html.Div(className="controles", children=[
        html.Div([html.Div("Período dos gráficos", className="controle-rotulo"),
                  dcc.RadioItems(id="estado-periodo", value="2018-2020", inline=True,
                                 options=[{"label": NOME_PERIODO[p], "value": p} for p in PERIODOS])]),
    ]),

    html.H2("1. As estações"),
    leitura(f"Episódios de chuva forte em 2018-2020 — {episodios('2018-2020')}. Em 2021-2024 — "
            f"{episodios('2021-2024')}. O Recife sozinho tem mais episódios que o Agreste inteiro; o Sertão "
            "tem muitas estações e episódios curtos e intensos."),
    cartao(grafico(id="estado-mapa")),

    html.H2("2. Quando chove forte"),
    leitura("Cada região tem a sua estação chuvosa e o seu horário. No Litoral, a chuva forte vem de abril a "
            "julho, à noite e de madrugada, o padrão das chuvas que chegam do oceano com os ventos de leste. No "
            "Sertão, vem de dezembro a abril, da tarde à noite, o horário típico das tempestades formadas pelo "
            "calor do dia. O Agreste fica no meio: fevereiro a abril, à tarde."),
    cartao(grafico(id="estado-climatologia")),

    html.H2("3. Como a chuva forte começa"),
    leitura(f"Só {seco['Litoral/Mata']} dos episódios do Litoral começam sem chuva nas 6 horas anteriores, "
            f"contra {seco['Agreste']} no Agreste e {seco['Sertão']} no Sertão. No Litoral a chuva forte é "
            "quase sempre uma chuva que já caía e engrossou; no interior ela aparece de repente, e é também "
            "mais intensa."),
    cartao(grafico(id="estado-inicio")),

    html.H2("4. O que vem antes"),
    leitura("Aqui entram só as chuvas que começam depois de 6 horas secas. Cada início é classificado pelo que "
            "acontece depois: vira forte (chuva forte em até 3 horas) ou fica fraca (nenhuma chuva forte nas "
            "12 horas seguintes). As curvas mostram, hora a hora, o quanto cada variável estava acima ou abaixo "
            "do normal daquela estação, mês e hora."),
    cartao(
        html.Div(className="controles", children=[
            html.Div([html.Div("Variável", className="controle-rotulo"),
                      dcc.Dropdown(id="estado-variavel", value="orvalho_c_desvio", clearable=False,
                                   style={"width": 440, "maxWidth": "100%"},
                                   options=[{"label": nome(v), "value": v} for v in VARIAVEIS_COMPOSTOS])]),
        ]),
        grafico(id="estado-compostos"),
    ),
    leitura([html.B("Sinais claros nas 6 horas antes (2018-2020). "),
             html.Br(), f"Litoral/Mata: {sinais_claros('Litoral/Mata')}.",
             html.Br(), f"Agreste: {sinais_claros('Agreste')}.",
             html.Br(), f"Sertão: {sinais_claros('Sertão')}."]),
    leitura("Em todo o estado, a chuva que vira forte encontra o ar mais úmido que o normal (ponto de orvalho "
            "mais alto) e o vento de leste mais fraco. No interior, o alísio de sudeste perde também a "
            "componente de sul e, no Sertão, o vento acalma e a pressão cai. No Agreste, o dia está mais quente "
            "que o normal: calor e umidade juntos são o combustível das tempestades de fim de tarde."),
    cartao(grafico(id="estado-diferencas")),

    html.H2("5. Quais medições separam as horas que antecedem chuva forte"),
    leitura(f"Agora olhando todas as horas, inclusive as em que já chovia. A medição que melhor separa sozinha "
            f"é: no Litoral/Mata, {melhor_auc('Litoral/Mata')}; no Agreste, {melhor_auc('Agreste')}; no Sertão, "
            f"{melhor_auc('Sertão')}. No interior, a quantidade de água no ar vale mais do que a chuva recente; "
            "no Litoral é o contrário. A ordem das variáveis se repete em 2021-2024 (losangos), então os padrões "
            "não são acaso. A pressão sozinha quase não ajuda em nenhuma região."),
    cartao(grafico(fig_auc())),

    html.H2("6. Sem ar úmido não há chuva forte"),
    leitura(f"Com ponto de orvalho abaixo de 18 °C, a chance de chuva forte nas próximas 3 horas é de "
            f"{orv_interior[0]} das horas no Sertão e {orv_agreste[0]} no Agreste. A partir de 20 °C ela sobe "
            f"para {orv_interior[1]} e {orv_agreste[1]}. No Litoral o ar quase nunca fica abaixo de 20 °C, e "
            "o salto acontece mais acima, entre 21 e 22 °C."),
    cartao(grafico(id="estado-limiar")),

    html.H2("7. Regiões que chovem juntas"),
    leitura("Quando o Agreste tem chuva forte, a chance de também haver no Litoral ou no Sertão no mesmo dia fica "
            "cerca de 4 vezes maior. Litoral e Sertão quase não se influenciam: são sistemas de tempo diferentes, "
            "e o Agreste fica no caminho dos dois."),
    cartao(
        html.Div(className="controles", children=[
            html.Div([html.Div("Comparar com", className="controle-rotulo"),
                      dcc.RadioItems(id="estado-quando", value="mesmo dia", inline=True,
                                     options=[{"label": "o mesmo dia", "value": "mesmo dia"},
                                              {"label": "o dia seguinte", "value": "dia seguinte"}])]),
        ]),
        grafico(id="estado-coocorrencia"),
    ),

    html.H2("8. Qualidade da umidade nas outras estações"),
    leitura(("A umidade de cada estação foi comparada com a das vizinhas, mês a mês. "
             + (f"O sensor de Cabrobó falhou de {mes_ano(cabrobo['inicio'])} a {mes_ano(cabrobo['fim'])}, "
                f"chegando a marcar "
                f"{decimal(abs(cabrobo['desvio_medio']), 0)} pontos abaixo do esperado em média; nesse período a "
                "umidade, o orvalho e o déficit de Cabrobó foram descartados. "
                if cabrobo is not None else "Nenhuma estação passou do limite. ")
             + "A umidade do Recife depois da deriva de 2021 também ficou de fora.")),
    cartao(grafico(fig_umidade_sensores())),

    html.H2("O que isso muda na previsão"),
    html.Ul(className="leitura", children=[
        html.Li("O ponto de orvalho medido, e não só o desvio do normal, precisa entrar no modelo: no interior ele "
                "é a variável que mais separa as horas de chuva forte."),
        html.Li("A direção do vento ajuda no interior, onde os anemômetros funcionaram. No Recife ele continua de "
                "fora por causa do buraco de 2019-2020."),
        html.Li("Os padrões mudam de região para região (chuva recente no Litoral, umidade e vento no interior), "
                "então o modelo com todas as estações precisa saber a região ou a estação."),
        html.Li("A falha de umidade de Cabrobó precisa ser tratada no pré-processamento antes de treinar com todas "
                "as estações."),
    ]),
])


@callback(Output("estado-mapa", "figure"), Output("estado-climatologia", "figure"),
          Output("estado-inicio", "figure"), Output("estado-diferencas", "figure"),
          Output("estado-limiar", "figure"), Input("estado-periodo", "value"))
def atualizar_periodo(periodo):
    return (fig_mapa_estacoes(periodo), fig_climatologia(periodo), fig_inicio_episodios(periodo),
            fig_diferencas(periodo), fig_limiar_orvalho(periodo))


@callback(Output("estado-compostos", "figure"), Input("estado-variavel", "value"), Input("estado-periodo", "value"))
def atualizar_compostos(variavel, periodo):
    return fig_compostos(variavel, periodo)


@callback(Output("estado-coocorrencia", "figure"), Input("estado-periodo", "value"), Input("estado-quando", "value"))
def atualizar_coocorrencia(periodo, quando):
    return fig_coocorrencia(periodo, quando)
