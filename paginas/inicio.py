import dash
import pandas as pd
from dash import dcc, html

from src.componentes import inteiro, numero, pct
from src.figuras import ler, ler_json

dash.register_page(__name__, path="/", name="Início", order=0)

regimes = ler("recife_regimes.parquet")
resumo = ler_json("clusters_resumo.json")
estacoes = ler("estado_estacoes.csv")
episodios = ler("estado_episodios_resumo.csv")
por_regiao = estacoes.drop_duplicates("codigo")["regiao"].value_counts()
deriva = ler_json("eda_deriva_resumo.json")
inicio_deriva = pd.Timestamp(deriva["inicio_deriva"])

layout = html.Div([
    html.H1("Previsão de chuva forte em Pernambuco"),
    html.P("Dados horários das estações automáticas do INMET em Pernambuco são usados para entender quando e "
           "como chove forte no Litoral, no Agreste e no Sertão, descobrir regimes meteorológicos e prever "
           "se vai chover forte (10 mm ou mais) nas próximas 3 horas. Os regimes e os outliers são estudados "
           "na estação do Recife, a que mais registra chuva forte no estado.", className="lead"),

    html.H2("O estado"),
    html.Div(className="numeros", children=[
        numero(str(len(estacoes.drop_duplicates("codigo"))),
               f"estações automáticas ({por_regiao['Litoral/Mata']} no Litoral/Mata, "
               f"{por_regiao['Agreste']} no Agreste, {por_regiao['Sertão']} no Sertão)"),
        numero(inteiro(int(estacoes["horas"].sum())), "horas analisadas nas estações (2018 a jun/2024)"),
        numero(inteiro(int(episodios["episodios"].sum())), "episódios de chuva forte (10 mm ou mais em 3 h)"),
    ]),

    html.H2("Regimes no Recife"),
    html.Div(className="numeros", children=[
        numero(inteiro(len(regimes)), "horas completas no Recife (2018 a nov/2021)"),
        numero(inteiro(int(regimes["alvo"].sum())),
               f"horas com chuva forte nas 3 h seguintes ({pct(regimes['alvo'].mean(), 1)} do total)"),
        numero(str(resumo["k"]), "regimes meteorológicos encontrados"),
        numero(pct(resumo["concordancia_treino"]), "de concordância entre K-Means e GMM"),
        numero(f"{inicio_deriva:%d/%m/%Y}", "início da deriva do sensor de umidade do Recife"),
    ]),

    html.H2("Perguntas de pesquisa"),
    html.P([html.B("PP1. "), "Que regimes meteorológicos aparecem no Recife após a redução de "
            "dimensionalidade, e K-Means e GMM encontram os mesmos?"], className="leitura"),
    html.P([html.B("PP2. "), "Esses regimes melhoram a previsão de chuva forte, e o desempenho é justo "
            "entre épocas, horários e regiões? Treinar com mais dados de Pernambuco reduz a desigualdade?"],
           className="leitura"),

    html.H2("Páginas"),
    html.Div(className="atalhos", children=[
        dcc.Link(className="atalho", href="/regimes", children=[
            html.B("Regimes no Recife"), html.P("PCA, escolha do número de grupos, K-Means contra GMM, perfil de cada "
                                      "regime e a chance de chuva forte em cada um (PP1).")]),
        dcc.Link(className="atalho", href="/regioes", children=[
            html.B("Estações e regiões"),
            html.P("Quando e como chove forte no Litoral, no Agreste e no Sertão, o que acontece nas horas "
                   "antes e quais medições separam melhor essas horas.")]),
        dcc.Link(className="atalho", href="/qualidade", children=[
            html.B("Outliers e qualidade dos dados"),
            html.P("Horas fora do comum por três métodos, quem são elas e a deriva do sensor de umidade "
                   "em 2021, que afeta o ano de teste.")]),
    ]),

    html.H2("Como os dados foram preparados"),
    html.Ul(className="leitura", children=[
        html.Li("Dados: 13 estações do INMET em Pernambuco, de 2018 a jun/2024, agrupadas em Litoral/Mata, "
                "Agreste e Sertão. Estações-ano com menos de 60% das horas válidas ficam de fora."),
        html.Li("Alvo: 1 se a chuva somada nas 3 horas seguintes for de pelo menos 10 mm."),
        html.Li("Divisão no tempo no Recife: treino 2018-19, validação 2020 e teste 2021. Tudo o que é "
                "ajustado (padronização, PCA, grupos) usa só o treino."),
        html.Li("Os regimes do Recife são calculados sobre o desvio de cada variável em relação ao normal daquela "
                "hora e mês, sem a chuva e sem a radiação. Assim eles não viram apenas dia e noite ou "
                "verão e inverno."),
        html.Li("O vento ficou de fora: o anemômetro do Recife não mediu de set/2019 a nov/2020."),
        html.Li("Como há poucos episódios de chuva forte, as taxas aparecem com intervalo de 95% "
                "calculado por bootstrap de dias inteiros."),
    ]),
])
