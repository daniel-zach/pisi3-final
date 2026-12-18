import dash
import pandas as pd
from dash import dcc, html

from src.componentes import detalhes, inteiro, numero, pct, termo
from src.figuras import decimal, ler, ler_json
from src.narrativa import paginas

dash.register_page(__name__, path="/", name="Início", order=0)

regimes = ler("recife_regimes.parquet")
resumo = ler_json("clusters_resumo.json")
estacoes = ler("estado_estacoes.csv")
episodios = ler("estado_episodios_resumo.csv")
por_regiao = estacoes.drop_duplicates("codigo")["regiao"].value_counts()
deriva = ler_json("eda_deriva_resumo.json")
inicio_deriva = pd.Timestamp(deriva["inicio_deriva"])
metricas = ler("classif_metricas.csv").set_index(["periodo", "recorte", "algoritmo", "conjunto", "metrica"])["valor"]
TESTE, TODAS = "teste 2021", "todas as horas"
antecipados = metricas[(TESTE, TODAS, "logistica", "sem_regime", "episodios_antecipados")]


def layout():
    # Função, e não variável, para o cartão da Pesquisa apontar para a página que vier depois do Início
    proxima = paginas()[1]["href"]
    return html.Div([
        html.H1("Chuva forte em Pernambuco"),
        html.P("Os dados horários das estações do INMET dizem quando chove forte no estado? E dá para avisar "
               "antes?", className="resposta"),

        html.Div(className="entradas", children=[
            dcc.Link(className="entrada", href=proxima, children=[
                html.B("Pesquisa"),
                html.Span("O trabalho em ordem. Cada página responde uma pergunta, com um gráfico e o "
                          "detalhe disponível."),
            ]),
            dcc.Link(className="entrada", href=dash.get_relative_path("/explorar"), children=[
                html.B("Explorar"),
                html.Span("Todos os gráficos e controles, sem texto. Filtros na lateral e tabela com os números.")
            ]),
        ]),

        html.H2("Em três frases"),
        html.Ol(className="leitura", children=[
            html.Li([termo("chuva forte", "Chuva forte"), " é rara: no Recife, só ",
                     pct(regimes["alvo"].mean(), 1), " das horas vêm antes de uma. Cada região do estado tem a sua "
                     "época e o seu horário."]),
            html.Li(["Os ", termo("tipo de tempo", "tipos de tempo"), " encontrados no Recife não ajudam a prever. "
                     "O modelo acerta quando a chuva já começou e quase nunca avisa antes (só ",
                     pct(antecipados), " dos casos do teste)."]),
            html.Li("Treinar com o estado todo deixa o modelo mais parecido entre as regiões, mas o Sertão continua "
                    "com menos chuvas fortes avisadas: lá ela costuma começar de repente."),
        ]),

        html.Div(className="numeros", children=[
            numero(str(len(estacoes.drop_duplicates("codigo"))),
                   f"estações ({por_regiao['Litoral/Mata']} no Litoral/Mata, {por_regiao['Agreste']} no Agreste, "
                   f"{por_regiao['Sertão']} no Sertão)"),
            numero(inteiro(int(estacoes["horas"].sum())), "horas de medição, de 2018 a jun/2024"),
            numero(inteiro(int(episodios["episodios"].sum())), "episódios de chuva forte"),
        ]),

        detalhes(
            html.H3("Perguntas de pesquisa"),
            html.P([html.B("PP1. "), "Que regimes meteorológicos aparecem no Recife após a redução de "
                    "dimensionalidade, e K-Means e GMM encontram os mesmos?"], className="leitura"),
            html.P([html.B("PP2. "), "Esses regimes melhoram a previsão de chuva forte com 3 horas de antecedência, "
                    "e em que o modelo se apoia quando alerta?"], className="leitura"),
            html.P([html.B("PP3. "), "O desempenho é parecido entre épocas do ano, períodos do dia e regiões, e "
                    "treinar com as estações de Pernambuco reduz as diferenças?"], className="leitura"),
            html.H3("Como os dados foram preparados"),
            html.Ul(className="leitura", children=[
                html.Li("13 estações automáticas do INMET em Pernambuco, de 2018 a jun/2024, agrupadas em "
                        "Litoral/Mata, Agreste e Sertão. Estação-ano com menos de 60% das horas válidas fica de fora."),
                html.Li(["Alvo: ", termo("chuva forte"), " nas 3 horas seguintes (10 mm ou mais somados)."]),
                html.Li("Recife: treino em 2018-19, validação em 2020 e teste em 2021. Tudo o que é ajustado usa só o "
                        "treino; as escolhas usam só a validação."),
                html.Li("Modelo de Pernambuco: as 13 estações nos mesmos anos de treino e validação, testado de 2021 a "
                        "jun/2024."),
                html.Li("Os tipos de tempo são calculados sobre o quanto cada medição foge do normal daquela hora e "
                        "mês, sem a chuva e sem a radiação. Assim eles não viram só dia e noite ou verão e inverno."),
                html.Li("O vento ficou de fora no Recife: o anemômetro parou de set/2019 a nov/2020."),
                html.Li(["Há poucos episódios, então as taxas vêm com ", termo("IC 95%", "margem de erro (IC 95%)"),
                         ", calculada sorteando dias inteiros."]),
            ]),
            html.H3("Números do Recife"),
            html.Div(className="numeros", children=[
                numero(inteiro(len(regimes)), "horas completas (2018 a nov/2021)"),
                numero(str(resumo["k"]), "tipos de tempo"),
                numero(pct(resumo["concordancia_treino"]), "de acordo entre K-Means e GMM"),
                numero(decimal(metricas[(TESTE, TODAS, "logistica", "sem_regime", "pr_auc")]),
                       "qualidade do alerta (PR-AUC) da regressão logística no teste"),
                numero(f"{inicio_deriva:%d/%m/%Y}", "início da falha do sensor de umidade"),
            ]),
        ),
    ])
