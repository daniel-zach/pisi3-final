import dash
from dash import html

from src.componentes import inteiro, pagina, pct, secao, termo
from src.figuras import ler
from src.figuras_classificacao import MESES
from src.figuras_dados import resumo
from src.paineis import controle_global, painel

dash.register_page(__name__, path="/dados", name="Os dados", order=1)

r = resumo()
cobertura = ler("base_cobertura.csv")
mantidas, total = int(cobertura["mantida"].sum()), len(cobertura)
FILTROS = ["local", "faixa", "epoca", "periodo_dia", "variavel_base"]


def mes_ano(data) -> str:
    return f"{MESES[data.month - 1]}/{data.year}"


layout = pagina(
    "Que dados foram usados?",
    f"Medições de hora em hora de {r['estacoes']} estações automáticas do INMET em Pernambuco, de "
    f"{mes_ano(r['inicio'])} a {mes_ano(r['fim'])}: {inteiro(r['horas'])} horas e {r['episodios']} episódios de "
    f"chuva forte. Nenhuma estação tem todos os anos, e o Recife para em {mes_ano(r['fim_recife'])}.",
    painel("dados_serie", ocultos=FILTROS),
    ["Escolha o lugar, a variável e os anos acima. Em Pernambuco, cada linha é a média das estações de uma região; "
     "escolhendo uma região, cada linha é uma estação. Buracos na linha são períodos sem medição. Os gráficos desta "
     "página são calculados na hora, direto da base: mudar um filtro muda todos."],

    secao("De onde vêm os dados",
          ["O INMET publica as medições de todas as estações automáticas do Brasil (4,5 GB de 2018 a 2024). Daqui saíram "
           "só as de Pernambuco. Cada linha da base é uma estação numa hora, com chuva, pressão, temperatura, umidade, "
           "radiação e vento. O que se quer prever é a ", termo("chuva forte"), " nas 3 horas seguintes; horas "
           "seguidas de chuva forte formam um ", termo("episódio"), "."],
          html.Div(className="controles", children=[controle_global("epoca"), controle_global("periodo_dia")]),
          html.P("A época do ano e o período do dia valem para todos os gráficos da página, inclusive o de cima.",
                 className="nota")),
    secao("Onde estão as estações",
          "Na base inteira, o Recife tem mais episódios que qualquer outra estação, mas o Sertão, somando as suas oito estações, tem "
          "mais que o Litoral.",
          painel("dados_mapa", ocultos=FILTROS)),
    secao("Em que hora e em que mês",
          "Cada célula é a média de todas as horas daquele mês naquela hora. Com a variável \"horas antes de chuva "
          "forte\", aparece quando o risco é maior em cada lugar.",
          painel("dados_calor", ocultos=FILTROS)),
    secao("Quanto falta",
          f"Uma estação-ano só entrou na base com pelo menos 60% das horas com o alvo medido: ficaram {mantidas} de "
          f"{total}. Mesmo assim, só {pct(r['completas'])} das horas têm todas as variáveis medidas ao mesmo tempo. "
          "O vento do Recife, por exemplo, ficou sem dados de set/2019 a nov/2020.",
          painel("dados_cobertura", ocultos=FILTROS)),
    secao("As linhas da base",
          "Algumas horas da base como elas são. Dá para sortear ou ver as horas extremas da variável escolhida.",
          painel("dados_amostra", ocultos=FILTROS)),
    secao("Por que os números mudam de uma página para outra",
          "Aqui contam todas as horas com o alvo medido. A previsão do Recife só usa as horas completas (todas as "
          "variáveis do modelo medidas), e a análise das regiões só usa 2018-2020 para procurar padrões. Por isso "
          "cada página conta um número um pouco diferente de episódios."),
    antes=html.Div(className="controles", children=[
        controle_global("local"), controle_global("variavel_base"), controle_global("faixa")]),
)
