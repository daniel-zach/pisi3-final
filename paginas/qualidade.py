import dash
import pandas as pd
from dash import Input, Output, callback, dcc, html

from src.componentes import cartao, grafico, inteiro, leitura, pct, tabela
from src.figuras import (METODOS_OUTLIER, NOME_DIVISAO, ORDEM_DIVISAO, decimal, fig_deriva_regimes,
                         fig_outliers_por_mes, fig_outliers_univariados, fig_umidade_diaria,
                         fig_umidade_estacoes, fig_umidade_por_hora, ler, ler_json)

dash.register_page(__name__, path="/qualidade", name="Outliers e qualidade dos dados", order=3)

picos = ler("eda_outliers_picos.csv")
conc = ler("eda_outliers_concordancia.csv")
por_div = ler("eda_outliers_por_divisao.csv").set_index("divisao")
perfil = ler("eda_outliers_perfil.csv").set_index("grupo")
taxa_out = ler("eda_outliers_taxa_evento.csv").set_index(["grupo", "divisao"])
deriva = ler_json("eda_deriva_resumo.json")
comp = ler("eda_deriva_comparacao.csv").set_index(["janela", "anos"])
inicio = pd.Timestamp(deriva["inicio_deriva"])
depois = comp.xs(f"de {inicio:%d/%m} em diante", level="janela")
antes = comp.xs(f"antes de {inicio:%d/%m}", level="janela")
normal, ano = f"2018-{inicio.year - 1}", str(inicio.year)

NOMES_METODOS = {"mahalanobis": "Mahalanobis", "gmm": "GMM", "isolation_forest": "Isolation Forest"}


def taxa_ic(grupo: str, divisao: str) -> str:
    t = taxa_out.loc[(grupo, divisao)]
    return f"{pct(t['taxa'], 1)} ({pct(t['ic_inf'], 1)} a {pct(t['ic_sup'], 1)})"


layout = html.Div([
    html.H1("Outliers e qualidade dos dados"),
    html.P("Quais horas do Recife fogem do comum, se elas são erro de medição ou tempo de verdade, e o que "
           "isso muda nos regimes e no ano de teste. A checagem do sensor de umidade das outras estações está "
           "na página Estações e regiões.", className="lead"),

    html.H2("1. Outliers de uma variável só"),
    leitura("Os limites (3 vezes a distância entre os quartis) vêm do treino. No valor medido quase nada passa "
            "do limite, porque o ciclo do dia e do ano é maior que qualquer variação incomum. No desvio do "
            "normal da hora e do mês aparecem as horas de chuva, com umidade alta e temperatura baixa."),
    cartao(grafico(fig_outliers_univariados())),
    leitura(f"Picos isolados, em que um valor foge das duas horas vizinhas e volta: "
            f"{int(picos['picos'].sum())} em {inteiro(int(picos['horas_validas'].max()))} horas. "
            "Os dados do INMET já chegam sem erros grosseiros de leitura."),

    html.H2("2. Outliers de várias variáveis juntas"),
    leitura("Três métodos medem o quanto uma hora é rara no espaço do PCA: distância de Mahalanobis, baixa "
            "verossimilhança no GMM e Isolation Forest. O limite de cada um é o 1% mais extremo do treino. "
            "A hora é outlier quando pelo menos dois concordam. Nas sete variáveis originais a distância de "
            "Mahalanobis não funciona, porque o déficit de orvalho é a temperatura menos o orvalho e a "
            "covariância fica singular."),
    tabela(["Métodos", "Correlação dos scores (Spearman)", "Sobreposição dos outliers (Jaccard)"],
           [[f"{NOMES_METODOS[a]} × {NOMES_METODOS[b]}", decimal(s, 3), decimal(j)]
            for a, b, s, j in conc[["metodo_a", "metodo_b", "spearman", "jaccard"]].itertuples(index=False)]),
    tabela(["Período", "% de horas outlier"],
           [[NOME_DIVISAO[d], pct(por_div.loc[d, "outlier"], 1)] for d in ORDEM_DIVISAO]),
    cartao(
        html.Div(className="controles", children=[
            html.Div([html.Div("Método", className="controle-rotulo"),
                      dcc.Dropdown(id="outlier-metodo", value="outlier", clearable=False, style={"width": 300},
                                   options=[{"label": v, "value": k} for k, v in METODOS_OUTLIER.items()])]),
        ]),
        grafico(id="outlier-mes"),
    ),

    html.H2("3. Quem são os outliers"),
    leitura(f"São {inteiro(int(perfil.loc['outlier', 'horas']))} horas. Em {pct(perfil.loc['outlier', 'pct_chovendo_3h'])} "
            f"delas já chovia (contra {pct(perfil.loc['demais', 'pct_chovendo_3h'])} nas demais), "
            f"{pct(perfil.loc['outlier', 'pct_regime_2'])} estão no regime úmido e "
            f"{pct(perfil.loc['outlier', 'pct_regime_0'])} no seco. Na média, a umidade fica "
            f"{decimal(perfil.loc['outlier', 'umid_pct_desvio'], 0)} pontos acima do normal. São horas de tempo "
            "fora do comum, não erros."),
    leitura(f"A chance de chuva forte a seguir nos outliers é igual à das outras horas no treino "
            f"({taxa_ic('outlier', 'treino')} contra {taxa_ic('demais', 'treino')}), mas maior no teste "
            f"({taxa_ic('outlier', 'teste')} contra {taxa_ic('demais', 'teste')})."),
    leitura(f"Só {pct(perfil.loc['outlier', 'pct_madrugada'])} dos outliers são de madrugada. O gráfico abaixo "
            "explica: até 2020 o sensor nunca passava de 95%, e à noite a umidade normal já fica perto disso. "
            "Não tinha como uma hora da madrugada ficar muito acima do normal."),
    cartao(grafico(fig_umidade_por_hora())),

    html.H2(f"4. Deriva do sensor de umidade em {inicio.year}"),
    html.Div(className="aviso", children=[
        html.B("Achado principal. "),
        f"A partir de {inicio:%d/%m/%Y}, a umidade do Recife passa do teto de "
        f"{decimal(deriva['teto_umidade_2018_2020'], 0)}% que nunca tinha passado em três anos, chegando a 100% "
        f"até em dias sem chuva. Isso acontece em {pct(deriva['pct_horas_acima_teto_apos'])} das horas "
        "depois dessa data, que fica no meio do ano de teste.",
    ]),
    cartao(grafico(fig_umidade_diaria())),
    leitura(f"Se fosse um período mais úmido de verdade, as outras estações também subiriam. Elas não sobem, "
            f"enquanto a pressão do Recife acompanha a das outras estações dia a dia (correlação de "
            f"{decimal(deriva['corr_pressao_diaria_recife_vs_media_outras'])} com a média delas e "
            f"{decimal(deriva['corr_pressao_diaria_recife_vs_palmares'], 3)} com Palmares). O problema é só "
            "da umidade."),
    cartao(grafico(fig_umidade_estacoes())),
    leitura(f"Comparando a mesma parte do ano: de {inicio:%d/%m} em diante, o regime úmido ocupa "
            f"{pct(depois.loc[ano, 'pct_regime_2'])} das horas em {ano} contra "
            f"{pct(depois.loc[normal, 'pct_regime_2'])} em {normal}, mas a chance de chuva forte é a mesma "
            f"({pct(depois.loc[ano, 'taxa_evento'], 2)} contra {pct(depois.loc[normal, 'taxa_evento'], 2)}). "
            f"Antes de {inicio:%d/%m}, {ano} foi de fato mais chuvoso ({pct(antes.loc[ano, 'taxa_evento'], 1)} "
            f"contra {pct(antes.loc[normal, 'taxa_evento'], 1)}) e os regimes estavam normais."),
    cartao(grafico(fig_deriva_regimes())),
    leitura("Decisão: a umidade não é corrigida, para não apagar a umidade real daquele inverno. Na "
            "classificação, o teste é avaliado no ano inteiro e separado em antes e depois da deriva, e uma "
            "versão do modelo sem as variáveis de umidade mostra o quanto o resultado depende delas."),
])


@callback(Output("outlier-mes", "figure"), Input("outlier-metodo", "value"))
def atualizar_outliers_mes(metodo):
    return fig_outliers_por_mes(metodo)
