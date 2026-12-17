import dash
from dash import Input, Output, callback, dcc, html

from src.componentes import cartao, grafico, leitura, pct
from src.figuras import (CORES_PCA, NOME_DIVISAO, ORDEM_DIVISAO, decimal, fig_escolha_k, fig_kmeans_vs_gmm,
                         fig_pca, fig_pca_cargas, fig_perfil_regimes, fig_regimes_mes_hora, fig_sensibilidade,
                         fig_taxa_chuva_recente, fig_taxa_epoca_periodo, fig_transicoes, ler, ler_json)

dash.register_page(__name__, path="/regimes", name="Regimes no Recife", order=1)

resumo = ler_json("clusters_resumo.json")
perfil = ler("eda_regimes_perfil.csv").set_index("regime")
taxas = ler("regimes_taxa_evento_ic.csv")
treino = taxas[taxas["divisao"] == "treino"].set_index("regime")
sens = ler("eda_sensibilidade_regimes.csv")
mais_raras = sens[sens["criterio"] == "mais raras"].set_index("fracao_removida")


def faixa(r: int) -> str:
    linha = treino.loc[r]
    return f"{pct(linha['valor'], 2)} (IC 95%: {pct(linha['ic_inf'], 2)} a {pct(linha['ic_sup'], 2)})"


layout = html.Div([
    html.H1("Regimes meteorológicos do Recife"),
    html.P("Resposta à PP1: que regimes aparecem depois da redução de dimensionalidade, e se K-Means e GMM "
           "concordam. A análise usa a estação do Recife, a com mais chuva forte em Pernambuco; as outras "
           "estações estão na página Estações e regiões.", className="lead"),

    html.H2("1. Redução de dimensionalidade"),
    leitura(f"Sete variáveis (pressão, temperatura, orvalho, déficit de orvalho, umidade e as tendências de "
            f"pressão e umidade) viram desvios do normal de cada hora e mês e passam pelo PCA. "
            f"{resumo['componentes_pca']} componentes guardam {pct(resumo['variancia_explicada'])} da variância. "
            "A primeira já resume quase metade da informação: ar mais seco e quente de um lado, mais úmido e "
            "frio do outro."),
    cartao(grafico(fig_pca_cargas())),

    html.H2("2. Quantos regimes"),
    leitura("O número de grupos foi escolhido pela melhor posição média em silhueta, Davies-Bouldin e "
            "estabilidade. A silhueta baixa (perto de 0,2) indica que os dados formam um contínuo, sem grupos "
            "bem separados: os regimes são faixas desse contínuo."),
    cartao(grafico(fig_escolha_k())),

    html.H2("3. As horas no espaço do PCA"),
    leitura("Use os controles para ver cada período, comparar os rótulos do K-Means e do GMM e ver onde o GMM "
            "tem pouca confiança (na fronteira entre os regimes)."),
    cartao(
        html.Div(className="controles", children=[
            html.Div([html.Div("Período", className="controle-rotulo"),
                      dcc.Checklist(id="pca-divisoes", value=ORDEM_DIVISAO, inline=True,
                                    options=[{"label": NOME_DIVISAO[d], "value": d} for d in ORDEM_DIVISAO])]),
            html.Div([html.Div("Cor", className="controle-rotulo"),
                      dcc.RadioItems(id="pca-cor", value="cluster_kmeans", inline=True,
                                     options=[{"label": v, "value": k} for k, v in CORES_PCA.items()])]),
            html.Div([html.Div("Outliers", className="controle-rotulo"),
                      dcc.Checklist(id="pca-outliers", value=["sim"], inline=True,
                                    options=[{"label": "destacar", "value": "sim"}])]),
        ]),
        grafico(id="pca-grafico"),
    ),

    html.H2("4. K-Means contra GMM"),
    leitura(f"Com o mesmo número de grupos, os dois métodos concordam em {pct(resumo['concordancia_treino'])} das "
            f"horas do treino (ARI {decimal(resumo['ari_treino'])}). O GMM, que aceita grupos alongados, "
            "empurra parte do regime úmido do K-Means para o normal."),
    cartao(grafico(fig_kmeans_vs_gmm())),

    html.H2("5. Como é cada regime"),
    leitura(f"Regime 0: umidade {decimal(abs(perfil.loc[0, 'umid_pct_desvio']), 0)} pontos abaixo do normal e "
            f"temperatura {decimal(perfil.loc[0, 'temp_c_desvio'], 1)} °C acima. Regime 2: umidade "
            f"{decimal(perfil.loc[2, 'umid_pct_desvio'], 0)} pontos acima e temperatura "
            f"{decimal(abs(perfil.loc[2, 'temp_c_desvio']), 1)} °C abaixo, típico de hora com chuva "
            f"(em {pct(perfil.loc[2, 'pct_chovendo_3h'])} delas já chovia nas 3 horas anteriores)."),
    cartao(grafico(fig_perfil_regimes())),

    html.H2("6. Chance de chuva forte em cada regime"),
    leitura(f"No treino, a chance de chuva forte nas 3 horas seguintes é de {faixa(0)} no regime 0, "
            f"{faixa(1)} no regime 1 e {faixa(2)} no regime 2. O regime seco quase nunca antecede chuva forte. "
            "Já os regimes 1 e 2 ficam parecidos quando se compara só horas em que já chovia: a diferença entre "
            "eles vem mais da chuva recente do que do regime."),
    cartao(grafico(fig_taxa_chuva_recente())),
    leitura("Na época seca o risco cai em todos os regimes, e à tarde o regime normal quase não tem chuva forte. "
            "Por isso o classificador ainda precisa do mês e da hora, além do regime."),
    cartao(grafico(fig_taxa_epoca_periodo())),

    html.H2("7. Quando os regimes aparecem e quanto duram"),
    cartao(grafico(fig_regimes_mes_hora())),
    leitura("O regime seco é mais comum no fim da manhã e à tarde, quando o ar seca mais do que o normal. "
            "Os regimes mudam a cada poucas horas, o que mostra que descrevem o estado do tempo na hora, "
            "não um padrão de vários dias."),
    cartao(grafico(fig_transicoes())),

    html.H2("8. Quanto os regimes dependem das horas mais raras"),
    leitura(f"Refazendo o K-Means sem o 1% de horas mais raras do treino, os regimes quase não mudam (ARI "
            f"{decimal(mais_raras.loc[0.01, 'ari'])}). Sem os 2% mais raros, o ARI cai para "
            f"{decimal(mais_raras.loc[0.02, 'ari'])} e o regime úmido passa a "
            f"{pct(mais_raras.loc[0.02, 'pct_regime_2'])} do treino. O regime úmido é a ponta de um contínuo, "
            "puxada pelas horas mais extremas."),
    cartao(grafico(fig_sensibilidade())),
])


@callback(Output("pca-grafico", "figure"),
          Input("pca-divisoes", "value"), Input("pca-cor", "value"), Input("pca-outliers", "value"))
def atualizar_pca(divisoes, cor, outliers):
    return fig_pca(divisoes or ORDEM_DIVISAO, cor, bool(outliers))
