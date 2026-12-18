import dash
from dash import dcc, html

from src.componentes import com_ic, pct, termo
from src.figuras import decimal, ler, ler_json
from src.narrativa import GLOSSARIO

dash.register_page(__name__, path="/conclusoes", name="Conclusões", order=9)

TESTE, TODAS = "teste 2021", "todas as horas"

# Tipos de tempo
clusters = ler_json("clusters_resumo.json")
escolha_k = ler("clusters_escolha_k.csv").set_index("k")
taxa_regime = ler("regimes_taxa_evento_ic.csv").set_index(["divisao", "regime"])["valor"]

# Previsão no Recife
metricas = ler("classif_metricas.csv").set_index(["periodo", "recorte", "algoritmo", "conjunto", "metrica"])
diferencas = ler("classif_diferencas.csv").set_index(["periodo", "recorte", "comparacao", "metrica"])
secas = ler("shap_horas_secas.csv").set_index(["periodo", "algoritmo"])
pr_lr = metricas.loc[(TESTE, TODAS, "logistica", "sem_regime", "pr_auc")]
n_episodios = int(pr_lr["episodios"])
antecipados = metricas.loc[(TESTE, TODAS, "logistica", "sem_regime", "episodios_antecipados"), "valor"]
detectados = metricas.loc[(TESTE, TODAS, "logistica", "sem_regime", "episodios_detectados"), "valor"]
seca_lr = secas.loc[(TESTE, "logistica")]

# Justiça
lacunas = ler("justica_recife_lacunas.csv")
lacunas["politica"] = lacunas["politica"].fillna("")
lacunas = lacunas.set_index(["periodo", "agrupamento", "modelo", "politica", "metrica"])
recall_epoca = lacunas.loc[(TESTE, "época", "logistica__sem_regime", "limiar único", "recall")]
grupos = ler("justica_recife_grupos.csv")
episodios_seca = int(grupos[(grupos["periodo"] == TESTE) & (grupos["agrupamento"] == "época")
                            & (grupos["grupo"] == "seca (set-fev)") & (grupos["modelo"] == "logistica__sem_regime")
                            & (grupos["metrica"] == "recall")]["episodios"].iloc[0])
regioes = ler("regioes_metricas.csv")
regioes["politica"] = regioes["politica"].fillna("")
regioes = regioes.set_index(["avaliacao", "recorte", "nivel", "grupo", "modelo", "politica", "metrica"])["valor"]
comp = ler("regioes_comparacoes.csv")
comp["politica"] = comp["politica"].fillna("")


def dif(comparacao: str) -> str:
    linha = diferencas.loc[(TESTE, TODAS, comparacao, "pr_auc")]
    return com_ic(linha["valor"], linha["ic_inf"], linha["ic_sup"], 3, sinal=True)


def lacuna_regioes(treino: str, metrica: str) -> float:
    politica = "" if metrica == "roc_auc" else "limiar único"
    linha = comp[(comp["avaliacao"] == "principal") & (comp["recorte"] == TODAS) & (comp["algoritmo"] == "xgboost")
                 & (comp["tipo"] == f"lacuna entre regiões · {treino}") & (comp["metrica"] == metrica)
                 & (comp["politica"] == politica)].iloc[0]
    return linha["valor"]


def recall_regiao(regiao: str) -> str:
    return pct(regioes[("principal", TODAS, "região", regiao, "pe__xgboost", "limiar único", "recall")])


def pontos(v: float) -> str:
    return f"{100 * v:.0f}".replace("-", "−")


def resposta(pp: str, pergunta: str, texto: list, pagina: str, rotulo: str) -> html.Div:
    return html.Div(className="cartao", children=[
        html.Div([html.B(f"{pp}. "), pergunta], className="nota"),
        html.P(texto, className="leitura"),
        dcc.Link(f"Ver em {rotulo} →", href=dash.get_relative_path(pagina)),
    ])


layout = html.Div([
    html.H1("O que dá para concluir?"),
    html.P("Os dados das estações bastam para reconhecer a chuva forte que já começou, mas não para avisar antes. "
           "Os tipos de tempo não melhoram a previsão, e o modelo acerta menos na época seca e no Sertão.",
           className="resposta"),

    html.H2("As respostas"),
    resposta("PP1", "Que tipos de tempo aparecem no Recife depois da redução de dimensionalidade, e K-Means e GMM "
                    "encontram os mesmos?",
             [f"Três: mais seco, próximo do normal e mais úmido do que o costume para a hora e o mês. O PCA resume "
              f"as medições em {clusters['componentes_pca']} eixos ({pct(clusters['variancia_explicada'])} da "
              f"variação), e os dois métodos concordam em {pct(clusters['concordancia_treino'])} das horas. Mas a "
              f"separação é fraca (silhueta {decimal(escolha_k.loc[3, 'kmeans_silhueta'])}): são cortes de um "
              "contínuo, e não grupos bem separados. A chance de chuva forte sobe de "
              f"{pct(taxa_regime[('treino', 0)], 2)} no tipo seco para {pct(taxa_regime[('treino', 2)], 1)} no "
              "úmido."],
             "/regimes", "Tipos de tempo"),
    resposta("PP2", "Os tipos de tempo melhoram a previsão de chuva forte, e em que o modelo se apoia quando "
                    "alerta?",
             ["Não melhoram: com o tipo de tempo, a ", termo("PR-AUC"), f" muda {dif('logística: regime K-Means − sem regime')} "
              f"na logística e {dif('XGBoost: regime K-Means − sem regime')} no XGBoost. O modelo dá alerta em "
              f"{pct(detectados)} dos {n_episodios} episódios do teste, mas só {pct(antecipados)} antes de a chuva "
              "forte começar. O alerta vem da chuva já caída; sem ela, a umidade e a época sobem o risco, mas a "
              f"probabilidade nunca passou de {pct(seca_lr['prob_max_secas'], 1)}, abaixo do limiar de "
              f"{pct(seca_lr['limiar'], 1)}. Nenhuma hora sem chuva nas 3 horas anteriores recebeu alerta."],
             "/previsao", "Previsão"),
    resposta("PP3", "O desempenho é parecido entre épocas, horários e regiões, e treinar com as estações de "
                    "Pernambuco reduz as diferenças?",
             ["Não é parecido. No Recife, o ", termo("recall"), f" da época chuvosa fica {pontos(recall_epoca['lacuna'])} "
              f"pontos percentuais acima do da seca (IC 95%: {pontos(recall_epoca['ic_inf'])} a {pontos(recall_epoca['ic_sup'])}). "
              "Treinar com as 13 estações aproxima a ", termo("ROC-AUC"), " das regiões (diferença de "
              f"{decimal(lacuna_regioes('Recife', 'roc_auc'))} para {decimal(lacuna_regioes('Pernambuco', 'roc_auc'))} "
              f"no XGBoost), mas o recall continua desigual: {recall_regiao('Litoral/Mata')} no Litoral/Mata contra "
              f"{recall_regiao('Sertão')} no Sertão, onde a chuva forte costuma começar do seco."],
             "/justica", "Justiça"),

    html.H2("Os limites deste trabalho"),
    html.Ul(className="leitura", children=[
        html.Li(f"Poucos casos. O teste do Recife tem {n_episodios} episódios, e a época seca só {episodios_seca}. As margens de "
                "erro são largas, e não ver diferença não prova que ela não existe."),
        html.Li("A falha do sensor de umidade do Recife apareceu no ano de teste e só foi achada depois. O teste foi "
                "mantido como estava, e o efeito no modelo é fraco e incerto."),
        html.Li("O Recife só tem dados até novembro de 2021. O modelo de Pernambuco foi testado nas mesmas estações "
                "em que treinou, em anos seguintes: mostra que funciona no tempo."),
        html.Li("Chuva forte é 10 mm em 3 horas, uma escolha deste trabalho. Outros limites não foram testados."),
        html.Li("O limiar de alerta é o de maior F1 na validação. Outro ponto de operação troca alarmes falsos por "
                "avisos antecipados (página Previsão)."),
        html.Li(["A explicação (", termo("SHAP"), ") e a simulação só mostram como o modelo reage, não o que causa a "
                 "chuva na atmosfera."]),
    ]),

    html.H2("Glossário"),
    html.P("Nas outras páginas, os termos com sublinhado pontilhado mostram a definição quando você passa o mouse. "
           "Aqui estão todos juntos.", className="leitura"),
    html.Dl(className="glossario", children=[
        item for termo_, definicao in GLOSSARIO.items() for item in (html.Dt(termo_), html.Dd(definicao))
    ]),
])
