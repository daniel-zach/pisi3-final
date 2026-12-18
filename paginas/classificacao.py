import dash
from dash import Input, Output, callback, html

from src.componentes import com_ic, pagina, pct, secao, tabela, termo
from src.figuras import decimal, ler, ler_json
from src.figuras_classificacao import limiar_do_modelo, nome_modelo, resumo_limiar
from src.paineis import controle_global, painel

dash.register_page(__name__, path="/previsao", name="Previsão no Recife", order=4)

resumo = ler_json("classif_resumo.json")
metricas = ler("classif_metricas.csv").set_index(["periodo", "recorte", "algoritmo", "conjunto", "metrica"])
diferencas = ler("classif_diferencas.csv").set_index(["periodo", "recorte", "comparacao", "metrica"])
controle_deriva = ler("classif_deriva_controle.csv").set_index(["ano", "trecho", "algoritmo", "metrica"])
TESTE, TODAS = "teste 2021", "todas as horas"
corte = f"{resumo['inicio_deriva'][8:10]}/{resumo['inicio_deriva'][5:7]}"


def m(algoritmo, conjunto, metrica, periodo=TESTE, recorte=TODAS):
    return metricas.loc[(periodo, recorte, algoritmo, conjunto, metrica)]


def valor(algoritmo, conjunto, metrica, periodo=TESTE, recorte=TODAS, casas=2) -> str:
    linha = m(algoritmo, conjunto, metrica, periodo, recorte)
    return com_ic(linha["valor"], linha["ic_inf"], linha["ic_sup"], casas)


def dif(comparacao, metrica="pr_auc", periodo=TESTE, recorte=TODAS) -> str:
    linha = diferencas.loc[(periodo, recorte, comparacao, metrica)]
    return com_ic(linha["valor"], linha["ic_inf"], linha["ic_sup"], 3, sinal=True)


def deriva(ano, trecho, algoritmo) -> str:
    linha = controle_deriva.loc[(ano, trecho, algoritmo, "pr_auc")]
    return com_ic(linha["diferenca"], linha["dif_ic_inf"], linha["dif_ic_sup"], 3, sinal=True)


def hiperparametros(info: dict) -> str:
    p = info["params"]
    if info["algoritmo"] == "logistica":
        return f"alpha = {p['alpha']} · class_weight = {p['class_weight']}"
    return (f"profundidade {p['max_depth']} · min_child_weight {p['min_child_weight']} · "
            f"scale_pos_weight {p['scale_pos_weight']} · ~{p['arvores_mediana']} árvores")


base = m("logistica", "sem_regime", "pr_auc")
taxa_base = base["horas_evento"] / base["horas"]
n_episodios = int(base["episodios"])
lr_ep = m("logistica", "sem_regime", "episodios_detectados")["valor"]
xgb_ep = m("xgboost", "sem_regime", "episodios_detectados")["valor"]
lr_ant = m("logistica", "sem_regime", "episodios_antecipados")["valor"]
xgb_ant = m("xgboost", "sem_regime", "episodios_antecipados")["valor"]
episodios = ler("classif_episodios.csv")
ep_teste = episodios[(episodios["periodo"] == TESTE) & (episodios["algoritmo"] == "logistica")
                     & (episodios["conjunto"] == "sem_regime")]
comecam_secos = int((ep_teste["chuva_3h_no_inicio"] == 0).sum())
baixo = resumo_limiar("logistica__sem_regime", TESTE, 0.05)

# Os controles do bloco de detalhe valem para os gráficos do grupo "d"; o gráfico principal fica fixo
MODELO = ["periodo", "algoritmo", "conjunto"]
LIMIAR_INICIAL = round(limiar_do_modelo("logistica__sem_regime") * 200) / 2
D = "d"

layout = pagina(
    "Dá para prever a chuva forte?",
    f"Em parte. O modelo reconhece a chuva que já começou e vai engrossar, mas quase nunca avisa antes: só "
    f"{pct(lr_ant)} dos episódios de 2021 tiveram alerta antes de a chuva forte começar. E os tipos de tempo não "
    "ajudam.",
    painel("serie", ocultos=["algoritmo", "conjunto", "limiar"]),
    ["Em cima, a probabilidade que a regressão logística dá a cada hora. Acima da linha tracejada, ela dá alerta "
     "(pontos pretos). Embaixo, a chuva que caiu nas 3 horas seguintes; em laranja, as horas de ",
     termo("chuva forte"), ". Os alertas chegam com a chuva, não antes."],

    html.Div(className="controles", children=[
        controle_global("periodo", rotulo="Período", grupo=D),
        controle_global("algoritmo", rotulo="Modelo", grupo=D),
        controle_global("conjunto", grupo=D),
    ]),
    secao("Como os modelos se saíram",
          ["Em 2021, só ", pct(taxa_base, 1), f" das horas vêm antes de chuva forte ({n_episodios} episódios). Por "
           "isso a medida principal é a ", termo("PR-AUC", "qualidade do alerta (PR-AUC)"), ", que olha só para a "
           f"classe rara; um palpite ao acaso vale {pct(taxa_base, 1)}. A regressão logística chega a "
           f"{valor('logistica', 'sem_regime', 'pr_auc')} e o XGBoost a {valor('xgboost', 'sem_regime', 'pr_auc')}. "
           f"A ", termo("persistência"), f" fica em {valor('referencia', 'persistencia', 'pr_auc')}."],
          painel("modelos", ocultos=["periodo"], grupo=D)),
    secao("O tipo de tempo ajuda?",
          f"Não. Com o tipo de tempo do K-Means, a diferença é de {dif('logística: regime K-Means − sem regime')} na "
          f"logística e {dif('XGBoost: regime K-Means − sem regime')} no XGBoost. Ele é calculado com a umidade, a "
          "temperatura e a pressão, que o modelo já tem. Os dois algoritmos superam a persistência (logística "
          f"{dif('logística sem regime − persistência')}), e o XGBoost não supera a logística "
          f"({dif('sem_regime: XGBoost − logística')}).",
          painel("diferencas_modelos", ocultos=["periodo"], grupo=D)),
    secao("Quando vem o alerta",
          f"A logística dá alerta em {pct(lr_ep)} dos episódios e o XGBoost em {pct(xgb_ep)}, mas só {pct(lr_ant)} e "
          f"{pct(xgb_ant)} chegam antes. Sem chuva nas 3 horas anteriores, nenhum modelo dá alerta. "
          f"{comecam_secos} dos {n_episodios} episódios de 2021 começaram assim.",
          painel("episodios", ocultos=MODELO, grupo=D)),
    secao("Escolha o limiar",
          ["O ", termo("limiar"), " saiu da validação, pelo maior F1. Com 5% na logística, "
           f"{baixo['antecipados']} dos {baixo['episodios']} episódios seriam antecipados, mas "
           f"{pct(baixo['alertas_pct'])} das horas ficariam em alerta e só {pct(baixo['precisao'])} dos alertas "
           "acertariam. Avisar antes custa muito alarme falso."],
          html.Div(className="controles", children=[html.Div(style={"flex": "1 1 420px"}, children=[
              controle_global("limiar", valor=LIMIAR_INICIAL, tipo="slider", rotulo="Limiar de alerta (%)",
                              grupo=D)])]),
          painel("curva_limiar", ocultos=MODELO + ["limiar"], valores={"limiar": LIMIAR_INICIAL}, grupo=D)),
    secao("As probabilidades são confiáveis?",
          ["Sim, depois da ", termo("calibração"), f". O Brier no teste é "
           f"{valor('logistica', 'sem_regime', 'brier', casas=4)} na logística e "
           f"{valor('xgboost', 'sem_regime', 'brier', casas=4)} no XGBoost (menor é melhor; a climatologia fica em "
           f"{valor('referencia', 'climatologia', 'brier', casas=4)})."],
          painel("calibracao", ocultos=["periodo"], grupo=D)),
    secao("E a falha do sensor de umidade?",
          f"Em 2021, tirar a umidade piora o modelo antes de {corte} (logística "
          f"{deriva(2021, f'antes de {corte}', 'logistica')}) e, no XGBoost, ajuda depois "
          f"({deriva(2021, f'a partir de {corte}', 'xgboost')}). Mas em 2020, com o sensor bom e o mesmo corte, o "
          f"XGBoost faz o contrário ({deriva(2020, f'antes de {corte}', 'xgboost')} antes). O padrão pode ser só a "
          "época do ano: o efeito da falha no modelo é fraco.",
          painel("deriva_modelo", grupo=D)),
    secao("Sorte da semente no XGBoost",
          "Cada XGBoost depende de uma semente aleatória. O modelo usado é a média de 10, para tirar essa sorte.",
          painel("sementes", grupo=D)),
    secao("Como os modelos foram montados", None,
          html.Ul(className="leitura", children=[
              html.Li("Variáveis: chuva na última hora e em 3, 6 e 24 horas; pressão e sua tendência; temperatura, "
                      "ponto de orvalho, déficit de orvalho, umidade e sua tendência; radiação; hora e mês."),
              html.Li("Quatro versões de cada algoritmo: sem tipo de tempo, com o tipo do K-Means, com as "
                      "probabilidades do GMM e sem as quatro variáveis de umidade."),
              html.Li("Referências: climatologia (frequência por mês e período do dia), persistência e uma "
                      "logística só com a chuva recente."),
              html.Li("Hiperparâmetros pela maior PR-AUC na validação; probabilidade calibrada na validação "
                      "(Platt); limiar pelo maior F1 na validação."),
          ]),
          tabela(["Modelo", "Hiperparâmetros", "Limiar", "PR-AUC na validação"],
                 [[nome_modelo(k), hiperparametros(v), f"{decimal(100 * v['limiar'], 1)}%",
                   decimal(v["pr_auc_validacao"])]
                  for k, v in resumo["modelos"].items() if v["algoritmo"] != "referencia"])),
)


@callback(Output({"tipo": "global", "nome": "limiar", "modo": "h", "grupo": D}, "value"),
          Input({"tipo": "global", "nome": "algoritmo", "modo": "h", "grupo": D}, "value"),
          Input({"tipo": "global", "nome": "conjunto", "modo": "h", "grupo": D}, "value"),
          prevent_initial_call=True)
def limiar_do_modelo_escolhido(algoritmo, conjunto):
    # Ao trocar de modelo, o limiar volta ao escolhido na validação
    return round(limiar_do_modelo(f"{algoritmo}__{conjunto}") * 200) / 2
