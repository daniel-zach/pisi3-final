import dash
from dash import html

from src.componentes import com_ic, pagina, secao, termo
from src.figuras import decimal, ler
from src.paineis import controle_global, painel

dash.register_page(__name__, path="/justica", name="Justiça", order=6)

TESTE = "teste 2021"
lac = ler("justica_recife_lacunas.csv")
lac["politica"] = lac["politica"].fillna("")
lac = lac.set_index(["periodo", "agrupamento", "modelo", "politica", "metrica"])
reg = ler("regioes_metricas.csv")
reg["politica"] = reg["politica"].fillna("")
reg = reg.set_index(["avaliacao", "recorte", "nivel", "grupo", "modelo", "politica", "metrica"])
comp = ler("regioes_comparacoes.csv")
comp["politica"] = comp["politica"].fillna("")
TODAS = "todas as horas"
grupos = ler("justica_recife_grupos.csv")
taxa_epoca = grupos[(grupos["periodo"] == TESTE) & (grupos["agrupamento"] == "época")
                    & (grupos["metrica"] == "taxa_base") & (grupos["modelo"] == "logistica__sem_regime")]
taxa_epoca = taxa_epoca.set_index("grupo")["valor"]
razao_epocas = taxa_epoca.max() / taxa_epoca.min()


def pontos(v: float, casas: int = 0) -> str:
    # Diferença entre duas porcentagens, em pontos percentuais
    return f"{100 * v:+.{casas}f}".replace(".", ",").replace("-", "−")


def lacuna_recife(agrupamento, modelo, metrica, politica="limiar único", periodo=TESTE, casas=0) -> str:
    linha = lac.loc[(periodo, agrupamento, modelo, "" if metrica in ("roc_auc", "obs_prev") else politica, metrica)]
    if metrica in ("roc_auc", "obs_prev"):
        return com_ic(linha["lacuna"], linha["ic_inf"], linha["ic_sup"])
    return (f"{pontos(linha['lacuna'], casas)} p.p. (IC 95%: {pontos(linha['ic_inf'], casas)} a "
            f"{pontos(linha['ic_sup'], casas)})")


def regiao(grupo, modelo, metrica, recorte=TODAS, politica="limiar único") -> float:
    pol = "" if metrica in ("roc_auc", "obs_prev", "pr_auc") else politica
    nivel = "Pernambuco" if grupo == "Pernambuco" else "região"
    return reg.loc[("principal", recorte, nivel, grupo, modelo, pol, metrica), "valor"]


def comparacao(tipo, metrica, algoritmo="xgboost") -> str:
    pol = "" if metrica in ("roc_auc", "obs_prev", "pr_auc") else "limiar único"
    linha = comp[(comp["avaliacao"] == "principal") & (comp["recorte"] == TODAS) & (comp["tipo"] == tipo)
                 & (comp["metrica"] == metrica) & (comp["algoritmo"] == algoritmo) & (comp["politica"] == pol)].iloc[0]
    if metrica in ("roc_auc", "obs_prev", "pr_auc"):
        return com_ic(linha["valor"], linha["ic_inf"], linha["ic_sup"], sinal=True)
    return f"{pontos(linha['valor'])} p.p. (IC 95%: {pontos(linha['ic_inf'])} a {pontos(linha['ic_sup'])})"


def lacuna_valor(treino, metrica, algoritmo="xgboost") -> float:
    pol = "" if metrica in ("roc_auc", "obs_prev", "pr_auc") else "limiar único"
    linha = comp[(comp["avaliacao"] == "principal") & (comp["recorte"] == TODAS)
                 & (comp["tipo"] == f"lacuna entre regiões · {treino}") & (comp["metrica"] == metrica)
                 & (comp["algoritmo"] == algoritmo) & (comp["politica"] == pol)].iloc[0]
    return linha["valor"]


def d(v, casas=2) -> str:
    return decimal(v, casas)


def p(v) -> str:
    return f"{decimal(100 * v, 0)}%"


# Controles do bloco de Pernambuco, que valem para os três gráficos do bloco
PE = ["metrica_pe", "algoritmo", "horas", "politica_pe", "avaliacao"]


layout = pagina(
    "O modelo funciona igual para todos?",
    "Não. No Recife, a época seca quase não recebe alerta. No estado, treinar com todas as estações deixa a "
    "qualidade parecida entre as regiões, mas o Sertão continua com menos chuvas fortes avisadas.",
    painel("regioes", ocultos=["algoritmo", "horas", "politica_pe", "avaliacao"],
           valores={"algoritmo": "xgboost", "metrica_pe": "recall"}),
    ["Cada grupo de barras é uma região, testada de 2021 a 2024. Azul: o modelo treinado só no Recife; verde: o "
     "treinado com as 13 estações (o verde escuro também usa vento e região); cinza: a ", termo("persistência"),
     ". Pelo ", termo("recall"), ", o Sertão fica atrás em todos. Troque para ROC-AUC e o modelo de Pernambuco "
     "quase iguala as regiões."],

    secao("Critérios", None, html.Ul(className="leitura", children=[
        html.Li(["Oportunidade igual: o ", termo("recall"), " deveria ser parecido entre os grupos. Também entram o ",
                 termo("falso alarme"), " e a ", termo("precisão"), "."]),
        html.Li(["Calibração por grupo: eventos observados ÷ previstos perto de 1 em todos."]),
        html.Li([termo("ROC-AUC"), " por grupo: se o modelo ordena bem as horas dentro de cada um. A PR-AUC não "
                 "serve para comparar grupos, porque depende de quanto chove em cada um."]),
        html.Li("Lacuna = melhor grupo − pior grupo, com margem de erro pareada. Grupos com menos de 10 episódios são "
                "juntados dentro da mesma época."),
    ])),
    secao("Recife: épocas, horários e tipos de tempo",
          f"A diferença de recall entre a época chuvosa e a seca no teste é de "
          f"{lacuna_recife('época', 'logistica__sem_regime', 'recall')} na logística e "
          f"{lacuna_recife('época', 'xgboost__sem_regime', 'recall')} no XGBoost. As probabilidades da época seca "
          f"estão certas; ela só tem {decimal(razao_epocas, 0)} vezes menos chuva forte, e a probabilidade não "
          "chega ao limiar único. Calibração boa e recall igual não cabem juntos quando a frequência muda tanto "
          "entre os grupos.",
          painel("recife_grupos")),
    secao("Um limiar para cada época",
          f"Um limiar próprio para a seca, escolhido na validação, leva a diferença de recall para perto de zero "
          f"(logística: {lacuna_recife('época', 'logistica__sem_regime', 'recall', 'limiar por época')}), com mais "
          f"alarme falso na seca. Entre os períodos do dia o recall não muda de forma clara, mas a madrugada é "
          f"ordenada pior (lacuna de ROC-AUC {lacuna_recife('período do dia', 'logistica__sem_regime', 'roc_auc')}). "
          f"Entre os tipos de tempo, o úmido recebe mais alarme falso "
          f"({lacuna_recife('regime', 'logistica__sem_regime', 'falso_alarme', casas=1)}).",
          painel("recife_epoca")),
    secao("Pernambuco: região por região e estação por estação",
          f"No XGBoost treinado no Recife, a ROC-AUC cai de {d(regiao('Litoral/Mata', 'recife__xgboost', 'roc_auc'))}"
          f" no Litoral/Mata para {d(regiao('Sertão', 'recife__xgboost', 'roc_auc'))} no Sertão, e o risco do Sertão "
          f"fica subestimado (observado ÷ previsto {d(regiao('Sertão', 'recife__xgboost', 'obs_prev'), 1)}). O "
          f"modelo de Pernambuco fica entre "
          f"{d(min(regiao(r, 'pe__xgboost', 'roc_auc') for r in ['Litoral/Mata', 'Agreste', 'Sertão']))} e "
          f"{d(max(regiao(r, 'pe__xgboost', 'roc_auc') for r in ['Litoral/Mata', 'Agreste', 'Sertão']))} nas três "
          "regiões e não perde no Litoral.",
          html.Div(className="controles", children=[
              controle_global("metrica_pe", grupo="pe"), controle_global("algoritmo", valor="xgboost", grupo="pe"),
              controle_global("horas", grupo="pe"), controle_global("politica_pe", grupo="pe"),
              controle_global("avaliacao", grupo="pe"),
          ]),
          painel("estacoes", ocultos=PE, valores={"algoritmo": "xgboost"}, grupo="pe")),
    secao("A desigualdade entre regiões diminui?",
          f"Em parte. Treinar com Pernambuco reduz a lacuna de ROC-AUC (XGBoost: "
          f"{d(lacuna_valor('Recife', 'roc_auc'))} → {d(lacuna_valor('Pernambuco', 'roc_auc'))}; mudança "
          f"{comparacao('lacuna Pernambuco − lacuna Recife', 'roc_auc')}), mas não a de recall "
          f"({p(lacuna_valor('Recife', 'recall'))} → {p(lacuna_valor('Pernambuco', 'recall'))}; mudança "
          f"{comparacao('lacuna Pernambuco − lacuna Recife', 'recall')}). No Sertão a chuva forte costuma começar "
          "do seco, e nenhum modelo dá alerta sem chuva antes.",
          painel("lacunas", ocultos=PE, valores={"algoritmo": "xgboost"}, grupo="pe")),
)
