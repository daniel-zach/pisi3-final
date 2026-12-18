import dash
from dash import html

from src.componentes import com_ic, pagina, pct, secao, tabela, termo
from src.figuras import decimal, ler, ler_json
from src.figuras_shap import NOME_ALGORITMO
from src.paineis import controle_global, painel

dash.register_page(__name__, path="/shap", name="Explicação dos modelos", order=5)

TESTE = "teste 2021"
resumo = ler_json("shap_resumo.json")
imp = ler("shap_importancia.csv")
imp = imp[(imp["periodo"] == TESTE) & (imp["nivel"] == "grupo") & (imp["conjunto"] == "sem_regime")
          & (imp["recorte"] == "todas as horas")].set_index(["algoritmo", "nome"])
sep = ler("shap_separacao.csv")
sep = sep[(sep["periodo"] == TESTE) & (sep["nivel"] == "grupo")].set_index(["recorte", "algoritmo", "nome"])
secas = ler("shap_horas_secas.csv").set_index(["periodo", "algoritmo"])
regime = ler("shap_regime.csv")
regime = regime[regime["periodo"] == TESTE].set_index(["algoritmo", "nome"])
umid = ler("shap_umidade_deriva.csv")
umid = umid[umid["horas"] == "secas sem evento"].set_index(["periodo", "algoritmo", "nome"])
corte = f"{resumo['inicio_deriva'][8:10]}/{resumo['inicio_deriva'][5:7]}"
ALGORITMOS = ["logistica", "xgboost"]


def participacao(algoritmo, grupo) -> str:
    return pct(imp.loc[(algoritmo, grupo), "participacao"])


def total(recorte, algoritmo) -> str:
    return f"{sep.loc[(recorte, algoritmo, 'total (escore)'), 'diferenca']:+.2f}".replace(".", ",")


def deriva_umidade(algoritmo) -> str:
    linha = umid.loc[("2021 − 2020", algoritmo, "umidade (4 variáveis)")]
    return com_ic(linha["diferenca"], linha["ic_inf"], linha["ic_sup"], sinal=True)


TODAS = "todas as horas"
s_lr, s_xgb = secas.loc[(TESTE, "logistica")], secas.loc[(TESTE, "xgboost")]
ep = {e["tipo"]: e for e in resumo["episodios"]}


def data(episodio: dict) -> str:
    # "2021-05-13 04:00:00" vira "13/05/2021"
    t = episodio["inicio_local"]
    return f"{t[8:10]}/{t[5:7]}/{t[:4]}"


layout = pagina(
    "Por que o modelo alerta quando alerta?",
    "Porque já está chovendo. A umidade é o que mais mexe no cálculo, mas sem chuva ela nunca leva a "
    "probabilidade até o limiar.",
    painel("shap_separacao"),
    ["Cada barra mostra o quanto um grupo de medições empurra a previsão para cima nas horas que vêm antes de "
     "chuva forte, em comparação com as outras horas (", termo("SHAP", "o que pesou na previsão"), "). Escolha "
     "\"sem chuva nas 3 h anteriores\" para ver o que sobra quando ainda não chove."],

    secao("O que mais mexe no cálculo",
          f"A umidade ({participacao('logistica', 'umidade')} na logística e {participacao('xgboost', 'umidade')} "
          f"no XGBoost), depois a chuva recente ({participacao('logistica', 'chuva recente (1 a 6 h)')} e "
          f"{participacao('xgboost', 'chuva recente (1 a 6 h)')}), a época do ano e, no XGBoost, a chuva em 24 "
          "horas. Mexer muito não é o mesmo que separar: é por isso que o gráfico principal mede a diferença.",
          painel("shap_grupos")),
    secao("Por que não há alerta sem chuva antes",
          f"Sem chuva nas 3 horas anteriores, a maior probabilidade dada em 2021 foi {pct(s_lr['prob_max_secas'], 1)} "
          f"na logística e {pct(s_xgb['prob_max_secas'], 1)} no XGBoost, abaixo dos limiares de "
          f"{pct(s_lr['limiar'], 1)} e {pct(s_xgb['limiar'], 1)}. O modelo vê o risco: nas horas secas que vêm antes "
          f"de chuva forte, a probabilidade mediana é {pct(s_lr['prob_mediana_secas_evento'], 1)}, contra "
          f"{pct(s_lr['prob_mediana_secas_sem_evento'], 1)} nas outras (logística). É umas 4 vezes mais, mas longe "
          "do limiar.",
          tabela(["2021, sem chuva nas 3 h anteriores", NOME_ALGORITMO["logistica"], NOME_ALGORITMO["xgboost"]],
                 [["horas (com evento)", f"{int(s_lr['horas_secas'])} ({int(s_lr['horas_secas_evento'])})",
                   f"{int(s_xgb['horas_secas'])} ({int(s_xgb['horas_secas_evento'])})"],
                  ["alertas", str(int(s_lr["alertas_secas"])), str(int(s_xgb["alertas_secas"]))],
                  ["maior probabilidade", pct(s_lr["prob_max_secas"], 1), pct(s_xgb["prob_max_secas"], 1)],
                  ["limiar de alerta", pct(s_lr["limiar"], 1), pct(s_xgb["limiar"], 1)],
                  ["mediana nas horas com evento", pct(s_lr["prob_mediana_secas_evento"], 1),
                   pct(s_xgb["prob_mediana_secas_evento"], 1)],
                  ["mediana nas horas sem evento", pct(s_lr["prob_mediana_secas_sem_evento"], 1),
                   pct(s_xgb["prob_mediana_secas_sem_evento"], 1)]])),
    secao("Dois episódios de perto",
          f"Um que deu alerta ({data(ep['detectado'])}, {ep['detectado']['horas_positivas']} horas seguidas de chuva "
          f"forte): o alerta vem quando a chuva já caía. Um que passou sem alerta ({data(ep['perdido'])}, até "
          f"{decimal(ep['perdido']['chuva_max_3h'], 1)} mm em 3 horas): a probabilidade só sobe quando o episódio "
          "já tinha acabado.",
          html.Div(className="controles", children=[
              controle_global("episodio", grupo="ep"), controle_global("algoritmo", grupo="ep"),
          ]),
          painel("shap_episodio", ocultos=["episodio", "algoritmo"], grupo="ep"),
          painel("shap_cascata", ocultos=["episodio", "algoritmo"], grupo="ep")),
    secao("Como cada medição age",
          "No XGBoost, a chuva das últimas 3 horas funciona como um degrau: quase nada até 1 mm e um salto a partir "
          "de 2 mm. Na logística, o ponto de orvalho age como uma reta.",
          painel("shap_dependencia", valores={"algoritmo": "xgboost"})),
    secao("Medição por medição",
          "Os dois algoritmos discordam na ordem das medições, mas concordam na ordem dos grupos: orvalho, umidade "
          "e déficit dizem quase a mesma coisa, e cada modelo reparte o peso entre eles de um jeito.",
          painel("shap_variaveis")),
    secao("Cada hora, em cada medição",
          "No beeswarm, cada ponto é uma hora de 2021. A posição diz o quanto a medição empurrou o escore e a cor diz "
          "se o valor medido era alto (vermelho) ou baixo (azul). Na chuva recente, as horas secas formam um bloco "
          "logo à esquerda do zero e as horas com chuva se espalham para a direita: é o degrau que vira alerta. "
          "Orvalho e umidade altos também empurram para cima, mas, como mostra a seção anterior, sem chuva isso "
          "não chega ao limiar. Escolha \"sem chuva nas 3 h anteriores\" para ver só essas horas.",
          painel("shap_beeswarm")),
    secao("O tipo de tempo dentro do modelo",
          f"Quando entra, o tipo de tempo fica com "
          f"{pct(regime.loc[('logistica', 'regime'), 'participacao_com_regime'])} do peso na logística, tirado "
          "quase todo da umidade, e "
          f"{pct(regime.loc[('xgboost', 'regime'), 'participacao_com_regime'], 1)} no XGBoost. Ele repete o que a "
          "umidade já diz.",
          painel("shap_regime")),
    secao("A umidade antes e depois da falha do sensor",
          f"Nas horas secas sem chuva forte depois, a contribuição da umidade depois de {corte} sobe em 2021 e cai "
          f"em 2020. Descontando 2020, a falha empurra o cálculo para cima: {deriva_umidade('logistica')} na "
          f"logística e {deriva_umidade('xgboost')} no XGBoost (log-odds). É pouco para gerar alerta.",
          painel("shap_umidade")),
    secao("Como foi calculado", None,
          html.Ul(className="leitura", children=[
              html.Li("Na regressão logística o SHAP é exato. No XGBoost, é o TreeExplainer em cada uma das 10 "
                      "sementes, com a média dos valores."),
              html.Li("Tudo em log-odds, antes da calibração, que não muda a ordem das horas."),
              html.Li("Seno e cosseno da hora e do mês viram uma variável só, e as variáveis são somadas em grupos."),
          ])),
)
