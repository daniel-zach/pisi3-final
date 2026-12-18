"""Ordem das páginas do dashboard, agrupadas em quatro atos, e o glossário.

Cada página tem um nome curto (menu) e a pergunta que ela responde (usada no
rodapé "anterior / próximo"). Páginas listadas aqui que ainda não existem são
ignoradas.
"""
import dash

ATOS = [
    ("Conhecer", [
        ("/", "Início", "Do que trata este trabalho?"),
        ("/dados", "Dados", "Que dados foram usados?"),
        ("/qualidade", "Qualidade", "Dá para confiar nas medições?"),
    ]),
    ("Entender", [
        ("/regioes", "Onde e quando", "Onde e quando chove forte em Pernambuco?"),
        ("/regimes", "Tipos de tempo", "Que tipos de tempo existem no Recife?"),
    ]),
    ("Prever", [
        ("/previsao", "Previsão", "Dá para prever a chuva forte?"),
        ("/shap", "Explicação", "Por que o modelo alerta quando alerta?"),
        ("/simulacao", "Simulação", "E se as condições fossem outras?"),
    ]),
    ("Questionar", [
        ("/justica", "Justiça", "O modelo funciona igual para todos?"),
        ("/conclusoes", "Conclusões", "O que dá para concluir?"),
    ]),
]

GLOSSARIO = {
    "chuva forte": "10 mm ou mais de chuva somados nas 3 horas seguintes.",
    "episódio": "Uma sequência de horas seguidas de chuva forte. Conta como um caso só.",
    "tipo de tempo": "O jeito da atmosfera naquela hora: mais seca, normal ou mais úmida do que o costume para "
                     "a hora e o mês. É o que o agrupamento chama de regime.",
    "PCA": "Técnica que resume várias medições em poucos eixos, perdendo pouca informação.",
    "K-Means": "Método que separa as horas em grupos pela distância até o centro de cada grupo.",
    "GMM": "Método de agrupamento que aceita grupos alongados e dá a chance de cada hora estar em cada grupo.",
    "ponto de orvalho": "Temperatura em que o ar fica saturado. Quanto mais alto, mais água há no ar.",
    "deriva do sensor": "Quando o sensor passa a medir errado aos poucos. A umidade do Recife subiu sem motivo a "
                        "partir de maio de 2021.",
    "limiar": "A probabilidade a partir da qual o modelo dá alerta.",
    "recall": "% das horas de chuva forte que receberam alerta.",
    "falso alarme": "% das horas sem chuva forte que receberam alerta.",
    "precisão": "% dos alertas que acertaram.",
    "PR-AUC": "Qualidade do alerta, sem fixar um limiar. Um palpite ao acaso vale a fração de horas com chuva forte "
              "(perto de 2% no Recife).",
    "ROC-AUC": "O quanto o modelo põe as horas de risco acima das outras. 0,5 é acaso; 1 é perfeito.",
    "IC 95%": "Margem de erro. Faixa onde o valor real deve estar, calculada sorteando dias inteiros de novo "
              "(bootstrap).",
    "calibração": "Se a probabilidade bate com o que acontece: de cada 10 horas com 10%, uma deve ter chuva forte.",
    "persistência": "Referência simples: dar alerta quando já choveu bastante nas últimas 3 horas.",
    "SHAP": "O que pesou na previsão: quanto cada medição empurrou a probabilidade para cima ou para baixo.",
}


def paginas() -> list[dict]:
    """Páginas que existem, na ordem da história, com o ato de cada uma."""
    registro = {p["path"]: p for p in dash.page_registry.values()}
    saida = []
    for numero, (ato, itens) in enumerate(ATOS, start=1):
        for caminho, menu, pergunta in itens:
            if caminho in registro:
                saida.append({"ato": ato, "numero_ato": numero, "menu": menu, "pergunta": pergunta,
                              "href": registro[caminho]["relative_path"]})
    return saida
