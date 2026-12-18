import dash

from src import simulacao as sim
from src.componentes import pagina, pct, secao, termo

dash.register_page(__name__, path="/simulacao", name="Simulação", order=6)

# Números do exemplo que abre a tela: a mesma hora com e sem a chuva das últimas horas
real = sim.hora_real(*sim.PADRAO)
sem_chuva = real | {"precip_mm": 0, "precip_3h": 0, "precip_6h": 0, "precip_24h": 0}
antes = sim.prever_todos(real)["recife__logistica"]
depois = sim.prever_todos(sem_chuva)["recife__logistica"]

layout = pagina(
    "E se as condições fossem outras?",
    ["Mude qualquer medição de uma hora real e veja o que os modelos responderiam. Quase sempre, é a chuva das "
     f"últimas horas que liga ou desliga o alerta: na hora que abre a tela, a regressão logística do Recife dá "
     f"{pct(antes, 1)}; zerando a chuva já caída, cai para {pct(depois, 1)}."],
    sim.layout("h"),
    ["Escolha a estação, a data e a hora e aperte \"Carregar esta hora\". Os campos mostram as medições daquela "
     "hora; mude o que quiser. As barras cinza são a hora real, as azuis são com as suas mudanças, e o traço preto "
     "é o ", termo("limiar"), " de cada modelo. Os campos mudados ficam destacados, com o valor real embaixo."],

    secao("O que a simulação mostra e o que não mostra",
          "Ela mostra como os modelos reagem, não como a atmosfera reagiria. As medições andam juntas: subir a "
          "umidade sem mexer no ponto de orvalho cria uma hora que talvez nunca aconteça, e o modelo responde mesmo "
          "assim. Os avisos acima do gráfico apontam combinações que não fecham entre si e valores que o treino "
          "quase não viu."),
    secao("Os modelos",
          "Os mesmos das páginas Previsão e Justiça, já treinados: regressão logística e XGBoost, treinados só com "
          "o Recife ou com as 13 estações de Pernambuco (2018-2019), com e sem as variáveis de umidade, e um do "
          "estado com vento e região. Calibração e limiar são os escolhidos na validação (2020). Nada é treinado "
          "aqui. O XGBoost responde em degraus: uma mudança pequena pode não mexer em nada, e outra igual, logo "
          "depois, pode mexer muito."),
    secao("Quando aparece \"sem previsão\"",
          "Os modelos foram treinados só com horas em que todas as suas variáveis estavam medidas. Se a hora real "
          "não tem alguma delas (o vento do Recife entre 2019 e 2020, por exemplo), preencha o campo para ver a "
          "previsão."),
)
