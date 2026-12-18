import dash

from src.componentes import pagina, pct, secao, termo
from src.figuras import cotovelo, decimal, ler, ler_json
from src.paineis import painel

dash.register_page(__name__, path="/regimes", name="Tipos de tempo no Recife", order=1)

resumo = ler_json("clusters_resumo.json")
perfil = ler("eda_regimes_perfil.csv").set_index("regime")
taxas = ler("regimes_taxa_evento_ic.csv")
treino = taxas[taxas["divisao"] == "treino"].set_index("regime")
sens = ler("eda_sensibilidade_regimes.csv")
mais_raras = sens[sens["criterio"] == "mais raras"].set_index("fracao_removida")
curva = ler("clusters_cotovelo.csv")
joelho_inercia = cotovelo(curva["k"], curva["kmeans_inercia"])
joelho_bic = cotovelo(curva["k"], curva["gmm_bic"])
sil = ler("clusters_silhueta_amostras.parquet")
sil = sil[sil["k"] == resumo["k"]]
sil_km = sil[sil["modelo"] == "kmeans"]
negativas_umido = (sil_km.loc[sil_km["grupo"] == 2, "silhueta"] < 0).mean()


def faixa(r: int) -> str:
    linha = treino.loc[r]
    return f"{pct(linha['valor'], 2)} ({pct(linha['ic_inf'], 2)} a {pct(linha['ic_sup'], 2)})"


layout = pagina(
    "Que tipos de tempo existem no Recife?",
    [f"Três: um mais seco, um perto do normal e um mais úmido que o costume para a hora e o mês. K-Means e GMM "
     f"concordam em {pct(resumo['concordancia_treino'])} das horas, mas os grupos são faixas de um contínuo, não "
     "blocos separados."],
    painel("perfil_regimes"),
    ["Cada coluna é um ", termo("tipo de tempo"), "; cada célula diz o quanto a medição fica acima "
     f"(vermelho) ou abaixo (azul) do normal. No mais seco, a umidade fica "
     f"{decimal(abs(perfil.loc[0, 'umid_pct_desvio']), 0)} pontos abaixo; no mais úmido, "
     f"{decimal(perfil.loc[2, 'umid_pct_desvio'], 0)} pontos acima, e em {pct(perfil.loc[2, 'pct_chovendo_3h'])} "
     "dessas horas já chovia."],

    secao("Chance de chuva forte em cada um",
          f"No treino, a chance de chuva forte nas 3 horas seguintes é de {faixa(0)} no mais seco, {faixa(1)} no "
          f"normal e {faixa(2)} no mais úmido. O seco quase nunca vem antes de chuva forte. Os outros dois ficam "
          "parecidos quando se olha só as horas em que já chovia: a diferença entre eles é mais a chuva do que o "
          "tipo de tempo.",
          painel("taxa_chuva_recente")),
    secao("Época do ano e hora do dia",
          "Na época seca o risco cai em todos, e à tarde o tipo normal quase não tem chuva forte. Por isso o "
          "modelo de previsão ainda precisa do mês e da hora.",
          painel("taxa_epoca_periodo")),
    secao("Como os grupos foram feitos",
          ["Sete medições (pressão, temperatura, orvalho, déficit de orvalho, umidade e as tendências de pressão e "
           "umidade) viram o quanto fogem do normal da hora e do mês. O ", termo("PCA"), f" resume isso em "
           f"{resumo['componentes_pca']} eixos, que guardam {pct(resumo['variancia_explicada'])} da informação."],
          painel("pca_cargas")),
    secao("Quantos grupos",
          "O número de grupos saiu da melhor posição média em três critérios: silhueta, Davies-Bouldin e "
          "estabilidade. A silhueta perto de 0,2 mostra que não há grupos bem separados.",
          painel("escolha_k")),
    secao("A curva do cotovelo",
          f"A inércia do K-Means cai sempre que se põe mais um grupo, sem uma dobra clara: o cotovelo calculado fica "
          f"em k = {joelho_inercia}, vizinho do k = {resumo['k']} escolhido. No GMM, o BIC quase para de melhorar a "
          f"partir de k = {joelho_bic}. As duas curvas apontam para 3 ou 4 grupos, sem um corte nítido.",
          painel("cotovelo")),
    secao("A silhueta hora a hora",
          f"Cada faixa é um grupo, com as horas da amostra em ordem de silhueta. Com k = {resumo['k']}, o mais "
          f"úmido é o grupo mais fraco: {pct(negativas_umido)} das horas dele ficam mais perto de outro grupo "
          f"(silhueta negativa), contra {pct((sil_km['silhueta'] < 0).mean())} no total. Mudando o k ou trocando para "
          "o GMM, dá para ver que nenhum arranjo separa bem as horas.",
          painel("silhueta")),
    secao("K-Means contra GMM",
          f"Com o mesmo número de grupos, os dois métodos dão o mesmo rótulo em "
          f"{pct(resumo['concordancia_treino'])} das horas (ARI {decimal(resumo['ari_treino'])}). O GMM, que aceita "
          "grupos alongados, puxa parte do úmido para o normal.",
          painel("kmeans_gmm")),
    secao("As horas no espaço do PCA", None, painel("pca")),
    secao("Quando aparecem e quanto duram",
          "O seco é mais comum no fim da manhã e à tarde. Os grupos mudam a cada poucas horas: descrevem o tempo "
          "da hora, não um padrão de vários dias.",
          painel("regimes_mes_hora"), painel("transicoes")),
    secao("Sem as horas mais raras",
          f"Refazendo o K-Means sem o 1% de horas mais raras do treino, os grupos quase não mudam (ARI "
          f"{decimal(mais_raras.loc[0.01, 'ari'])}). Sem os 2% mais raros, o ARI cai para "
          f"{decimal(mais_raras.loc[0.02, 'ari'])}: o tipo úmido é a ponta do contínuo, puxada pelas horas extremas.",
          painel("sensibilidade")),
)
