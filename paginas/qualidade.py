import dash
import pandas as pd

from src.componentes import inteiro, pagina, pct, secao, tabela, termo
from src.figuras import NOME_DIVISAO, ORDEM_DIVISAO, decimal, ler, ler_json
from src.paineis import painel

dash.register_page(__name__, path="/qualidade", name="Qualidade dos dados", order=3)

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


layout = pagina(
    "Dá para confiar nas medições?",
    ["Quase sempre. O problema sério é a ", termo("deriva do sensor", "falha do sensor de umidade"),
     f" do Recife, que começou em {inicio:%d/%m/%Y}, no meio do ano de teste."],
    painel("umidade_diaria"),
    f"Em cima, o maior valor de umidade de cada dia. A linha vermelha é o máximo de {normal} "
    f"({decimal(deriva['teto_umidade_2018_2020'], 0)}%), que o sensor nunca passava. Depois da linha tracejada ele "
    f"passa em {pct(deriva['pct_horas_acima_teto_apos'])} das horas, até em dias secos.",

    secao("As outras estações não subiram",
          f"Se fosse um inverno mais úmido de verdade, as vizinhas também subiriam. Não sobem. Já a pressão do "
          f"Recife segue a das outras estações dia a dia (correlação de "
          f"{decimal(deriva['corr_pressao_diaria_recife_vs_media_outras'])}): o defeito é só da umidade.",
          painel("umidade_estacoes")),
    secao("O que isso muda nos tipos de tempo",
          f"De {inicio:%d/%m} em diante, o tipo de tempo úmido ocupa {pct(depois.loc[ano, 'pct_regime_2'])} das "
          f"horas em {ano}, contra {pct(depois.loc[normal, 'pct_regime_2'])} em {normal}, mas a chuva forte não "
          f"aumentou ({pct(depois.loc[ano, 'taxa_evento'], 2)} contra {pct(depois.loc[normal, 'taxa_evento'], 2)}). "
          f"Antes de {inicio:%d/%m}, {ano} choveu mais de fato ({pct(antes.loc[ano, 'taxa_evento'], 1)} contra "
          f"{pct(antes.loc[normal, 'taxa_evento'], 1)}).",
          painel("deriva_regimes")),
    secao("O que foi feito",
          "A umidade não foi corrigida, para não apagar a umidade real daquele inverno. O teste é avaliado no ano "
          "inteiro e também antes e depois da falha, e uma versão do modelo sem as variáveis de umidade mostra o "
          "quanto o resultado depende delas."),
    secao("Horas fora do comum, uma medição por vez",
          f"Os limites (3 vezes a distância entre os quartis) vêm do treino. Quase nada passa do limite no valor "
          f"medido; no quanto ele foge do normal da hora e do mês aparecem as horas de chuva. Picos isolados, que "
          f"sobem e voltam numa hora: {int(picos['picos'].sum())} em {inteiro(int(picos['horas_validas'].max()))} "
          "horas. Os dados do INMET já chegam limpos de erros grosseiros.",
          painel("outliers_univariados")),
    secao("Horas fora do comum, várias medições juntas",
          "Três métodos medem o quanto uma hora é rara no espaço do PCA. O limite de cada um é o 1% mais extremo "
          "do treino, e a hora é outlier quando pelo menos dois concordam. Os três quase sempre concordam.",
          tabela(["Métodos", "Correlação (Spearman)", "Sobreposição (Jaccard)"],
                 [[f"{NOMES_METODOS[a]} × {NOMES_METODOS[b]}", decimal(s, 3), decimal(j)]
                  for a, b, s, j in conc[["metodo_a", "metodo_b", "spearman", "jaccard"]].itertuples(index=False)]),
          tabela(["Período", "Horas outlier"], [[NOME_DIVISAO[d], pct(por_div.loc[d, "outlier"], 1)]
                                                for d in ORDEM_DIVISAO]),
          painel("outliers_mes")),
    secao("Quem são essas horas",
          f"São {inteiro(int(perfil.loc['outlier', 'horas']))} horas. Em "
          f"{pct(perfil.loc['outlier', 'pct_chovendo_3h'])} delas já chovia (nas outras, "
          f"{pct(perfil.loc['demais', 'pct_chovendo_3h'])}). São tempo fora do comum, não erro. "
          f"A chance de chuva forte depois delas é a mesma das outras horas no treino "
          f"({taxa_ic('outlier', 'treino')} contra {taxa_ic('demais', 'treino')}) e maior no teste "
          f"({taxa_ic('outlier', 'teste')} contra {taxa_ic('demais', 'teste')}). Só "
          f"{pct(perfil.loc['outlier', 'pct_madrugada'])} são de madrugada: à noite a umidade normal já fica perto "
          "do teto do sensor, então não tinha como passar muito do normal.",
          painel("umidade_por_hora")),
)
