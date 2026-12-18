import dash
from dash import html

from src.componentes import pagina, pct, secao, termo
from src.figuras import decimal, ler
from src.figuras_estado import REGIOES, nome
from src.paineis import controle_global, painel

dash.register_page(__name__, path="/regioes", name="Onde e quando chove forte", order=2)

resumo_ep = ler("estado_episodios_resumo.csv").set_index(["regiao", "periodo"])
aucs = ler("estado_auc.csv")
limiar = ler("estado_limiar_orvalho.csv")
suspeitas = ler("estado_umidade_suspeita.csv")
dif = ler("estado_compostos_diferenca.csv")


def episodios(periodo: str) -> str:
    return ", ".join(f"{r} {int(resumo_ep.loc[(r, periodo), 'episodios'])}" for r in REGIOES)


def melhor_auc(regiao: str) -> str:
    g = aucs[(aucs["regiao"] == regiao) & (aucs["periodo"] == "2018-2020")].sort_values("forca", ascending=False)
    linha = g.iloc[0]
    return f"{nome(linha['variavel'])} (AUC {decimal(linha['auc'])})"


def chance_orvalho(regiao: str, abaixo: float, acima: float) -> tuple[str, str]:
    g = limiar[(limiar["regiao"] == regiao) & (limiar["periodo"] == "2018-2020")]
    baixo = g[g["orvalho_min"] < abaixo]
    alto = g[g["orvalho_min"] >= acima]
    return (pct(baixo["horas_evento"].sum() / baixo["horas"].sum(), 2),
            pct(alto["horas_evento"].sum() / alto["horas"].sum(), 1))


# Como dizer cada sinal quando a diferença forte - fraca é positiva ou negativa
SINAIS = {
    "orvalho_c_desvio": ("ar mais úmido", "ar mais seco"),
    "umid_pct_desvio": ("umidade relativa mais alta", "umidade relativa mais baixa"),
    "deficit_orvalho_desvio": ("ar mais longe da saturação", "ar mais perto da saturação"),
    "temp_c_desvio": ("mais quente", "mais frio"),
    "pressao_anom_desvio": ("pressão mais alta", "pressão mais baixa"),
    "pressao_tend_3h_desvio": ("pressão subindo", "pressão caindo"),
    "umid_tend_3h_desvio": ("umidade subindo", "umidade caindo"),
    "vento_vel_ms_desvio": ("vento mais forte", "vento mais fraco"),
    "vento_u_desvio": ("menos vento de leste", "mais vento de leste"),
    "vento_v_desvio": ("mais vento de sul", "menos vento de sul"),
}


def sinais_claros(regiao: str) -> str:
    g = dif[(dif["regiao"] == regiao) & (dif["periodo"] == "2018-2020") & (dif["variavel"] != "precip_mm")]
    g = g[(g["ic_inf"] > 0) | (g["ic_sup"] < 0)].sort_values("diferenca_dp", key=abs, ascending=False)
    return "; ".join(SINAIS[v][0 if d > 0 else 1] for v, d in zip(g["variavel"], g["diferenca"])) or "nenhum"


def mes_ano(texto: str) -> str:
    # "2019-02" vira "fev/2019"
    meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    ano, mes = texto.split("-")
    return f"{meses[int(mes) - 1]}/{ano}"


seco = {r: pct(resumo_ep.loc[(r, "2018-2020"), "pct_comeca_no_seco"]) for r in REGIOES}
orv_sertao = chance_orvalho("Sertão", 18, 20)
orv_agreste = chance_orvalho("Agreste", 18, 20)
cabrobo = suspeitas.iloc[0] if len(suspeitas) else None
ANOS = ["anos"]

layout = pagina(
    "Onde e quando chove forte em Pernambuco?",
    "Cada região tem a sua época e o seu horário. No Litoral, de abril a julho, da noite ao começo da manhã; no "
    "Sertão, "
    "de dezembro a abril, da tarde à noite; o Agreste fica no meio, com o fim do verão à tarde.",
    painel("climatologia", ocultos=ANOS),
    "Cada linha é uma região. A altura diz quantas horas daquele mês (à esquerda) ou daquela hora (à direita) vêm "
    "antes de chuva forte. Os padrões foram procurados em 2018-2020 e conferidos em 2021-2024.",

    html.Div(className="controles", children=[controle_global("anos", rotulo="Anos dos gráficos")]),
    secao("As estações",
          f"Episódios de chuva forte em 2018-2020: {episodios('2018-2020')}. Em 2021-2024: "
          f"{episodios('2021-2024')}. O Recife sozinho tem mais episódios que o Agreste inteiro.",
          painel("mapa", ocultos=ANOS)),
    secao("Como a chuva forte começa",
          f"Só {seco['Litoral/Mata']} dos episódios do Litoral começam sem chuva nas 6 horas antes, contra "
          f"{seco['Agreste']} no Agreste e {seco['Sertão']} no Sertão. No Litoral, a chuva forte é uma chuva que "
          "engrossou; no Sertão, aparece de repente e é mais intensa.",
          painel("inicio_episodios", ocultos=ANOS)),
    secao("O que acontece nas horas antes",
          "Só as chuvas que começam depois de 6 horas secas. Cada início vira forte (chuva forte em até 3 horas) ou "
          "fica fraco (nada de chuva forte nas 12 horas seguintes). As curvas mostram o quanto cada medição estava "
          "acima ou abaixo do normal da estação, do mês e da hora.",
          painel("compostos", ocultos=ANOS),
          html.P([html.B("Sinais claros nas 6 horas antes (2018-2020). "),
                  html.Br(), f"Litoral/Mata: {sinais_claros('Litoral/Mata')}.",
                  html.Br(), f"Agreste: {sinais_claros('Agreste')}.",
                  html.Br(), f"Sertão: {sinais_claros('Sertão')}."], className="leitura"),
          painel("diferencas", ocultos=ANOS)),
    secao("O que mais separa as horas antes de chuva forte",
          f"Medindo cada variável sozinha: no Litoral/Mata, {melhor_auc('Litoral/Mata')}; no Agreste, "
          f"{melhor_auc('Agreste')}; no Sertão, {melhor_auc('Sertão')}. No interior, a água no ar vale mais que a "
          "chuva recente; no Litoral, é o contrário. A ordem se repete em 2021-2024 (losangos).",
          painel("auc")),
    secao("Sem ar úmido, quase não há chuva forte",
          ["Com ", termo("ponto de orvalho"), f" abaixo de 18 °C, a chance de chuva forte nas 3 horas seguintes é de "
           f"{orv_sertao[0]} no Sertão e {orv_agreste[0]} no Agreste. A partir de 20 °C, sobe para {orv_sertao[1]} e "
           f"{orv_agreste[1]}. No Litoral o salto acontece mais acima, entre 21 e 22 °C."],
          painel("limiar_orvalho", ocultos=ANOS)),
    secao("Regiões que chovem juntas",
          "Quando o Agreste tem chuva forte, a chance de o Litoral ou o Sertão também terem no mesmo dia fica cerca "
          "de 4 vezes maior. Litoral e Sertão quase não se influenciam.",
          painel("coocorrencia", ocultos=ANOS)),
    secao("A umidade nas outras estações",
          ("A umidade de cada estação foi comparada com a das vizinhas, mês a mês. "
           + (f"O sensor de Cabrobó falhou de {mes_ano(cabrobo['inicio'])} a {mes_ano(cabrobo['fim'])}, marcando em "
              f"média {decimal(abs(cabrobo['desvio_medio']), 0)} pontos abaixo do esperado; nesse período a umidade "
              "de Cabrobó foi descartada."
              if cabrobo is not None else "Nenhuma estação passou do limite.")),
          painel("umidade_sensores")),
)
