"""Lista de todos os painéis do dashboard e dos seus controles.

Cada painel liga uma função de figura aos controles que ela aceita. Os valores
de "horas" e dos outros controles globais são os mesmos em todas as abas; cada
painel traduz para os nomes que o seu artefato usa.
"""
from dataclasses import dataclass, field
from typing import Callable

import plotly.graph_objects as go

from src import figuras as f
from src import figuras_classificacao as fc
from src import figuras_dados as fd
from src import figuras_estado as fe
from src import figuras_justica as fj
from src import figuras_shap as fs
from src.componentes import numero, pct


@dataclass
class Controle:
    nome: str
    rotulo: str
    opcoes: dict | None
    padrao: object
    tipo: str = "radio"          # radio, lista, check, numero, slider ou faixa
    largura: int = 300
    minimo: float = 0
    maximo: float = 100
    passo: float = 1
    dica: str = ""
    marcas: list | None = None   # marcas do slider

    def converter(self, texto: str):
        # Valor que veio da URL (sempre texto) para o tipo do controle
        try:
            if self.tipo == "check":
                valor = [v for v in texto.split(",") if v in self.opcoes]
                return valor if valor else self.padrao
            if self.tipo == "faixa":
                a, b = sorted(int(float(v)) for v in texto.split(","))
                return [max(a, int(self.minimo)), min(b, int(self.maximo))]
            if self.tipo in ("numero", "slider"):
                return float(texto) if texto not in ("", "None") else None
            return texto if texto in self.opcoes else self.padrao
        except (TypeError, ValueError):
            return self.padrao


@dataclass
class Painel:
    id: str
    titulo: str
    aba: str
    figura: Callable[..., go.Figure]
    controles: list[Controle] = field(default_factory=list)
    extra: Callable | None = None     # conteúdo acima do gráfico (ex.: números do limiar)


def sem_dados(texto: str) -> go.Figure:
    return f.estilo(fc.aviso(go.Figure(), texto), "Sem dados para essa escolha", "", 300)


# ---------- controles ----------

HORAS = {"todas": "todas as horas", "secas": "sem chuva nas 3 h anteriores",
         "chovendo": "chovendo nas 3 h anteriores"}
HORAS_CLASSIF = dict(zip(HORAS, fc.RECORTES))
HORAS_SHAP = dict(zip(HORAS, fs.RECORTES))
HORAS_REGIOES = {"todas": "todas as horas", "secas": "sem chuva nas últimas 3h"}

C = [
    # Globais: no Explorar ficam na barra lateral
    Controle("periodo", "Período avaliado", {p: p for p in fc.PERIODOS}, "teste 2021"),
    Controle("algoritmo", "Algoritmo", {"logistica": "Regressão logística", "xgboost": "XGBoost"}, "logistica"),
    Controle("conjunto", "Variáveis do modelo", {k: fc.NOME_CONJUNTO[k] for k in
                                                 ["sem_regime", "regime_kmeans", "prob_gmm", "sem_umidade"]},
             "sem_regime", tipo="lista"),
    Controle("horas", "Horas", HORAS, "todas"),
    Controle("limiar", "Limiar de alerta (%) · vazio = o da validação", None, None, tipo="numero", minimo=0.5,
             maximo=80, passo=0.5, dica="auto", marcas=[1, 5, 10, 20, 40, 60, 80]),
    Controle("anos", "Anos (regiões)", fe.NOME_PERIODO, "2018-2020"),
    Controle("local", "Lugar", fd.locais(), "PE", tipo="lista", largura=280),
    Controle("faixa", "Anos", None, list(fd.ANOS), tipo="faixa", minimo=fd.ANOS[0], maximo=fd.ANOS[1], largura=400),
    Controle("epoca", "Época do ano", fd.EPOCAS, "todas", tipo="lista", largura=220),
    Controle("periodo_dia", "Período do dia", fd.PERIODOS_DIA, "todos", tipo="lista", largura=220),
    Controle("variavel_base", "Variável", {v: n for v, (n, _) in fd.VARIAVEIS.items()}, "precip_mm", tipo="lista",
             largura=280),
    # Locais: ficam no próprio painel
    Controle("divisoes", "Período", f.NOME_DIVISAO, f.ORDEM_DIVISAO, tipo="check"),
    Controle("cor", "Cor", f.CORES_PCA, "cluster_kmeans"),
    Controle("modelo_cluster", "Modelo", f.NOME_MODELO_CLUSTER, "kmeans"),
    Controle("k_silhueta", "Número de grupos (k)", {str(k): str(k) for k in range(2, 9)}, "3"),
    Controle("destaque", "Outliers", {"sim": "destacar"}, ["sim"], tipo="check"),
    Controle("metodo", "Método", f.METODOS_OUTLIER, "outlier", tipo="lista"),
    Controle("variavel_estado", "Variável", {v: fe.nome(v) for v in [
        "orvalho_c_desvio", "umid_pct_desvio", "deficit_orvalho_desvio", "temp_c_desvio", "pressao_anom_desvio",
        "pressao_tend_3h_desvio", "vento_vel_ms_desvio", "vento_u_desvio", "vento_v_desvio", "precip_mm"]},
             "orvalho_c_desvio", tipo="lista", largura=440),
    Controle("quando", "Comparar com", {"mesmo dia": "o mesmo dia", "dia seguinte": "o dia seguinte"}, "mesmo dia"),
    Controle("metrica_classif", "Métrica", fc.NOME_METRICA, "pr_auc", tipo="lista", largura=320),
    Controle("metrica_dif", "Métrica", {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}, "pr_auc"),
    Controle("mes", "Mês", {m: f"{fc.MESES[int(m[5:]) - 1]}/{m[:4]}" for p in fc.PERIODOS
                           for m in fc.meses_disponiveis(p)}, fc.mes_com_mais_eventos("teste 2021"),
             tipo="lista", largura=200),
    Controle("variavel_shap", "Variável", {v: v for v in fs.VARIAVEIS}, "chuva 3 h", tipo="lista", largura=260),
    Controle("horas_umidade", "Horas", {"secas sem evento": "secas sem evento", "todas as horas": "todas as horas"},
             "secas sem evento"),
    Controle("episodio", "Episódio", {"detectado": "detectado", "perdido": "perdido"}, "perdido"),
    Controle("metrica_recife", "Métrica", {m: fj.NOME_METRICA[m] for m in [
        "recall", "falso_alarme", "precisao", "roc_auc", "obs_prev", "episodios_detectados",
        "episodios_antecipados", "taxa_base"]}, "recall", tipo="lista", largura=330),
    Controle("agrupamento", "Grupos", {g: g for g in [
        "época", "período do dia", "época × período do dia", "regime"]}, "época × período do dia"),
    Controle("politica_recife", "Limiar", {p: p for p in ["limiar único", "limiar por época"]}, "limiar único"),
    Controle("metrica_pe", "Métrica", {m: fj.NOME_METRICA[m] for m in [
        "roc_auc", "pr_auc", "obs_prev", "recall", "falso_alarme", "precisao", "episodios_detectados",
        "episodios_antecipados", "taxa_base"]}, "roc_auc", tipo="lista", largura=330),
    Controle("politica_pe", "Limiar", {p: p for p in ["limiar único", "limiar por região"]}, "limiar único"),
    Controle("agregacao", "Agregar por", fd.AGREGACOES, "mes"),
    Controle("ordem", "Quais horas", fd.ORDENS, "acaso"),
    Controle("avaliacao", "Variáveis", {"principal": "todas (horas completas)",
                                        "sem umidade": "sem umidade (mais horas)"}, "principal"),
]
CONTROLES = {c.nome: c for c in C}
GLOBAIS = ["local", "faixa", "epoca", "periodo_dia", "variavel_base",
           "periodo", "algoritmo", "conjunto", "horas", "limiar", "anos"]


def ctl(*nomes) -> list[Controle]:
    return [CONTROLES[n] for n in nomes]


def fracao(limiar) -> float | None:
    # O limiar chega em %; vazio quer dizer "o escolhido na validação"
    return limiar / 100 if limiar else None


# ---------- figuras que precisam traduzir os controles ----------

def fig_regioes(metrica_pe, algoritmo, horas, politica_pe, avaliacao):
    if horas not in HORAS_REGIOES:
        return sem_dados("Por região só há todas as horas e as horas sem chuva antes")
    return fj.fig_regioes(metrica_pe, algoritmo, HORAS_REGIOES[horas], politica_pe, avaliacao)


def fig_estacoes(metrica_pe, algoritmo, horas, politica_pe):
    if horas not in HORAS_REGIOES:
        return sem_dados("Por estação só há todas as horas e as horas sem chuva antes")
    return fj.fig_estacoes(metrica_pe, algoritmo, HORAS_REGIOES[horas], politica_pe)


def fig_lacunas(algoritmo, horas, avaliacao):
    if horas not in HORAS_REGIOES:
        return sem_dados("As lacunas só existem para todas as horas e as horas sem chuva antes")
    return fj.fig_lacunas(algoritmo, HORAS_REGIOES[horas], avaliacao)


def numeros_limiar(algoritmo, conjunto, periodo, limiar):
    modelo = f"{algoritmo}__{conjunto}"
    r = fc.resumo_limiar(modelo, periodo, fracao(limiar) or fc.limiar_do_modelo(modelo))
    precisao = pct(r["precisao"]) if r["precisao"] == r["precisao"] else "—"
    return [
        numero(pct(r["recall"]), "das horas de chuva forte com alerta (recall)"),
        numero(precisao, "dos alertas certos (precisão)"),
        numero(pct(r["alertas_pct"], 1), f"das horas em alerta ({r['falsos']} alertas falsos)"),
        numero(f"{r['detectados']} de {r['episodios']}", f"episódios com alerta ({r['antecipados']} antecipados)"),
        numero(str(r["alertas_secos"]), "alertas sem chuva nas 3 h anteriores"),
    ]


FILTROS_BASE = ["local", "faixa", "epoca", "periodo_dia"]

P = [
    # Dados (calculados na hora a partir da base horária)
    Painel("dados_serie", "A variável ao longo do tempo", "dados",
           lambda local, faixa, epoca, periodo_dia, variavel_base, agregacao: fd.fig_serie(
               local, faixa, epoca, periodo_dia, variavel_base, agregacao),
           ctl(*FILTROS_BASE, "variavel_base", "agregacao")),
    Painel("dados_mapa", "Episódios por estação", "dados",
           lambda local, faixa, epoca, periodo_dia: fd.fig_mapa(local, faixa, epoca, periodo_dia), ctl(*FILTROS_BASE)),
    Painel("dados_calor", "Hora do dia contra mês", "dados",
           lambda local, faixa, epoca, periodo_dia, variavel_base: fd.fig_calor(
               local, faixa, epoca, periodo_dia, variavel_base), ctl(*FILTROS_BASE, "variavel_base")),
    Painel("dados_cobertura", "Horas medidas por estação e ano", "dados",
           lambda faixa, variavel_base: fd.fig_cobertura(faixa, variavel_base), ctl("faixa", "variavel_base")),
    Painel("dados_amostra", "Linhas da base", "dados",
           lambda local, faixa, epoca, periodo_dia, variavel_base, ordem: fd.fig_amostra(
               local, faixa, epoca, periodo_dia, variavel_base, ordem),
           ctl(*FILTROS_BASE, "variavel_base", "ordem")),
    # Onde e quando chove forte
    Painel("mapa", "Estações e episódios de chuva forte", "regioes",
           lambda anos: fe.fig_mapa_estacoes(anos), ctl("anos")),
    Painel("climatologia", "Mês e hora da chuva forte por região", "regioes",
           lambda anos: fe.fig_climatologia(anos), ctl("anos")),
    Painel("inicio_episodios", "Como os episódios começam", "regioes",
           lambda anos: fe.fig_inicio_episodios(anos), ctl("anos")),
    Painel("compostos", "O que acontece nas horas antes", "regioes",
           lambda variavel_estado, anos: fe.fig_compostos(variavel_estado, anos), ctl("variavel_estado", "anos")),
    Painel("diferencas", "Sinais nas 6 horas antes", "regioes",
           lambda anos: fe.fig_diferencas(anos), ctl("anos")),
    Painel("auc", "Medições que mais separam as horas de chuva forte", "regioes", fe.fig_auc),
    Painel("limiar_orvalho", "Chance de chuva forte pelo ponto de orvalho", "regioes",
           lambda anos: fe.fig_limiar_orvalho(anos), ctl("anos")),
    Painel("coocorrencia", "Regiões que chovem juntas", "regioes",
           lambda anos, quando: fe.fig_coocorrencia(anos, quando), ctl("anos", "quando")),
    Painel("umidade_sensores", "Umidade de cada estação contra as vizinhas", "regioes", fe.fig_umidade_sensores),
    # Tipos de tempo (regimes)
    Painel("pca_cargas", "O que cada eixo do PCA resume", "regimes", f.fig_pca_cargas),
    Painel("escolha_k", "Quantos grupos", "regimes", f.fig_escolha_k),
    Painel("cotovelo", "Curva do cotovelo", "regimes", f.fig_cotovelo),
    Painel("silhueta", "Silhueta de cada hora", "regimes",
           lambda modelo_cluster, k_silhueta: f.fig_silhueta(modelo_cluster, k_silhueta),
           ctl("modelo_cluster", "k_silhueta")),
    Painel("pca", "As horas no espaço do PCA", "regimes",
           lambda divisoes, cor, destaque: f.fig_pca(divisoes or f.ORDEM_DIVISAO, cor, bool(destaque)),
           ctl("divisoes", "cor", "destaque")),
    Painel("kmeans_gmm", "K-Means contra GMM", "regimes", f.fig_kmeans_vs_gmm),
    Painel("perfil_regimes", "Como é cada tipo de tempo", "regimes", f.fig_perfil_regimes),
    Painel("taxa_chuva_recente", "Chance de chuva forte em cada tipo de tempo", "regimes", f.fig_taxa_chuva_recente),
    Painel("taxa_epoca_periodo", "Chance por época e período do dia", "regimes", f.fig_taxa_epoca_periodo),
    Painel("regimes_mes_hora", "Quando cada tipo de tempo aparece", "regimes", f.fig_regimes_mes_hora),
    Painel("transicoes", "Quanto tempo cada tipo de tempo dura", "regimes", f.fig_transicoes),
    Painel("sensibilidade", "Os grupos sem as horas mais raras", "regimes", f.fig_sensibilidade),
    # Qualidade dos dados
    Painel("outliers_univariados", "Outliers de uma variável só", "qualidade", f.fig_outliers_univariados),
    Painel("outliers_mes", "Outliers de várias variáveis, mês a mês", "qualidade",
           lambda metodo: f.fig_outliers_por_mes(metodo), ctl("metodo")),
    Painel("umidade_por_hora", "Umidade do Recife por hora do dia", "qualidade", f.fig_umidade_por_hora),
    Painel("umidade_diaria", "Umidade diária do Recife", "qualidade", f.fig_umidade_diaria),
    Painel("umidade_estacoes", "Umidade do Recife e das outras estações", "qualidade", f.fig_umidade_estacoes),
    Painel("deriva_regimes", "Tipos de tempo antes e depois da deriva", "qualidade", f.fig_deriva_regimes),
    # Previsão
    Painel("modelos", "Desempenho de cada modelo", "previsao",
           lambda metrica_classif, periodo, horas: fc.fig_modelos(metrica_classif, periodo, HORAS_CLASSIF[horas]),
           ctl("metrica_classif", "periodo", "horas")),
    Painel("diferencas_modelos", "Diferenças entre modelos", "previsao",
           lambda metrica_dif, periodo, horas: fc.fig_diferencas(metrica_dif, periodo, HORAS_CLASSIF[horas]),
           ctl("metrica_dif", "periodo", "horas")),
    Painel("episodios", "Quando veio o alerta em cada episódio", "previsao",
           lambda algoritmo, conjunto, periodo: fc.fig_episodios(f"{algoritmo}__{conjunto}", periodo),
           ctl("algoritmo", "conjunto", "periodo")),
    Painel("curva_limiar", "Precisão contra recall e limiar de alerta", "previsao",
           lambda algoritmo, conjunto, periodo, limiar: fc.fig_curva_pr(f"{algoritmo}__{conjunto}", periodo,
                                                                         fracao(limiar)),
           ctl("algoritmo", "conjunto", "periodo", "limiar"), extra=numeros_limiar),
    Painel("serie", "Probabilidade hora a hora", "previsao",
           lambda algoritmo, conjunto, mes, limiar: fc.fig_serie(f"{algoritmo}__{conjunto}", mes, fracao(limiar)),
           ctl("algoritmo", "conjunto", "mes", "limiar")),
    Painel("calibracao", "Probabilidade prevista contra a observada", "previsao", fc.fig_calibracao, ctl("periodo")),
    Painel("deriva_modelo", "Modelo sem umidade antes e depois da deriva", "previsao",
           lambda metrica_dif: fc.fig_deriva(metrica_dif), ctl("metrica_dif")),
    Painel("sementes", "XGBoost: variação entre sementes", "previsao", fc.fig_sementes),
    # Explicação (SHAP)
    Painel("shap_grupos", "Quanto cada grupo de variáveis pesa", "explicacao",
           lambda horas: fs.fig_shap_grupos(HORAS_SHAP[horas]), ctl("horas")),
    Painel("shap_separacao", "O que separa as horas de chuva forte", "explicacao",
           lambda horas: fs.fig_shap_separacao(HORAS_SHAP[horas]), ctl("horas")),
    Painel("shap_variaveis", "Variável por variável", "explicacao", fs.fig_shap_variaveis),
    Painel("shap_beeswarm", "Beeswarm: cada hora em cada variável", "explicacao",
           lambda algoritmo, horas: fs.fig_shap_beeswarm(algoritmo, HORAS_SHAP[horas]), ctl("algoritmo", "horas")),
    Painel("shap_dependencia", "Efeito de cada variável", "explicacao",
           lambda variavel_shap, algoritmo: fs.fig_shap_dependencia(variavel_shap, algoritmo),
           ctl("variavel_shap", "algoritmo")),
    Painel("shap_regime", "O tipo de tempo dentro do modelo", "explicacao", fs.fig_shap_regime),
    Painel("shap_umidade", "Umidade antes e depois da deriva", "explicacao",
           lambda horas_umidade: fs.fig_shap_umidade(horas_umidade), ctl("horas_umidade")),
    Painel("shap_episodio", "Um episódio hora a hora", "explicacao",
           lambda episodio, algoritmo: fs.fig_shap_episodio(episodio, algoritmo), ctl("episodio", "algoritmo")),
    Painel("shap_cascata", "O que pesou numa hora", "explicacao",
           lambda episodio, algoritmo: fs.fig_shap_cascata(episodio, algoritmo), ctl("episodio", "algoritmo")),
    # Justiça
    Painel("recife_grupos", "Recife: desempenho por grupo", "justica",
           lambda metrica_recife, agrupamento, periodo, politica_recife: fj.fig_recife_grupos(
               metrica_recife, agrupamento, periodo, politica_recife),
           ctl("metrica_recife", "agrupamento", "periodo", "politica_recife")),
    Painel("recife_epoca", "Recife: limiar próprio para a época seca", "justica",
           lambda algoritmo, periodo: fj.fig_recife_epoca_limiar(algoritmo, periodo), ctl("algoritmo", "periodo")),
    Painel("regioes", "Pernambuco: desempenho por região", "justica", fig_regioes,
           ctl("metrica_pe", "algoritmo", "horas", "politica_pe", "avaliacao")),
    Painel("estacoes", "Pernambuco: desempenho por estação", "justica", fig_estacoes,
           ctl("metrica_pe", "algoritmo", "horas", "politica_pe")),
    Painel("lacunas", "Diferença entre a melhor e a pior região", "justica", fig_lacunas,
           ctl("algoritmo", "horas", "avaliacao")),
]
CATALOGO = {p.id: p for p in P}

# Abas do Explorar, na ordem, com a página da Pesquisa que trata do mesmo tema
ABAS = {
    "dados": ("Dados", "/dados"),
    "regioes": ("Onde e quando", "/regioes"),
    "regimes": ("Tipos de tempo", "/regimes"),
    "previsao": ("Previsão", "/previsao"),
    "explicacao": ("Explicação", "/shap"),
    "justica": ("Justiça", "/justica"),
    "simulacao": ("Simulação", "/simulacao"),
    "qualidade": ("Qualidade", "/qualidade"),
}


# Abas que não são feitas de painéis
ABAS_PROPRIAS = {"simulacao"}


def abas_existentes() -> list[str]:
    com_painel = {p.aba for p in P} | ABAS_PROPRIAS
    return [a for a in ABAS if a in com_painel]
