"""Métricas de classificação por grupo, com intervalo de confiança por bootstrap.

Cada reamostra entra como um peso por linha (quantas vezes a linha foi
sorteada), então os escores são ordenados uma vez só e cada reamostra custa
só somas acumuladas. Com peso 1 em todas as linhas, os valores são os mesmos
de classificacao.pr_roc e classificacao.metricas_hora.

Métricas:
  - de ordem (não dependem do limiar): pr_auc, roc_auc
  - de probabilidade: brier e obs_prev (eventos observados / soma das
    probabilidades; 1 = bem calibrado no grupo, < 1 = o modelo exagera o risco)
  - de alerta (dependem do limiar): recall (fração das horas com evento que
    tiveram alerta), falso_alarme (fração das horas sem evento com alerta),
    precisao e alertas_pct
  - por episódio: detectados, antecipados e atraso mediano
"""
import numpy as np
import pandas as pd

from src.classificacao import metricas_episodio

NIVEL = 0.95
METRICAS_ORDEM = ["taxa_base", "pr_auc", "roc_auc"]
METRICAS_PROB = ["brier", "obs_prev"]
METRICAS_ALERTA = ["recall", "falso_alarme", "precisao", "alertas_pct"]
METRICAS_EPISODIO = ["episodios_detectados", "episodios_antecipados", "atraso_mediano_h"]


class Grupo:
    """Linhas de um grupo, já na ordem decrescente de cada escore, com os pontos
    em que o escore muda (empates viram um ponto só da curva)."""

    def __init__(self, mascara: np.ndarray, escores: dict):
        self.linhas = np.flatnonzero(mascara)
        self.ordem = {}
        for nome, s in escores.items():
            idx = self.linhas[np.argsort(-s[self.linhas], kind="mergesort")]
            ss = s[idx]
            cortes = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1] if len(ss) else np.array([], int)
            self.ordem[nome] = (idx, cortes)


def ordem(y, w, idx, cortes) -> list:
    wy = w[idx] * y[idx]
    wn = w[idx] - wy
    p, n = wy.sum(), wn.sum()
    if p == 0 or n == 0:
        return [np.nan, np.nan]
    vp = np.cumsum(wy)[cortes]
    fp = np.cumsum(wn)[cortes]
    recall = vp / p
    with np.errstate(invalid="ignore", divide="ignore"):
        precisao = np.nan_to_num(vp / (vp + fp))
    pr = recall[0] * precisao[0] + np.sum(np.diff(recall) * precisao[1:])
    fpr = fp / n
    # Trapézios da curva ROC, começando em (0, 0)
    roc = fpr[0] * recall[0] / 2 + np.sum(np.diff(fpr) * (recall[1:] + recall[:-1]) / 2)
    return [float(pr), float(roc)]


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def avaliar(y: np.ndarray, escores: dict, alertas: dict, grupos: dict,
            ep_linha: np.ndarray, atrasos: dict, pesos) -> tuple[list, np.ndarray, np.ndarray]:
    """Métricas de cada grupo, modelo e política de limiar.

    escores: {modelo: (escore, é probabilidade?)}
    alertas: {(modelo, política): alerta em cada linha}
    grupos:  {grupo: máscara das linhas}
    ep_linha: primeira linha de cada episódio; o episódio pertence ao grupo dessa linha
    atrasos: {(modelo, política): atraso de cada episódio, NaN = não detectado}
    pesos:   iterável com o peso de cada linha em cada reamostra

    Devolve as chaves (grupo, modelo, política, métrica), os valores com peso 1
    e uma matriz reamostra × chave."""
    y = y.astype(float)
    s = {m: v[0].astype(float) for m, v in escores.items()}
    nomes_grupos = list(grupos)
    objetos = [Grupo(grupos[g], s) for g in nomes_grupos]
    ep_do_grupo = [grupos[g][ep_linha] for g in nomes_grupos]
    # Somas (eventos, alertas, Brier...) são feitas por célula, a combinação de
    # grupos a que a linha pertence, e depois somadas para cada grupo
    padroes, celula = np.unique(np.column_stack([grupos[g] for g in nomes_grupos]), axis=0, return_inverse=True)
    celula = celula.ravel()
    M = padroes.T.astype(float)
    n_cel = len(padroes)
    prob = [m for m, (_, p) in escores.items() if p]
    sq = {m: (s[m] - y) ** 2 for m in prob}

    def soma(v):
        return M @ np.bincount(celula, v, n_cel)

    chaves = []
    for g in nomes_grupos:
        for m, (_, p) in escores.items():
            chaves += [(g, m, "", nome) for nome in METRICAS_ORDEM + (METRICAS_PROB if p else [])]
        for (m, pol) in alertas:
            chaves += [(g, m, pol, nome) for nome in METRICAS_ALERTA + METRICAS_EPISODIO]

    def calcular(w):
        wy = w * y
        wn = w - wy
        P, N = soma(wy), soma(wn)
        total = P + N
        por_modelo = {}
        for m in escores:
            col = [_div(P, total)]
            if m in prob:
                col += [_div(soma(w * sq[m]), total), _div(P, soma(w * s[m]))]
            por_modelo[m] = col
        por_alerta = {}
        for chave, a in alertas.items():
            vp, fp = soma(wy * a), soma(wn * a)
            por_alerta[chave] = [_div(vp, P), _div(fp, N), _div(vp, vp + fp), _div(vp + fp, total)]
        peso_ep = w[ep_linha]
        v = []
        for i, obj in enumerate(objetos):
            for m in escores:
                col = por_modelo[m]
                v.append(col[0][i])
                v += ordem(y, w, *obj.ordem[m])
                if m in prob:
                    v += [col[1][i], col[2][i]]
            sel = ep_do_grupo[i]
            for chave in alertas:
                v += [c[i] for c in por_alerta[chave]]
                v += metricas_episodio(atrasos[chave][sel], peso_ep[sel])
        return v

    valor = np.array(calcular(np.ones(len(y))), dtype=float)
    amostras = np.array([calcular(w) for w in pesos], dtype=float)
    return chaves, valor, amostras


def intervalo(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    alfa = (1 - NIVEL) / 2
    return tuple(np.quantile(v, [alfa, 1 - alfa]))


def tabela(chaves, valor, amostras) -> pd.DataFrame:
    linhas = []
    for i, (g, m, pol, nome) in enumerate(chaves):
        inf, sup = intervalo(amostras[:, i])
        linhas.append({"grupo": g, "modelo": m, "politica": pol, "metrica": nome,
                       "valor": valor[i], "ic_inf": inf, "ic_sup": sup})
    return pd.DataFrame(linhas)


def contexto(d: pd.DataFrame, episodio: np.ndarray, grupos: dict) -> pd.DataFrame:
    """Horas e episódios de cada grupo. "episodios" conta os episódios com
    alguma hora no grupo (é o que pesa nas métricas por hora); "episodios_iniciados"
    conta os que começaram no grupo (é o que entra nas métricas por episódio)."""
    y = d["alvo"].to_numpy()
    tem = episodio >= 0
    primeira = pd.Series(np.arange(len(d)))[tem].groupby(episodio[tem]).min().to_numpy()
    linhas = []
    for g, m in grupos.items():
        linhas.append({"grupo": g, "horas": int(m.sum()), "horas_evento": int(y[m].sum()),
                       "episodios": int(np.unique(episodio[m & tem]).size),
                       "episodios_iniciados": int(m[primeira].sum())})
    return pd.DataFrame(linhas)


class Amostras:
    """Acesso às colunas da matriz de reamostras pela chave, para montar
    diferenças e lacunas pareadas (todas vêm das mesmas reamostras)."""

    def __init__(self, chaves, valor, amostras):
        self.pos = {c: i for i, c in enumerate(chaves)}
        self.valor, self.amostras = valor, amostras

    def __call__(self, chave) -> tuple[float, np.ndarray]:
        i = self.pos[chave]
        return self.valor[i], self.amostras[:, i]

    def lacuna(self, grupos: list, modelo: str, politica: str, metrica: str) -> dict:
        """Diferença entre o grupo de maior e o de menor valor. Os dois grupos são
        escolhidos na amostra original e a diferença entre eles é medida em cada
        reamostra (pareada). Recalcular o máximo e o mínimo em cada reamostra daria
        um intervalo puxado para cima, porque o maior de vários grupos ruidosos é
        sempre grande. Um IC que cruza zero quer dizer que o pior grupo não se
        distingue do melhor."""
        v = np.array([self((g, modelo, politica, metrica))[0] for g in grupos])
        if np.isfinite(v).sum() < 2:
            return {"lacuna": np.nan, "ic_inf": np.nan, "ic_sup": np.nan, "grupo_maior": None,
                    "grupo_menor": None, "amostras": np.full(len(self.amostras), np.nan)}
        maior, menor = grupos[int(np.nanargmax(v))], grupos[int(np.nanargmin(v))]
        valor, amostra = self.diferenca((maior, modelo, politica, metrica), (menor, modelo, politica, metrica))
        inf, sup = intervalo(amostra)
        return {"lacuna": valor, "ic_inf": inf, "ic_sup": sup, "grupo_maior": maior, "grupo_menor": menor,
                "amostras": amostra}

    def diferenca(self, a, b) -> tuple[float, np.ndarray]:
        va, aa = self(a)
        vb, ab = self(b)
        return va - vb, aa - ab
