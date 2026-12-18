"""Ferramentas para avaliar métricas com poucos eventos independentes.

Uso: python -m src.avaliacao
Gera reports/subgrupos_recife.csv e reports/composicao_regioes.csv
"""
from typing import Callable

import numpy as np
import pandas as pd

from src.config import PE_FEATURES_PARQUET, REPORTS_DIR

INTERVALO_EPISODIO_H = 6
MIN_EPISODIOS = 10
SEED = 42


def marcar_episodios(df: pd.DataFrame) -> pd.Series:
    """Número do episódio de cada hora positiva; -1 nas horas sem evento."""
    pos = df.loc[df["alvo"] == 1, ["codigo", "datahora_utc"]].sort_values(["codigo", "datahora_utc"])
    distancia = pos["datahora_utc"].diff()
    nova = (pos["codigo"] != pos["codigo"].shift()) | (distancia > pd.Timedelta(hours=INTERVALO_EPISODIO_H))
    episodio = pd.Series(-1, index=df.index)
    episodio.loc[pos.index] = nova.cumsum().values - 1
    return episodio


def blocos(df: pd.DataFrame, episodio: pd.Series, juntar_estacoes: bool = False) -> pd.Series:
    """Bloco de cada hora: estação + dia. Com juntar_estacoes, só o dia, e todas
    as estações daquele dia entram ou saem juntas da reamostra (chuva forte em
    estações vizinhas no mesmo dia não é independente)."""
    dia = df["datahora_local"].dt.normalize()
    # Todas as horas de um episódio vão para o dia em que ele começou
    inicio = dia[episodio >= 0].groupby(episodio[episodio >= 0]).transform("min")
    dia = dia.copy()
    dia.loc[inicio.index] = inicio
    if juntar_estacoes:
        return dia.dt.strftime("%Y-%m-%d")
    return df["codigo"].astype(str) + "_" + dia.dt.strftime("%Y-%m-%d")


def reamostras(df: pd.DataFrame, n: int, seed: int = SEED, juntar_estacoes: bool = False):
    """Sorteia n reamostras de blocos de dias, com reposição. Devolve as linhas
    de cada bloco e um gerador com os blocos sorteados em cada reamostra.
    Espera um índice 0..n-1."""
    codigos, _ = pd.factorize(blocos(df, marcar_episodios(df), juntar_estacoes))
    ordem = np.argsort(codigos, kind="stable")
    linhas_por_bloco = np.split(ordem, np.flatnonzero(np.diff(codigos[ordem])) + 1)
    n_blocos = len(linhas_por_bloco)

    def gerar():
        rng = np.random.default_rng(seed)
        for _ in range(n):
            yield rng.integers(0, n_blocos, n_blocos)
    return linhas_por_bloco, gerar()


def pesos_bootstrap(df: pd.DataFrame, n: int, seed: int = SEED, juntar_estacoes: bool = False):
    """Para cada reamostra, quantas vezes cada linha entrou nela. Dá o mesmo
    resultado que montar a reamostra, mas deixa calcular as métricas sem copiar
    nem reordenar os dados a cada vez."""
    linhas_por_bloco, sorteios = reamostras(df, n, seed, juntar_estacoes)
    bloco = np.empty(len(df), dtype=int)
    for b, linhas in enumerate(linhas_por_bloco):
        bloco[linhas] = b
    for sorteio in sorteios:
        yield np.bincount(sorteio, minlength=len(linhas_por_bloco))[bloco].astype(float)


def ic_bootstrap(df: pd.DataFrame, metrica: Callable[[pd.DataFrame], float],
                 n: int = 1000, nivel: float = 0.95, seed: int = SEED) -> dict:
    """Valor da métrica e intervalo de confiança por bootstrap de blocos de dias."""
    linha = ic_bootstrap_varias(df, {"m": metrica}, n, nivel, seed).iloc[0]
    return {"valor": linha["valor"], "ic_inf": linha["ic_inf"], "ic_sup": linha["ic_sup"],
            "blocos": int(linha["blocos"])}


def ic_bootstrap_varias(df: pd.DataFrame, metricas: dict[str, Callable[[pd.DataFrame], float]],
                        n: int = 1000, nivel: float = 0.95, seed: int = SEED) -> pd.DataFrame:
    """Como ic_bootstrap, mas para várias métricas sobre as mesmas reamostras.
    Assim a diferença entre dois modelos é medida de forma pareada."""
    df = df.reset_index(drop=True)
    linhas_por_bloco, sorteios = reamostras(df, n, seed)
    n_blocos = len(linhas_por_bloco)
    valores = {nome: [] for nome in metricas}
    for sorteio in sorteios:
        amostra = df.iloc[np.concatenate([linhas_por_bloco[b] for b in sorteio])]
        for nome, f in metricas.items():
            valores[nome].append(f(amostra))
    alfa = (1 - nivel) / 2
    linhas = []
    for nome, f in metricas.items():
        v = np.asarray(valores[nome], dtype=float)
        inf, sup = np.nanquantile(v, [alfa, 1 - alfa]) if np.isfinite(v).any() else (np.nan, np.nan)
        linhas.append({"metrica": nome, "valor": f(df), "ic_inf": inf, "ic_sup": sup, "blocos": n_blocos})
    return pd.DataFrame(linhas)


def ic_por_grupo(df: pd.DataFrame, metrica: Callable[[pd.DataFrame], float],
                 por: str | list[str], n: int = 1000) -> pd.DataFrame:
    """Métrica com intervalo de 95% para cada grupo (por estação, por região...).
    Grupos sem episódio aparecem na tabela sem valor de métrica."""
    colunas = [por] if isinstance(por, str) else list(por)
    linhas = []
    for chave, g in df.groupby(colunas, observed=True):
        ep = marcar_episodios(g.reset_index(drop=True))
        linha = dict(zip(colunas, chave))
        linha.update(horas=len(g), horas_evento=int(g["alvo"].sum()),
                     episodios=int(ep[ep >= 0].nunique()))
        if linha["episodios"]:
            linha.update(ic_bootstrap(g, metrica, n=n))
        linhas.append(linha)
    return pd.DataFrame(linhas)


def composicao_regioes(df: pd.DataFrame) -> pd.DataFrame:
    """Quais estações formam cada região em cada ano, com horas e episódios."""
    df = df.reset_index(drop=True)
    df = df.assign(episodio=marcar_episodios(df))
    return (df.groupby(["regiao", "ano", "divisao", "codigo", "estacao"], observed=True)
              .agg(horas=("alvo", "size"), horas_evento=("alvo", "sum"),
                   episodios=("episodio", lambda s: s[s >= 0].nunique()))
              .reset_index())


def subgrupos(df: pd.DataFrame, pai: str, filho: str, min_episodios: int = MIN_EPISODIOS) -> pd.Series:
    """Rótulo de subgrupo para cada hora (ex.: pai = época, filho = período do dia).

    Dentro de cada pai, os filhos com poucos episódios são juntados, do menor
    para o maior, até o grupo ter pelo menos `min_episodios`. Se o pai inteiro
    não chega ao mínimo, ele vira um grupo só, e a métrica dele deve ser lida
    com cuidado (intervalo de confiança largo)."""
    episodio = marcar_episodios(df)
    rotulo = pd.Series("", index=df.index, dtype="object")
    for valor_pai, g in df.groupby(pai, observed=True):
        ep = episodio[g.index]
        eps_por_filho = {f: set(ep[(g[filho] == f) & (ep >= 0)]) for f in g[filho].unique()}
        ordem = sorted(eps_por_filho, key=lambda f: len(eps_por_filho[f]))

        grupos, atual, eps = [], [], set()
        for f in ordem:
            atual.append(f)
            eps |= eps_por_filho[f]
            if len(eps) >= min_episodios:
                grupos.append(atual)
                atual, eps = [], set()
        if atual:
            if grupos:
                grupos[-1] += atual   # sobra pequena vai para o último grupo formado
            else:
                grupos.append(atual)  # o pai inteiro tem poucos episódios

        for membros in grupos:
            nome = f"{valor_pai} · {' + '.join(sorted(map(str, membros)))}"
            if len(grupos) == 1 and len(membros) > 1:
                nome = str(valor_pai)
            rotulo[g.index[g[filho].isin(membros)]] = nome
    return rotulo


def main():
    todas = pd.read_parquet(PE_FEATURES_PARQUET)
    composicao = composicao_regioes(todas)
    composicao.to_csv(REPORTS_DIR / "composicao_regioes.csv", index=False)

    df = todas[todas["recife"]].reset_index(drop=True)
    df["episodio"] = marcar_episodios(df)

    partes = []
    for nome, g in df.groupby("divisao", observed=True):
        g = g.copy()
        g["grupo_usado"] = subgrupos(g, "epoca", "periodo_dia")
        tabela = (g.groupby(["epoca", "periodo_dia", "grupo_usado"], observed=True)
                   .agg(horas=("alvo", "size"), horas_evento=("alvo", "sum"),
                        episodios=("episodio", lambda s: s[s >= 0].nunique()))
                   .reset_index())
        por_grupo = g[g["episodio"] >= 0].groupby("grupo_usado")["episodio"].nunique()
        tabela["episodios_grupo"] = tabela["grupo_usado"].map(por_grupo).fillna(0).astype(int)
        tabela.insert(0, "divisao", nome)
        partes.append(tabela)
    saida = pd.concat(partes, ignore_index=True)
    saida.to_csv(REPORTS_DIR / "subgrupos_recife.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Episódios no Recife: {df.loc[df['episodio'] >= 0, 'episodio'].nunique()}")
    print(f"Subgrupos época × período (mínimo de {MIN_EPISODIOS} episódios):")
    print(saida.to_string(index=False))

    print("\nEstações que formam cada região no período de 2021 a 2024:")
    depois = composicao[composicao["ano"] >= 2021]
    for (regiao, ano), g in depois.groupby(["regiao", "ano"], observed=True):
        print(f"  {regiao:<12} {ano}: {', '.join(sorted(g['estacao'].astype(str).str.title()))}")


if __name__ == "__main__":
    main()
