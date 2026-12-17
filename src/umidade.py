"""Verificação de falha do sensor de umidade.

Cada estação é comparada com as vizinhas a até 200 km, mês a mês, usando a
umidade média das horas sem chuva. Uma estação pode ser sempre mais úmida ou
mais seca que as vizinhas (rio, serra, litoral), então o que conta é o quanto a
diferença do mês foge da diferença habitual daquela estação.

Um período é suspeito quando essa diferença passa de 15 pontos por pelo menos
3 meses seguidos. A estação com mais meses suspeitos é marcada primeiro e sai
da comparação, para não fazer as vizinhas parecerem erradas também. O período
se estende aos meses vizinhos que já fogem pelo menos metade do limite, porque
a falha costuma começar aos poucos.
"""
import numpy as np
import pandas as pd

from src.pluviometro import distancia_km

RAIO_VIZINHAS_KM = 200
MIN_VIZINHAS = 2
MIN_HORAS_MES = 48          # horas sem chuva no mês para ele entrar na comparação
LIMITE_PONTOS = 15.0
MIN_MESES_SEGUIDOS = 3
VARIAVEIS_UMIDADE = ["umid_pct", "orvalho_c", "deficit_orvalho", "umid_tend_3h"]


def umidade_mensal(df: pd.DataFrame) -> pd.DataFrame:
    """Umidade média das horas sem chuva nas 6 h anteriores, por mês e estação."""
    seco = df[df["precip_6h"] == 0]
    mes = seco["datahora_local"].dt.to_period("M")
    m = seco.groupby([mes, seco["codigo"]])["umid_pct"].agg(["mean", "count"])
    return m.loc[m["count"] >= MIN_HORAS_MES, "mean"].unstack()


def vizinhas(codigos) -> dict:
    return {c: [o for o in codigos if o != c and distancia_km(c, o) <= RAIO_VIZINHAS_KM] for c in codigos}


def desvios(mensal: pd.DataFrame, viz: dict) -> pd.DataFrame:
    """Diferença para a mediana das vizinhas, menos a diferença habitual da estação."""
    saida = {}
    for c in mensal.columns:
        outras = mensal[[v for v in viz[c] if v in mensal]]
        diferenca = (mensal[c] - outras.median(axis=1)).where(outras.notna().sum(axis=1) >= MIN_VIZINHAS)
        saida[c] = diferenca - diferenca.median()
    return pd.DataFrame(saida)


def sequencias_longas(flag: pd.Series) -> pd.Series:
    grupo = (flag != flag.shift()).cumsum()
    return flag & (flag.groupby(grupo).transform("size") >= MIN_MESES_SEGUIDOS)


def estender(flag: pd.Series, desvio: pd.Series) -> pd.Series:
    # Inclui os meses vizinhos que já fogem pelo menos metade do limite
    meio = desvio.abs() > LIMITE_PONTOS / 2
    flag = flag.copy()
    while True:
        novo = flag | (meio & (flag.shift(1, fill_value=False) | flag.shift(-1, fill_value=False)))
        if novo.equals(flag):
            return flag
        flag = novo


def periodos_suspeitos(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve (desvios mensais de todas as estações, períodos suspeitos)."""
    mensal = umidade_mensal(df)
    viz = vizinhas(mensal.columns)
    primeiro = desvios(mensal, viz)
    restante = mensal.copy()
    periodos = []
    while True:
        d = desvios(restante, viz)
        flags = pd.DataFrame({c: sequencias_longas(d[c].abs() > LIMITE_PONTOS) for c in d})
        if not flags.any().any():
            break
        pior = flags.sum().idxmax()
        marcados = estender(flags[pior], d[pior])
        grupo = (marcados != marcados.shift()).cumsum()
        for _, meses in marcados[marcados].groupby(grupo[marcados]):
            periodos.append({"codigo": pior, "inicio": meses.index.min(), "fim": meses.index.max(),
                             "meses": len(meses), "desvio_medio": float(d.loc[meses.index, pior].mean())})
        restante.loc[marcados[marcados].index, pior] = np.nan

    tabela = primeiro.stack().rename("desvio").reset_index()
    tabela.columns = ["mes", "codigo", "desvio"]
    periodos = pd.DataFrame(periodos, columns=["codigo", "inicio", "fim", "meses", "desvio_medio"])
    tabela["suspeito"] = False
    for p in periodos.itertuples():
        tabela.loc[(tabela["codigo"] == p.codigo) & tabela["mes"].between(p.inicio, p.fim), "suspeito"] = True
    tabela["mes"] = tabela["mes"].astype(str)
    return tabela, periodos


def apagar_umidade_suspeita(df: pd.DataFrame, periodos: pd.DataFrame) -> pd.DataFrame:
    mes = df["datahora_local"].dt.to_period("M")
    for p in periodos.itertuples():
        ruim = (df["codigo"] == p.codigo) & mes.between(p.inicio, p.fim)
        df.loc[ruim, VARIAVEIS_UMIDADE] = np.nan
    return df
