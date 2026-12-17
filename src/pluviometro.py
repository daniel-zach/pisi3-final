"""Verificação de falha do pluviômetro.

Procurar sequências de dias seguidos com 0 mm em que outros sinais dizem que choveu:

  - dia úmido: umidade média do dia >= 90%. Em todas as estações, quase todo
    dia assim tem chuva registrada (no Recife, 100% deles);
  - chuva vizinha: alguma estação a até 150 km somou >= 20 mm no dia.

A chuva vizinha sozinha não é suficiente, então ela só conta quando a sequência também é úmida.

As horas dos períodos suspeitos viram NaN. 
"""
import numpy as np
import pandas as pd

from src.config import COORDENADAS

MIN_HORAS_DIA = 20          # dia só conta com pelo menos 20 horas medidas
MIN_DIAS_SEQUENCIA = 5      # sequências de 0 mm mais curtas são normais
UMIDADE_DIA_CHUVOSO = 90.0
CHUVA_VIZINHA_MM = 20.0
RAIO_VIZINHAS_KM = 150
MIN_DIAS_COM_SINAL = 2
UMIDADE_MEDIA_MIN = 75.0    # para a chuva vizinha contar, a sequência tem que ser úmida


def distancia_km(a: str, b: str) -> float:
    (lat1, lon1), (lat2, lon2) = COORDENADAS[a], COORDENADAS[b]
    return 111 * np.hypot(lat1 - lat2, (lon1 - lon2) * np.cos(np.deg2rad((lat1 + lat2) / 2)))


def dia_local(datahora_utc: pd.Series) -> pd.Series:
    return datahora_utc.dt.tz_convert("America/Recife").dt.tz_localize(None).dt.normalize()


def resumo_diario(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["codigo", "precip_mm", "umid_pct"]].assign(dia=dia_local(df["datahora_utc"]))
    dia = (d.groupby(["codigo", "dia"])
             .agg(mm=("precip_mm", "sum"), horas=("precip_mm", "count"), umid=("umid_pct", "mean"))
             .reset_index())
    dia = dia[dia["horas"] >= MIN_HORAS_DIA].copy()

    # Maior chuva do dia entre as vizinhas de cada estação
    mm = dia.pivot(index="dia", columns="codigo", values="mm")
    maior_vizinha = {}
    for cod in mm.columns:
        vizinhas = [o for o in mm.columns if o != cod and distancia_km(cod, o) <= RAIO_VIZINHAS_KM]
        maior_vizinha[cod] = mm[vizinhas].max(axis=1) if vizinhas else pd.Series(np.nan, index=mm.index)
    dia["mm_vizinha"] = [maior_vizinha[c].get(d, np.nan) for c, d in zip(dia["codigo"], dia["dia"])]

    dia["zero"] = dia["mm"] == 0
    dia["dia_umido"] = dia["zero"] & (dia["umid"] >= UMIDADE_DIA_CHUVOSO)
    dia["chuva_vizinha"] = dia["zero"] & (dia["mm_vizinha"] >= CHUVA_VIZINHA_MM)
    return dia


def periodos_suspeitos(df: pd.DataFrame) -> pd.DataFrame:
    """Recebe a grade horária (codigo, datahora_utc, precip_mm, umid_pct) e
    devolve uma linha por sequência de 0 mm, com a marcação de suspeita."""
    dia = resumo_diario(df)
    linhas = []
    for cod, g in dia.groupby("codigo"):
        g = g.sort_values("dia")
        nova = ~g["zero"] | (g["dia"].diff() != pd.Timedelta("1D"))
        seq = nova.cumsum()
        for _, s in g[g["zero"]].groupby(seq[g["zero"]]):
            if len(s) < MIN_DIAS_SEQUENCIA:
                continue
            linhas.append({"codigo": cod, "inicio": s["dia"].min(), "fim": s["dia"].max(),
                           "dias": len(s), "dias_umidos": int(s["dia_umido"].sum()),
                           "dias_chuva_vizinha": int(s["chuva_vizinha"].sum()),
                           "umid_media": round(s["umid"].mean(), 1)})
    per = pd.DataFrame(linhas)
    per["suspeito"] = ((per["dias_umidos"] >= MIN_DIAS_COM_SINAL)
                       | ((per["dias_chuva_vizinha"] >= MIN_DIAS_COM_SINAL)
                          & (per["umid_media"] >= UMIDADE_MEDIA_MIN)))
    return per


def apagar_chuva_suspeita(df: pd.DataFrame, periodos: pd.DataFrame) -> pd.DataFrame:
    dia = dia_local(df["datahora_utc"])
    apagar = pd.Series(False, index=df.index)
    for p in periodos[periodos["suspeito"]].itertuples():
        apagar |= (df["codigo"] == p.codigo) & dia.between(p.inicio, p.fim)
    df.loc[apagar, "precip_mm"] = np.nan
    return df
