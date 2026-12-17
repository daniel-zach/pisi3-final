"""pré-processamento, variáveis derivadas e alvo.

Entrada: data/interim/pe_horario.parquet (saída de src.extract_pe)
Saída:   data/processed/pe_features.parquet
         reports/cobertura_estacao_ano.csv
         reports/pluviometro_sequencias_zero.csv

Cada linha é uma estação em uma hora t. Todas as variáveis usam só
informação disponível até t; o alvo olha para t+1..t+3.

Uso: python -m src.preprocess
"""
import numpy as np
import pandas as pd

from src.config import (MIN_COVERAGE, MUDANCAS_DE_LOCAL, PE_FEATURES_PARQUET,
                        PE_RAW_PARQUET, PROCESSED_DIR, RECIFE, REGIAO_POR_ESTACAO, REPORTS_DIR,
                        TARGET_HORIZON_H, TARGET_THRESHOLD_MM, TRAIN_YEARS,
                        VAL_YEARS)
from src.pluviometro import apagar_chuva_suspeita, periodos_suspeitos

# Faixas físicas plausíveis; fora delas o valor vira NaN
FAIXAS = {
    "precip_mm": (0, 100), "pressao_mb": (850, 1050), "pressao_max_mb": (850, 1050),
    "pressao_min_mb": (850, 1050), "radiacao_kjm2": (0, 5000), "temp_c": (5, 45),
    "orvalho_c": (-10, 35), "temp_max_c": (5, 48), "temp_min_c": (5, 45),
    "orvalho_max_c": (-10, 35), "orvalho_min_c": (-10, 35), "umid_max_pct": (1, 100),
    "umid_min_pct": (1, 100), "umid_pct": (1, 100), "vento_dir_graus": (0, 360),
    "vento_rajada_ms": (0, 50), "vento_vel_ms": (0, 40),
}
HORAS_NOITE_UTC = {22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8}  # 19h às 5h no horário local

# Variáveis usadas nos modelos
FEATURES = [
    "precip_mm", "precip_3h", "precip_6h", "precip_24h",
    "pressao_anom", "pressao_tend_3h", "temp_c", "orvalho_c", "deficit_orvalho",
    "umid_pct", "umid_tend_3h", "radiacao_kjm2",
    "hora_sin", "hora_cos", "mes_sin", "mes_cos",
]
# O anemômetro do Recife ficou sem dados de set/2019 a nov/2020, então o vento
# fica no arquivo só como registro e não entra nos modelos
VENTO = ["vento_vel_ms", "vento_rajada_ms", "vento_u", "vento_v"]


def limpar_faixas(df: pd.DataFrame) -> pd.DataFrame:
    for c, (lo, hi) in FAIXAS.items():
        df[c] = df[c].where(df[c].between(lo, hi))
    # Radiação vem vazia à noite: com a estação funcionando, isso é zero
    funcionando = df["temp_c"].notna()
    noite = df["datahora_utc"].dt.hour.isin(HORAS_NOITE_UTC)
    df.loc[noite & funcionando & df["radiacao_kjm2"].isna(), "radiacao_kjm2"] = 0.0
    return df


def grade_horaria(df: pd.DataFrame) -> pd.DataFrame:
    """Completa as horas ausentes de cada estação com NaN, para que lags e
    janelas móveis olhem para horas de verdade e não para linhas vizinhas."""
    partes = []
    for cod, g in df.groupby("codigo", observed=True):
        idx = pd.date_range(g["datahora_utc"].min(), g["datahora_utc"].max(), freq="h")
        g = g.set_index("datahora_utc").reindex(idx)
        g.index.name = "datahora_utc"
        g["codigo"] = cod
        partes.append(g.reset_index())
    out = pd.concat(partes, ignore_index=True)
    out["estacao"] = out.groupby("codigo")["estacao"].transform(lambda s: s.dropna().iloc[0])
    out["altitude"] = out.groupby("codigo")["altitude"].transform(lambda s: s.dropna().iloc[0])
    return out


def por_estacao(df: pd.DataFrame) -> pd.DataFrame:
    """Variáveis derivadas e alvo para uma estação (grade horária completa)."""
    p = df["precip_mm"]
    # Somas passadas exigem todas as horas da janela
    df["precip_3h"] = p.rolling(3, min_periods=3).sum()
    df["precip_6h"] = p.rolling(6, min_periods=6).sum()
    df["precip_24h"] = p.rolling(24, min_periods=24).sum()
    df["pressao_tend_3h"] = df["pressao_mb"] - df["pressao_mb"].shift(3)
    df["umid_tend_3h"] = df["umid_pct"] - df["umid_pct"].shift(3)
    # Alvo: soma de t+1..t+3, só quando as três horas foram medidas
    futuro = sum(p.shift(-k) for k in range(1, TARGET_HORIZON_H + 1))
    df["chuva_prox_3h"] = futuro
    df["alvo"] = (futuro >= TARGET_THRESHOLD_MM).astype("float").where(futuro.notna())
    return df


def derivadas_gerais(df: pd.DataFrame) -> pd.DataFrame:
    df["deficit_orvalho"] = df["temp_c"] - df["orvalho_c"]
    rad = np.deg2rad(df["vento_dir_graus"])
    # Componentes do vento (de onde ele sopra, convenção meteorológica)
    df["vento_u"] = -df["vento_vel_ms"] * np.sin(rad)
    df["vento_v"] = -df["vento_vel_ms"] * np.cos(rad)
    local = df["datahora_utc"].dt.tz_convert("America/Recife")
    df["datahora_local"] = local.dt.tz_localize(None)
    df["ano"] = local.dt.year
    df["mes"] = local.dt.month
    df["hora_local"] = local.dt.hour
    df["hora_sin"] = np.sin(2 * np.pi * df["hora_local"] / 24)
    df["hora_cos"] = np.cos(2 * np.pi * df["hora_local"] / 24)
    df["mes_sin"] = np.sin(2 * np.pi * (df["mes"] - 1) / 12)
    df["mes_cos"] = np.cos(2 * np.pi * (df["mes"] - 1) / 12)
    # Grupos usados na análise de justiça
    df["epoca"] = np.where(df["mes"].between(3, 8), "chuvosa (mar-ago)", "seca (set-fev)")
    df["periodo_dia"] = pd.cut(df["hora_local"], [-1, 5, 11, 17, 23],
                               labels=["madrugada", "manhã", "tarde", "noite"]).astype(str)
    df["regiao"] = df["codigo"].map(REGIAO_POR_ESTACAO)
    return df


def local_da_estacao(df: pd.DataFrame) -> pd.Series:
    # Uma estação que mudou de lugar conta como dois locais, um antes e um depois
    local = df["codigo"].copy()
    for cod, data in MUDANCAS_DE_LOCAL.items():
        antes = (df["codigo"] == cod) & (df["datahora_utc"] < pd.Timestamp(data, tz="UTC"))
        local[antes] = f"{cod} (antes de {data})"
    return local


def anomalia_pressao(df: pd.DataFrame) -> pd.DataFrame:
    """Pressão menos a média do local no treino (2018-19). A altitude muda a
    pressão absoluta de um local para outro; a anomalia é comparável."""
    local = local_da_estacao(df)
    treino = df["ano"].isin(TRAIN_YEARS)
    media = df[treino].groupby(local[treino])["pressao_mb"].mean()
    # Local sem dado de pressão no treino: usa a média do primeiro ano disponível
    sem = set(local.unique()) - set(media.dropna().index)
    for nome in sem:
        g = df[(local == nome) & df["pressao_mb"].notna()]
        if len(g):
            media[nome] = g[g["ano"] == g["ano"].min()]["pressao_mb"].mean()
    df["pressao_anom"] = df["pressao_mb"] - local.map(media)
    return df


def divisao(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select([df["ano"].isin(TRAIN_YEARS), df["ano"].isin(VAL_YEARS)],
                               ["treino", "validacao"], "teste"), index=df.index)


def cobertura(df: pd.DataFrame) -> pd.DataFrame:
    horas = df.groupby(["codigo", "ano"]).size().rename("horas_no_ano")
    cob = (df.groupby(["codigo", "estacao", "regiao", "ano"])
             .agg(horas_alvo_valido=("alvo", "count"),
                  horas_completas=("completa", "sum"),
                  eventos=("alvo", "sum"))
             .reset_index())
    # Denominador: horas do ano civil (local), não só as que existem no arquivo
    cob["horas_ano_civil"] = cob["ano"].map(lambda a: 8784 if a % 4 == 0 else 8760)
    cob.loc[cob["ano"] == 2024, "horas_ano_civil"] = 4368  # dados vão até junho de 2024
    cob["cobertura"] = (cob["horas_alvo_valido"] / cob["horas_ano_civil"]).round(3)
    cob["mantida"] = cob["cobertura"] >= MIN_COVERAGE
    cob["taxa_eventos_pct"] = (100 * cob["eventos"] / cob["horas_alvo_valido"]).round(2)
    return cob


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    bruto = pd.read_parquet(PE_RAW_PARQUET)
    bruto["codigo"] = bruto["codigo"].astype(str)
    bruto["estacao"] = bruto["estacao"].astype(str)
    df = limpar_faixas(bruto)
    df = grade_horaria(df)
    # Pluviômetro que registra 0 mm enquanto chove: a chuva desses dias vira faltante
    sequencias = periodos_suspeitos(df)
    sequencias.to_csv(REPORTS_DIR / "pluviometro_sequencias_zero.csv", index=False)
    df = apagar_chuva_suspeita(df, sequencias)
    df = pd.concat([por_estacao(g.copy()) for _, g in df.groupby("codigo")], ignore_index=True)
    df = derivadas_gerais(df)
    df = anomalia_pressao(df)
    df["completa"] = df[FEATURES].notna().all(axis=1)
    # As 3 primeiras horas UTC de 2018 caem em 2017 no horário local
    df = df[df["ano"] >= 2018]

    cob = cobertura(df)
    cob.to_csv(REPORTS_DIR / "cobertura_estacao_ano.csv", index=False)

    # Mantém só horas com alvo conhecido e estações-ano com cobertura suficiente
    mantidas = cob.loc[cob["mantida"], ["codigo", "ano"]]
    df = df[df["alvo"].notna()].merge(mantidas, on=["codigo", "ano"])
    df["alvo"] = df["alvo"].astype("int8")
    df["divisao"] = divisao(df)
    df["recife"] = df["codigo"] == RECIFE

    colunas = (["datahora_utc", "datahora_local", "codigo", "estacao", "regiao", "altitude",
                "ano", "mes", "hora_local", "epoca", "periodo_dia", "divisao", "recife",
                "pressao_mb"] + FEATURES + VENTO + ["completa", "chuva_prox_3h", "alvo"])
    df = df[colunas].sort_values(["codigo", "datahora_utc"]).reset_index(drop=True)
    for c in ["codigo", "estacao", "regiao", "epoca", "periodo_dia", "divisao"]:
        df[c] = df[c].astype("category")
    df.to_parquet(PE_FEATURES_PARQUET, index=False)

    print(f"{len(df)} linhas, {df['codigo'].nunique()} estações, "
          f"{int(df['alvo'].sum())} horas com evento ({100 * df['alvo'].mean():.2f}%)")
    suspeitas = sequencias[sequencias["suspeito"]]
    print(f"Pluviômetro: {len(suspeitas)} sequências de 0 mm suspeitas ({suspeitas['dias'].sum()} dias) "
          f"em {suspeitas['codigo'].nunique()} estações; a chuva desses dias foi apagada")
    print(f"Estações-ano descartadas por cobertura < {MIN_COVERAGE:.0%}: {(~cob['mantida']).sum()} de {len(cob)}")
    rec = df[df["recife"]]
    print("Recife por divisão:")
    print(rec.groupby("divisao", observed=True)["alvo"].agg(horas="size", eventos="sum", taxa="mean").to_string())


if __name__ == "__main__":
    main()
