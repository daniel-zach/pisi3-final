"""Cópia enxuta da base horária para o dashboard.

O dashboard não lê data/ (fica fora do git e do deploy). Este script copia de
pe_features.parquet só as colunas que o app usa, com tipos menores (float32), para
artefatos/. Os gráficos da tela Dados são calculados a partir daqui.

Entrada: data/processed/pe_features.parquet, reports/cobertura_estacao_ano.csv
Saída:   artefatos/base_horaria.parquet
         artefatos/base_estacoes.csv
         artefatos/base_cobertura.csv

Uso: python -m src.base_app   (depois de src.preprocess)
"""
import pandas as pd

from src.avaliacao import marcar_episodios
from src.config import ARTEFATOS_DIR, COORDENADAS, PE_FEATURES_PARQUET, REPORTS_DIR

# Medições e variáveis derivadas. Ficam em float32 sem arredondar: é o mesmo
# valor que o XGBoost vê no treino (ele converte tudo para float32). A chuva é
# exceção: no treino o log1p é feito antes da conversão, então ela fica em
# float64 para a previsão a partir desta base sair igual à do treino.
CHUVA = ["precip_mm", "precip_3h", "precip_6h", "precip_24h"]
MEDICOES = [
    "precip_mm", "precip_3h", "precip_6h", "precip_24h",
    "pressao_mb", "pressao_anom", "pressao_tend_3h",
    "temp_c", "orvalho_c", "deficit_orvalho", "umid_pct", "umid_tend_3h",
    "radiacao_kjm2", "vento_vel_ms", "vento_rajada_ms", "vento_u", "vento_v",
    "chuva_prox_3h",
]
CATEGORIAS = ["codigo", "epoca", "periodo_dia", "divisao"]


def main():
    df = pd.read_parquet(PE_FEATURES_PARQUET)
    df = df.sort_values(["codigo", "datahora_utc"]).reset_index(drop=True)

    # Primeira hora de cada episódio, para contar episódios sem refazer a conta no app
    episodio = marcar_episodios(df)
    inicio = (episodio >= 0) & (episodio != episodio.shift())

    base = pd.DataFrame({"datahora_local": df["datahora_local"].astype("datetime64[s]")})
    for c in CATEGORIAS:
        base[c] = df[c].astype(str).astype("category")
    base["ano"] = df["ano"].astype("int16")
    base["mes"] = df["mes"].astype("int8")
    base["hora_local"] = df["hora_local"].astype("int8")
    for c in MEDICOES:
        base[c] = df[c].astype("float64" if c in CHUVA else "float32")
    base["completa"] = df["completa"]
    base["alvo"] = df["alvo"].astype("int8")
    base["inicio_episodio"] = inicio.values

    estacoes = (df.groupby("codigo", observed=True)
                .agg(estacao=("estacao", "first"), regiao=("regiao", "first"), altitude=("altitude", "first"))
                .reset_index())
    estacoes["codigo"] = estacoes["codigo"].astype(str)
    estacoes["lat"] = estacoes["codigo"].map(lambda c: COORDENADAS[c][0])
    estacoes["lon"] = estacoes["codigo"].map(lambda c: COORDENADAS[c][1])

    cobertura = pd.read_csv(REPORTS_DIR / "cobertura_estacao_ano.csv")

    ARTEFATOS_DIR.mkdir(exist_ok=True)
    base.to_parquet(ARTEFATOS_DIR / "base_horaria.parquet", index=False, compression="zstd")
    estacoes.to_csv(ARTEFATOS_DIR / "base_estacoes.csv", index=False)
    cobertura.to_csv(ARTEFATOS_DIR / "base_cobertura.csv", index=False)

    tamanho = (ARTEFATOS_DIR / "base_horaria.parquet").stat().st_size / 1e6
    print(f"{len(base):,} horas, {base['codigo'].nunique()} estações, {int(base['inicio_episodio'].sum())} episódios")
    print(f"base_horaria.parquet: {tamanho:.1f} MB; memória: {base.memory_usage(deep=True).sum() / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
