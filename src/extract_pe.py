"""extrai as estações de Pernambuco dos CSVs anuais do INMET.

Os arquivos de original-dataset/ têm o Brasil inteiro (4,5 GB), então eles são
lidos linha a linha e só as linhas de PE são guardadas. O resultado é um
parquet com nomes de colunas curtos, data/hora em UTC e faltantes como NaN.

Uso: python -m src.extract_pe
"""
import csv
import io
import time

import numpy as np
import pandas as pd

from src.config import INTERIM_DIR, PE_RAW_PARQUET, RAW_DIR, REPORTS_DIR, YEARS

# Ordem das colunas nos CSVs (igual em todos os anos; só os nomes mudam)
COLUNAS = [
    "data", "hora", "precip_mm", "pressao_mb", "pressao_max_mb", "pressao_min_mb",
    "radiacao_kjm2", "temp_c", "orvalho_c", "temp_max_c", "temp_min_c",
    "orvalho_max_c", "orvalho_min_c", "umid_max_pct", "umid_min_pct", "umid_pct",
    "vento_dir_graus", "vento_rajada_ms", "vento_vel_ms",
    "regiao", "uf", "estacao", "codigo", "latitude", "longitude", "altitude", "fundacao",
]
NUMERICAS = COLUNAS[2:19]
FILTRO = ",NE,PE,"


def ler_ano(ano: int) -> pd.DataFrame:
    caminho = RAW_DIR / f"{ano}.csv"
    linhas = []
    with open(caminho, encoding="utf-8", errors="replace") as f:
        cabecalho = next(f)
        n_cols = next(csv.reader([cabecalho])).__len__()
        assert n_cols == len(COLUNAS), f"{caminho.name}: {n_cols} colunas"
        for linha in f:
            if FILTRO in linha:
                linhas.append(linha)
    df = pd.read_csv(io.StringIO("".join(linhas)), header=None, names=COLUNAS,
                     dtype=str, keep_default_na=False)
    return df


def para_numero(s: pd.Series) -> pd.Series:
    # Decimal com vírgula (",3", "960,8") e, em alguns anos, com ponto ("77.0")
    s = s.str.strip().str.replace(",", ".", regex=False)
    x = pd.to_numeric(s.replace("", np.nan), errors="coerce")
    return x.mask(x <= -9999)


def para_datahora(data: pd.Series, hora: pd.Series) -> pd.Series:
    # 2018: "2018-01-01" e "00:00"; 2019+: "2019/01/01" e "0000 UTC"
    d = data.str.replace("/", "-", regex=False)
    h = hora.str.replace(" UTC", "", regex=False).str.replace(":", "", regex=False).str.zfill(4)
    return pd.to_datetime(d + " " + h.str[:2] + ":" + h.str[2:], format="%Y-%m-%d %H:%M", utc=True)


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"datahora_utc": para_datahora(df["data"], df["hora"])})
    for c in ["codigo", "estacao"]:
        out[c] = df[c].str.strip()
    for c in NUMERICAS + ["latitude", "longitude", "altitude"]:
        out[c] = para_numero(df[c])
    return out


def main():
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    partes = []
    for ano in YEARS:
        t0 = time.time()
        bruto = ler_ano(ano)
        df = limpar(bruto)
        partes.append(df)
        print(f"{ano}: {len(df):>7} linhas de PE, {df['codigo'].nunique()} estações ({time.time() - t0:.0f} s)")
    pe = pd.concat(partes, ignore_index=True)
    pe = pe.drop_duplicates(["codigo", "datahora_utc"]).sort_values(["codigo", "datahora_utc"])
    # Latitude/longitude vêm truncadas para inteiros nos CSVs; as coordenadas
    # para uso ficam em config.COORDENADAS.
    pe = pe.drop(columns=["latitude", "longitude"])
    pe["codigo"] = pe["codigo"].astype("category")
    pe["estacao"] = pe["estacao"].astype("category")
    pe.to_parquet(PE_RAW_PARQUET, index=False)

    resumo = (pe.assign(ano=pe["datahora_utc"].dt.year,
                        com_dado=pe[NUMERICAS].notna().any(axis=1))
                .groupby(["codigo", "estacao", "ano"], observed=True)
                .agg(linhas=("datahora_utc", "size"), horas_com_dado=("com_dado", "sum"))
                .reset_index())
    resumo.to_csv(REPORTS_DIR / "pe_linhas_por_estacao_ano.csv", index=False)
    print(f"Total: {len(pe)} linhas, {pe['codigo'].nunique()} estações -> {PE_RAW_PARQUET}")


if __name__ == "__main__":
    main()
