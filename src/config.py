"""Caminhos, estações e parâmetros compartilhados pelo projeto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "original-dataset"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

PE_RAW_PARQUET = INTERIM_DIR / "pe_horario.parquet"
PE_FEATURES_PARQUET = PROCESSED_DIR / "pe_features.parquet"

YEARS = range(2018, 2025)
RECIFE = "A301"

# Alvo: chuva acumulada nas próximas 3 horas >= 10 mm
TARGET_HORIZON_H = 3
TARGET_THRESHOLD_MM = 10.0

# Divisão temporal (o mesmo esquema para Recife e para o modelo multi-estação)
TRAIN_YEARS = (2018, 2019)
VAL_YEARS = (2020,)
# Recife: teste 2021 (não há dados depois). Multi-estação: teste 2021-2024.

# Cobertura mínima de horas com alvo válido para manter uma estação-ano
MIN_COVERAGE = 0.60

# Região de cada estação de PE (mesorregiões do IBGE agrupadas em três).
# São Francisco Pernambucano entra em Sertão.
REGIAO_POR_ESTACAO = {
    "A301": "Litoral/Mata",   # Recife
    "A357": "Litoral/Mata",   # Palmares
    "A322": "Agreste",        # Garanhuns
    "A341": "Agreste",        # Caruaru
    "A328": "Agreste",        # Surubim
    "A309": "Sertão",         # Arcoverde
    "A349": "Sertão",         # Ibimirim
    "A350": "Sertão",         # Serra Talhada
    "A329": "Sertão",         # Cabrobó
    "A351": "Sertão",         # Floresta
    "A307": "Sertão",         # Petrolina
    "A366": "Sertão",         # Ouricuri
    "A370": "Sertão",         # Salgueiro
}

# Coordenadas das estações no INMET (os CSVs trazem lat/lon truncadas).
# Usadas nos mapas e para achar as estações vizinhas.
COORDENADAS = {
    "A301": (-8.0593, -34.9592), "A357": (-8.6667, -35.5681), "A322": (-8.9108, -36.4933),
    "A341": (-8.3653, -36.0283), "A328": (-7.8397, -35.8011), "A309": (-8.4336, -37.0556),
    "A349": (-8.5094, -37.7117), "A350": (-7.9542, -38.2950), "A329": (-8.5039, -39.3153),
    "A351": (-8.5989, -38.5842), "A307": (-9.3883, -40.5233), "A366": (-7.8858, -40.1028),
    "A370": (-8.0581, -39.0961),
}

# Estações que mudaram de lugar: data (UTC) da primeira medição no local novo.
MUDANCAS_DE_LOCAL = {
    "A341": "2018-07-19",
}

# Modelos treinados (gerados pelos scripts, não versionados)
MODELS_DIR = ROOT / "data" / "modelos"
# Tabelas pequenas que o dashboard lê (versionadas, vão junto no deploy)
ARTEFATOS_DIR = ROOT / "artefatos"
