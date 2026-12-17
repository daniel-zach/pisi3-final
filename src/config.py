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

# Coordenadas aproximadas das estações (os CSVs trazem lat/lon truncadas).
# Servem só para mapas no dashboard.
COORDENADAS = {
    "A301": (-8.06, -34.96), "A357": (-8.67, -35.57), "A322": (-8.91, -36.49),
    "A341": (-8.24, -35.99), "A328": (-7.84, -35.80), "A309": (-8.43, -37.06),
    "A349": (-8.51, -37.71), "A350": (-7.95, -38.30), "A329": (-8.50, -39.32),
    "A351": (-8.60, -38.58), "A307": (-9.39, -40.52), "A366": (-7.89, -40.10),
    "A370": (-8.06, -39.10),
}

# Modelos treinados (gerados pelos scripts, não versionados)
MODELS_DIR = ROOT / "data" / "modelos"
# Tabelas pequenas que o dashboard lê (versionadas, vão junto no deploy)
ARTEFATOS_DIR = ROOT / "artefatos"
