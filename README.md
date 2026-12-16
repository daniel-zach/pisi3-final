# PISI3 – Final: previsão de chuva forte no Recife

Projeto de Machine Learning com dados horários das estações automáticas do
INMET em Pernambuco (2018 a jun/2024) para prever chuva forte (>= 10 mm nas
próximas 3 horas) no Recife, com descoberta de regimes meteorológicos por
clusterização, explicação por SHAP, análise de justiça e um dashboard em
Plotly Dash.

## Perguntas de pesquisa
- **PP1**: Que regimes meteorológicos aparecem no Recife após a redução de
  dimensionalidade, e K-Means e GMM encontram os mesmos?
- **PP2**: Esses regimes melhoram a previsão de chuva forte, e o desempenho é
  justo entre épocas, horários e regiões? Treinar com mais dados de PE reduz a
  desigualdade?

## Estrutura
```
original-dataset/   CSVs anuais do INMET (Brasil inteiro; não versionados)
data/interim/       pe_horario.parquet   – só PE, colunas padronizadas
data/processed/     pe_features.parquet  – variáveis derivadas, alvo e divisão
reports/            tabelas de cobertura e resultados
src/config.py       caminhos, estações, regiões e parâmetros
src/extract_pe.py   etapa 1: extração de PE
src/preprocess.py   etapa 2: limpeza, variáveis e alvo
```

## Como reproduzir
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# Coloque 2018.csv ... 2024.csv do INMET em original-dataset/
python -m src.extract_pe        # ~30 s
python -m src.preprocess        # ~10 s
```

## Dados e decisões do pré-processamento
- Filtro `,NE,PE,` nos CSVs: 13 estações, 736 mil linhas horárias.
- Formatos de data/hora e de faltantes (`-9999`, vazio) de 2018 e de 2019+ são
  unificados; decimais com vírgula e com ponto são aceitos.
- Valores fora de faixas físicas viram NaN; radiação vazia à noite vira 0.
- Cada estação é completada para uma grade horária contínua, para que lags e
  janelas olhem horas reais.
- **Alvo**: `alvo = 1` se a chuva somada em t+1, t+2 e t+3 for >= 10 mm. Só
  entram horas com as três medições futuras presentes.
- **Variáveis** (só informação até t): chuva na hora, em 3 h, 6 h e 24 h;
  anomalia de pressão (pressão menos a média da estação em 2018-19, para
  comparar estações de altitudes diferentes) e sua tendência em 3 h;
  temperatura, ponto de orvalho, déficit de orvalho, umidade e sua tendência;
  radiação; vento (velocidade, rajada, componentes u/v); hora e mês cíclicos.
- **Cobertura**: estações-ano com menos de 60% das horas com alvo válido são
  descartadas (`reports/cobertura_estacao_ano.csv`).
- **Divisão temporal**: treino 2018-19, validação 2020, teste 2021 (Recife) ou
  2021-2024 (demais estações). Recife não tem dados depois de 12/11/2021.
