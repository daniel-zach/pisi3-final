# PISI3 – Previsão de chuva forte em Pernambuco

## Links do projeto

- **Base de dados:** [Dados meteorológicos INMET 2018–2024 (Kaggle)](https://www.kaggle.com/datasets/gnomows/dados-metereologicos-2018-2024-inmet)
- **Dashboard (deploy):** [chuva-forte-pisi3 no Plotly Cloud](https://8213c8a6-22b6-46d6-8d8f-813ec0897d60.plotly.app/)
- **Artigo:** <!-- texto e o link do artigo -->

## Resumo

Projeto de Machine Learning com os dados horários das estações automáticas do
INMET em Pernambuco (13 estações, 2018 a jun/2024) para entender e prever
**chuva forte**, definida como 10 mm ou mais acumulados nas próximas 3 horas.

O trabalho tem quatro partes:

1. **Regimes meteorológicos:** PCA, K-Means e GMM no Recife, a estação que mais
   registra chuva forte.
2. **Padrões em Pernambuco:** quando e como a chuva forte começa no Litoral/Mata,
   no Agreste e no Sertão.
3. **Previsão:** regressão logística e XGBoost, com e sem os regimes, explicados
   com SHAP.
4. **Justiça:** o desempenho é parecido entre épocas do ano, períodos do dia e
   regiões? Treinar com todas as estações de PE reduz a diferença?

Os modelos são treinados em 2018-19, ajustados em 2020 e testados depois (2021
no Recife; 2021 a jun/2024 nas demais estações). Todas as métricas têm
intervalo de confiança de 95% por bootstrap de blocos de dias. Os resultados
estão num dashboard em Plotly Dash (seção [Dashboard](#dashboard)).

## Perguntas

- **PP1:** Que regimes meteorológicos aparecem no Recife após a redução de
  dimensionalidade, e K-Means e GMM encontram os mesmos?
- **PP2:** Esses regimes melhoram a previsão de chuva forte com 3 horas de
  antecedência, e em que o modelo se apoia (SHAP) quando alerta?
- **PP3:** O desempenho é parecido entre épocas do ano, períodos do dia e
  regiões, e treinar com as estações de Pernambuco reduz as diferenças?

## Principais achados e conclusões

**PP1 – Regimes**
- Aparecem 3 regimes no Recife: mais seco que o normal, próximo do normal e
  muito mais úmido que o normal. A taxa de chuva forte sobe de 0,08% no seco
  para 3,0% no úmido.
- K-Means e GMM concordam em 92% das horas (ARI 0,75). A estrutura é fraca
  (silhueta 0,22): os regimes são recortes de um contínuo, e o úmido é a cauda
  dele. Cada regime dura em média 3 a 5 horas.

**Qualidade dos dados**
- O sensor de umidade do Recife passa a marcar valores altos demais a partir de
  14/05/2021, e o de Cabrobó falha de fev/2019 a dez/2020. Por isso o teste do
  Recife é lido também antes e depois dessa data, e a umidade de Cabrobó nessa
  época é descartada.
- O anemômetro do Recife ficou quase um ano sem dados, então o vento não entra
  nos regimes nem nos modelos.

**Padrões em Pernambuco**
- A chuva forte vem em épocas diferentes: abril a julho no Litoral/Mata, de
  fevereiro a abril no Agreste e de dezembro a abril no Sertão.
- O ponto de orvalho é o melhor sinal isolado no Agreste e no Sertão (AUC 0,85).
  No interior, abaixo de 18 °C a chuva forte quase não acontece; a partir de
  20 °C a chance fica de 20 a 40 vezes maior.

**PP2 – Previsão**
- Não houve ganho detectável dos regimes: as diferenças de PR-AUC com e sem
  regime são próximas de zero e o intervalo de confiança inclui zero.
- Os modelos superam a climatologia e a persistência da chuva (PR-AUC de cerca de
  0,30 no teste, contra 2% de taxa base), e XGBoost e regressão logística ficam
  praticamente empatados.
- O modelo funciona como um detector de persistência: nenhum modelo alerta em
  hora sem chuva nas 3 horas anteriores, e só 4 dos 32 episódios do teste (12%)
  recebem alerta da regressão logística antes de a chuva forte começar (2 no
  XGBoost). O SHAP confirma que o alerta vem da chuva
  recente; sem chuva, a umidade e a época do ano aumentam o risco, mas não
  chegam perto do limiar.

**PP3 – Justiça**
- No Recife, o modelo quase não alerta na época seca (recall entre 0 e 0,08), e o
  recall da época chuvosa fica cerca de 0,35 acima. Um limiar por época elimina
  essa diferença, ao custo de mais alarmes falsos.
- Treinar com as 13 estações de PE **reduz** a diferença entre regiões na
  ordenação do risco (ROC-AUC) e na calibração, e o modelo continua bom no
  Litoral. Mas **não elimina** a diferença de recall: o Sertão fica com 0,14
  contra 0,38 no Litoral, porque lá a maioria dos episódios começa sem chuva
  prévia.

**Limitações**
- O Recife não tem dados depois de 12/11/2021, e o teste dele tem só 32 episódios.
  Muitas comparações são, por isso, exploratórias.
- Prever o início da chuva continua sem solução com este conjunto de variáveis.

## Dashboard

Em Plotly Dash, publicado no Plotly Cloud (link no topo). Tem dois modos, com a
mesma base de gráficos:

- **Pesquisa:** conta o trabalho em quatro atos (Conhecer, Entender, Prever,
  Questionar). Cada página responde uma pergunta: a resposta em uma frase, o
  gráfico principal, como ler e um bloco recolhido com o detalhe. Páginas:
  Início, Dados, Qualidade, Onde e quando, Tipos de tempo, Previsão,
  Explicação, Simulação, Justiça e Conclusões.
- **Explorar:** os mesmos gráficos em abas, sem texto, com todos os controles,
  filtros na lateral, tabela com os números, CSV e PNG para baixar e um link
  que reproduz a tela.

## Estrutura e tecnologias

**Tecnologias:** Python, pandas, NumPy, PyArrow, scikit-learn, XGBoost, SHAP,
SciPy, Plotly, Dash (dashboard) e Plotly Cloud (deploy).

```
original-dataset/   CSVs anuais do INMET (não versionados)
data/               dados tratados e modelos treinados (não versionados)
artefatos/          tabelas pequenas, cópia enxuta da base horária e modelos
                    exportados, que o dashboard lê (versionados)
reports/            tabelas de cobertura e composição das regiões
src/                pipeline: extração, pré-processamento, clusterização,
                    EDA, classificação, SHAP, justiça e figuras
paginas/            páginas do dashboard (Pesquisa) e a página Explorar (abas)
assets/             estilo do dashboard
app.py              dashboard em Plotly Dash
docs/metodologia.md decisões e detalhes de cada etapa
```

## Como reproduzir

Requer Python 3.10 ou mais novo.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

**Só ver o dashboard** (os resultados já estão em `artefatos/`):

```bash
python app.py
```

**Refazer toda a análise:** baixe os arquivos `2018.csv` a `2024.csv` da base do
Kaggle, coloque em `original-dataset/` e rode os scripts em ordem:

```bash
python -m src.extract_pe
python -m src.preprocess
python -m src.base_app
python -m src.avaliacao
python -m src.clustering
python -m src.silhueta
python -m src.eda
python -m src.figuras
python -m src.eda_estado
python -m src.malha_pe              # opcional: refaz o mapa (precisa de internet)
python -m src.figuras_estado
python -m src.classificacao
python -m src.figuras_classificacao
python -m src.shap_recife
python -m src.figuras_shap
python -m src.justica_recife
python -m src.justica_regioes
python -m src.figuras_justica
python -m src.exportar_modelos
python app.py
```
