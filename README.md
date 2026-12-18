# PISI3 – Final: previsão de chuva forte em Pernambuco

Projeto de Machine Learning com dados horários das estações automáticas do
INMET em Pernambuco (2018 a jun/2024) para entender e prever chuva forte
(>= 10 mm nas próximas 3horas) no Litoral/Mata, no Agreste e no Sertão, com
descoberta de regimes meteorológicos por clusterização, explicação por SHAP,
análise de justiça e um dashboard em Plotly Dash. Os regimes e os outliers são
estudados na estação do Recife, a que mais registra chuva forte; os padrões
regionais usam as 13 estações.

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
data/modelos/       scaler, PCA, K-Means, GMM e classificadores treinados
artefatos/          tabelas pequenas lidas pelo dashboard (versionadas)
reports/            tabelas de cobertura e resultados
src/config.py       caminhos, estações, regiões e parâmetros
src/extract_pe.py   extração de PE
src/preprocess.py   limpeza, variáveis e alvo
src/pluviometro.py  verificação de falha do pluviômetro
src/avaliacao.py    episódios, bootstrap por blocos de dias, subgrupos e
                    avaliação por estação ou região
src/clustering.py   PCA + K-Means e GMM no Recife
src/eda.py          análise exploratória dos regimes e dos outliers
src/figuras.py      figuras Plotly (usadas no dashboard; HTML em reports/figuras/)
src/umidade.py      verificação de falha do sensor de umidade (comparação com as vizinhas)
src/eda_estado.py   padrões que antecedem a chuva forte nas 13 estações de PE
src/figuras_estado.py figuras da análise de Pernambuco
src/classificacao.py regressão logística e XGBoost, com e sem os regimes
src/shap_recife.py  explicação dos classificadores com SHAP
src/figuras_shap.py figuras do SHAP
src/metricas_grupo.py métricas por grupo (região, época...) com IC, diferenças e lacunas pareadas
src/justica_recife.py justiça do classificador do Recife entre épocas, períodos do dia e regimes
src/justica_regioes.py modelo do Recife contra modelo treinado com as 13 estações, por região
src/figuras_justica.py figuras da análise de justiça
src/malha_pe.py    contorno de PE e divisas dos municípios para o mapa (artefatos/pe_mapa.geojson)
src/componentes.py  pedaços de layout do dashboard
app.py              dashboard em Plotly Dash (lê só artefatos/)
paginas/            páginas do dashboard
assets/             estilo do dashboard
```

## Como reproduzir
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell (cmd: .venv\Scripts\activate; Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt   # requirements.txt tem só o que o dashboard usa

# Coloque 2018.csv ... 2024.csv do INMET em original-dataset/
python -m src.extract_pe        # ~30 s
python -m src.preprocess        # ~10 s
python -m src.avaliacao         # ~3 s  (subgrupos e composição das regiões)
python -m src.clustering        # ~1,5 min
python -m src.eda               # ~40 s
python -m src.figuras           # ~5 s  (HTML em reports/figuras/)
python -m src.eda_estado        # ~1,5 min
python -m src.malha_pe          # ~5 s  (para refazer o mapa; precisa de internet e shapely)
python -m src.figuras_estado    # ~5 s
python -m src.classificacao     # ~2,5 min
python -m src.shap_recife       # ~5 s
python -m src.figuras_shap      # ~5 s
python -m src.justica_recife    # ~20 s
python -m src.justica_regioes   # ~10 min (treina os modelos de Pernambuco e faz o bootstrap)
python -m src.figuras_justica   # ~5 s
python app.py                   # dashboard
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
- **Variáveis** (só informação até t): chuva na hora, em 3h, 6h e 24h (as
  somas exigem todas as horas da janela);
  anomalia de pressão (pressão menos a média da estação em 2018-19, para
  comparar estações de altitudes diferentes) e sua tendência em 3h;
  temperatura, ponto de orvalho, déficit de orvalho, umidade e sua tendência;
  radiação; hora e mês cíclicos.
- **Mudança de local**: a estação de Caruaru foi transferida em 2018 (cerca de
  300 m mais alta), então a anomalia de pressão usa uma média para cada local.
- **Vento fora dos modelos**: o anemômetro do Recife ficou sem dados de
  set/2019 a nov/2020 (90% de 2020 vazio). As colunas de vento ficam no
  parquet, mas não entram no PCA, nos clusters nem nos classificadores.
- **Pluviômetro**: Sequências de 5 ou mais dias com 0 mm são suspeitas quando 
  têm pelo menos 2 dias com umidade média >= 90% (dias assim quase sempre têm chuva)
  ou, se a sequência for úmida (média >= 75%), pelo menos 2 dias com >= 20 mm 
  numa estação a até 150 km. A chuva desses dias vira faltante
  (`reports/pluviometro_sequencias_zero.csv`). Recife não tem nenhuma.
- **Cobertura**: estações-ano com menos de 60% das horas com alvo válido são
  descartadas (`reports/cobertura_estacao_ano.csv`).
- **Divisão temporal**: treino 2018-19, validação 2020, teste 2021 (Recife) ou
  2021-2024 (demais estações). Recife não tem dados depois de 12/11/2021.
- **Regiões**: as estações que formam cada região mudam de ano para ano
  (`reports/composicao_regioes.csv`), então os resultados regionais devem ser
  lidos junto com os resultados por estação.

## Análise exploratória e outliers
- **Outliers de uma variável**: limites de 3 IQR calculados no treino, no valor
  medido e no desvio da média de hora e mês. No valor medido quase nada passa do
  limite; no desvio aparecem as horas de chuva.
- **Picos isolados** (valor que foge dos dois vizinhos): 1 em 33 mil horas.
  Os dados do INMET já chegam sem erros grosseiros.
- **Outliers multivariados**: Mahalanobis, GMM e Isolation Forest no espaço do
  PCA, com limite no 1% mais extremo do treino; outlier = apontado por pelo menos
  dois métodos. Nas 7 variáveis a covariância é singular (déficit = temperatura -
  orvalho), por isso a distância é calculada no PCA.
- **Extremos de pressão são tempo real**: a pressão diária do Recife acompanha a
  das outras estações (correlação 0,95; com Palmares, 0,99).
- **Deriva do sensor de umidade em 2021**: a partir de 14/05/2021 a umidade do
  Recife passa do teto de 95% que nunca tinha passado em 2018-2020 (chega a 100%
  em dias sem chuva) e fica de 5 a 7 pontos acima do normal, enquanto as outras
  estações não sobem. Na mesma época do ano, o regime úmido vai de 11% para 25%
  das horas sem a chuva forte aumentar (`artefatos/eda_deriva_comparacao.csv`).
- **Sensibilidade**: tirar do treino até 1% das horas mais raras não muda os
  regimes (ARI >= 0,96); tirar 2% ou mais desloca a fronteira entre os regimes 1
  e 2 (ARI ~0,45). O regime úmido é a cauda de um contínuo.

## Chuva forte em Pernambuco
Os padrões são procurados em 2018-2020 e conferidos em 2021-2024. As variáveis
viram desvio do normal de cada estação, mês e hora (média de 2018-2020).
- **Quando**: Litoral/Mata de abril a julho, à noite e de madrugada; Sertão de
  dezembro a abril, da tarde à noite; Agreste de fevereiro a abril, à tarde.
- **Como começa**: só 24% dos episódios do Litoral começam sem chuva nas 6h
  anteriores, contra 44% no Agreste e 65% no Sertão.
- **O que vem antes** (chuva que vira forte x chuva que fica fraca, 6h antes do
  início): ar mais úmido (ponto de orvalho mais alto) e vento de leste mais fraco
  nas três regiões; no interior, menos vento de sul; no Sertão, vento mais calmo
  e pressão mais baixa; no Agreste, mais calor.
- **Melhor variável sozinha (AUC)**: ponto de orvalho medido no Agreste e no
  Sertão (0,85); chuva nas últimas 6h no Litoral (0,84). A ordem se repete em
  2021-2024.
- **Limiar de umidade**: no interior, abaixo de 18 °C de ponto de orvalho a
  chuva forte quase não acontece; a partir de 20 °C a chance fica 20 a 40 vezes
  maior.
- **Sensor de umidade de Cabrobó** com falha de fev/2019 a dez/2020
  (`artefatos/estado_umidade_suspeita.csv`): umidade, orvalho e déficit desse
  período ficam fora da análise, assim como a umidade do Recife depois da deriva.

## Classificação no Recife
- **Modelos**: regressão logística e XGBoost, cada um com quatro conjuntos de
  variáveis: sem regime; com o regime do K-Means; com a probabilidade de cada
  regime no GMM; e sem as variáveis de umidade (umidade, sua tendência, ponto de
  orvalho e déficit de orvalho). Este último também fica sem regime, porque os
  regimes são calculados com essas variáveis.
- **Referências**: climatologia (frequência de chuva forte por mês e período do
  dia no treino); persistência (alerta quando a chuva das últimas 3h chega a
  x mm, com x escolhido na validação); e uma regressão logística só com a chuva
  da última hora, 3h e 6h.
- **Escolha**: treino em 2018-19; tudo o mais é escolhido na validação (2020).
  O peso da classe rara (`class_weight` na logística, `scale_pos_weight` no
  XGBoost) é um só por algoritmo, o de maior PR-AUC médio nos conjuntos com e
  sem regime. Os demais hiperparâmetros saem pelo maior PR-AUC.
- **XGBoost com 10 sementes**: a previsão é a média das 10, e a variação de cada
  semente sozinha fica em `artefatos/classif_sementes.csv`.
- **Métricas** (`artefatos/classif_metricas.csv`), com IC 95% por bootstrap de
  blocos de dias: PR-AUC, ROC-AUC, Brier e, no limiar, precisão, recall, F1, CSI
  e % de horas em alerta. Cada uma em todas as horas, nas horas sem chuva nas
  últimas 3h (o início da chuva) e nas horas com chuva (a continuação).
- **Por episódio** (`artefatos/classif_episodios.csv`): se houve alerta, se ele
  veio na primeira hora positiva ou até 3h antes (antecipado) e o atraso
  mediano em horas.
- **Diferenças entre modelos** são pareadas (mesmas reamostras,
  `artefatos/classif_diferencas.csv`). São muitas comparações para 32
  episódios, então devem ser lidas como exploratórias.
- **Deriva de umidade**: a validação e o teste são separados em antes e depois
  de 14/05. Em 2020 o sensor estava bom, então o mesmo corte serve de controle
  para separar o efeito do sensor do efeito da época do ano
  (`artefatos/classif_deriva_controle.csv`).
- **O modelo não reconhece o início**: nenhum modelo dá alerta
  em hora sem chuva nas 3h anteriores, e quase nenhum episódio recebe alerta
  antes de a chuva começar. No Recife há só 25 a 26 horas de evento sem chuva
  anterior por ano, poucas demais para treinar a previsão do início. Essa
  pergunta fica para o modelo com todas as estações de PE: no Sertão, 65% dos
  episódios começam sem chuva nas 6h anteriores.

## Explicação dos classificadores (SHAP)
- **Cálculo**: na regressão logística o SHAP é exato. No
  XGBoost é o `TreeExplainer` em cada uma das 10 sementes, cortadas na árvore da
  parada antecipada, e a média dos valores. Tudo na escala de log-odds antes da
  calibração, que não muda a ordem. Seno e cosseno da hora (e do mês) são somados
  numa variável só; as variáveis também são somadas em grupos (chuva recente,
  chuva em 24 h, umidade, pressão, temperatura, radiação, hora, época).
- **Duas medidas**: a média do |SHAP| (`artefatos/shap_importancia.csv`) diz quanto
  uma variável mexe no escore; a diferença do SHAP médio entre horas com e sem
  evento (`artefatos/shap_separacao.csv`, com IC por bootstrap de dias) diz o que
  o modelo usa para separar as duas.
- **Horas secas** (`artefatos/shap_horas_secas.csv`): a maior probabilidade dada
  sem chuva nas 3h anteriores, comparada com o limiar de alerta.
- **Regime** (`artefatos/shap_regime.csv`): peso de cada grupo com e sem o regime
  do K-Means.
- **Umidade antes e depois de 14/05** (`artefatos/shap_umidade_deriva.csv`):
  contribuição média depois menos antes, em 2021 e em 2020 (controle), e a
  diferença entre os anos.
- **Episódios** (`artefatos/shap_episodios_tempo.csv` e `shap_episodios_cascata.csv`):
  um episódio do teste detectado pelos dois algoritmos (o de alerta mais cedo) e
  um perdido pelos dois (o de mais chuva), hora a hora.
- `artefatos/shap_por_hora.parquet` guarda o SHAP de cada hora da validação e do
  teste, com os valores medidos, para os gráficos de dependência.
