"""Previsão dos classificadores dentro do dashboard, só com numpy e pandas.

Os modelos treinados ficam em data/modelos/ (joblib, scikit-learn e XGBoost),
que não vão para o deploy. O src.exportar_modelos copia deles só os números
necessários para artefatos/modelos_app.json, e este módulo refaz a conta:

- regressão logística: padroniza, multiplica pelos coeficientes, sigmoide;
- XGBoost: percorre as árvores de cada semente, soma as folhas, sigmoide, e
  tira a média das sementes;
- depois, a calibração de Platt e o limiar escolhidos na validação.

A entrada é uma tabela com as colunas da base horária (as mesmas do treino).
Seno e cosseno da hora e do mês e as colunas de região são calculados aqui.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import ARTEFATOS_DIR

ARQUIVO = ARTEFATOS_DIR / "modelos_app.json"
REGIOES = {"regiao_litoral": "Litoral/Mata", "regiao_agreste": "Agreste", "regiao_sertao": "Sertão"}


@lru_cache(maxsize=None)
def _carregar() -> dict:
    import json
    dados = json.loads(ARQUIVO.read_text(encoding="utf-8"))
    for m in dados["modelos"].values():
        if m["algoritmo"] == "xgboost":
            for s in m["xgboost"]["sementes"]:
                s["var"] = np.asarray(s["var"], dtype=np.int32)
                # O XGBoost compara em float32; com o corte em float32 a conta dá igual
                s["corte"] = np.asarray(s["corte"], dtype=np.float32)
                s["esq"] = np.asarray(s["esq"], dtype=np.int32)
                s["dir"] = np.asarray(s["dir"], dtype=np.int32)
                s["padrao_esq"] = np.asarray(s["padrao_esq"], dtype=bool)
                s["raiz"] = np.asarray(s["raiz"], dtype=np.int32)
        else:
            for chave in ("media", "escala", "coef"):
                m["logistica"][chave] = np.asarray(m["logistica"][chave], dtype=float)
    return dados


def modelos() -> dict:
    """Nome → informações do modelo (treino, algoritmo, colunas, limiar...)."""
    return _carregar()["modelos"]


def info(nome: str) -> dict:
    return modelos()[nome]


def limiar(nome: str, regiao: str | None = None) -> float:
    m = info(nome)
    if regiao and m.get("limiar_regiao"):
        return m["limiar_regiao"][regiao]
    return m["limiar"]


# ---------- entradas ----------

def completar(d: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta as colunas que o treino usa e a base não guarda."""
    d = d.copy()
    if "hora_sin" not in d:
        d["hora_sin"] = np.sin(2 * np.pi * d["hora_local"].astype(float) / 24)
        d["hora_cos"] = np.cos(2 * np.pi * d["hora_local"].astype(float) / 24)
    if "mes_sin" not in d:
        d["mes_sin"] = np.sin(2 * np.pi * (d["mes"].astype(float) - 1) / 12)
        d["mes_cos"] = np.cos(2 * np.pi * (d["mes"].astype(float) - 1) / 12)
    if "regiao" in d:
        for coluna, regiao in REGIOES.items():
            if coluna not in d:
                d[coluna] = (d["regiao"].astype(str) == regiao).astype(float)
    return d


def matriz(nome: str, d: pd.DataFrame) -> np.ndarray:
    m = info(nome)
    d = completar(d)
    X = d[m["colunas"]].to_numpy(dtype=float, copy=True)
    for i, c in enumerate(m["colunas"]):
        if c in m["log1p"]:
            X[:, i] = np.log1p(X[:, i])
    return X


# ---------- modelos ----------

def _sigmoide(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def margem_logistica(m: dict, X: np.ndarray) -> np.ndarray:
    lr = m["logistica"]
    return ((X - lr["media"]) / lr["escala"]) @ lr["coef"] + lr["intercepto"]


def margem_arvores(s: dict, X: np.ndarray, base: float) -> np.ndarray:
    """Soma das folhas de todas as árvores de uma semente, para cada linha."""
    X32 = X.astype(np.float32)
    n = len(X32)
    no = np.broadcast_to(s["raiz"], (n, len(s["raiz"]))).copy()   # nó atual de cada linha em cada árvore
    linhas = np.arange(n)[:, None]
    for _ in range(s["profundidade"]):
        folha = s["esq"][no] < 0
        if folha.all():
            break
        x = X32[linhas, s["var"][no]]
        vai_esq = np.where(np.isnan(x), s["padrao_esq"][no], x < s["corte"][no])
        proximo = np.where(vai_esq, s["esq"][no], s["dir"][no])
        no = np.where(folha, no, proximo)
    # Nas folhas, o "corte" guarda o valor da folha
    return base + s["corte"][no].astype(np.float64).sum(axis=1)


def probabilidade_bruta(nome: str, X: np.ndarray) -> np.ndarray:
    m = info(nome)
    if m["algoritmo"] == "logistica":
        return _sigmoide(margem_logistica(m, X))
    xgb = m["xgboost"]
    return np.mean([_sigmoide(margem_arvores(s, X, xgb["margem_base"])) for s in xgb["sementes"]], axis=0)


def prever(nome: str, d: pd.DataFrame, calibrada: bool = True, lote: int = 5000) -> np.ndarray:
    """Probabilidade de chuva forte nas 3 h seguintes. NaN onde falta alguma
    variável do modelo: ele foi treinado só com horas completas."""
    X = matriz(nome, d)
    saida = np.full(len(X), np.nan)
    ok = ~np.isnan(X).any(axis=1)
    idx = np.flatnonzero(ok)
    for i in range(0, len(idx), lote):
        parte = idx[i:i + lote]
        saida[parte] = probabilidade_bruta(nome, X[parte])
    if calibrada:
        a, b = info(nome)["calibracao"]
        saida[ok] = _sigmoide(a * _logit(saida[ok]) + b)
    return saida


# ---------- conferência com as dependências do dashboard ----------

def main():
    """Refaz as previsões do Recife a partir da base do dashboard e compara com
    as salvas por src.classificacao. Roda só com o requirements.txt."""
    import time

    base = pd.read_parquet(ARTEFATOS_DIR / "base_horaria.parquet")
    salvas = pd.read_parquet(ARTEFATOS_DIR / "classif_previsoes.parquet")
    recife = base[base["codigo"] == "A301"].set_index("datahora_local")
    print(f"{len(modelos())} modelos em {ARQUIVO.name}")
    for nome, coluna in [("recife__logistica", "prob_logistica__sem_regime"),
                         ("recife__xgboost", "prob_xgboost__sem_regime"),
                         ("recife_sem_umidade__logistica", "prob_logistica__sem_umidade"),
                         ("recife_sem_umidade__xgboost", "prob_xgboost__sem_umidade")]:
        s = salvas.dropna(subset=[coluna])
        t = time.time()
        p = prever(nome, recife.loc[s["datahora_local"]].reset_index())
        dif = np.abs(p - s[coluna].to_numpy(float))
        print(f"{nome:32s} {len(s):6d} horas  diferença máx. {np.nanmax(dif):.1e}  "
              f"sem previsão {int(np.isnan(p).sum())}  {time.time() - t:.2f} s")
    # 13/05/2021 02 h: 2 h antes de um episódio do teste, que os modelos do Recife alertaram
    uma = recife.loc[[pd.Timestamp("2021-05-13 02:00")]].reset_index()
    for nome in modelos():
        t = time.time()
        p = prever(nome, uma.assign(regiao="Litoral/Mata"))[0]
        print(f"13/05/2021 02 h · {nome:32s} {p:6.1%}  limiar {limiar(nome):5.1%}  "
              f"{'ALERTA' if p >= limiar(nome) else '      '}  {(time.time() - t) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
