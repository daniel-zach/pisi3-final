"""Exporta os classificadores para um formato que o dashboard lê sem
scikit-learn nem XGBoost, e confere se a previsão sai igual.

Entrada: data/modelos/recife_classificadores.joblib (src.classificacao)
         data/modelos/pe_classificadores.joblib     (src.justica_regioes)
         data/processed/pe_features.parquet
         artefatos/classif_previsoes.parquet, artefatos/regioes_resumo.json
Saída:   artefatos/modelos_app.json
         artefatos/modelos_app_conferencia.csv

Ficam de fora os modelos com o regime (precisariam também do PCA, do
K-Means e do GMM, e o regime não melhorou a previsão).

Uso: python -m src.exportar_modelos   (depois de src.justica_regioes e src.base_app)
"""
import json

import joblib
import numpy as np
import pandas as pd

from src import motor
from src.classificacao import calibrar, matriz, media_proba
from src.clustering import CHUVA
from src.config import ARTEFATOS_DIR, MODELS_DIR, PE_FEATURES_PARQUET, RECIFE

TOLERANCIA = 1e-5
# Nome no app → (arquivo, nome no arquivo)
ESCOLHIDOS = {
    "recife__logistica": ("recife", "logistica__sem_regime"),
    "recife__xgboost": ("recife", "xgboost__sem_regime"),
    "recife_sem_umidade__logistica": ("recife", "logistica__sem_umidade"),
    "recife_sem_umidade__xgboost": ("recife", "xgboost__sem_umidade"),
    "pe__logistica": ("pe", "pe__logistica"),
    "pe__xgboost": ("pe", "pe__xgboost"),
    "pe_sem_umidade__logistica": ("pe", "pe_sem_umidade__logistica"),
    "pe_sem_umidade__xgboost": ("pe", "pe_sem_umidade__xgboost"),
    "pe_ampliado__xgboost": ("pe", "pe_ampliado__xgboost"),
}
NOME_VARIAVEIS = {"sem_regime": "todas", "sem_umidade": "sem umidade", "ampliado": "todas + vento e região"}


def f32(valores) -> list:
    # O texto mais curto que volta ao mesmo float32 (o arquivo fica menor e a conta não muda)
    return [float(str(v)) for v in np.asarray(valores, dtype=np.float32)]


def exportar_logistica(pipeline) -> dict:
    escala, lr = pipeline.named_steps["standardscaler"], pipeline.named_steps["logisticregression"]
    return {"media": escala.mean_.tolist(), "escala": escala.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercepto": float(lr.intercept_[0])}


def exportar_semente(modelo) -> tuple[dict, float]:
    """Árvores de uma semente, até a iteração escolhida pela parada antecipada,
    juntas em vetores (os filhos apontam para a posição no vetor)."""
    booster = modelo.get_booster()[: modelo.best_iteration + 1]
    bruto = json.loads(booster.save_raw("json"))
    base = float(bruto["learner"]["learner_model_param"]["base_score"].strip("[]"))
    var, corte, esq, dir_, padrao, raiz = [], [], [], [], [], []
    profundidade = 0
    for arvore in bruto["learner"]["gradient_booster"]["model"]["trees"]:
        inicio = len(var)
        raiz.append(inicio)
        e, d = np.asarray(arvore["left_children"]), np.asarray(arvore["right_children"])
        folha = e < 0
        var += np.where(folha, 0, arvore["split_indices"]).tolist()
        corte += f32(arvore["split_conditions"])     # nas folhas, é o valor da folha
        esq += np.where(folha, -1, e + inicio).tolist()
        dir_ += np.where(folha, -1, d + inicio).tolist()
        padrao += [int(v) for v in arvore["default_left"]]
        profundidade = max(profundidade, profundidade_arvore(e, d))
    margem_base = float(np.log(base / (1 - base)))
    return {"var": var, "corte": corte, "esq": esq, "dir": dir_, "padrao_esq": padrao, "raiz": raiz,
            "profundidade": profundidade + 1}, margem_base


def profundidade_arvore(esq: np.ndarray, dir_: np.ndarray) -> int:
    nivel, pilha = 0, [(0, 0)]
    while pilha:
        no, n = pilha.pop()
        nivel = max(nivel, n)
        if esq[no] >= 0:
            pilha += [(esq[no], n + 1), (dir_[no], n + 1)]
    return nivel


def exportar(nome: str, salvo: dict, limiar_regiao: dict | None) -> dict:
    variaveis = salvo.get("variaveis", salvo.get("conjunto"))
    saida = {
        "treino": "Recife" if nome.startswith("recife") else "Pernambuco",
        "algoritmo": salvo["algoritmo"],
        "variaveis": NOME_VARIAVEIS.get(variaveis, variaveis),
        "colunas": list(salvo["colunas"]),
        "log1p": [c for c in CHUVA if c in salvo["colunas"]],
        "calibracao": [float(v) for v in salvo["calibracao"]],
        "limiar": float(salvo["limiar"]),
        "limiar_regiao": {r: float(v) for r, v in (limiar_regiao or {}).items()} or None,
    }
    if salvo["algoritmo"] == "logistica":
        saida["logistica"] = exportar_logistica(salvo["modelos"][0])
    else:
        sementes = [exportar_semente(m) for m in salvo["modelos"]]
        saida["xgboost"] = {"margem_base": sementes[0][1], "sementes": [s for s, _ in sementes]}
        assert all(abs(b - sementes[0][1]) < 1e-12 for _, b in sementes)
    return saida


# ---------- conferência ----------

def dados_conferencia() -> pd.DataFrame:
    df = pd.read_parquet(PE_FEATURES_PARQUET)
    df = df[df["divisao"].isin(["validacao", "teste"])].copy()
    for c in ["codigo", "regiao", "divisao", "epoca", "periodo_dia"]:
        df[c] = df[c].astype(str)
    for coluna, regiao in motor.REGIOES.items():
        df[coluna] = (df["regiao"] == regiao).astype(float)
    return df.reset_index(drop=True)


def conferir(nome: str, salvo: dict, df: pd.DataFrame) -> dict:
    """Motor numpy contra o modelo original, nas horas de validação e teste."""
    d = df if nome.startswith("pe") else df[df["codigo"] == RECIFE]
    d = d[d[salvo["colunas"]].notna().all(axis=1)]
    original = calibrar(media_proba(salvo["modelos"], matriz(d, salvo["colunas"])), salvo["calibracao"])
    novo = motor.prever(nome, d)
    dif = np.abs(novo - original)
    alerta_original, alerta_novo = original >= salvo["limiar"], novo >= motor.limiar(nome)
    return {"modelo": nome, "horas": len(d), "dif_max": float(dif.max()), "dif_media": float(dif.mean()),
            "alertas": int(alerta_original.sum()), "alertas_diferentes": int((alerta_original != alerta_novo).sum())}


def conferir_salvas(df: pd.DataFrame) -> list[dict]:
    """Motor numpy contra as probabilidades que src.classificacao salvou."""
    salvas = pd.read_parquet(ARTEFATOS_DIR / "classif_previsoes.parquet")
    recife = df[df["codigo"] == RECIFE].set_index("datahora_utc")
    linhas = []
    for app, coluna in [("recife__logistica", "prob_logistica__sem_regime"),
                        ("recife__xgboost", "prob_xgboost__sem_regime"),
                        ("recife_sem_umidade__logistica", "prob_logistica__sem_umidade"),
                        ("recife_sem_umidade__xgboost", "prob_xgboost__sem_umidade")]:
        s = salvas.dropna(subset=[coluna])
        novo = motor.prever(app, recife.loc[s["datahora_utc"]].reset_index())
        dif = np.abs(novo - s[coluna].to_numpy(float))
        linhas.append({"modelo": app, "horas": len(s), "dif_max": float(np.nanmax(dif)),
                       "dif_media": float(np.nanmean(dif)), "sem_previsao": int(np.isnan(novo).sum())})
    return linhas


def conferir_base() -> list[dict]:
    """Mesma previsão a partir da base do dashboard (arredondada e em float32)."""
    base = pd.read_parquet(ARTEFATOS_DIR / "base_horaria.parquet")
    estacoes = pd.read_csv(ARTEFATOS_DIR / "base_estacoes.csv").set_index("codigo")
    base["regiao"] = base["codigo"].astype(str).map(estacoes["regiao"])
    base = base[base["divisao"].isin(["validacao", "teste"])].reset_index(drop=True)
    completo = pd.read_parquet(PE_FEATURES_PARQUET)
    completo = completo[completo["divisao"].isin(["validacao", "teste"])].reset_index(drop=True)
    completo["regiao"] = completo["regiao"].astype(str)
    assert (completo["datahora_local"].to_numpy() == base["datahora_local"].to_numpy()).all()
    linhas = []
    for nome in ESCOLHIDOS:
        a, b = motor.prever(nome, completo), motor.prever(nome, base)
        ok = ~np.isnan(a) & ~np.isnan(b)
        lim = motor.limiar(nome)
        linhas.append({"modelo": nome, "horas": int(ok.sum()), "dif_max": float(np.abs(a - b)[ok].max()),
                       "dif_media": float(np.abs(a - b)[ok].mean()),
                       "alertas": int((a[ok] >= lim).sum()),
                       "alertas_diferentes": int(((a[ok] >= lim) != (b[ok] >= lim)).sum()),
                       "so_numa": int((np.isnan(a) != np.isnan(b)).sum())})
    return linhas


def main():
    arquivos = {"recife": joblib.load(MODELS_DIR / "recife_classificadores.joblib"),
                "pe": joblib.load(MODELS_DIR / "pe_classificadores.joblib")}
    # Limiar por região dos modelos do Recife (os de PE já vêm com ele no arquivo)
    resumo = json.loads((ARTEFATOS_DIR / "regioes_resumo.json").read_text(encoding="utf-8"))
    por_regiao = {m: v.get("limiar_regiao") for m, v in resumo.get("modelos", {}).items()}

    saida = {"descricao": "Classificadores de chuva forte (>= 10 mm nas 3 h seguintes) exportados de "
                          "data/modelos/ por src.exportar_modelos. Lidos por src.motor.",
             "modelos": {}}
    for nome, (arquivo, chave) in ESCOLHIDOS.items():
        salvo = arquivos[arquivo][chave]
        saida["modelos"][nome] = exportar(nome, salvo, salvo.get("limiar_regiao") or por_regiao.get(nome))
    ARTEFATOS_DIR.mkdir(exist_ok=True)
    (ARTEFATOS_DIR / "modelos_app.json").write_text(json.dumps(saida, separators=(",", ":"), ensure_ascii=False),
                                                    encoding="utf-8")
    motor._carregar.cache_clear()
    tamanho = (ARTEFATOS_DIR / "modelos_app.json").stat().st_size / 1e6
    print(f"modelos_app.json: {len(ESCOLHIDOS)} modelos, {tamanho:.1f} MB")

    df = dados_conferencia()
    contra_original = pd.DataFrame([conferir(n, arquivos[a][c], df) for n, (a, c) in ESCOLHIDOS.items()])
    contra_salvas = pd.DataFrame(conferir_salvas(df))
    contra_base = pd.DataFrame(conferir_base())
    tabela = pd.concat([contra_original.assign(comparacao="motor × modelo original"),
                        contra_salvas.assign(comparacao="motor × previsões salvas (classif_previsoes)"),
                        contra_base.assign(comparacao="pe_features × base do dashboard")], ignore_index=True)
    tabela.to_csv(ARTEFATOS_DIR / "modelos_app_conferencia.csv", index=False)
    pd.set_option("display.width", 160)
    print(tabela.to_string(index=False, float_format=lambda v: f"{v:.2e}"))

    erro = pd.concat([contra_original, contra_salvas])["dif_max"].max()
    if erro > TOLERANCIA:
        raise SystemExit(f"Diferença máxima {erro:.2e} acima de {TOLERANCIA:.0e}: o motor não reproduz os modelos")
    print(f"\nOK: o motor reproduz os modelos (diferença máxima {erro:.1e}).")


if __name__ == "__main__":
    main()
