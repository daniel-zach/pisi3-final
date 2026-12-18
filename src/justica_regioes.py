"""Justiça entre regiões de Pernambuco: modelo do Recife contra modelo do estado.

Dois modelos com as mesmas variáveis e o mesmo esquema de anos:
  - Recife: os classificadores do src.classificacao, treinados só com o Recife
  - Pernambuco: treinados com as 13 estações em 2018-19, escolhidos e
    calibrados com as 13 estações em 2020
Os dois são testados em todas as estações de 2021 a 2024 e comparados por
região (Litoral/Mata, Agreste, Sertão) e por estação. A pergunta é se treinar
com o estado inteiro diminui a diferença de desempenho entre as regiões.

Também entram:
  - Pernambuco ampliado (só XGBoost): mais o vento e a região. O vento não
    entra no modelo do Recife porque o anemômetro de lá ficou sem dados de
    set/2019 a nov/2020; o XGBoost aceita esses buracos, a regressão logística não.
  - persistência: alerta quando a chuva das últimas 3 h chega a x mm
  - duas políticas de limiar: único (o da validação do próprio modelo) e por
    região (maior F1 de cada região na validação de 2020)
  - modelos sem umidade, avaliados nas horas em que só a umidade falta
    (Cabrobó 2021 e Ibimirim 2023-24 ficaram sem o sensor de umidade)

A umidade de Cabrobó de fev/2019 a dez/2020 é apagada antes do treino, pela
mesma regra da análise exploratória (src.umidade). O pe_features fica com os
valores originais, para a análise continuar mostrando a falha.

Uso: python -m src.justica_regioes   (depois de src.classificacao)
"""
import json
import time

import joblib
import numpy as np
import pandas as pd

from src import metricas_grupo as mg
from src.avaliacao import MIN_EPISODIOS, marcar_episodios, pesos_bootstrap
from src.classificacao import (GRADE, PESO, UMIDADE, ajustar, atrasos, episodios, finalizar,
                               limiar_f1, matriz, media_proba, pr_roc, prever)
from src.config import ARTEFATOS_DIR, MODELS_DIR, PE_FEATURES_PARQUET, REGIAO_POR_ESTACAO
from src.preprocess import FEATURES
from src.umidade import apagar_umidade_suspeita, periodos_suspeitos

N_BOOTSTRAP = 1000
REGIOES = ["Litoral/Mata", "Agreste", "Sertão"]
VENTO = ["vento_u", "vento_v", "vento_vel_ms"]
DUMMIES_REGIAO = {"Litoral/Mata": "regiao_litoral", "Agreste": "regiao_agreste", "Sertão": "regiao_sertao"}
SEM_UMIDADE = [f for f in FEATURES if f not in UMIDADE]
VARIAVEIS = {"pe": "sem_regime", "pe_sem_umidade": "sem_umidade", "pe_ampliado": "ampliado"}
RECORTES = {"todas as horas": None, "sem chuva nas últimas 3h": 0}
POLITICAS = ["limiar único", "limiar por região"]
ALGORITMOS = ["logistica", "xgboost"]
METRICAS_COMPARADAS = ["pr_auc", "roc_auc", "obs_prev", "recall", "falso_alarme", "precisao",
                       "episodios_detectados", "episodios_antecipados"]

# Conjuntos de avaliação: horas usadas e modelos comparados em cada um
AVALIACOES = {
    "principal": {"completa": "completa",
                  "modelos": ["recife__logistica", "recife__xgboost", "pe__logistica", "pe__xgboost",
                              "pe_ampliado__xgboost", "referencia__persistencia"]},
    "sem umidade": {"completa": "completa_sem_umidade",
                    "modelos": ["recife_sem_umidade__logistica", "recife_sem_umidade__xgboost",
                                "pe_sem_umidade__logistica", "pe_sem_umidade__xgboost",
                                "referencia__persistencia"]},
}
# Pares Pernambuco − Recife comparados de forma pareada
PARES = {"principal": {a: (f"pe__{a}", f"recife__{a}") for a in ALGORITMOS},
         "sem umidade": {a: (f"pe_sem_umidade__{a}", f"recife_sem_umidade__{a}") for a in ALGORITMOS}}


# ---------- dados ----------

def carregar() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(PE_FEATURES_PARQUET)
    for c in ["codigo", "estacao", "regiao", "epoca", "periodo_dia", "divisao"]:
        df[c] = df[c].astype(str)
    # Mesma regra da análise exploratória: só o sensor de Cabrobó é marcado
    _, periodos = periodos_suspeitos(df)
    df = apagar_umidade_suspeita(df, periodos)
    df["completa"] = df[FEATURES].notna().all(axis=1)
    df["completa_sem_umidade"] = df[SEM_UMIDADE].notna().all(axis=1)
    for regiao, coluna in DUMMIES_REGIAO.items():
        df[coluna] = (df["regiao"] == regiao).astype(float)
    # Nomes na grafia oficial (os arquivos trazem maiúsculas sem acento)
    df["estacao"] = df["estacao"].str.title().replace({"Cabrobo": "Cabrobó", "Arco Verde": "Arcoverde"})
    df = df.sort_values(["codigo", "datahora_utc"]).reset_index(drop=True)
    return df, periodos


# ---------- modelos ----------

def modelos_recife() -> dict:
    """Classificadores do src.classificacao, com a calibração e o limiar de lá."""
    salvos = joblib.load(MODELS_DIR / "recife_classificadores.joblib")
    saida = {}
    for conjunto, nome in [("sem_regime", "recife"), ("sem_umidade", "recife_sem_umidade")]:
        for a in ALGORITMOS:
            s = salvos[f"{a}__{conjunto}"]
            saida[f"{nome}__{a}"] = {
                "treino": "Recife", "algoritmo": a, "variaveis": conjunto, "colunas": s["colunas"],
                "params": s["params"], "modelos": s["modelos"], "calibracao": s["calibracao"],
                "limiar": s["limiar"], "probabilidade": True,
                "prever_bruto": (lambda l, c: lambda d: media_proba(l, matriz(d, c)))(s["modelos"], s["colunas"])}
    return saida


def peso_fixo(algoritmo: str) -> dict:
    # O peso da classe rara é o escolhido na classificação do Recife
    resumo = json.loads((ARTEFATOS_DIR / "classif_resumo.json").read_text(encoding="utf-8"))
    texto = resumo["pesos"][algoritmo]
    valor = None if texto == "None" else (texto if algoritmo == "logistica" else float(texto))
    return {PESO[algoritmo][0]: valor}


def treinar_pe(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    conjuntos = {
        "pe": ("completa", FEATURES, ALGORITMOS),
        "pe_sem_umidade": ("completa_sem_umidade", SEM_UMIDADE, ALGORITMOS),
        "pe_ampliado": ("completa", FEATURES + VENTO + list(DUMMIES_REGIAO.values()), ["xgboost"]),
    }
    modelos, linhas = {}, []
    for nome, (completa, colunas, algoritmos) in conjuntos.items():
        tr = df[(df["divisao"] == "treino") & df[completa]]
        va = df[(df["divisao"] == "validacao") & df[completa]]
        Xtr, Xva = matriz(tr, colunas), matriz(va, colunas)
        ytr, yva = tr["alvo"].to_numpy(), va["alvo"].to_numpy()
        for a in algoritmos:
            melhor = None
            for params in GRADE[a]:
                completo = {**params, **peso_fixo(a)}
                t0 = time.time()
                lista, extra = ajustar(a, completo, Xtr, ytr, Xva, yva)
                pr, roc = pr_roc(yva, media_proba(lista, Xva))
                linhas.append({"modelo": f"{nome}__{a}", "params": json.dumps(params), **extra,
                               "pr_auc_validacao": pr, "roc_auc_validacao": roc,
                               "segundos": round(time.time() - t0, 1)})
                if melhor is None or pr > melhor[0]:
                    melhor = (pr, lista, {**completo, **extra})
            info = {"treino": "Pernambuco", "algoritmo": a, "variaveis": VARIAVEIS[nome],
                    "conjunto": nome, "coluna": f"{nome}__{a}",
                    "colunas": colunas, "params": melhor[2], "modelos": melhor[1], "probabilidade": True,
                    "prever_bruto": (lambda l, c: lambda d: media_proba(l, matriz(d, c)))(melhor[1], colunas)}
            modelos[f"{nome}__{a}"] = finalizar(info, va, yva)
        print(f"  {nome}: {len(tr):,} horas de treino ({int(ytr.sum())} com evento)".replace(",", "."))
    grade = pd.DataFrame(linhas)
    grade["escolhido"] = grade.groupby("modelo")["pr_auc_validacao"].transform("max") == grade["pr_auc_validacao"]
    return modelos, grade


def persistencia(df: pd.DataFrame) -> dict:
    va = df[(df["divisao"] == "validacao") & df["completa"]]
    info = {"treino": "referência", "algoritmo": "referencia", "variaveis": "persistencia",
            "conjunto": "persistencia", "coluna": "referencia__persistencia",
            "colunas": ["precip_3h"], "params": {}, "probabilidade": False,
            "prever_bruto": lambda d: d["precip_3h"].to_numpy(float)}
    return finalizar(info, va, va["alvo"].to_numpy(), calibrar_prob=False)


def limiares_por_regiao(df: pd.DataFrame, modelos: dict, escores_val: dict) -> None:
    """Limiar de maior F1 em cada região, na validação de 2020."""
    for nome, info in modelos.items():
        val, s = escores_val[nome]
        info["limiar_regiao"] = {r: limiar_f1(val.loc[val["regiao"] == r, "alvo"].to_numpy(),
                                              s[(val["regiao"] == r).to_numpy()]) for r in REGIOES}


# ---------- avaliação ----------

def atrasos_por_estacao(d: pd.DataFrame, eps: pd.DataFrame, alerta: np.ndarray) -> np.ndarray:
    """Atraso do primeiro alerta em cada episódio, olhando só os alertas da mesma estação."""
    saida = np.full(len(eps), np.nan)
    codigo = d["codigo"].to_numpy()
    cod_ep = codigo[eps["linha"].to_numpy()]
    for cod in np.unique(cod_ep):
        linhas = np.flatnonzero(codigo == cod)
        sel = np.flatnonzero(cod_ep == cod)
        sub = d.iloc[linhas].reset_index(drop=True)
        saida[sel] = atrasos(sub, eps.iloc[sel], alerta[linhas].astype(float).reshape(-1, 1), [0.5])[:, 0]
    return saida


def grupos_de(d: pd.DataFrame) -> dict:
    """{(recorte, nível, grupo): máscara}"""
    grupos = {}
    for recorte, valor in RECORTES.items():
        base = np.ones(len(d), bool) if valor is None else (d["precip_3h"] == valor).to_numpy()
        grupos[(recorte, "Pernambuco", "Pernambuco")] = base
        for r in REGIOES:
            grupos[(recorte, "região", r)] = base & (d["regiao"] == r).to_numpy()
        for (cod, est), _ in d.groupby(["codigo", "estacao"]):
            grupos[(recorte, "estação", f"{est} ({cod})")] = base & (d["codigo"] == cod).to_numpy()
    return grupos


def avaliar(df: pd.DataFrame, modelos: dict, avaliacao: str, n: int):
    cfg = AVALIACOES[avaliacao]
    d = df[(df["divisao"] == "teste") & df[cfg["completa"]]].reset_index(drop=True)
    nomes = cfg["modelos"]
    y = d["alvo"].to_numpy().astype(np.int64)
    escores = {m: (prever(modelos[m], d), modelos[m]["probabilidade"]) for m in nomes}
    regiao = d["regiao"].to_numpy()
    alertas = {}
    for m in nomes:
        alertas[(m, POLITICAS[0])] = escores[m][0] >= modelos[m]["limiar"]
        limiar = pd.Series(regiao).map(modelos[m]["limiar_regiao"]).to_numpy(float)
        alertas[(m, POLITICAS[1])] = escores[m][0] >= limiar
    eps = episodios(d)
    atraso = {chave: atrasos_por_estacao(d, eps, a) for chave, a in alertas.items()}
    grupos = grupos_de(d)
    chaves, valor, amostras = mg.avaliar(y, escores, alertas, grupos, eps["linha"].to_numpy(), atraso,
                                         pesos_bootstrap(d, n, juntar_estacoes=True))
    ctx = mg.contexto(d, marcar_episodios(d).to_numpy(), grupos)

    # Tabela de episódios: quando cada modelo deu o primeiro alerta
    t = eps.copy()
    linha = t["linha"].to_numpy()
    t["codigo"], t["estacao"], t["regiao"] = (d[c].to_numpy()[linha] for c in ["codigo", "estacao", "regiao"])
    t["inicio_local"] = d["datahora_local"].to_numpy()[linha]
    t["comeca_sem_chuva"] = d["precip_3h"].to_numpy()[linha] == 0
    tabela_eps = pd.concat([t.drop(columns=["inicio", "fim", "linha", "episodio"])
                            .assign(avaliacao=avaliacao, modelo=m, politica=pol, atraso_h=a)
                            for (m, pol), a in atraso.items()], ignore_index=True)
    return chaves, valor, amostras, ctx, tabela_eps, len(d)


def comparacoes(acesso: mg.Amostras, avaliacao: str, ctx: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    eps = ctx.set_index("grupo")["episodios"]

    def registrar(tipo, recorte, nivel, grupo, algoritmo, politica, metrica, valor, amostra, **extra):
        inf, sup = mg.intervalo(amostra)
        linhas.append({"avaliacao": avaliacao, "tipo": tipo, "recorte": recorte, "nivel": nivel, "grupo": grupo,
                       "algoritmo": algoritmo, "politica": politica, "metrica": metrica,
                       "valor": valor, "ic_inf": inf, "ic_sup": sup, **extra})

    for algoritmo, (pe, rec) in PARES[avaliacao].items():
        for (recorte, nivel, grupo) in eps.index:
            for metrica in METRICAS_COMPARADAS:
                politicas = [""] if metrica in mg.METRICAS_ORDEM + mg.METRICAS_PROB else POLITICAS
                for pol in politicas:
                    chave_pe, chave_rec = ((recorte, nivel, grupo), pe, pol, metrica), ((recorte, nivel, grupo), rec, pol, metrica)
                    if chave_pe not in acesso.pos:
                        continue
                    v, a = acesso.diferenca(chave_pe, chave_rec)
                    registrar("Pernambuco − Recife", recorte, nivel, grupo, algoritmo, pol, metrica, v, a)

        # Lacuna entre as regiões: cada modelo e a diferença entre as lacunas
        for recorte in RECORTES:
            regioes = [(recorte, "região", r) for r in REGIOES]
            pequenos = any(eps[g] < MIN_EPISODIOS for g in regioes)
            for metrica in METRICAS_COMPARADAS:
                politicas = [""] if metrica in mg.METRICAS_ORDEM + mg.METRICAS_PROB else POLITICAS
                for pol in politicas:
                    lac = {}
                    for treino, m in [("Pernambuco", pe), ("Recife", rec)]:
                        r = acesso.lacuna(regioes, m, pol, metrica)
                        lac[treino] = r
                        registrar(f"lacuna entre regiões · {treino}", recorte, "região", "", algoritmo, pol, metrica,
                                  r["lacuna"], r["amostras"], grupo_maior=(r["grupo_maior"] or ("", "", ""))[2],
                                  grupo_menor=(r["grupo_menor"] or ("", "", ""))[2], grupos_pequenos=pequenos)
                    registrar("lacuna Pernambuco − lacuna Recife", recorte, "região", "", algoritmo, pol, metrica,
                              lac["Pernambuco"]["lacuna"] - lac["Recife"]["lacuna"],
                              lac["Pernambuco"]["amostras"] - lac["Recife"]["amostras"], grupos_pequenos=pequenos)
        # Efeito do limiar por região sobre a lacuna de recall, para os dois treinos
        for recorte in RECORTES:
            regioes = [(recorte, "região", r) for r in REGIOES]
            for treino, m in [("Pernambuco", pe), ("Recife", rec)]:
                for metrica in ["recall", "falso_alarme", "episodios_detectados"]:
                    unico = acesso.lacuna(regioes, m, POLITICAS[0], metrica)
                    regiao = acesso.lacuna(regioes, m, POLITICAS[1], metrica)
                    registrar(f"lacuna por região − lacuna única · {treino}", recorte, "região", "", algoritmo,
                              "", metrica, regiao["lacuna"] - unico["lacuna"], regiao["amostras"] - unico["amostras"])
    return pd.DataFrame(linhas)


# ---------- saída ----------

def mostrar(metricas: pd.DataFrame, comp: pd.DataFrame):
    pd.set_option("display.width", 250)

    def texto(v, a, b, sinal=""):
        return f"{v:{sinal}.3f} ({a:{sinal}.3f} a {b:{sinal}.3f})" if np.isfinite(v) else "—"

    m = metricas[(metricas["avaliacao"] == "principal") & (metricas["nivel"] != "estação")]
    for recorte in RECORTES:
        t = m[(m["recorte"] == recorte) & m["politica"].isin(["", POLITICAS[0]])
              & m["metrica"].isin(["pr_auc", "roc_auc", "obs_prev", "recall", "falso_alarme", "episodios_detectados",
                                   "episodios_antecipados"])]
        t = t.assign(texto=[texto(*v) for v in t[["valor", "ic_inf", "ic_sup"]].values])
        c = t.drop_duplicates("grupo").set_index("grupo")
        print(f"\nTeste 2021-24 · {recorte} · limiar único (IC 95%)")
        print("  " + " · ".join(f"{g}: {int(c.loc[g, 'horas']):,} h, {int(c.loc[g, 'horas_evento'])} com evento, "
                                f"{int(c.loc[g, 'episodios'])} episódios".replace(",", ".") for g in c.index))
        print(t.pivot_table(index=["grupo", "modelo"], columns="metrica", values="texto", aggfunc="first",
                            sort=False).to_string())

    c = comp[(comp["avaliacao"] == "principal")]
    t = c[(c["tipo"] == "Pernambuco − Recife") & (c["nivel"] != "estação")
          & c["metrica"].isin(["pr_auc", "roc_auc", "obs_prev", "recall", "falso_alarme"])
          & c["politica"].isin(["", POLITICAS[0]])]
    t = t.assign(texto=[texto(*v, "+") for v in t[["valor", "ic_inf", "ic_sup"]].values])
    print("\nPernambuco − Recife (mesmas reamostras):")
    print(t.pivot_table(index=["recorte", "algoritmo", "grupo"], columns="metrica", values="texto",
                        aggfunc="first", sort=False).to_string())
    t = c[c["tipo"].str.startswith("lacuna") & c["metrica"].isin(["roc_auc", "obs_prev", "recall", "falso_alarme"])
          & c["politica"].isin(["", POLITICAS[0]]) & ~c["tipo"].str.contains("única")]
    t = t.assign(texto=[texto(*v, "+") for v in t[["valor", "ic_inf", "ic_sup"]].values])
    print("\nLacuna entre regiões (região de maior − de menor valor), limiar único:")
    print(t.pivot_table(index=["recorte", "algoritmo", "tipo"], columns="metrica", values="texto",
                        aggfunc="first", sort=False).to_string())
    t = c[c["tipo"].str.contains("única")]
    t = t.assign(texto=[texto(*v, "+") for v in t[["valor", "ic_inf", "ic_sup"]].values])
    print("\nEfeito do limiar por região na lacuna (lacuna por região − lacuna única):")
    print(t.pivot_table(index=["recorte", "algoritmo", "tipo"], columns="metrica", values="texto",
                        aggfunc="first", sort=False).to_string())


def main():
    t0 = time.time()
    df, periodos_umidade = carregar()
    print("Treino dos modelos de Pernambuco:")
    modelos, grade = treinar_pe(df)
    modelos.update(modelos_recife())
    modelos["referencia__persistencia"] = persistencia(df)
    print(f"  {time.time() - t0:.0f} s")

    # Limiar por região: escolhido na validação de 2020, nas horas de cada avaliação
    for cfg in AVALIACOES.values():
        val = df[(df["divisao"] == "validacao") & df[cfg["completa"]]].reset_index(drop=True)
        sub = {m: modelos[m] for m in cfg["modelos"] if "limiar_regiao" not in modelos[m]}
        limiares_por_regiao(df, sub, {m: (val, prever(modelos[m], val)) for m in sub})

    metricas, comps, eps_tabelas, horas = [], [], [], {}
    for avaliacao in AVALIACOES:
        t1 = time.time()
        chaves, valor, amostras, ctx, tabela_eps, horas[avaliacao] = avaliar(df, modelos, avaliacao, N_BOOTSTRAP)
        t = mg.tabela(chaves, valor, amostras).merge(ctx, on="grupo")
        t["recorte"], t["nivel"], t["grupo"] = zip(*t["grupo"])
        t["avaliacao"] = avaliacao
        metricas.append(t)
        comps.append(comparacoes(mg.Amostras(chaves, valor, amostras), avaliacao, ctx))
        eps_tabelas.append(tabela_eps)
        print(f"  bootstrap {avaliacao}: {time.time() - t1:.0f} s")

    metricas = pd.concat(metricas, ignore_index=True)
    for c in ["treino", "algoritmo", "variaveis"]:
        metricas[c] = metricas["modelo"].map(lambda m: modelos[m][c])
    metricas["regiao"] = np.where(metricas["nivel"] == "estação",
                                  metricas["grupo"].str[-5:-1].map(REGIAO_POR_ESTACAO), metricas["grupo"])
    metricas.loc[metricas["nivel"] == "Pernambuco", "regiao"] = ""
    metricas["poucos_episodios"] = metricas["episodios"] < MIN_EPISODIOS
    colunas = ["avaliacao", "recorte", "nivel", "grupo", "regiao", "modelo", "treino", "algoritmo", "variaveis",
               "politica", "metrica", "valor", "ic_inf", "ic_sup", "horas", "horas_evento", "episodios",
               "episodios_iniciados", "poucos_episodios"]
    comp = pd.concat(comps, ignore_index=True)

    resumo = {
        "umidade_apagada": periodos_umidade.astype({"inicio": str, "fim": str}).to_dict(orient="records"),
        "horas_teste": horas,
        "pesos": {a: peso_fixo(a) for a in ALGORITMOS},
        "modelos": {m: {"treino": i["treino"], "algoritmo": i["algoritmo"], "variaveis": i["variaveis"],
                        "colunas": i["colunas"], "params": i["params"], "calibracao": i.get("calibracao"),
                        "limiar": round(float(i["limiar"]), 5),
                        "limiar_regiao": {r: round(float(v), 5) for r, v in i.get("limiar_regiao", {}).items()}}
                    for m, i in modelos.items()},
    }
    ARTEFATOS_DIR.mkdir(parents=True, exist_ok=True)
    grade.round(4).to_csv(ARTEFATOS_DIR / "regioes_grade.csv", index=False)
    metricas[colunas].round(4).to_csv(ARTEFATOS_DIR / "regioes_metricas.csv", index=False)
    comp.round(4).to_csv(ARTEFATOS_DIR / "regioes_comparacoes.csv", index=False)
    eps = pd.concat(eps_tabelas, ignore_index=True)
    eps.round(dict.fromkeys(eps.select_dtypes("number").columns, 3)).to_csv(
        ARTEFATOS_DIR / "regioes_episodios.csv", index=False)
    (ARTEFATOS_DIR / "regioes_resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    joblib.dump({m: {c: i[c] for c in ["treino", "algoritmo", "variaveis", "colunas", "params", "modelos",
                                       "calibracao", "limiar", "limiar_regiao"]}
                 for m, i in modelos.items() if i["treino"] == "Pernambuco" and i["algoritmo"] in GRADE},
                MODELS_DIR / "pe_classificadores.joblib")

    mostrar(metricas, comp)
    print(f"\nTempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
