"""Justiça do classificador do Recife entre subgrupos de horas.

Os modelos são os do src.classificacao (sem regime), com o limiar e a
calibração escolhidos na validação. A pergunta é se o modelo acerta igual em
todas as épocas, períodos do dia e regimes. Os critérios olhados:
  - igualdade de oportunidade: recall parecido entre os grupos
  - igualdade de falso alarme: fração de horas sem evento com alerta parecida
  - paridade preditiva: precisão parecida
  - calibração por grupo: eventos observados / probabilidade somada perto de 1
  - capacidade de ordenar: ROC-AUC parecida (a PR-AUC depende da taxa de
    eventos do grupo, então não serve para comparar grupos)

Além do limiar único da validação, testo um limiar por época, também
escolhido na validação (maior F1 dentro de cada época). Ele não muda o modelo,
só quando o alerta dispara.

Os subgrupos de época x período do dia são formados no teste, juntando os
períodos com menos de 10 episódios dentro da mesma época, e a mesma divisão
é usada na validação, para as duas serem comparáveis.

A lacuna de cada métrica é a diferença entre o grupo de maior e o de menor
valor, entre os grupos com pelo menos 10 episódios, com IC 95% por bootstrap
de blocos de dias (pareado: as mesmas reamostras para os dois grupos). Quando
menos de dois grupos chegam a 10 episódios, entram todos, e a lacuna é marcada
como de grupos pequenos.

Uso: python -m src.justica_recife   (depois de src.classificacao)
"""
import json
import time

import numpy as np
import pandas as pd

from src import metricas_grupo as mg
from src.avaliacao import MIN_EPISODIOS, marcar_episodios, pesos_bootstrap, subgrupos
from src.classificacao import atrasos, episodios, limiar_f1
from src.config import ARTEFATOS_DIR

N_BOOTSTRAP = 1000
MODELOS = ["logistica__sem_regime", "xgboost__sem_regime", "referencia__persistencia"]
POLITICAS = ["limiar único", "limiar por época"]
NOME_REGIME = {0: "0 · mais seco", 1: "1 · próximo do normal", 2: "2 · mais úmido"}
ORDEM_PERIODO = ["madrugada", "manhã", "tarde", "noite"]
METRICAS_LACUNA = ["roc_auc", "recall", "falso_alarme", "precisao", "obs_prev", "episodios_detectados"]


def carregar() -> tuple[pd.DataFrame, dict]:
    previsoes = pd.read_parquet(ARTEFATOS_DIR / "classif_previsoes.parquet")
    resumo = json.loads((ARTEFATOS_DIR / "classif_resumo.json").read_text(encoding="utf-8"))
    for c in ["epoca", "periodo_dia", "codigo"]:
        previsoes[c] = previsoes[c].astype(str)
    return previsoes, resumo["modelos"]


def epoca_periodo(previsoes: pd.DataFrame) -> pd.Series:
    """Rótulo de época × período do dia formado no teste e aplicado aos dois anos."""
    teste = previsoes[previsoes["divisao"] == "teste"].reset_index(drop=True)
    teste["grupo"] = subgrupos(teste, "epoca", "periodo_dia")
    mapa = teste.groupby(["epoca", "periodo_dia"])["grupo"].first()
    chave = pd.MultiIndex.from_frame(previsoes[["epoca", "periodo_dia"]])
    return pd.Series(mapa.reindex(chave).to_numpy(), index=previsoes.index)


def agrupamentos(d: pd.DataFrame) -> dict:
    """{agrupamento: {grupo: máscara}}, na ordem em que aparecem nas figuras."""
    saida = {"todas as horas": {"todas as horas": np.ones(len(d), bool)}}
    saida["época"] = {e: (d["epoca"] == e).to_numpy() for e in sorted(d["epoca"].unique())}
    saida["período do dia"] = {p: (d["periodo_dia"] == p).to_numpy() for p in ORDEM_PERIODO}

    def posicao(g):
        # Época primeiro; dentro dela, pelo primeiro período que aparece no rótulo
        periodos = [ORDEM_PERIODO.index(p) for p in ORDEM_PERIODO if p in g]
        return g.split(" · ")[0], min(periodos, default=-1)

    ordem = sorted(d["epoca_periodo"].unique(), key=posicao)
    saida["época × período do dia"] = {g: (d["epoca_periodo"] == g).to_numpy() for g in ordem}
    saida["regime"] = {NOME_REGIME[r]: (d["regime"] == r).to_numpy() for r in sorted(NOME_REGIME)}
    return saida


def limiares_por_epoca(previsoes: pd.DataFrame, info: dict) -> dict:
    """{modelo: {época: limiar}}, escolhidos na validação."""
    val = previsoes[previsoes["divisao"] == "validacao"]
    return {m: {e: limiar_f1(g["alvo"].to_numpy(), g[info[m]["coluna"]].to_numpy(float))
                for e, g in val.groupby("epoca")} for m in MODELOS}


def atrasos_alertas(d: pd.DataFrame, eps: pd.DataFrame, alerta: np.ndarray) -> np.ndarray:
    # atrasos() recebe escores e limiares; com o alerta pronto, o escore é o próprio alerta
    return atrasos(d, eps, alerta.astype(float).reshape(-1, 1), [0.5])[:, 0]


def avaliar_periodo(d: pd.DataFrame, info: dict, por_epoca: dict, n: int):
    d = d.sort_values("datahora_utc").reset_index(drop=True)
    y = d["alvo"].to_numpy().astype(np.int64)
    # A persistência não dá probabilidade (o escore é a chuva em mm)
    escores = {m: (d[info[m]["coluna"]].to_numpy(float), m != "referencia__persistencia") for m in MODELOS}
    limiar = {(m, POLITICAS[0]): np.full(len(d), info[m]["limiar"]) for m in MODELOS}
    limiar.update({(m, POLITICAS[1]): d["epoca"].map(por_epoca[m]).to_numpy(float) for m in MODELOS})
    alertas = {chave: escores[chave[0]][0] >= lim for chave, lim in limiar.items()}
    eps = episodios(d)
    atrasos_dict = {chave: atrasos_alertas(d, eps, a) for chave, a in alertas.items()}

    grupos_por_agr = agrupamentos(d)
    # Os nomes dos grupos podem se repetir entre agrupamentos; a chave interna leva os dois
    grupos = {(a, g): m for a, gs in grupos_por_agr.items() for g, m in gs.items()}
    chaves, valor, amostras = mg.avaliar(y, escores, alertas, grupos, eps["linha"].to_numpy(),
                                         atrasos_dict, pesos_bootstrap(d, n))
    ctx = mg.contexto(d, marcar_episodios(d).to_numpy(), grupos)
    return chaves, valor, amostras, ctx, grupos_por_agr


def lacunas(chaves, valor, amostras, ctx: pd.DataFrame, grupos_por_agr: dict, periodo: str) -> pd.DataFrame:
    acesso = mg.Amostras(chaves, valor, amostras)
    eps = ctx.set_index("grupo")["episodios"]
    linhas = []
    for agr, gs in grupos_por_agr.items():
        if len(gs) < 2:
            continue
        nomes = [(agr, g) for g in gs]
        grandes = [k for k in nomes if eps[k] >= MIN_EPISODIOS]
        pequenos = len(grandes) < 2
        usados = [k for k in nomes if eps[k] >= 1] if pequenos else grandes
        for m in MODELOS:
            for metrica in METRICAS_LACUNA:
                ordem = metrica in mg.METRICAS_ORDEM + mg.METRICAS_PROB
                for pol in ([""] if ordem else POLITICAS):
                    if (usados[0], m, pol, metrica) not in acesso.pos:
                        continue
                    r = acesso.lacuna(usados, m, pol, metrica)
                    linhas.append({"periodo": periodo, "agrupamento": agr, "modelo": m, "politica": pol,
                                   "metrica": metrica,
                                   "lacuna": r["lacuna"], "ic_inf": r["ic_inf"], "ic_sup": r["ic_sup"],
                                   "grupo_maior": r["grupo_maior"][1] if r["grupo_maior"] else "",
                                   "grupo_menor": r["grupo_menor"][1] if r["grupo_menor"] else "",
                                   "grupos_usados": " | ".join(k[1] for k in usados),
                                   "grupos_pequenos": pequenos})
    return pd.DataFrame(linhas)


def mostrar(tabela: pd.DataFrame, lac: pd.DataFrame):
    pd.set_option("display.width", 250)

    def texto(t):
        return [f"{v:.3f} ({a:.3f}–{b:.3f})" if np.isfinite(v) else "—"
                for v, a, b in t[["valor", "ic_inf", "ic_sup"]].values]

    t = tabela[(tabela["periodo"] == "teste 2021") & (tabela["modelo"] != "referencia__persistencia")]
    t = t[t["metrica"].isin(["taxa_base", "roc_auc", "obs_prev", "recall", "falso_alarme", "episodios_detectados"])]
    t = t.assign(texto=texto(t), coluna=t["metrica"] + np.where(t["politica"] == "limiar por época", " (época)", ""))
    t = t[(t["politica"] != "limiar por época") | t["metrica"].isin(["recall", "falso_alarme"])]
    for m, g in t.groupby("modelo", sort=False):
        print(f"\nTeste 2021 · {m} (IC 95%)")
        print(g.pivot_table(index=["agrupamento", "grupo", "episodios"], columns="coluna", values="texto",
                            aggfunc="first", sort=False).to_string())
    lt = lac[(lac["periodo"] == "teste 2021") & (lac["modelo"] != "referencia__persistencia")]
    lt = lt.assign(texto=[f"{v:+.3f} ({a:+.3f} a {b:+.3f})" + (" *" if p else "")
                          for v, a, b, p in lt[["lacuna", "ic_inf", "ic_sup", "grupos_pequenos"]].values],
                   coluna=lt["metrica"] + np.where(lt["politica"] == "limiar por época", " (época)", ""))
    print("\nLacunas no teste 2021 (grupo de maior − de menor valor; * = grupos com menos de 10 episódios):")
    print(lt.pivot_table(index=["modelo", "agrupamento"], columns="coluna", values="texto",
                         aggfunc="first", sort=False).to_string())


def main():
    t0 = time.time()
    previsoes, info = carregar()
    previsoes["epoca_periodo"] = epoca_periodo(previsoes)
    por_epoca = limiares_por_epoca(previsoes, info)

    tabelas, lacs = [], []
    for periodo, divisao in [("validação 2020", "validacao"), ("teste 2021", "teste")]:
        chaves, valor, amostras, ctx, grupos_por_agr = avaliar_periodo(
            previsoes[previsoes["divisao"] == divisao], info, por_epoca, N_BOOTSTRAP)
        t = mg.tabela(chaves, valor, amostras)
        t["agrupamento"] = [g[0] for g in t["grupo"]]
        ctx["agrupamento"] = [g[0] for g in ctx["grupo"]]
        lacs.append(lacunas(chaves, valor, amostras, ctx, grupos_por_agr, periodo))
        t = t.merge(ctx, on=["agrupamento", "grupo"])
        t["grupo"] = [g[1] for g in t["grupo"]]
        t["poucos_episodios"] = t["episodios"] < MIN_EPISODIOS
        tabelas.append(t.assign(periodo=periodo))
        print(f"  bootstrap {periodo}: {time.time() - t0:.0f} s")

    tabela = pd.concat(tabelas, ignore_index=True)
    tabela["algoritmo"] = tabela["modelo"].map(lambda m: info[m]["algoritmo"])
    tabela["conjunto"] = tabela["modelo"].map(lambda m: info[m]["conjunto"])
    colunas = ["periodo", "agrupamento", "grupo", "modelo", "algoritmo", "conjunto", "politica", "metrica",
               "valor", "ic_inf", "ic_sup", "horas", "horas_evento", "episodios", "episodios_iniciados",
               "poucos_episodios"]
    lac = pd.concat(lacs, ignore_index=True)

    ARTEFATOS_DIR.mkdir(parents=True, exist_ok=True)
    tabela[colunas].round(4).to_csv(ARTEFATOS_DIR / "justica_recife_grupos.csv", index=False)
    lac.round(4).drop(columns=[c for c in ["amostras"] if c in lac]).to_csv(
        ARTEFATOS_DIR / "justica_recife_lacunas.csv", index=False)
    resumo = {"politicas": POLITICAS, "min_episodios": MIN_EPISODIOS,
              "limiares": {m: {"limiar único": info[m]["limiar"], "limiar por época": por_epoca[m]}
                           for m in MODELOS},
              "epoca_periodo": previsoes.groupby(["epoca", "periodo_dia"])["epoca_periodo"].first()
                                        .reset_index().to_dict(orient="records")}
    (ARTEFATOS_DIR / "justica_recife_resumo.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    mostrar(tabela, lac)
    print(f"\nTempo: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
