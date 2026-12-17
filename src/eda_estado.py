"""Análise exploratória da chuva forte nas 13 estações de Pernambuco.

Procura os padrões que antecedem a chuva forte em cada região:
  - quando ela acontece (mês e hora) e como começa (do seco ou já chovendo);
  - como a atmosfera se comporta nas 24 h antes de uma chuva que vira forte,
    comparada com uma chuva que fica fraca;
  - quais variáveis, medidas na hora da previsão, separam melhor as horas que
    antecedem chuva forte (AUC);
  - o limiar de umidade do ar (ponto de orvalho) e se as regiões têm chuva
    forte nos mesmos dias.

Os padrões são procurados em 2018-2020 e conferidos em 2021-2024, para que
os anos de teste não influenciem o que é encontrado.

Uso: python -m src.eda_estado   (depois de src.eda)
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.avaliacao import blocos, ic_bootstrap, marcar_episodios
from src.config import ARTEFATOS_DIR, COORDENADAS, PE_FEATURES_PARQUET, RECIFE
from src.umidade import VARIAVEIS_UMIDADE, apagar_umidade_suspeita, periodos_suspeitos

SEED = 42
ANO_FIM_DESENVOLVIMENTO = 2020
PERIODOS = {"2018-2020": "desenvolvimento", "2021-2024": "conferência"}

FISICAS = ["pressao_anom", "pressao_tend_3h", "temp_c", "orvalho_c", "deficit_orvalho",
           "umid_pct", "umid_tend_3h", "vento_vel_ms", "vento_u", "vento_v"]
CHUVA = ["precip_mm", "precip_3h", "precip_6h", "precip_24h"]
# Variáveis testadas na AUC: chuva recente, desvios do normal e alguns valores medidos
VARIAVEIS_AUC = CHUVA + [f"{v}_desvio" for v in FISICAS] + ["orvalho_c", "umid_pct", "temp_c", "vento_u", "vento_v"]

HORAS_SECAS_ANTES = 6        # início de chuva: nenhuma chuva nas 6 h anteriores
JANELA_FORTE_H = 3           # vira forte: episódio de chuva forte em até 3 h do início
JANELA_FRACA_H = 12          # fica fraca: nenhum episódio de chuva forte em 12 h
DEFASAGENS = range(-24, 7)
REAMOSTRAGENS_COMPOSTOS = 500
REAMOSTRAGENS_AUC = 200
REAMOSTRAGENS_LIMIAR = 200
FAIXAS_ORVALHO = [-10, 16, 17, 18, 19, 20, 21, 22, 23, 24, 30]
MIN_HORAS_DIA = 12           # região-dia só conta com pelo menos 12 horas de alvo válido

pd.set_option("display.width", 200)


# Preparação

def grade_horaria(df: pd.DataFrame) -> pd.DataFrame:
    # pe_features só guarda horas com alvo; aqui volto a ter todas as horas, para
    # olhar para trás a partir de cada início de chuva
    partes = []
    for cod, g in df.groupby("codigo"):
        idx = pd.date_range(g["datahora_utc"].min(), g["datahora_utc"].max(), freq="h", name="datahora_utc")
        g = g.set_index("datahora_utc").reindex(idx).reset_index()
        g["codigo"] = cod
        partes.append(g)
    grade = pd.concat(partes, ignore_index=True)
    grade["datahora_local"] = grade["datahora_utc"].dt.tz_convert("America/Recife").dt.tz_localize(None)
    grade["ano"] = grade["datahora_local"].dt.year
    grade["mes"] = grade["datahora_local"].dt.month
    grade["hora_local"] = grade["datahora_local"].dt.hour
    for c in ["estacao", "regiao"]:
        grade[c] = grade.groupby("codigo")[c].transform(lambda s: s.dropna().iloc[0])
    grade["periodo"] = np.where(grade["ano"] <= ANO_FIM_DESENVOLVIMENTO, "2018-2020", "2021-2024")
    return grade


def desvio_do_normal(grade: pd.DataFrame) -> pd.DataFrame:
    """Cada variável menos a média daquela estação, mês e hora em 2018-2020.
    Onde a estação não tem 2018-2020 naquele mês, uso a média de todos os anos."""
    chave = ["codigo", "mes", "hora_local"]
    dev = grade["periodo"] == "2018-2020"
    normal = grade[dev].groupby(chave)[FISICAS].mean()
    reserva = grade.groupby(chave)[FISICAS].mean()
    idx = pd.MultiIndex.from_frame(grade[chave])
    n = normal.reindex(idx).values
    n = np.where(np.isnan(n), reserva.reindex(idx).values, n)
    desvio = pd.DataFrame(grade[FISICAS].values - n, columns=[f"{v}_desvio" for v in FISICAS], index=grade.index)
    return pd.concat([grade, desvio], axis=1)


def carregar() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    df = pd.read_parquet(PE_FEATURES_PARQUET)
    for c in ["codigo", "estacao", "regiao", "epoca", "periodo_dia", "divisao"]:
        df[c] = df[c].astype(str)
    grade = grade_horaria(df.drop(columns=["datahora_local", "ano", "mes", "hora_local"]))

    # Sensores de umidade com falha: Cabrobó pela comparação com as vizinhas e
    # o Recife depois da deriva de 2021
    tabela, periodos = periodos_suspeitos(grade)
    grade = apagar_umidade_suspeita(grade, periodos)
    deriva = {}
    caminho = ARTEFATOS_DIR / "eda_deriva_resumo.json"
    if caminho.exists():
        deriva = json.loads(caminho.read_text(encoding="utf-8"))
        depois = (grade["codigo"] == RECIFE) & (grade["datahora_local"] >= deriva["inicio_deriva"])
        grade.loc[depois, VARIAVEIS_UMIDADE] = np.nan

    grade = desvio_do_normal(grade)
    grade = grade.sort_values(["codigo", "datahora_utc"]).reset_index(drop=True)
    grade["episodio"] = marcar_episodios(grade)
    return grade, tabela, periodos, deriva


def com_alvo(grade: pd.DataFrame) -> pd.DataFrame:
    return grade[grade["alvo"].notna()]


# Quando e como

def resumo_estacoes(grade: pd.DataFrame) -> pd.DataFrame:
    g = com_alvo(grade)
    r = (g.groupby(["codigo", "estacao", "regiao", "periodo"])
           .agg(anos=("ano", "nunique"), horas=("alvo", "size"), horas_evento=("alvo", "sum"),
                episodios=("episodio", lambda s: s[s >= 0].nunique()),
                chuva_mm_ano=("precip_mm", lambda s: s.mean() * 8766))
           .reset_index())
    r["taxa"] = r["horas_evento"] / r["horas"]
    r["episodios_por_ano"] = r["episodios"] / (r["horas"] / 8766)
    r["lat"] = r["codigo"].map(lambda c: COORDENADAS[c][0])
    r["lon"] = r["codigo"].map(lambda c: COORDENADAS[c][1])
    return r


def climatologia(grade: pd.DataFrame, coluna: str) -> pd.DataFrame:
    g = com_alvo(grade)
    return (g.groupby(["regiao", "periodo", coluna])
              .agg(horas=("alvo", "size"), horas_evento=("alvo", "sum"), taxa=("alvo", "mean"))
              .reset_index())


def episodios(grade: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por episódio de chuva forte: quando começou e quão forte foi."""
    g = grade[grade["episodio"] >= 0]
    primeira = g.groupby("episodio").head(1).set_index("episodio")
    maximo = g.groupby("episodio")["chuva_prox_3h"].max()
    duracao = g.groupby("episodio").size()
    e = primeira[["codigo", "estacao", "regiao", "periodo", "datahora_local", "mes", "hora_local",
                  "precip_6h", "precip_24h"]].copy()
    e["comeca_no_seco"] = e["precip_6h"] == 0
    e["periodo_dia"] = pd.cut(e["hora_local"], [-1, 5, 11, 17, 23],
                              labels=["madrugada", "manhã", "tarde", "noite"]).astype(str)
    e["max_chuva_3h"] = maximo
    e["horas_com_alvo"] = duracao
    return e.reset_index()


def resumo_episodios(ep: pd.DataFrame) -> pd.DataFrame:
    r = ep.groupby(["regiao", "periodo"]).agg(
        episodios=("episodio", "size"), pct_comeca_no_seco=("comeca_no_seco", "mean"),
        chuva_3h_mediana=("max_chuva_3h", "median"),
        chuva_3h_p90=("max_chuva_3h", lambda s: s.quantile(0.9)), chuva_3h_max=("max_chuva_3h", "max"))
    periodo = pd.crosstab([ep["regiao"], ep["periodo"]], ep["periodo_dia"], normalize="index")
    periodo.columns = [f"pct_{c}" for c in periodo.columns]
    return r.join(periodo).reset_index()


# O que vem antes

def inicios_de_chuva(grade: pd.DataFrame) -> pd.DataFrame:
    """Horas em que a chuva está para começar depois de 6 h secas, separadas pelo
    que acontece depois: vira forte (episódio em até 3 h) ou fica fraca (nenhum
    episódio em 12 h). Os casos no meio ficam de fora."""
    cod = grade["codigo"]
    comeco = (grade["precip_6h"] == 0) & (grade["chuva_prox_3h"] > 0)
    comeco &= ~comeco.groupby(cod).shift(1, fill_value=False)
    alvo = grade["alvo"].fillna(0)

    def algum_evento(horas: int) -> pd.Series:
        r = alvo.copy()
        for k in range(1, horas + 1):
            r = np.maximum(r, alvo.groupby(cod).shift(-k).fillna(0))
        return r

    classe = np.select([comeco & (algum_evento(JANELA_FORTE_H) == 1),
                        comeco & (algum_evento(JANELA_FRACA_H) == 0)], ["forte", "fraca"], "")
    inicios = grade.loc[classe != "", ["codigo", "regiao", "periodo", "datahora_local"]].copy()
    inicios["classe"] = classe[classe != ""]
    return inicios


def janelas(grade: pd.DataFrame, inicios: pd.DataFrame, variaveis: list[str]) -> dict:
    """Para cada variável, uma matriz (inícios x defasagens) com os valores em torno de cada início."""
    pos = inicios.index.values
    codigo = grade["codigo"].values
    saida = {}
    for v in variaveis:
        valores = grade[v].values
        m = np.full((len(pos), len(DEFASAGENS)), np.nan)
        for j, lag in enumerate(DEFASAGENS):
            idx = pos + lag
            ok = (idx >= 0) & (idx < len(grade))
            ok[ok] &= codigo[idx[ok]] == codigo[pos[ok]]   # não atravessa para outra estação
            m[ok, j] = valores[idx[ok]]
        saida[v] = m
    return saida


def media_com_ic(m: np.ndarray, rng: np.random.Generator) -> tuple:
    media = np.nanmean(m, axis=0)
    sorteios = rng.integers(0, len(m), (REAMOSTRAGENS_COMPOSTOS, len(m)))
    boot = np.array([np.nanmean(m[s], axis=0) for s in sorteios])
    return media, np.nanquantile(boot, 0.025, axis=0), np.nanquantile(boot, 0.975, axis=0)


def compostos(grade: pd.DataFrame, inicios: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    variaveis = [f"{v}_desvio" for v in FISICAS] + ["precip_mm"]
    mats = janelas(grade, inicios, variaveis)
    rng = np.random.default_rng(SEED)
    linhas, diferencas = [], []
    lags = np.array(list(DEFASAGENS))
    antes = (lags >= -HORAS_SECAS_ANTES) & (lags <= 0)
    for regiao, periodo in inicios[["regiao", "periodo"]].drop_duplicates().itertuples(index=False):
        posicoes = {c: np.flatnonzero((inicios["regiao"] == regiao) & (inicios["periodo"] == periodo)
                                      & (inicios["classe"] == c)) for c in ["forte", "fraca"]}
        if min(len(p) for p in posicoes.values()) == 0:
            continue
        for v in variaveis:
            for classe, p in posicoes.items():
                media, inf, sup = media_com_ic(mats[v][p], rng)
                for lag, a, b, c in zip(DEFASAGENS, media, inf, sup):
                    linhas.append({"regiao": regiao, "periodo": periodo, "classe": classe, "variavel": v,
                                   "defasagem": lag, "media": a, "ic_inf": b, "ic_sup": c, "inicios": len(p)})
            # Diferença forte - fraca na média das 6 h antes do início
            f = np.nanmean(mats[v][posicoes["forte"]][:, antes], axis=1)
            w = np.nanmean(mats[v][posicoes["fraca"]][:, antes], axis=1)
            f, w = f[~np.isnan(f)], w[~np.isnan(w)]
            boot = [rng.choice(f, len(f)).mean() - rng.choice(w, len(w)).mean()
                    for _ in range(REAMOSTRAGENS_COMPOSTOS)]
            # Também em desvios-padrão, para comparar variáveis de unidades diferentes
            dp = np.sqrt((f.var() + w.var()) / 2)
            diferencas.append({"regiao": regiao, "periodo": periodo, "variavel": v,
                               "forte": f.mean(), "fraca": w.mean(), "diferenca": f.mean() - w.mean(),
                               "ic_inf": np.quantile(boot, 0.025), "ic_sup": np.quantile(boot, 0.975),
                               "diferenca_dp": (f.mean() - w.mean()) / dp,
                               "ic_inf_dp": np.quantile(boot, 0.025) / dp, "ic_sup_dp": np.quantile(boot, 0.975) / dp,
                               "inicios_forte": len(f), "inicios_fraca": len(w)})
    return pd.DataFrame(linhas), pd.DataFrame(diferencas)


def auc(y: np.ndarray, x: np.ndarray) -> float:
    ok = ~np.isnan(x)
    y, x = y[ok], x[ok]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(x)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_por_regiao(grade: pd.DataFrame) -> pd.DataFrame:
    """AUC de cada variável sozinha para separar as horas que antecedem chuva
    forte. 0,5 = não ajuda; acima de 0,5 = valores altos antecedem chuva forte;
    abaixo = valores baixos. IC por bootstrap de dias inteiros."""
    rng = np.random.default_rng(SEED)
    linhas = []
    for (regiao, periodo), g in com_alvo(grade).groupby(["regiao", "periodo"]):
        g = g.reset_index(drop=True)
        codigos, _ = pd.factorize(blocos(g, marcar_episodios(g)))
        ordem = np.argsort(codigos, kind="stable")
        por_bloco = np.split(ordem, np.flatnonzero(np.diff(codigos[ordem])) + 1)
        amostras = [np.concatenate([por_bloco[b] for b in rng.integers(0, len(por_bloco), len(por_bloco))])
                    for _ in range(REAMOSTRAGENS_AUC)]
        y = g["alvo"].values.astype(int)
        for v in VARIAVEIS_AUC:
            x = g[v].values.astype(float)
            boot = [auc(y[a], x[a]) for a in amostras]
            linhas.append({"regiao": regiao, "periodo": periodo, "variavel": v, "auc": auc(y, x),
                           "ic_inf": np.nanquantile(boot, 0.025), "ic_sup": np.nanquantile(boot, 0.975),
                           "horas": int((~np.isnan(x)).sum())})
    r = pd.DataFrame(linhas)
    r["forca"] = (r["auc"] - 0.5).abs()
    return r


def limiar_orvalho(grade: pd.DataFrame) -> pd.DataFrame:
    g = com_alvo(grade)
    g = g[g["orvalho_c"].notna()].copy()
    g["faixa"] = pd.cut(g["orvalho_c"], FAIXAS_ORVALHO)
    linhas = []
    for (regiao, periodo, faixa), h in g.groupby(["regiao", "periodo", "faixa"], observed=True):
        ep = marcar_episodios(h)
        linha = {"regiao": regiao, "periodo": periodo, "faixa": str(faixa), "orvalho_min": faixa.left,
                 "horas": len(h), "horas_evento": int(h["alvo"].sum()), "episodios": int(ep[ep >= 0].nunique()),
                 "taxa": h["alvo"].mean(), "ic_inf": 0.0, "ic_sup": 0.0}
        if linha["horas_evento"]:
            res = ic_bootstrap(h, lambda x: x["alvo"].mean(), n=REAMOSTRAGENS_LIMIAR)
            linha.update(ic_inf=res["ic_inf"], ic_sup=res["ic_sup"])
        linhas.append(linha)
    return pd.DataFrame(linhas)


def coocorrencia(grade: pd.DataFrame) -> pd.DataFrame:
    """Se uma região tem chuva forte num dia, quanto aumenta a chance de outra
    região ter no mesmo dia e no dia seguinte."""
    g = com_alvo(grade).assign(dia=lambda x: x["datahora_local"].dt.normalize())
    linhas = []
    for periodo, h in g.groupby("periodo"):
        dia = h.groupby(["dia", "regiao"]).agg(evento=("alvo", "max"), horas=("alvo", "size"))
        evento = dia["evento"].where(dia["horas"] >= MIN_HORAS_DIA).unstack()
        calendario = pd.date_range(evento.index.min(), evento.index.max(), freq="D")
        evento = evento.reindex(calendario)
        for a in evento.columns:
            for b in evento.columns:
                if a == b:
                    continue
                for nome, deslocado in [("mesmo dia", evento[b]), ("dia seguinte", evento[b].shift(-1))]:
                    ok = evento[a].notna() & deslocado.notna()
                    base = deslocado[ok].mean()
                    dado = deslocado[ok & (evento[a] == 1)].mean()
                    linhas.append({"periodo": periodo, "regiao_a": a, "regiao_b": b, "quando": nome,
                                   "dias": int(ok.sum()), "dias_com_evento_a": int((ok & (evento[a] == 1)).sum()),
                                   "chance_base": base, "chance_dado_a": dado, "razao": dado / base})
    return pd.DataFrame(linhas)


def main():
    grade, desvios_umidade, periodos, deriva = carregar()
    out = ARTEFATOS_DIR

    desvios_umidade.round(3).to_csv(out / "estado_umidade_desvios_mensais.csv", index=False)
    periodos.astype({"inicio": str, "fim": str}).round(2).to_csv(out / "estado_umidade_suspeita.csv", index=False)

    estacoes = resumo_estacoes(grade)
    estacoes.round(5).to_csv(out / "estado_estacoes.csv", index=False)
    climatologia(grade, "mes").round(5).to_csv(out / "estado_climatologia_mes.csv", index=False)
    climatologia(grade, "hora_local").round(5).to_csv(out / "estado_climatologia_hora.csv", index=False)
    ep = episodios(grade)
    ep.round(2).to_csv(out / "estado_episodios.csv", index=False)
    resumo_ep = resumo_episodios(ep)
    resumo_ep.round(4).to_csv(out / "estado_episodios_resumo.csv", index=False)

    inicios = inicios_de_chuva(grade)
    comp, dif = compostos(grade, inicios)
    comp.round(4).to_csv(out / "estado_compostos.csv", index=False)
    dif.round(4).to_csv(out / "estado_compostos_diferenca.csv", index=False)

    aucs = auc_por_regiao(grade)
    aucs.round(4).to_csv(out / "estado_auc.csv", index=False)
    limiar = limiar_orvalho(grade)
    limiar.round(5).to_csv(out / "estado_limiar_orvalho.csv", index=False)
    co = coocorrencia(grade)
    co.round(4).to_csv(out / "estado_coocorrencia.csv", index=False)

    # Resumo no terminal
    print("Sensores de umidade suspeitos:")
    print(periodos.to_string(index=False) if len(periodos) else "  nenhum")
    if deriva:
        print(f"  Recife: umidade apagada a partir de {deriva['inicio_deriva']} (deriva do sensor)")
    print("\nEpisódios por estação:")
    print(estacoes.pivot_table(index=["regiao", "estacao"], columns="periodo", values="episodios").to_string())
    print("\nComo os episódios começam:")
    print(resumo_ep.round(2).to_string(index=False))
    print("\nInícios de chuva usados nos compostos:")
    print(pd.crosstab([inicios["periodo"], inicios["regiao"]], inicios["classe"]).to_string())
    print("\nDiferença forte - fraca nas 6 h antes do início (2018-2020):")
    d = dif[dif["periodo"] == "2018-2020"].copy()
    d["texto"] = d.apply(lambda r: f"{r['diferenca']:+.2f} [{r['ic_inf']:+.2f}; {r['ic_sup']:+.2f}]", axis=1)
    print(d.pivot(index="variavel", columns="regiao", values="texto").to_string())
    print("\nAUC por variável (2018-2020 | 2021-2024):")
    a = aucs.pivot_table(index="variavel", columns=["regiao", "periodo"], values="auc").round(3)
    print(a.sort_values(("Sertão", "2018-2020")).to_string())
    print("\nChance de chuva forte por faixa de ponto de orvalho (% das horas):")
    print((limiar.pivot_table(index="faixa", columns=["regiao", "periodo"], values="taxa", sort=False) * 100)
          .round(2).to_string())
    print("\nChuva forte no mesmo dia em outra região (2018-2020):")
    c = co[co["periodo"] == "2018-2020"]
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
