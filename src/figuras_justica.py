"""Figuras Plotly da análise de justiça, a partir de artefatos/justica_recife_* e regioes_*.

Uso: python -m src.figuras_justica   (depois de src.justica_recife e src.justica_regioes;
HTML em reports/figuras/)
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import REPORTS_DIR
from src.figuras import CINZA, EIXO, TEXTO_2, decimal, estilo, ler
from src.figuras_estado import COR_REGIAO, REGIOES

COR_ALGORITMO = {"logistica": "#257de0", "xgboost": "#f47230"}
NOME_ALGORITMO = {"logistica": "Regressão logística", "xgboost": "XGBoost"}
COR_TREINO = {"Recife": "#257de0", "Pernambuco": "#00b894", "ampliado": "#0e7a62", "referência": CINZA}
NOME_METRICA = {
    "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "recall (horas com evento com alerta)",
    "falso_alarme": "falso alarme (horas sem evento com alerta)", "precisao": "precisão (alertas certos)",
    "obs_prev": "observado / previsto", "episodios_detectados": "episódios detectados",
    "episodios_antecipados": "episódios antecipados", "taxa_base": "taxa de horas com evento",
}
# Métricas mostradas em porcentagem
PORCENTAGEM = {"recall", "falso_alarme", "precisao", "episodios_detectados", "episodios_antecipados", "taxa_base"}
METRICAS_ORDEM_PROB = {"taxa_base", "pr_auc", "roc_auc", "brier", "obs_prev"}


def formato(metrica: str, v: float) -> str:
    if not np.isfinite(v):
        return "—"
    return f"{decimal(100 * v, 1)}%" if metrica in PORCENTAGEM else decimal(v, 2)


def formato_dif(metrica: str, v: float) -> str:
    # Diferença entre duas porcentagens sai em pontos percentuais
    if not np.isfinite(v):
        return "—"
    return f"{decimal(100 * v, 1)} p.p." if metrica in PORCENTAGEM else decimal(v, 2)


def escala(metrica: str) -> float:
    return 100 if metrica in PORCENTAGEM else 1


def erro(t: pd.DataFrame, metrica: str) -> dict:
    k = escala(metrica)
    return dict(type="data", symmetric=False, array=(t["ic_sup"] - t["valor"]) * k,
                arrayminus=(t["valor"] - t["ic_inf"]) * k, color=TEXTO_2, thickness=1.2, width=4)


def hover(t: pd.DataFrame, metrica: str, rotulo) -> list[str]:
    return [f"{r}<br>{formato(metrica, v)} (IC 95%: {formato(metrica, a)} a {formato(metrica, b)})"
            f"<br>{e} episódios · {h} horas com evento"
            for r, v, a, b, e, h in zip(rotulo, t["valor"], t["ic_inf"], t["ic_sup"], t["episodios"], t["horas_evento"])]


def eixo_metrica(fig, metrica: str, eixo: str = "y", **kw):
    titulo = NOME_METRICA.get(metrica, metrica)
    if metrica in PORCENTAGEM:
        getattr(fig, f"update_{eixo}axes")(title=titulo, ticksuffix="%", **kw)
    else:
        getattr(fig, f"update_{eixo}axes")(title=titulo, **kw)


# ---------- Recife: subgrupos ----------

def fig_recife_grupos(metrica: str = "recall", agrupamento: str = "época × período do dia",
                      periodo: str = "teste 2021", politica: str = "limiar único") -> go.Figure:
    """Métrica de cada grupo, para os dois algoritmos, com IC 95%."""
    t = ler("justica_recife_grupos.csv")
    pol = "" if metrica in METRICAS_ORDEM_PROB else politica
    t = t[(t["periodo"] == periodo) & (t["agrupamento"] == agrupamento) & (t["metrica"] == metrica)
          & (t["politica"].fillna("") == pol) & (t["algoritmo"] != "referencia")]
    grupos = list(dict.fromkeys(t["grupo"]))
    rotulos = [g.replace(" · ", "<br>") for g in grupos]
    fig = go.Figure()
    for a in COR_ALGORITMO:
        g = t[t["algoritmo"] == a].set_index("grupo").reindex(grupos).reset_index()
        fig.add_trace(go.Bar(x=rotulos, y=g["valor"] * escala(metrica), name=NOME_ALGORITMO[a],
                             marker=dict(color=COR_ALGORITMO[a], cornerradius=4), error_y=erro(g, metrica),
                             customdata=hover(g, metrica, [f"{NOME_ALGORITMO[a]} · {x}" for x in grupos]),
                             hovertemplate="%{customdata}<extra></extra>"))
    total = ler("justica_recife_grupos.csv")
    total = total[(total["periodo"] == periodo) & (total["agrupamento"] == "todas as horas")
                  & (total["metrica"] == metrica) & (total["politica"].fillna("") == pol)
                  & (total["algoritmo"] != "referencia")]
    for _, r in total.iterrows():
        fig.add_hline(y=r["valor"] * escala(metrica), line=dict(color=COR_ALGORITMO[r["algoritmo"]], width=1, dash="dot"))
    if metrica == "obs_prev":
        fig.add_hline(y=1, line=dict(color=EIXO, width=1))
    fig.update_layout(barmode="group", bargroupgap=0.1)
    eixo_metrica(fig, metrica)
    pequenos = sorted(set(t.loc[t["poucos_episodios"], "grupo"]))
    nota = f" Grupos com menos de 10 episódios: {', '.join(pequenos)}." if pequenos else ""
    limiar = f" Alerta com {politica}." if pol else ""
    return estilo(fig, f"Recife · {NOME_METRICA.get(metrica, metrica)} por {agrupamento}",
                  f"{periodo.capitalize()}, modelos sem regime.{limiar} Linhas pontilhadas: valor em todas as horas. "
                  f"Barras: IC 95% por bootstrap de blocos de dias.{nota}", 440)


def fig_recife_epoca_limiar(algoritmo: str = "logistica", periodo: str = "teste 2021") -> go.Figure:
    """Recall e falso alarme por época, com limiar único e com limiar por época."""
    t = ler("justica_recife_grupos.csv")
    t = t[(t["periodo"] == periodo) & (t["agrupamento"] == "época") & (t["algoritmo"] == algoritmo)]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["recall", "falso alarme"], horizontal_spacing=0.1)
    cores = {"limiar único": CINZA, "limiar por época": COR_ALGORITMO[algoritmo]}
    for col, metrica in enumerate(["recall", "falso_alarme"], start=1):
        for pol, cor in cores.items():
            g = t[(t["metrica"] == metrica) & (t["politica"] == pol)]
            fig.add_trace(go.Bar(x=g["grupo"], y=g["valor"] * 100, name=pol, showlegend=col == 1,
                                 marker=dict(color=cor, cornerradius=4), error_y=erro(g, metrica),
                                 customdata=hover(g, metrica, [f"{pol} · {x}" for x in g["grupo"]]),
                                 hovertemplate="%{customdata}<extra></extra>"), row=1, col=col)
        fig.update_yaxes(ticksuffix="%", row=1, col=col)
    fig.update_layout(barmode="group", bargroupgap=0.1)
    lac = ler("justica_recife_lacunas.csv")
    lac = lac[(lac["periodo"] == periodo) & (lac["agrupamento"] == "época") & (lac["metrica"] == "recall")
              & (lac["modelo"] == f"{algoritmo}__sem_regime")].set_index("politica")
    texto = " · ".join(f"{p}: {formato_dif('recall', lac.loc[p, 'lacuna'])} (IC {formato_dif('recall', lac.loc[p, 'ic_inf'])} "
                       f"a {formato_dif('recall', lac.loc[p, 'ic_sup'])})" for p in cores if p in lac.index)
    return estilo(fig, f"Recife · limiar por época: {NOME_ALGORITMO[algoritmo]}, {periodo}",
                  "O limiar da época seca, escolhido na validação, é bem mais baixo. Diferença de recall chuvosa − "
                  f"seca: {texto}. A época seca tem poucos episódios, então os intervalos são largos.", 440, paineis=True)


# ---------- Pernambuco: regiões e estações ----------

MODELOS_REGIAO = {"principal": ["recife", "pe", "pe_ampliado", "referencia"],
                  "sem umidade": ["recife_sem_umidade", "pe_sem_umidade", "referencia"]}
NOME_MODELO = {"recife": "treinado no Recife", "pe": "treinado em Pernambuco",
               "pe_ampliado": "Pernambuco + vento e região", "referencia": "persistência",
               "recife_sem_umidade": "treinado no Recife", "pe_sem_umidade": "treinado em Pernambuco"}
COR_MODELO = {"recife": COR_TREINO["Recife"], "pe": COR_TREINO["Pernambuco"], "pe_ampliado": COR_TREINO["ampliado"],
              "referencia": COR_TREINO["referência"], "recife_sem_umidade": COR_TREINO["Recife"],
              "pe_sem_umidade": COR_TREINO["Pernambuco"]}


def _modelo(prefixo: str, algoritmo: str) -> str:
    return "referencia__persistencia" if prefixo == "referencia" else f"{prefixo}__{algoritmo}"


def fig_regioes(metrica: str = "roc_auc", algoritmo: str = "xgboost", recorte: str = "todas as horas",
                politica: str = "limiar único", avaliacao: str = "principal") -> go.Figure:
    t = ler("regioes_metricas.csv")
    pol = "" if metrica in METRICAS_ORDEM_PROB else politica
    t = t[(t["avaliacao"] == avaliacao) & (t["recorte"] == recorte) & (t["nivel"] != "estação")
          & (t["metrica"] == metrica) & (t["politica"].fillna("") == pol)]
    grupos = ["Pernambuco"] + REGIOES
    fig = go.Figure()
    for prefixo in MODELOS_REGIAO[avaliacao]:
        m = _modelo(prefixo, algoritmo)
        if prefixo == "pe_ampliado" and algoritmo != "xgboost":
            continue
        # Sem chuva nas últimas 3 h, o escore da persistência é sempre zero
        if prefixo == "referencia" and recorte != "todas as horas":
            continue
        g = t[t["modelo"] == m].set_index("grupo").reindex(grupos).reset_index()
        if g["valor"].isna().all():
            continue
        fig.add_trace(go.Bar(x=grupos, y=g["valor"] * escala(metrica), name=NOME_MODELO[prefixo],
                             marker=dict(color=COR_MODELO[prefixo], cornerradius=4), error_y=erro(g, metrica),
                             customdata=hover(g, metrica, [f"{NOME_MODELO[prefixo]} · {x}" for x in grupos]),
                             hovertemplate="%{customdata}<extra></extra>"))
    if metrica == "obs_prev":
        fig.add_hline(y=1, line=dict(color=EIXO, width=1))
    if metrica == "roc_auc":
        fig.update_yaxes(range=[0.45, 1])
    elif metrica in PORCENTAGEM:
        fig.update_yaxes(rangemode="tozero")
        if not (t["valor"].fillna(0) > 0).any():
            fig.update_yaxes(range=[0, 5])
            fig.add_annotation(text="Nenhum modelo deu alerta nessas horas", x=0.5, y=0.5, xref="paper",
                               yref="paper", showarrow=False, font=dict(color=TEXTO_2, size=14))
    fig.update_layout(barmode="group", bargroupgap=0.1)
    eixo_metrica(fig, metrica)
    ctx = t.drop_duplicates("grupo").set_index("grupo")
    contagem = ", ".join(f"{g} {int(ctx.loc[g, 'episodios'])}" for g in REGIOES if g in ctx.index)
    extra = {"obs_prev": " Acima de 1: o modelo subestima o risco; abaixo de 1: exagera.",
             "roc_auc": " 0,5 = não ordena melhor que o acaso."}.get(metrica, "")
    limiar = f" Alerta com {politica}." if pol else ""
    return estilo(fig, f"{NOME_METRICA.get(metrica, metrica)} por região · {NOME_ALGORITMO[algoritmo]} · {recorte}",
                  f"Teste 2021-2024, horas {'com todas as variáveis' if avaliacao == 'principal' else 'sem contar a umidade'}. "
                  f"Episódios: {contagem}.{limiar}{extra} IC 95% por bootstrap de dias (todas as estações do dia juntas).",
                  460)


def fig_estacoes(metrica: str = "roc_auc", algoritmo: str = "xgboost", recorte: str = "todas as horas",
                 politica: str = "limiar único") -> go.Figure:
    """Modelo do Recife e de Pernambuco em cada estação, ligados por uma linha."""
    t = ler("regioes_metricas.csv")
    pol = "" if metrica in METRICAS_ORDEM_PROB else politica
    t = t[(t["avaliacao"] == "principal") & (t["recorte"] == recorte) & (t["nivel"] == "estação")
          & (t["metrica"] == metrica) & (t["politica"].fillna("") == pol)]
    rec = t[t["modelo"] == f"recife__{algoritmo}"].set_index("grupo")
    pe = t[t["modelo"] == f"pe__{algoritmo}"].set_index("grupo")
    ordem = (rec.assign(o=rec["regiao"].map({r: i for i, r in enumerate(REGIOES)}))
                .sort_values(["o", "valor"], ascending=[False, True]).index)
    ordem = [e for e in ordem if np.isfinite(rec.loc[e, "valor"])]
    k = escala(metrica)
    fig = go.Figure()
    for i, e in enumerate(ordem):
        fig.add_trace(go.Scatter(x=[rec.loc[e, "valor"] * k, pe.loc[e, "valor"] * k], y=[i, i], mode="lines",
                                 line=dict(color=EIXO, width=2), showlegend=False, hoverinfo="skip"))
    for nome, t_, cor, desloc in [("treinado no Recife", rec, COR_TREINO["Recife"], -0.15),
                                  ("treinado em Pernambuco", pe, COR_TREINO["Pernambuco"], 0.15)]:
        g = t_.reindex(ordem).reset_index()
        y = np.arange(len(ordem)) + desloc
        # Intervalo como uma linha fina, um pouco acima ou abaixo do ponto, para os dois não se cobrirem
        for yi, a, b in zip(y, g["ic_inf"] * k, g["ic_sup"] * k):
            fig.add_trace(go.Scatter(x=[a, b], y=[yi, yi], mode="lines", line=dict(color=cor, width=1.5),
                                     opacity=0.45, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g["valor"] * k, y=np.arange(len(ordem)), mode="markers", name=nome,
                                 marker=dict(size=11, color=cor, line=dict(color="white", width=1)),
                                 customdata=hover(g, metrica, [f"{nome} · {x}" for x in ordem]),
                                 hovertemplate="%{customdata}<extra></extra>"))
    if metrica == "obs_prev":
        fig.add_vline(x=1, line=dict(color=TEXTO_2, width=1, dash="dot"))
    eixo_metrica(fig, metrica, "x")
    # O nome de cada estação sai na cor da região
    # (o amarelo do Sertão fica mais escuro no texto, para dar leitura)
    cor_texto = {**COR_REGIAO, "Sertão": "#9a6a00"}
    rotulos = [f"<span style='color:{cor_texto[rec.loc[e, 'regiao']]}'>{e}</span>" for e in ordem]
    fig.update_yaxes(tickvals=list(range(len(ordem))), ticktext=rotulos, tickfont=dict(size=12), showgrid=False)
    cores = " · ".join(f"<span style='color:{COR_REGIAO[r]}'>■</span> {r}" for r in REGIOES)
    return estilo(fig, f"{NOME_METRICA.get(metrica, metrica)} em cada estação · {NOME_ALGORITMO[algoritmo]} · {recorte}",
                  f"Teste 2021-2024. A cor do nome indica a região: {cores}. Linhas finas: IC 95% por bootstrap de dias.", 580)


def fig_lacunas(algoritmo: str = "xgboost", recorte: str = "todas as horas", avaliacao: str = "principal") -> go.Figure:
    """Diferença entre a melhor e a pior região, para cada modelo, com IC."""
    c = ler("regioes_comparacoes.csv")
    c = c[(c["avaliacao"] == avaliacao) & (c["recorte"] == recorte) & (c["algoritmo"] == algoritmo)
          & c["tipo"].str.startswith("lacuna entre regiões") & c["politica"].fillna("").isin(["", "limiar único"])]
    metricas = ["roc_auc", "obs_prev", "recall", "falso_alarme", "episodios_detectados"]
    fig = make_subplots(rows=1, cols=len(metricas), subplot_titles=[NOME_METRICA[m].split(" (")[0] for m in metricas],
                        horizontal_spacing=0.06)
    for col, m in enumerate(metricas, start=1):
        for treino in ["Recife", "Pernambuco"]:
            r = c[(c["metrica"] == m) & (c["tipo"] == f"lacuna entre regiões · {treino}")]
            if r.empty:
                continue
            r = r.iloc[0]
            k = escala(m)
            texto = (f"treinado {'no' if treino == 'Recife' else 'em'} {treino}<br>{r['grupo_maior']} − {r['grupo_menor']}: "
                     f"{formato(m, r['valor'])} (IC 95%: {formato(m, r['ic_inf'])} a {formato(m, r['ic_sup'])})")
            fig.add_trace(go.Bar(x=[treino], y=[r["valor"] * k], name=f"treinado {'no' if treino == 'Recife' else 'em'} {treino}",
                                 marker=dict(color=COR_TREINO[treino], cornerradius=4), showlegend=col == 1,
                                 error_y=dict(type="data", symmetric=False, array=[(r["ic_sup"] - r["valor"]) * k],
                                              arrayminus=[(r["valor"] - r["ic_inf"]) * k], color=TEXTO_2, thickness=1.2, width=4),
                                 customdata=[texto], hovertemplate="%{customdata}<extra></extra>"), row=1, col=col)
        if m in PORCENTAGEM:
            fig.update_yaxes(ticksuffix="%", row=1, col=col)
        fig.update_xaxes(showticklabels=False, row=1, col=col)
    d = ler("regioes_comparacoes.csv")
    d = d[(d["avaliacao"] == avaliacao) & (d["recorte"] == recorte) & (d["algoritmo"] == algoritmo)
          & (d["tipo"] == "lacuna Pernambuco − lacuna Recife") & d["politica"].fillna("").isin(["", "limiar único"])
          & d["metrica"].isin(["roc_auc", "recall"])].set_index("metrica")
    texto = " · ".join(f"{NOME_METRICA[m].split(' (')[0]}: {formato_dif(m, d.loc[m, 'valor'])} "
                       f"(IC {formato_dif(m, d.loc[m, 'ic_inf'])} a {formato_dif(m, d.loc[m, 'ic_sup'])})"
                       for m in ["roc_auc", "recall"] if m in d.index)
    return estilo(fig, f"Diferença entre a melhor e a pior região · {NOME_ALGORITMO[algoritmo]} · {recorte}",
                  f"Teste 2021-2024, limiar único. Para observado/previsto, a lacuna é entre a região mais e a menos "
                  f"subestimada. Lacuna Pernambuco − lacuna Recife: {texto}.", 420, paineis=True)


FIGURAS = {
    "justica_recife_recall": fig_recife_grupos,
    "justica_recife_roc": lambda: fig_recife_grupos("roc_auc"),
    "justica_recife_regime": lambda: fig_recife_grupos("recall", "regime"),
    "justica_recife_limiar_epoca": fig_recife_epoca_limiar,
    "justica_regioes_roc": fig_regioes,
    "justica_regioes_calibracao": lambda: fig_regioes("obs_prev"),
    "justica_regioes_recall": lambda: fig_regioes("recall"),
    "justica_regioes_secas_roc": lambda: fig_regioes("roc_auc", recorte="sem chuva nas últimas 3h"),
    "justica_estacoes_roc": fig_estacoes,
    "justica_estacoes_calibracao": lambda: fig_estacoes("obs_prev"),
    "justica_lacunas": fig_lacunas,
}


def main():
    pasta = REPORTS_DIR / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, funcao in FIGURAS.items():
        funcao().write_html(pasta / f"{nome}.html", include_plotlyjs="cdn")
        print(f"reports/figuras/{nome}.html")


if __name__ == "__main__":
    main()
