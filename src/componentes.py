"""Pedaços de layout repetidos nas páginas do dashboard."""
from dash import html

from src.narrativa import GLOSSARIO


def leitura(texto) -> html.P:
    return html.P(texto, className="leitura")


def numero(valor: str, rotulo: str) -> html.Div:
    return html.Div([html.Div(valor, className="numero-valor"), html.Div(rotulo, className="numero-rotulo")],
                    className="numero")


def inteiro(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def pct(x: float, casas: int = 0) -> str:
    return f"{x * 100:.{casas}f}%".replace(".", ",")


def tabela(cabecalho: list[str], linhas: list[list]) -> html.Table:
    return html.Table([html.Thead(html.Tr([html.Th(c) for c in cabecalho])),
                       html.Tbody([html.Tr([html.Td(v) for v in linha]) for linha in linhas])],
                      className="tabela")


def com_ic(v: float, a: float, b: float, casas: int = 2, porcentagem: bool = False, sinal: bool = False) -> str:
    # "0,31 (IC 95%: 0,22 a 0,40)"; com porcentagem, os três em %; com sinal, sempre + ou −
    def f(x):
        texto = f"{x * 100 if porcentagem else x:{'+' if sinal else ''}.{casas}f}".replace(".", ",").replace("-", "−")
        return texto + ("%" if porcentagem else "")
    return f"{f(v)} (IC 95%: {f(a)} a {f(b)})"


def controle(rotulo: str, componente) -> html.Div:
    return html.Div([html.Div(rotulo, className="controle-rotulo"), componente])


def detalhes(*filhos, titulo: str = "Para quem quer o detalhe") -> html.Details:
    # Bloco recolhido com a parte técnica, para quem quiser o detalhe
    return html.Details([html.Summary(titulo), *filhos], className="detalhe")


def termo(chave: str, texto: str | None = None) -> html.Span:
    # Palavra do glossário: mostra a definição ao passar o mouse
    return html.Span(texto or chave, title=GLOSSARIO[chave], className="termo")


def pagina(pergunta: str, resposta, principal, como_ler, *detalhe, antes=None) -> html.Div:
    """Página da Pesquisa: pergunta, resposta curta, gráfico principal, como ler e o detalhe recolhido."""
    filhos = [html.H1(pergunta), html.P(resposta, className="resposta")]
    if antes is not None:
        filhos.append(antes)
    filhos += [principal, html.P([html.B("Como ler. "), *como_ler] if isinstance(como_ler, list)
                                 else [html.B("Como ler. "), como_ler], className="como-ler")]
    if detalhe:
        filhos.append(detalhes(*detalhe))
    return html.Div(filhos)


def secao(titulo: str, texto=None, *filhos) -> html.Div:
    # Um assunto dentro do bloco de detalhe
    return html.Div([html.H3(titulo), *([leitura(texto)] if texto else []), *filhos], className="secao")
