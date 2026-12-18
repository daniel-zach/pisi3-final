"""Prepara o contorno de Pernambuco e os limites dos municípios para o mapa do dashboard.

Baixa a malha municipal do IBGE (via geodata-br), tira Fernando de Noronha, simplifica os
polígonos mantendo as divisas compartilhadas e salva um GeoJSON pequeno em artefatos/.

Uso: python -m src.malha_pe   (precisa de internet e de shapely)
"""
import json
from urllib.request import urlopen

import shapely
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.ops import unary_union

from src.config import ARTEFATOS_DIR

URL = "https://raw.githubusercontent.com/tbrugz/geodata-br/master/geojson/geojs-26-mun.json"
NORONHA = "2605459"      # o arquipélago ficaria longe demais e encolheria o mapa
TOLERANCIA = 0.01        # em graus, cerca de 1 km
CASAS = 3
FECHAR = 0.03           # em graus: reentrâncias mais estreitas que isso (estuários) são fechadas
AREA_MINIMA = 0.001      # em graus quadrados; ilhotas menores que isso somem do contorno


def arredondar(geometria: dict) -> dict:
    # Três casas decimais (~100 m) bastam para o mapa e deixam o arquivo pequeno
    def passo(coords):
        if isinstance(coords[0], (int, float)):
            return [round(c, CASAS) for c in coords]
        return [passo(c) for c in coords]
    return {"type": geometria["type"], "coordinates": passo(geometria["coordinates"])}


def partes(geometria: dict) -> MultiPolygon:
    # Na fonte, um município com partes separadas (como Floresta, Ipojuca e Primavera) vem como um
    # polígono só, com as partes extras marcadas como furos. Quando isso invalida o polígono, cada
    # anel vira uma parte própria; consertar com buffer(0) apagaria a parte principal.
    poligonos = geometria["coordinates"] if geometria["type"] == "MultiPolygon" else [geometria["coordinates"]]
    resultado = []
    for aneis in poligonos:
        poligono = Polygon(aneis[0], aneis[1:])
        resultado += [poligono] if poligono.is_valid else [Polygon(anel) for anel in aneis]
    return MultiPolygon(resultado)


def contorno(poligonos) -> MultiPolygon:
    # Une os municípios e fica só com a borda externa: furos entre polígonos são folgas da malha
    uniao = unary_union(poligonos)
    partes = uniao.geoms if hasattr(uniao, "geoms") else [uniao]
    corpo = unary_union([Polygon(p.exterior) for p in partes if p.area > AREA_MINIMA])
    # Fechar as reentrâncias evita que um estuário pequeno pareça um furo no mapa
    corpo = corpo.buffer(FECHAR).buffer(-FECHAR).simplify(TOLERANCIA / 2)
    return MultiPolygon([Polygon(p.exterior) for p in (corpo.geoms if hasattr(corpo, "geoms") else [corpo])])


def main():
    with urlopen(URL) as resposta:
        dados = json.loads(resposta.read().decode("utf-8-sig"))
    municipios = [partes(f["geometry"]) for f in dados["features"] if f["properties"]["id"] != NORONHA]
    assert all(m.is_valid for m in municipios), "município com geometria inválida"

    # A simplificação em conjunto mantém as divisas entre vizinhos iguais dos dois lados
    simples = list(shapely.coverage_simplify(municipios, TOLERANCIA))
    estado = contorno(simples)
    limites = unary_union([m.boundary for m in simples])

    mapa = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"nome": "estado"}, "geometry": arredondar(mapping(estado))},
        {"type": "Feature", "properties": {"nome": "municipios"}, "geometry": arredondar(mapping(limites))},
    ]}
    destino = ARTEFATOS_DIR / "pe_mapa.geojson"
    destino.write_text(json.dumps(mapa, separators=(",", ":")), encoding="utf-8")
    print(f"{len(municipios)} municípios -> {destino.name} ({destino.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
