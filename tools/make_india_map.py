"""Simplify DataMeet state boundaries (CC BY 4.0) into small SVG paths per plate code.

Source: https://github.com/datameet/maps (States/Admin2.*), official Survey of India outline.
usage: python tools/make_india_map.py path/to/Admin2 assets/india_states.json   (needs pyshp, shapely)
"""
import json, math, sys
import shapefile
from shapely.geometry import shape, MultiPolygon, Polygon

NAME_TO_CODE = {
    "Arunachal Pradesh": "AR", "Assam": "AS", "Chandigarh": "CH", "Karnataka": "KA", "Manipur": "MN",
    "Meghalaya": "ML", "Mizoram": "MZ", "Nagaland": "NL", "Punjab": "PB", "Rajasthan": "RJ", "Sikkim": "SK",
    "Tripura": "TR", "Uttarakhand": "UK", "Telangana": "TS", "Bihar": "BR", "Kerala": "KL",
    "Madhya Pradesh": "MP", "Andaman & Nicobar": "AN", "Gujarat": "GJ", "Lakshadweep": "LD", "Odisha": "OD",
    "Dadra and Nagar Haveli and Daman and Diu": "DD", "Jammu & Kashmir": "JK", "Chhattisgarh": "CG",
    "Delhi": "DL", "Goa": "GA", "Haryana": "HR", "Himachal Pradesh": "HP", "Jharkhand": "JH",
    "Tamil Nadu": "TN", "Uttar Pradesh": "UP", "West Bengal": "WB", "Andhra Pradesh": "AP",
    "Puducherry": "PY", "Maharashtra": "MH", "Ladakh": "LA",
}
W = 300                         # SVG width in px
LON0, LON1, LAT0, LAT1 = 68.0, 97.5, 6.5, 37.2
K = math.cos(math.radians(22))  # equirectangular, scaled at India's middle latitude
sx = W / ((LON1 - LON0) * K)
H = round((LAT1 - LAT0) * sx)

def xy(lon, lat):
    return round((lon - LON0) * K * sx, 1), round((LAT1 - lat) * sx, 1)

r = shapefile.Reader(sys.argv[1])
out = {}
for s, rec in zip(r.shapes(), r.records()):
    code = NAME_TO_CODE[rec[0]]
    g = shape(s.__geo_interface__).buffer(0)
    tiny = code in ("CH", "DL", "PY", "LD", "AN", "DD", "GA", "SK")
    g = g.simplify(0.02 if tiny else 0.06, preserve_topology=True)
    polys = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
    min_area = 0.0004 if tiny else 0.01
    d = []
    for p in polys:
        if p.area < min_area:
            continue
        pts = [xy(*c) for c in p.exterior.coords]
        d.append("M" + " ".join(f"{x} {y}" for x, y in pts) + "Z")
    if not d:   # keep at least the biggest piece
        p = max(polys, key=lambda q: q.area)
        d.append("M" + " ".join(f"{x} {y}" for x, y in (xy(*c) for c in p.exterior.coords)) + "Z")
    c = g.representative_point()
    out[code] = {"d": "".join(d), "c": xy(c.x, c.y)}

json.dump({"w": W, "h": H, "states": out}, open(sys.argv[2], "w"), separators=(",", ":"))
print(W, H, sum(len(v["d"]) for v in out.values()), "chars")
