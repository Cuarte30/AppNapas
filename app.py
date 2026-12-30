import os
import io
import base64
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from PIL import Image
from pyproj import Transformer

from procesamiento_napas import (
    CRS_METRICO,
    CENTRO_LAT,
    CENTRO_LON,
    RADIO_KM,
    DIAS_MAX_VIGENCIA,
    leer_elevacion_dem,
    preparar_freatimetros,
    generar_modelo_hidrologico,
)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./napas_local.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(DATABASE_URL)
RUTA_DEM = "dem_noetinger_40km.tif"
RUTA_CANALES = "canales_idecor.geojson"

app = FastAPI(title="Mapa de Napas - Noetinger")
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


def init_db():
    is_sqlite = DATABASE_URL.startswith("sqlite")
    pk_def = "INTEGER PRIMARY KEY AUTOINCREMENT" if is_sqlite else "SERIAL PRIMARY KEY"
    with engine.begin() as conn:
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS freatimetros (
                id {pk_def},
                nombre VARCHAR(100) NOT NULL,
                establecimiento VARCHAR(100),
                ambiente VARCHAR(30) DEFAULT 'Media loma',
                lat DOUBLE PRECISION NOT NULL,
                lon DOUBLE PRECISION NOT NULL,
                elevacion_m DOUBLE PRECISION NOT NULL
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS mediciones_napa (
                id {pk_def},
                freatimetro_id INTEGER NOT NULL REFERENCES freatimetros(id) ON DELETE CASCADE,
                fecha_medicion TIMESTAMP NOT NULL,
                prof_napa_m DOUBLE PRECISION NOT NULL,
                ce_dsm DOUBLE PRECISION,
                cargado_por VARCHAR(80)
            )
        """))


init_db()


class FreatimetroCreate(BaseModel):
    nombre: str
    establecimiento: Optional[str] = ""
    ambiente: Optional[str] = "Media loma"
    lat: float
    lon: float
    elevacion_m: Optional[float] = None
    prof_napa_m: Optional[float] = None
    ce_dsm: Optional[float] = None
    cargado_por: Optional[str] = ""


class FreatimetroUpdate(BaseModel):
    nombre: str
    establecimiento: Optional[str] = ""
    ambiente: Optional[str] = "Media loma"
    elevacion_m: float


class MedicionCreate(BaseModel):
    freatimetro_id: int
    prof_napa_m: float
    ce_dsm: Optional[float] = None
    fecha_medicion: Optional[str] = None
    cargado_por: Optional[str] = ""


class MedicionUpdate(BaseModel):
    fecha_medicion: str
    prof_napa_m: float
    ce_dsm: Optional[float] = None


def generar_overlay_base64(modelo) -> str:
    z_prof = modelo["profundidad_m"]
    dists = modelo["dist_min_m"]
    radio_inf = modelo["radio_influencia_m"]

    h, w = z_prof.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    xp = [0.0, 0.8, 1.4, 2.2, 3.0, 4.0]
    r_vals = [211, 229, 251, 67, 46, 30]
    g_vals = [47, 57, 192, 160, 125, 136]
    b_vals = [47, 53, 45, 71, 50, 229]

    validos = ~np.isnan(z_prof)
    vals = z_prof[validos]
    d_val = dists[validos]

    rgba[validos, 0] = np.interp(vals, xp, r_vals).astype(np.uint8)
    rgba[validos, 1] = np.interp(vals, xp, g_vals).astype(np.uint8)
    rgba[validos, 2] = np.interp(vals, xp, b_vals).astype(np.uint8)

    factor_fade = np.clip(1.0 - (d_val / radio_inf) ** 2, 0.0, 1.0)
    rgba[validos, 3] = (165 * factor_fade).astype(np.uint8)

    rgba = np.flipud(rgba)
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/api/dem-elevacion")
def get_dem_elevacion(lat: float, lon: float):
    return {"elevacion_m": leer_elevacion_dem(lat, lon, RUTA_DEM)}


@app.get("/api/canales")
def get_canales():
    if os.path.exists(RUTA_CANALES):
        return FileResponse(RUTA_CANALES, media_type="application/geo+json")
    return JSONResponse({"type": "FeatureCollection", "features": []})


@app.get("/api/datos-mapa")
def obtener_datos_mapa():
    with engine.connect() as conn:
        freat_df = pd.read_sql(text("SELECT * FROM freatimetros"), conn)
        med_df = pd.read_sql(text("SELECT * FROM mediciones_napa ORDER BY fecha_medicion DESC"), conn)

    puntos_respuesta = []
    registros_con_med = []

    for _, f in freat_df.iterrows():
        meds_f = med_df[med_df["freatimetro_id"] == f["id"]]
        if len(meds_f) == 0:
            puntos_respuesta.append({
                "id": int(f["id"]),
                "nombre": f["nombre"],
                "establecimiento": f["establecimiento"] or "",
                "ambiente": f["ambiente"] or "Media loma",
                "lat": float(f["lat"]),
                "lon": float(f["lon"]),
                "elevacion_m": float(f["elevacion_m"]),
                "estado": "sin_datos",
                "dias_antiguedad": None,
                "prof_napa_m": None,
                "cota_piezometrica_m": None,
                "ce_dsm": None,
                "fecha_medicion": None,
            })
        else:
            ult = meds_f.iloc[0]
            registros_con_med.append({
                "id": int(f["id"]),
                "nombre": f["nombre"],
                "establecimiento": f["establecimiento"] or "",
                "ambiente": f["ambiente"] or "Media loma",
                "lat": float(f["lat"]),
                "lon": float(f["lon"]),
                "elevacion_m": float(f["elevacion_m"]),
                "prof_napa_m": float(ult["prof_napa_m"]),
                "ce_dsm": float(ult["ce_dsm"]) if pd.notna(ult["ce_dsm"]) else None,
                "fecha_medicion": ult["fecha_medicion"],
            })

    overlay_data = None
    flechas = []

    if len(registros_con_med) > 0:
        df_calc = pd.DataFrame(registros_con_med)
        activos, vencidos = preparar_freatimetros(df_calc, ruta_dem=None)

        for gdf_grupo in [activos, vencidos]:
            for _, r in gdf_grupo.iterrows():
                puntos_respuesta.append({
                    "id": int(r["id"]),
                    "nombre": r["nombre"],
                    "establecimiento": r["establecimiento"],
                    "ambiente": r["ambiente"],
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "elevacion_m": float(r["elevacion_m"]),
                    "estado": r["estado_dato"],
                    "dias_antiguedad": int(r["dias_antiguedad"]),
                    "prof_napa_m": round(float(r["prof_napa_m"]), 2),
                    "cota_piezometrica_m": round(float(r["cota_piezometrica_m"]), 2),
                    "ce_dsm": round(float(r["ce_dsm"]), 2) if pd.notna(r["ce_dsm"]) else None,
                    "fecha_medicion": str(r["fecha_medicion"])[:16],
                })

        if len(activos) >= 1:
            modelo = generar_modelo_hidrologico(activos)
            transformer = Transformer.from_crs(CRS_METRICO, "EPSG:4326", always_xy=True)
            xi, yi = modelo["xi"], modelo["yi"]
            lon_min, lat_min = transformer.transform(xi.min(), yi.min())
            lon_max, lat_max = transformer.transform(xi.max(), yi.max())

            overlay_data = {
                "imagen": generar_overlay_base64(modelo),
                "bounds": [[lat_min, lon_min], [lat_max, lon_max]],
            }

            u, v, z_prof = modelo["flujo_u"], modelo["flujo_v"], modelo["profundidad_m"]
            if not np.all(np.isnan(u)):
                magnitud = np.sqrt(u**2 + v**2)
                max_mag = np.nanmax(magnitud)
                paso = 12
                for i in range(0, xi.shape[0], paso):
                    for j in range(0, xi.shape[1], paso):
                        if np.isnan(z_prof[i, j]) or np.isnan(u[i, j]) or np.isnan(v[i, j]):
                            continue
                        if magnitud[i, j] < max_mag * 0.05:
                            continue
                        lon_p, lat_p = transformer.transform(xi[i, j], yi[i, j])
                        ang = float(np.degrees(np.arctan2(v[i, j], u[i, j])))
                        flechas.append({"lat": lat_p, "lon": lon_p, "angulo": ang})

    return {
        "centro": [CENTRO_LAT, CENTRO_LON],
        "radio_km": RADIO_KM,
        "dias_vigencia": DIAS_MAX_VIGENCIA,
        "puntos": puntos_respuesta,
        "overlay": overlay_data,
        "flechas": flechas,
    }


@app.get("/api/freatimetros/{fid}/historial")
def historial_freatimetro(fid: int):
    with engine.connect() as conn:
        df = pd.read_sql(
            text("""
                SELECT id, fecha_medicion, prof_napa_m, ce_dsm, cargado_por
                FROM mediciones_napa
                WHERE freatimetro_id = :fid
                ORDER BY fecha_medicion ASC
            """),
            conn,
            params={"fid": fid},
        )
    registros = []
    for _, r in df.iterrows():
        registros.append({
            "id": int(r["id"]),
            "fecha": str(r["fecha_medicion"])[:10],
            "prof_napa_m": round(float(r["prof_napa_m"]), 2),
            "ce_dsm": round(float(r["ce_dsm"]), 2) if pd.notna(r["ce_dsm"]) else None,
            "cargado_por": r["cargado_por"] or "",
        })
    return {"historial": registros}


@app.post("/api/freatimetros")
def crear_freatimetro(data: FreatimetroCreate):
    elev = data.elevacion_m if data.elevacion_m is not None else leer_elevacion_dem(data.lat, data.lon, RUTA_DEM)
    is_sqlite = DATABASE_URL.startswith("sqlite")
    with engine.begin() as conn:
        if is_sqlite:
            res = conn.execute(
                text("""
                    INSERT INTO freatimetros (nombre, establecimiento, ambiente, lat, lon, elevacion_m)
                    VALUES (:nombre, :est, :amb, :lat, :lon, :elev)
                """),
                {"nombre": data.nombre, "est": data.establecimiento, "amb": data.ambiente,
                 "lat": data.lat, "lon": data.lon, "elev": elev},
            )
            new_id = res.lastrowid
        else:
            res = conn.execute(
                text("""
                    INSERT INTO freatimetros (nombre, establecimiento, ambiente, lat, lon, elevacion_m)
                    VALUES (:nombre, :est, :amb, :lat, :lon, :elev)
                    RETURNING id
                """),
                {"nombre": data.nombre, "est": data.establecimiento, "amb": data.ambiente,
                 "lat": data.lat, "lon": data.lon, "elev": elev},
            )
            new_id = res.scalar()

        if data.prof_napa_m is not None:
            conn.execute(
                text("""
                    INSERT INTO mediciones_napa (freatimetro_id, fecha_medicion, prof_napa_m, ce_dsm, cargado_por)
                    VALUES (:fid, :fecha, :prof, :ce, :autor)
                """),
                {"fid": new_id, "fecha": datetime.now(), "prof": data.prof_napa_m,
                 "ce": data.ce_dsm, "autor": data.cargado_por},
            )
    return {"ok": True, "id": new_id, "elevacion_m": elev}


@app.put("/api/freatimetros/{fid}")
def editar_freatimetro(fid: int, data: FreatimetroUpdate):
    with engine.begin() as conn:
        conn.execute(
            text("""
                UPDATE freatimetros
                SET nombre = :nombre, establecimiento = :est, ambiente = :amb, elevacion_m = :elev
                WHERE id = :fid
            """),
            {"nombre": data.nombre, "est": data.establecimiento, "amb": data.ambiente,
             "elev": data.elevacion_m, "fid": fid},
        )
    return {"ok": True}


@app.delete("/api/freatimetros/{fid}")
def borrar_freatimetro(fid: int):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM mediciones_napa WHERE freatimetro_id = :fid"), {"fid": fid})
        conn.execute(text("DELETE FROM freatimetros WHERE id = :fid"), {"fid": fid})
    return {"ok": True}


@app.post("/api/mediciones")
def agregar_medicion(data: MedicionCreate):
    fecha = datetime.fromisoformat(data.fecha_medicion) if data.fecha_medicion else datetime.now()
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO mediciones_napa (freatimetro_id, fecha_medicion, prof_napa_m, ce_dsm, cargado_por)
                VALUES (:fid, :fecha, :prof, :ce, :autor)
            """),
            {"fid": data.freatimetro_id, "fecha": fecha, "prof": data.prof_napa_m,
             "ce": data.ce_dsm, "autor": data.cargado_por},
        )
    return {"ok": True}


@app.put("/api/mediciones/{mid}")
def editar_medicion(mid: int, data: MedicionUpdate):
    fecha = datetime.fromisoformat(f"{data.fecha_medicion[:10]}T12:00:00")
    with engine.begin() as conn:
        conn.execute(
            text("""
                UPDATE mediciones_napa
                SET fecha_medicion = :fecha, prof_napa_m = :prof, ce_dsm = :ce
                WHERE id = :mid
            """),
            {"fecha": fecha, "prof": data.prof_napa_m, "ce": data.ce_dsm, "mid": mid},
        )
    return {"ok": True}


@app.delete("/api/mediciones/{mid}")
def borrar_medicion(mid: int):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM mediciones_napa WHERE id = :mid"), {"mid": mid})
    return {"ok": True}
