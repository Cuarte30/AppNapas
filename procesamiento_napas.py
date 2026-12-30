import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree
import rasterio
from datetime import datetime, timedelta

# ==========================================
# CONFIGURACIÓN PRINCIPAL (ZONA NOETINGER)
# ==========================================
CRS_METRICO = "EPSG:32720"  # POSGAR / UTM 20S
CENTRO_LAT, CENTRO_LON = -32.3694, -62.3236  # Noetinger, Córdoba
RADIO_KM = 40
RES_GRILLA_M = 400  # 400m x 400m para interpolación fluida
DIAS_MAX_VIGENCIA = 14  # Si no se midió en 14 días, no influye en el mapa de calor
RADIO_INFLUENCIA_M = 12000.0  # Radio máximo de influencia visual por pozo (12 km)


# ------------------------------------------
# 1. FILTRO DE VIGENCIA Y CÁLCULO DE COTA
# ------------------------------------------
def leer_elevacion_dem(lat: float, lon: float, ruta_dem: str = "dem_noetinger_40km.tif") -> float:
    """Lee la elevación (m.s.n.m.) de un punto desde el DEM local. Devuelve 115.0 si cae fuera."""
    try:
        with rasterio.open(ruta_dem) as src:
            pt = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(src.crs).iloc[0]
            val = list(src.sample([(pt.x, pt.y)]))[0][0]
            if np.isnan(val) or val < -100:
                return 115.0
            return round(float(val), 2)
    except Exception:
        return 115.0

def preparar_freatimetros(df_mediciones: pd.DataFrame, ruta_dem: str | None = None, fecha_ref: datetime | None = None):
    """
    Filtra freatímetros vigentes (<= 14 días) vs vencidos (> 14 días),
    extrae la elevación real desde el DEM si está disponible y calcula
    la cota piezométrica (m.s.n.m.).
    """
    if fecha_ref is None:
        fecha_ref = datetime.now()

    df = df_mediciones.copy()
    df["fecha_medicion"] = pd.to_datetime(df["fecha_medicion"])
    df["dias_antiguedad"] = (fecha_ref - df["fecha_medicion"]).dt.days

    # Última medición de cada freatímetro
    df = df.sort_values("fecha_medicion", ascending=False).drop_duplicates(subset=["id"])

    # GeoDataFrame proyectado a metros (EPSG:32720)
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326"
    ).to_crs(CRS_METRICO)

    # Extraer elevación real del DEM (.tif)
    if ruta_dem:
        with rasterio.open(ruta_dem) as src:
            pts_dem = gdf.to_crs(src.crs)
            coords = [(p.x, p.y) for p in pts_dem.geometry]
            elevaciones = [float(val[0]) for val in src.sample(coords)]
            gdf["elevacion_m"] = elevaciones

    # Cota Piezométrica = Elevación del terreno - Profundidad de napa
    gdf["cota_piezometrica_m"] = gdf["elevacion_m"] - gdf["prof_napa_m"]

    # Separar activos (entran al modelo) vs vencidos (solo visuales en gris)
    gdf["estado_dato"] = np.where(gdf["dias_antiguedad"] <= DIAS_MAX_VIGENCIA, "activo", "vencido")

    gdf_activos = gdf[gdf["estado_dato"] == "activo"].copy()
    gdf_vencidos = gdf[gdf["estado_dato"] == "vencido"].copy()

    return gdf_activos, gdf_vencidos


# ------------------------------------------
# 2. INTERPOLACIÓN IDW (Inversa de la Distancia)
# ------------------------------------------
def interpolar_idw(xy_puntos, valores, xi, yi, potencia=2.0, suavizado=800.0):
    tree = cKDTree(xy_puntos)
    grid_pts = np.column_stack((xi.ravel(), yi.ravel()))

    dist, idx = tree.query(grid_pts, k=min(len(xy_puntos), 8))
    if dist.ndim == 1:
        dist = dist[:, np.newaxis]
        idx = idx[:, np.newaxis]

    pesos = 1.0 / ((dist + suavizado) ** potencia)
    valores_interp = np.sum(pesos * valores[idx], axis=1) / np.sum(pesos, axis=1)
    return valores_interp.reshape(xi.shape)


# ------------------------------------------
# 3. GRILLA REGIONAL + VECTORES DE FLUJO
# ------------------------------------------
def generar_modelo_hidrologico(
    gdf_activos: gpd.GeoDataFrame,
    res_m: int = RES_GRILLA_M,
    radio_km: int = RADIO_KM,
    radio_influencia_m: float = RADIO_INFLUENCIA_M,
):
    if len(gdf_activos) < 1:
        raise ValueError("Se necesita al menos 1 freatímetro activo (<= 14 días) para generar el mapa.")

    centro = gpd.GeoSeries([Point(CENTRO_LON, CENTRO_LAT)], crs="EPSG:4326").to_crs(CRS_METRICO).iloc[0]
    radio_m = radio_km * 1000

    x_min, x_max = centro.x - radio_m, centro.x + radio_m
    y_min, y_max = centro.y - radio_m, centro.y + radio_m

    gx = np.arange(x_min, x_max + res_m, res_m)
    gy = np.arange(y_min, y_max + res_m, res_m)
    xi, yi = np.meshgrid(gx, gy)

    distancia_centro = np.sqrt((xi - centro.x) ** 2 + (yi - centro.y) ** 2)

    xy_pts = np.column_stack((gdf_activos.geometry.x, gdf_activos.geometry.y))

    # Distancia al freatímetro ACTIVO más cercano (para evitar la nube donde no hay datos)
    tree = cKDTree(xy_pts)
    grid_pts = np.column_stack((xi.ravel(), yi.ravel()))
    dist_min, _ = tree.query(grid_pts, k=1)
    dist_min = dist_min.reshape(xi.shape)

    mascara_fuera = (distancia_centro > radio_m) | (dist_min > radio_influencia_m)

    # A) Grilla de Profundidad de Napa (Mapa de calor agronómico)
    z_prof = interpolar_idw(xy_pts, gdf_activos["prof_napa_m"].values, xi, yi, potencia=2.0, suavizado=800.0)
    z_prof[mascara_fuera] = np.nan

    # B) Grilla de Cota Piezométrica y Gradiente de Flujo (solo si hay >= 3 puntos activos)
    if len(gdf_activos) >= 3:
        z_piezo = interpolar_idw(xy_pts, gdf_activos["cota_piezometrica_m"].values, xi, yi, potencia=2.0, suavizado=1200.0)
        dy, dx = np.gradient(z_piezo, res_m)
        flujo_u = -dx
        flujo_v = -dy
        z_piezo[mascara_fuera] = np.nan
        flujo_u[mascara_fuera] = np.nan
        flujo_v[mascara_fuera] = np.nan
    else:
        z_piezo = np.full_like(z_prof, np.nan)
        flujo_u = np.full_like(z_prof, np.nan)
        flujo_v = np.full_like(z_prof, np.nan)

    return {
        "xi": xi,
        "yi": yi,
        "profundidad_m": z_prof,
        "cota_piezometrica_m": z_piezo,
        "flujo_u": flujo_u,
        "flujo_v": flujo_v,
        "dist_min_m": dist_min,
        "radio_influencia_m": radio_influencia_m,
        "centro_utm": (centro.x, centro.y),
    }


if __name__ == "__main__":
    hoy = datetime.now()
    datos_ejemplo = pd.DataFrame([
        {"id": "F01", "nombre": "Noetinger Norte", "lat": -32.33, "lon": -62.32, "prof_napa_m": 1.35, "ce_dsm": 1.2, "elevacion_m": 118.5, "fecha_medicion": hoy - timedelta(days=2)},
        {"id": "F02", "nombre": "Camino Chilibroste", "lat": -32.42, "lon": -62.38, "prof_napa_m": 0.90, "ce_dsm": 2.1, "elevacion_m": 115.2, "fecha_medicion": hoy - timedelta(days=5)},
        {"id": "F03", "nombre": "Ruta 2 Este (Bouquet)", "lat": -32.36, "lon": -62.18, "prof_napa_m": 2.15, "ce_dsm": 0.9, "elevacion_m": 120.8, "fecha_medicion": hoy - timedelta(days=1)},
        {"id": "F04", "nombre": "San Antonio de Litín", "lat": -32.22, "lon": -62.45, "prof_napa_m": 1.60, "ce_dsm": 1.5, "elevacion_m": 116.0, "fecha_medicion": hoy - timedelta(days=9)},
        {"id": "F05", "nombre": "Saira Viejo (Vencido)", "lat": -32.51, "lon": -62.20, "prof_napa_m": 0.50, "ce_dsm": 3.4, "elevacion_m": 114.0, "fecha_medicion": hoy - timedelta(days=20)},
    ])

    activos, vencidos = preparar_freatimetros(datos_ejemplo, ruta_dem="dem_noetinger_40km.tif", fecha_ref=hoy)
    modelo = generar_modelo_hidrologico(activos)
    print("Modelo generado OK. Activos:", len(activos), "| Vencidos:", len(vencidos))
