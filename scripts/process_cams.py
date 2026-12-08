import os
import json
import numpy as np
import xarray as xr
from shapely.geometry import shape, Point
from scipy.interpolate import griddata

RAW_DIR = "raw"
OUTPUT_FILE = "data/air_quality_forecast.json"
FARS_GEOJSON = "fars.json"

GRID_STEP = 0.08  # شبکه ریز و متراکم (حدود ۸ تا ۹ کیلومتر)

def get_fars_polygon():
    with open(FARS_GEOJSON, 'r', encoding='utf-8') as f:
        data = json.load(f)
    geom = data['features'][0]['geometry']
    return shape(geom)

def process_data():
    poly = get_fars_polygon()
    minx, miny, maxx, maxy = poly.bounds

    grid_lons = np.arange(minx - 0.2, maxx + 0.2, GRID_STEP)
    grid_lats = np.arange(miny - 0.2, maxy + 0.2, GRID_STEP)
    grid_lon_mesh, grid_lat_mesh = np.meshgrid(grid_lons, grid_lats)

    # فیلتر فقط نقاط داخل مرز فارس
    valid_mask = []
    fars_lons = []
    fars_lats = []
    for lon, lat in zip(grid_lon_mesh.ravel(), grid_lat_mesh.ravel()):
        if poly.contains(Point(lon, lat)):
            valid_mask.append(True)
            fars_lons.append(round(float(lon), 4))
            fars_lats.append(round(float(lat), 4))
        else:
            valid_mask.append(False)
    valid_mask = np.array(valid_mask)

    days_data = []

    files = sorted([f for f in os.listdir(RAW_DIR) if f.endswith('.nc')])
    if not files:
        print("No NetCDF files found in raw/")
        return

    for nc_file in files:
        date_str = nc_file.replace("cams_", "").replace(".nc", "")
        ds = xr.open_dataset(os.path.join(RAW_DIR, nc_file))

        # استخراج و تبدیل واحد به میکروگرم بر مترمکعب (kg/m3 to ug/m3: ضرب در 1e9)
        pm25_raw = ds['pm2p5'].values * 1e9
        pm10_raw = ds['pm10'].values * 1e9

        lats_raw = ds['latitude'].values
        lons_raw = ds['longitude'].values
        raw_lon_mesh, raw_lat_mesh = np.meshgrid(lons_raw, lats_raw)
        raw_pts = np.column_stack([raw_lon_mesh.ravel(), raw_lat_mesh.ravel()])

        pm25_interp = griddata(raw_pts, pm25_raw.ravel(), (grid_lon_mesh, grid_lat_mesh), method='cubic')
        pm10_interp = griddata(raw_pts, pm10_raw.ravel(), (grid_lon_mesh, grid_lat_mesh), method='cubic')

        # پر کردن لبه‌ها با nearest
        nan_m25 = np.isnan(pm25_interp)
        if np.any(nan_m25):
            pm25_near = griddata(raw_pts, pm25_raw.ravel(), (grid_lon_mesh, grid_lat_mesh), method='nearest')
            pm25_interp[nan_m25] = pm25_near[nan_m25]

        nan_m10 = np.isnan(pm10_interp)
        if np.any(nan_m10):
            pm10_near = griddata(raw_pts, pm10_raw.ravel(), (grid_lon_mesh, grid_lat_mesh), method='nearest')
            pm10_interp[nan_m10] = pm10_near[nan_m10]

        fars_pm25 = np.maximum(0, pm25_interp.ravel()[valid_mask])
        fars_pm10 = np.maximum(0, pm10_interp.ravel()[valid_mask])

        points = []
        for lon, lat, p25, p10 in zip(fars_lons, fars_lats, fars_pm25, fars_pm10):
            points.append({
                "lat": lat,
                "lon": lon,
                "pm25": round(float(p25), 1),
                "pm10": round(float(p10), 1)
            })

        days_data.append({
            "date": date_str,
            "stats": {
                "pm25": {
                    "min": round(float(np.min(fars_pm25)), 1),
                    "mean": round(float(np.mean(fars_pm25)), 1),
                    "max": round(float(np.max(fars_pm25)), 1)
                },
                "pm10": {
                    "min": round(float(np.min(fars_pm10)), 1),
                    "mean": round(float(np.mean(fars_pm10)), 1),
                    "max": round(float(np.max(fars_pm10)), 1)
                }
            },
            "points": points
        })

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump({"days": days_data}, f, ensure_ascii=False)
    print("Forecast data generated successfully with dense grid inside Fars.")

if __name__ == "__main__":
    process_data()
