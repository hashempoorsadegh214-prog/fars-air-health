import os
import glob
import json
import zipfile
from datetime import datetime, timezone
import numpy as np
import xarray as xr
import shapely.geometry
import cdsapi

RAW_DIR = "raw"
DATA_DIR = "data"
FARS_GEOJSON = "fars.json"
OUTPUT_JSON = os.path.join(DATA_DIR, "air_quality_forecast.json")

def ensure_dirs():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

def extract_if_zip(filepath):
    if zipfile.is_zipfile(filepath):
        print("[CAMS] فایل دانلودی زیپ است. در حال استخراج...")
        with zipfile.ZipFile(filepath, 'r') as zip_ref:
            zip_ref.extractall(RAW_DIR)
        nc_files = glob.glob(os.path.join(RAW_DIR, "*.nc"))
        extracted = [f for f in nc_files if os.path.abspath(f) != os.path.abspath(filepath)]
        if extracted:
            return extracted[0]
    return filepath

def download_cams(target_date_str=None):
    ensure_dirs()
    if target_date_str is None:
        target_date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    download_target = os.path.join(RAW_DIR, f"cams_{target_date_str}.download")
    print(f"[CAMS] در حال دریافت داده‌های تاریخ {target_date_str}...")

    try:
        client = cdsapi.Client()
        client.retrieve(
            'cams-global-atmospheric-composition-forecasts',
            {
                'variable': [
                    'particulate_matter_2.5um',
                    'particulate_matter_10um'
                ],
                'date': f"{target_date_str}/{target_date_str}",
                'time': '00:00',
                'leadtime_hour': [str(h) for h in range(0, 121, 24)],
                'type': 'forecast',
                'format': 'netcdf_zip',
                'area': [32.0, 50.0, 27.0, 56.0]
            },
            download_target
        )
        print(f"[CAMS] دانلود فایل کامل شد: {download_target}")
        return extract_if_zip(download_target)
    except Exception as e:
        print(f"[WARN] خطا در فرآیند دانلود CAMS: {e}")
        return None

def load_fars_boundary():
    if not os.path.exists(FARS_GEOJSON):
        return None
    with open(FARS_GEOJSON, 'r', encoding='utf-8') as f:
        data = json.load(f)
    features = data.get("features", [])
    if not features:
        return None
    return shapely.geometry.shape(features[0]["geometry"])

def get_var_name(ds, candidates):
    for c in candidates:
        if c in ds.variables:
            return c
    return None

def process_cams_data():
    ensure_dirs()
    fars_shape = load_fars_boundary()

    nc_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.nc")) + glob.glob(os.path.join(DATA_DIR, "*.nc")))
    if not nc_files:
        downloaded = download_cams()
        if downloaded and os.path.exists(downloaded) and downloaded.endswith('.nc'):
            latest_nc = downloaded
        else:
            nc_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.nc")))
            if not nc_files:
                raise FileNotFoundError("هیچ فایل netCDF در پوشه‌های raw یا data یافت نشد!")
            latest_nc = nc_files[-1]
    else:
        latest_nc = nc_files[-1]

    latest_nc = extract_if_zip(latest_nc)
    print(f"[CAMS] در حال پردازش فایل: {latest_nc}")
    ds = xr.open_dataset(latest_nc)

    lat_name = 'latitude' if 'latitude' in ds.coords else 'lat'
    lon_name = 'longitude' if 'longitude' in ds.coords else 'lon'

    pm25_name = get_var_name(ds, ['pm2p5', 'pm25', 'particulate_matter_2.5um'])
    pm10_name = get_var_name(ds, ['pm10', 'particulate_matter_10um'])

    # گرید منظم استان فارس با گام 0.08 درجه
    target_lats = np.arange(27.0, 32.05, 0.08)
    target_lons = np.arange(50.0, 56.05, 0.08)

    # درون‌یابی دو‌بعدی روی مختصات جغرافیایی
    interp_kwargs = {lat_name: target_lats, lon_name: target_lons}
    ds_interp = ds[[pm25_name, pm10_name]].interp(**interp_kwargs, method="linear")

    # ماتریس دو‌بعدی نقاط
    mesh_lon, mesh_lat = np.meshgrid(target_lons, target_lats)
    flat_lats = mesh_lat.flatten()
    flat_lons = mesh_lon.flatten()

    inside_mask = []
    if fars_shape:
        for lt, ln in zip(flat_lats, flat_lons):
            inside_mask.append(fars_shape.contains(shapely.geometry.Point(ln, lt)))
    else:
        inside_mask = [True] * len(flat_lats)
    inside_mask = np.array(inside_mask)

    f_lats = flat_lats[inside_mask]
    f_lons = flat_lons[inside_mask]

    # ابعاد غیر از طول و عرض را پیدا کن (مثل step یا time)
    non_spatial_dims = [d for d in ds_interp[pm25_name].dims if d not in [lat_name, lon_name]]
    
    # اگر بعد زمانی بود (معمولاً step با طول 6)
    main_dim = non_spatial_dims[-1] if non_spatial_dims else None
    n_steps = ds_interp.sizes[main_dim] if main_dim else 1

    forecast_days = []

    for t in range(n_steps):
        # انتخاب یک برش دقیق دو بعدی (lat, lon)
        selector = {}
        for d in non_spatial_dims:
            if d == main_dim:
                selector[d] = t
            else:
                selector[d] = 0

        sub = ds_interp.isel(selector)

        # دریافت برچسب تاریخ یا روز
        if 'valid_time' in sub.coords:
            time_str = str(sub['valid_time'].values)[:10]
        elif 'time' in sub.coords:
            time_str = str(sub['time'].values)[:10]
        else:
            time_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        v25 = sub[pm25_name].values.squeeze()
        v10 = sub[pm10_name].values.squeeze()

        # تبدیل به میکروگرم بر مترمکعب در صورت نیاز
        if np.nanmax(v25) < 0.001:
            v25 = v25 * 1e9
        if np.nanmax(v10) < 0.001:
            v10 = v10 * 1e9

        flat_v25 = v25.flatten()[inside_mask]
        flat_v10 = v10.flatten()[inside_mask]

        flat_v25 = np.nan_to_num(flat_v25, nan=float(np.nanmedian(flat_v25) if not np.isnan(np.nanmedian(flat_v25)) else 0.0))
        flat_v10 = np.nan_to_num(flat_v10, nan=float(np.nanmedian(flat_v10) if not np.isnan(np.nanmedian(flat_v10)) else 0.0))

        points_list = []
        for lt, ln, p25, p10 in zip(f_lats, f_lons, flat_v25, flat_v10):
            points_list.append({
                "lat": round(float(lt), 4),
                "lon": round(float(ln), 4),
                "pm25": round(float(p25), 1),
                "pm10": round(float(p10), 1)
            })

        forecast_days.append({
            "day": t,
            "date": time_str,
            "summary": {
                "pm25_min": round(float(np.min(flat_v25)), 1),
                "pm25_mean": round(float(np.mean(flat_v25)), 1),
                "pm25_max": round(float(np.max(flat_v25)), 1),
                "pm10_min": round(float(np.min(flat_v10)), 1),
                "pm10_mean": round(float(np.mean(flat_v10)), 1),
                "pm10_max": round(float(np.max(flat_v10)), 1)
            },
            "points": points_list
        })

    output_data = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "province": "Fars",
        "grid_step": 0.08,
        "forecast": forecast_days
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"[OK] پردازش با موفقیت به پایان رسید. خروجی در {OUTPUT_JSON} ذخیره شد.")

if __name__ == "__main__":
    process_cams_data()
