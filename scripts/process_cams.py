import os
import glob
import json
import zipfile
from datetime import datetime, timezone
import numpy as np
import xarray as xr
from scipy.interpolate import griddata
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
    """اگر فایل فشرده باشد، محتویات را استخراج کرده و مسیر فایل .nc را برمی‌گرداند."""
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

def get_variable_data(ds, candidates):
    for c in candidates:
        if c in ds.variables:
            return ds[c]
    return None

def extract_2d_slice(var, t_idx):
    """استخراج ماتریس دقیق ۲ بعدی (lat, lon) برای یک بازه زمانی خاص."""
    # اگر بعد زمان یا بعدهای اضافی دیگری دارد، اندیس را انتخاب کن
    arr = var
    # در صورتی که بعدهایی مثل valid_time یا time یا step وجود داشته باشد:
    time_dims = [d for d in arr.dims if 'time' in d.lower() or 'step' in d.lower()]
    if time_dims:
        arr = arr.isel({time_dims[0]: min(t_idx, arr.sizes[time_dims[0]] - 1)})
    
    # حذف هرگونه بعد تک‌مقداری دیگر مثل level
    arr = arr.squeeze()
    return arr.values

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

    lats = ds[lat_name].values
    lons = ds[lon_name].values

    # متغیرهای PM
    pm25_var = get_variable_data(ds, ['pm2p5', 'pm25', 'particulate_matter_2.5um'])
    pm10_var = get_variable_data(ds, ['pm10', 'particulate_matter_10um'])

    # گرید منظم درون‌استانی فارس با گام 0.08 درجه (~ 8 الی 9 کیلومتر)
    grid_lat = np.arange(27.0, 32.05, 0.08)
    grid_lon = np.arange(50.0, 56.05, 0.08)
    mesh_lon, mesh_lat = np.meshgrid(grid_lon, grid_lat)
    flat_lats = mesh_lat.flatten()
    flat_lons = mesh_lon.flatten()

    inside_mask = []
    if fars_shape:
        for lt, ln in zip(flat_lats, flat_lons):
            inside_mask.append(fars_shape.contains(shapely.geometry.Point(ln, lt)))
    else:
        inside_mask = [True] * len(flat_lats)
    inside_mask = np.array(inside_mask)

    target_lats = flat_lats[inside_mask]
    target_lons = flat_lons[inside_mask]

    orig_mesh_lon, orig_mesh_lat = np.meshgrid(lons, lats)
    orig_points = np.column_stack((orig_mesh_lat.flatten(), orig_mesh_lon.flatten()))

    # تعداد گام‌های زمانی
    time_dims = [d for d in ds.dims if 'time' in d.lower() or 'step' in d.lower()]
    time_steps = ds.sizes[time_dims[0]] if time_dims else 1

    forecast_days = []

    for t in range(time_steps):
        # دریافت مقدار تاریخ
        if time_dims and time_dims[0] in ds.coords:
            t_val = str(ds[time_dims[0]].values[t])
            time_str = t_val[:10]
        else:
            time_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        pm25_vals = extract_2d_slice(pm25_var, t)
        pm10_vals = extract_2d_slice(pm10_var, t)

        # تبدیل به میکروگرم بر متر مکعب در صورت نیاز
        if np.nanmax(pm25_vals) < 0.001:
            pm25_vals = pm25_vals * 1e9
        if np.nanmax(pm10_vals) < 0.001:
            pm10_vals = pm10_vals * 1e9

        # درون‌یابی دقیق
        interp_pm25 = griddata(orig_points, pm25_vals.flatten(), (target_lats, target_lons), method='linear')
        interp_pm10 = griddata(orig_points, pm10_vals.flatten(), (target_lats, target_lons), method='linear')

        nan_25 = np.isnan(interp_pm25)
        if np.any(nan_25):
            interp_pm25[nan_25] = griddata(orig_points, pm25_vals.flatten(), (target_lats[nan_25], target_lons[nan_25]), method='nearest')

        nan_10 = np.isnan(interp_pm10)
        if np.any(nan_10):
            interp_pm10[nan_10] = griddata(orig_points, pm10_vals.flatten(), (target_lats[nan_10], target_lons[nan_10]), method='nearest')

        points_list = []
        for lt, ln, p25, p10 in zip(target_lats, target_lons, interp_pm25, interp_pm10):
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
                "pm25_min": round(float(np.min(interp_pm25)), 1),
                "pm25_mean": round(float(np.mean(interp_pm25)), 1),
                "pm25_max": round(float(np.max(interp_pm25)), 1),
                "pm10_min": round(float(np.min(interp_pm10)), 1),
                "pm10_mean": round(float(np.mean(interp_pm10)), 1),
                "pm10_max": round(float(np.max(interp_pm10)), 1)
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

    print(f"[OK] پردازش با موفقیت پایان یافت. فایل خروجی ذخیره شد: {OUTPUT_JSON}")

if __name__ == "__main__":
    process_cams_data()
