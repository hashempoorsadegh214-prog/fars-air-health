import os
import sys
import glob
import json
import argparse
import numpy as np
import xarray as xr
from shapely.geometry import shape, Point
from datetime import datetime, timezone, timedelta
from scipy.interpolate import griddata

TEHRAN_TZ = timezone(timedelta(hours=3, minutes=30))

def get_fars_polygon(geojson_path="fars.json"):
    with open(geojson_path, "r", encoding="utf-8") as f:
        geo = json.load(f)
    if "features" in geo:
        geom = geo["features"][0]["geometry"]
    elif "geometry" in geo:
        geom = geo["geometry"]
    else:
        geom = geo
    return shape(geom)

def download_cams(date_str=None):
    os.makedirs("raw", exist_ok=True)
    api_key = os.environ.get("ADS_API_KEY")
    if not api_key:
        print("[WARN] کلید ADS_API_KEY یافت نشد. تلاش برای استفاده از فایل‌های موجود...")
        return

    try:
        import cdsapi
        client = cdsapi.Client()
        if not date_str:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        
        target_path = f"raw/cams_{date_str}.nc"
        print(f"[CAMS] در حال دریافت داده‌های تاریخ {date_str}...")
        client.retrieve(
            'cams-global-atmospheric-composition-forecasts',
            {
                'variable': ['particulate_matter_2.5um', 'particulate_matter_10um'],
                'date': f"{date_str}/{date_str}",
                'time': '00:00',
                'leadtime_hour': [str(h) for h in range(0, 121, 3)],
                'type': 'forecast',
                'area': [32.0, 50.0, 27.0, 56.0],  # محدوده جنوب ایران و استان فارس
                'format': 'netcdf_zip',
            },
            target_path
        )
        print(f"[CAMS] دانلود فایل کامل شد: {target_path}")
    except Exception as e:
        print(f"[WARN] خطا در فرآیند دانلود CAMS: {e}")

def process_cams_data():
    os.makedirs("data", exist_ok=True)
    os.makedirs("raw", exist_ok=True)

    nc_files = glob.glob("raw/*.nc") + glob.glob("data/*.nc")
    if not nc_files:
        print("[ERROR] هیچ فایل netCDF در پوشه‌های raw یا data یافت نشد!")
        sys.exit(1)

    latest_nc = max(nc_files, key=os.path.getctime)
    print(f"[CAMS] در حال پردازش فایل: {latest_nc}")

    ds = xr.open_dataset(latest_nc)
    fars_poly = get_fars_polygon("fars.json")
    min_lon, min_lat, max_lon, max_lat = fars_poly.bounds

    # شناسایی متغیرهای PM2.5 و PM10
    pm25_var = "pm2p5" if "pm2p5" in ds else ("particulate_matter_2.5um" if "particulate_matter_2.5um" in ds else None)
    pm10_var = "pm10" if "pm10" in ds else ("particulate_matter_10um" if "particulate_matter_10um" in ds else None)

    # ایجاد شبکه منظم ریز درون‌یابی (رزولوشن حدود 0.08 درجه)
    step = 0.08
    grid_lats = np.arange(min_lat - 0.05, max_lat + 0.05, step)
    grid_lons = np.arange(min_lon - 0.05, max_lon + 0.05, step)

    inside_points = []
    for lat in grid_lats:
        for lon in grid_lons:
            if fars_poly.contains(Point(lon, lat)):
                inside_points.append((lat, lon))

    target_lats = np.array([p[0] for p in inside_points])
    target_lons = np.array([p[1] for p in inside_points])

    # استخراج مختصات اصلی مدل
    lat_key = "latitude" if "latitude" in ds else "lat"
    lon_key = "longitude" if "longitude" in ds else "lon"
    src_lats = ds[lat_key].values
    src_lons = ds[lon_key].values

    if src_lons.ndim == 1:
        src_lon_grid, src_lat_grid = np.meshgrid(src_lons, src_lats)
    else:
        src_lat_grid, src_lon_grid = src_lats, src_lons

    src_points = np.column_stack((src_lat_grid.ravel(), src_lon_grid.ravel()))

    # شناسایی زمان‌ها و دسته‌بندی روزانه
    time_key = "valid_time" if "valid_time" in ds else "time"
    times = ds[time_key].values

    day_indices = {}
    for idx, t in enumerate(times):
        dt_utc = datetime.fromtimestamp(t.astype('datetime64[s]').astype(int), tz=timezone.utc)
        dt_tehran = dt_utc.astimezone(TEHRAN_TZ)
        day_str = dt_tehran.strftime("%Y-%m-%d")
        if day_str not in day_indices:
            day_indices[day_str] = []
        day_indices[day_str].append(idx)

    output = {
        "initialization_date": datetime.now(TEHRAN_TZ).strftime("%Y-%m-%d %H:%M"),
        "resolution_deg": step,
        "days": []
    }

    for day_str, time_idxs in day_indices.items():
        # میانگین‌گیری زمانی برای روز جاری
        slice_pm25 = ds[pm25_var].isel({time_key: time_idxs}).mean(dim=time_key).values
        slice_pm10 = ds[pm10_var].isel({time_key: time_idxs}).mean(dim=time_key).values

        # تبدیل واحد از kg/m3 به ug/m3 در صورت لزوم
        if np.nanmean(slice_pm25) < 0.001:
            slice_pm25 = slice_pm25 * 1e9
        if np.nanmean(slice_pm10) < 0.001:
            slice_pm10 = slice_pm10 * 1e9

        # درون‌یابی به شبکه ریز استان فارس
        interp_pm25 = griddata(src_points, slice_pm25.ravel(), (target_lats, target_lons), method='linear')
        interp_pm10 = griddata(src_points, slice_pm10.ravel(), (target_lats, target_lons), method='linear')

        # پر کردن لبه‌ها با نزدیک‌ترین همسایه
        mask_nan = np.isnan(interp_pm25)
        if np.any(mask_nan):
            nearest_pm25 = griddata(src_points, slice_pm25.ravel(), (target_lats[mask_nan], target_lons[mask_nan]), method='nearest')
            nearest_pm10 = griddata(src_points, slice_pm10.ravel(), (target_lats[mask_nan], target_lons[mask_nan]), method='nearest')
            interp_pm25[mask_nan] = nearest_pm25
            interp_pm10[mask_nan] = nearest_pm10

        points_list = []
        for i in range(len(target_lats)):
            points_list.append({
                "lat": round(float(target_lats[i]), 3),
                "lon": round(float(target_lons[i]), 3),
                "pm25": round(float(interp_pm25[i]), 1),
                "pm10": round(float(interp_pm10[i]), 1)
            })

        output["days"].append({
            "date": day_str,
            "points_count": len(points_list),
            "points": points_list
        })

    out_file = "data/air_quality_forecast.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)

    print(f"[CAMS] خروجی با موفقیت در {out_file} تولید شد ({len(target_lats)} نقطه در استان فارس).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()

    download_cams(args.date)
    process_cams_data()
