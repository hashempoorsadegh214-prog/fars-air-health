import os
import glob
import json
import numpy as np
import xarray as xr
from shapely.geometry import shape, Point
from scipy.interpolate import griddata
from datetime import datetime, timezone, timedelta

TEHRAN_TZ = timezone(timedelta(hours=3, minutes=30))

def get_fars_polygon(geojson_path="fars.json"):
    """خواندن پلی‌گون مرز استان فارس از فایل GeoJSON"""
    with open(geojson_path, "r", encoding="utf-8") as f:
        geo = json.load(f)
    if "features" in geo:
        return shape(geo["features"][0]["geometry"])
    elif "geometry" in geo:
        return shape(geo["geometry"])
    return shape(geo)

def interpolate_field(lats_raw, lons_raw, values_raw, fars_poly, res_deg=0.08):
    """
    درون‌یابی نرم مقادیر خام روی شبکه منظم و سپس ماسک کردن دقیق داخل مرز استان
    """
    # محدوده جغرافیایی استان فارس با اندکی حاشیه
    min_lon, min_lat, max_lon, max_lat = fars_poly.bounds
    
    grid_lat, grid_lon = np.mgrid[
        min_lat:max_lat:complex(0, int((max_lat - min_lat) / res_deg)),
        min_lon:max_lon:complex(0, int((max_lon - min_lon) / res_deg))
    ]
    
    points_coords = np.column_stack((lats_raw, lons_raw))
    
    # درون‌یابی دوخطی / پیوسته
    interpolated = griddata(
        points_coords,
        values_raw,
        (grid_lat, grid_lon),
        method='linear'
    )
    
    # پر کردن گوشه‌های مرزی که خطی جواب نمی‌دهد با نزدیک‌ترین مقدار
    interpolated_nearest = griddata(
        points_coords,
        values_raw,
        (grid_lat, grid_lon),
        method='nearest'
    )
    nan_mask = np.isnan(interpolated)
    interpolated[nan_mask] = interpolated_nearest[nan_mask]
    
    # غربال‌گری: فقط نقاطی که ۱۰۰٪ داخل مرز استان فارس هستند نگه داشته می‌شوند
    masked_points = []
    flat_lat = grid_lat.flatten()
    flat_lon = grid_lon.flatten()
    flat_val = interpolated.flatten()
    
    for lat, lon, val in zip(flat_lat, flat_lon, flat_val):
        pt = Point(lon, lat)
        if fars_poly.contains(pt) and not np.isnan(val):
            masked_points.append({
                "lat": round(float(lat), 3),
                "lon": round(float(lon), 3),
                "val": round(float(val), 1)
            })
            
    return masked_points

def process_cams_interpolated():
    nc_files = glob.glob("data/*.nc")
    if not nc_files:
        print("[ERROR] هیچ فایل netCDF در فولدر data یافت نشد.")
        return

    latest_nc = max(nc_files, key=os.path.getctime)
    print(f"[CAMS] پردازش فایل: {latest_nc}")

    ds = xr.open_dataset(latest_nc)
    fars_poly = get_fars_polygon("fars.json")

    # شناسایی متغیرهای آلاینده
    pm25_var = "pm2p5" if "pm2p5" in ds else ("particulate_matter_2.5um" if "particulate_matter_2.5um" in ds else None)
    pm10_var = "pm10" if "pm10" in ds else ("particulate_matter_10um" if "particulate_matter_10um" in ds else None)

    lats = ds["latitude"].values
    lons = ds["longitude"].values

    # ایجاد شبکه نقاط اولیه CAMS برای تغذیه به درون‌یاب
    mesh_lon, mesh_lat = np.meshgrid(lons, lats)
    raw_lats = mesh_lat.flatten()
    raw_lons = mesh_lon.flatten()

    # تبدیل زمان به تقویم روزانه ایران
    times = ds["valid_time"].values if "valid_time" in ds else ds["time"].values
    day_indices = {}
    for idx, t in enumerate(times):
        dt_utc = datetime.fromtimestamp(t.astype('datetime64[s]').astype(int), tz=timezone.utc)
        dt_tehran = dt_utc.astimezone(TEHRAN_TZ)
        day_str = dt_tehran.strftime("%Y-%m-%d")
        if day_str not in day_indices:
            day_indices[day_str] = []
        day_indices[day_str].append(idx)

    output = {
        "title": "CAMS Interpolated Air Quality - Fars Province",
        "initialization_date": datetime.now(TEHRAN_TZ).strftime("%Y-%m-%d %H:%M"),
        "method": "Linear-Spatial-Interpolation Masked by Fars Boundary",
        "days": []
    }

    time_dim = "valid_time" if "valid_time" in ds else "time"

    for day_str, time_idxs in day_indices.items():
        print(f"[CAMS] درون‌یابی و ماسک برای روز: {day_str}")
        
        # محاسبه میانگین ۲۴ ساعته PM2.5 خام
        pm25_raw_slice = ds[pm25_var].isel({time_dim: time_idxs}).mean(dim=time_dim).values
        if np.nanmean(pm25_raw_slice) < 0.001:
            pm25_raw_slice = pm25_raw_slice * 1e9
        pm25_raw_flat = pm25_raw_slice.flatten()

        # محاسبه میانگین ۲۴ ساعته PM10 خام
        pm10_raw_slice = ds[pm10_var].isel({time_dim: time_idxs}).mean(dim=time_dim).values
        if np.nanmean(pm10_raw_slice) < 0.001:
            pm10_raw_slice = pm10_raw_slice * 1e9
        pm10_raw_flat = pm10_raw_slice.flatten()

        # اعمال درون‌یابی پیوسته و فیلتر مرزی
        interp_pm25 = interpolate_field(raw_lats, raw_lons, pm25_raw_flat, fars_poly, res_deg=0.08)
        interp_pm10 = interpolate_field(raw_lats, raw_lons, pm10_raw_flat, fars_poly, res_deg=0.08)

        # ادغام نتایج دو شاخص
        day_points = []
        for p25, p10 in zip(interp_pm25, interp_pm10):
            day_points.append({
                "lat": p25["lat"],
                "lon": p25["lon"],
                "pm25": p25["val"],
                "pm10": p10["val"]
            })

        all_pm25 = [p["pm25"] for p in day_points]
        all_pm10 = [p["pm10"] for p in day_points]

        output["days"].append({
            "date": day_str,
            "stats": {
                "pm25": {"min": min(all_pm25), "max": max(all_pm25), "mean": round(float(np.mean(all_pm25)), 1)},
                "pm10": {"min": min(all_pm10), "max": max(all_pm10), "mean": round(float(np.mean(all_pm10)), 1)}
            },
            "points": day_points
        })

    os.makedirs("data", exist_ok=True)
    out_file = "data/air_quality_forecast.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[CAMS] داده‌های درون‌یابی‌شده داخل مرز استان ذخیره شدند: {out_file}")

if __name__ == "__main__":
    process_cams_interpolated()
