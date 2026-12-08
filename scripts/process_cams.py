import os
import glob
import json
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
        return shape(geo["features"][0]["geometry"])
    return shape(geo)

def process_cams_interpolated():
    nc_files = glob.glob("data/*.nc")
    if not nc_files:
        print("[ERROR] هیچ فایل netCDF در فولدر data یافت نشد.")
        return

    latest_nc = max(nc_files, key=os.path.getctime)
    print(f"[CAMS] پردازش فایل: {latest_nc}")
    ds = xr.open_dataset(latest_nc)

    fars_poly = get_fars_polygon("fars.json")
    min_lon, min_lat, max_lon, max_lat = fars_poly.bounds

    # متغیرهای آلاینده
    pm25_var = "pm2p5" if "pm2p5" in ds else ("particulate_matter_2.5um" if "particulate_matter_2.5um" in ds else None)
    pm10_var = "pm10" if "pm10" in ds else ("particulate_matter_10um" if "particulate_matter_10um" in ds else None)

    # ایجاد شبکه ریز درون‌یابی (گام ~ ۱۰ کیلومتر)
    step = 0.1
    grid_lat = np.arange(min_lat - 0.1, max_lat + 0.1, step)
    grid_lon = np.arange(min_lon - 0.1, max_lon + 0.1, step)
    grid_x, grid_y = np.meshgrid(grid_lon, grid_lat)

    # استخراج نقاط خام CAMS
    raw_lats = ds["latitude"].values
    raw_lons = ds["longitude"].values
    raw_x, raw_y = np.meshgrid(raw_lons, raw_lats)
    cams_points = np.column_stack((raw_x.ravel(), raw_y.ravel()))

    # فیلتر ماسک استان فارس برای نقاط هدف
    fars_targets = []
    fars_coords = []
    for y_idx in range(len(grid_lat)):
        for x_idx in range(len(grid_lon)):
            lon_val = float(grid_x[y_idx, x_idx])
            lat_val = float(grid_y[y_idx, x_idx])
            pt = Point(lon_val, lat_val)
            if fars_poly.contains(pt):
                fars_targets.append((lat_val, lon_val))
                fars_coords.append((lon_val, lat_val))

    target_points = np.array(fars_coords)
    print(f"[CAMS] تعداد {len(target_points)} نقطه درون‌یابی‌شده داخل مرز استان فارس محاسبه خواهد شد.")

    # دسته‌بندی زمانی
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
        "title": "CAMS Air Quality Interpolated - Fars Province",
        "initialization_date": datetime.now(TEHRAN_TZ).strftime("%Y-%m-%d %H:%M"),
        "resolution_deg": step,
        "days": []
    }

    for day_str, time_idxs in day_indices.items():
        # استخراج و میانگین‌گیری زمانی مقادیر CAMS
        if "valid_time" in ds:
            sub_25 = ds[pm25_var].isel(valid_time=time_idxs).mean(dim="valid_time").values
            sub_10 = ds[pm10_var].isel(valid_time=time_idxs).mean(dim="valid_time").values
        else:
            sub_25 = ds[pm25_var].isel(time=time_idxs).mean(dim="time").values
            sub_10 = ds[pm10_var].isel(time=time_idxs).mean(dim="time").values

        # تبدیل به میکروگرم بر مترمکعب در صورت نیاز
        if np.nanmean(sub_25) < 0.001:
            sub_25 = sub_25 * 1e9
        if np.nanmean(sub_10) < 0.001:
            sub_10 = sub_10 * 1e9

        # درون‌یابی با SciPy
        val_25_raw = sub_25.ravel()
        val_10_raw = sub_10.ravel()

        # درون‌یابی دو مرحله‌ای (linear سپس nearest برای حاشیه‌ها)
        interp_25 = griddata(cams_points, val_25_raw, target_points, method="linear")
        mask_nan_25 = np.isnan(interp_25)
        if np.any(mask_nan_25):
            interp_25[mask_nan_25] = griddata(cams_points, val_25_raw, target_points[mask_nan_25], method="nearest")

        interp_10 = griddata(cams_points, val_10_raw, target_points, method="linear")
        mask_nan_10 = np.isnan(interp_10)
        if np.any(mask_nan_10):
            interp_10[mask_nan_10] = griddata(cams_points, val_10_raw, target_points[mask_nan_10], method="nearest")

        day_points = []
        for (lat_val, lon_val), v25, v10 in zip(fars_targets, interp_25, interp_10):
            day_points.append({
                "lat": round(lat_val, 3),
                "lon": round(lon_val, 3),
                "pm25": round(float(v25), 1),
                "pm10": round(float(v10), 1)
            })

        all_pm25 = [p["pm25"] for p in day_points]
        all_pm10 = [p["pm10"] for p in day_points]

        output["days"].append({
            "date": day_str,
            "stats": {
                "pm25": {
                    "min": round(float(np.min(all_pm25)), 1),
                    "mean": round(float(np.mean(all_pm25)), 1),
                    "max": round(float(np.max(all_pm25)), 1)
                },
                "pm10": {
                    "min": round(float(np.min(all_pm10)), 1),
                    "mean": round(float(np.mean(all_pm10)), 1),
                    "max": round(float(np.max(all_pm10)), 1)
                }
            },
            "points": day_points
        })

    os.makedirs("data", exist_ok=True)
    out_file = "data/air_quality_forecast.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    print(f"[CAMS] ذخیره‌سازی داده‌های درون‌یابی‌شده با موفقیت انجام شد: {out_file}")

if __name__ == "__main__":
    process_cams_interpolated()
