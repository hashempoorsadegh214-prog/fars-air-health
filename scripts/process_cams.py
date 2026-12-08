import os
import glob
import json
import numpy as np
import xarray as xr
from shapely.geometry import shape, Point
from datetime import datetime, timezone, timedelta

TEHRAN_TZ = timezone(timedelta(hours=3, minutes=30))

def get_fars_polygon(geojson_path="fars.json"):
    with open(geojson_path, "r", encoding="utf-8") as f:
        geo = json.load(f)
    if "features" in geo:
        return shape(geo["features"][0]["geometry"])
    return shape(geo["geometry"])

def process_cams_to_points():
    nc_files = glob.glob("data/*.nc")
    if not nc_files:
        print("[ERROR] هیچ فایل netCDF در فولدر data یافت نشد.")
        return

    latest_nc = max(nc_files, key=os.path.getctime)
    print(f"[CAMS] پردازش فایل: {latest_nc}")

    ds = xr.open_dataset(latest_nc)
    fars_poly = get_fars_polygon("fars.json")

    # نام متغیرها در CAMS
    pm25_var = "pm2p5" if "pm2p5" in ds else ("particulate_matter_2.5um" if "particulate_matter_2.5um" in ds else None)
    pm10_var = "pm10" if "pm10" in ds else ("particulate_matter_10um" if "particulate_matter_10um" in ds else None)

    lats = ds["latitude"].values
    lons = ds["longitude"].values

    # شناسایی نقاط شبکه CAMS که درون مرز استان فارس قرار دارند
    grid_points = []
    for lat in lats:
        for lon in lons:
            pt = Point(lon, lat)
            if fars_poly.contains(pt):
                grid_points.append({"lat": float(lat), "lon": float(lon)})

    print(f"[CAMS] تعداد {len(grid_points)} نقطه درون مرز استان شناسایی شد.")

    # تبدیل زمان‌ها به افق‌های روزانه به وقت ایران
    times = ds["valid_time"].values if "valid_time" in ds else ds["time"].values
    
    # گروه‌بندی شاخص‌های زمانی بر اساس روز (تاریخ شمسی/میلادی به وقت تهران)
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
        "resolution_deg": 0.4,
        "days": []
    }

    # محاسبه میانگین روزانه برای هر نقطه مجزا
    for day_str, time_idxs in day_indices.items():
        points_data = []

        for pt in grid_points:
            lat_val = pt["lat"]
            lon_val = pt["lon"]

            # استخراج برش زمانی برای این مختصات
            p_slice = ds.sel(latitude=lat_val, longitude=lon_val)

            # استخراج مقادیر PM2.5 (تبدیل kg/m3 به ug/m3 در صورت نیاز)
            pm25_vals = p_slice[pm25_var].isel(valid_time=time_idxs).values if "valid_time" in p_slice else p_slice[pm25_var].isel(time=time_idxs).values
            if np.nanmean(pm25_vals) < 0.001:  # اگر واحد kg/m^3 بود ضرب در 10^9
                pm25_vals = pm25_vals * 1e9
            mean_pm25 = float(np.nanmean(pm25_vals))

            # استخراج مقادیر PM10
            pm10_vals = p_slice[pm10_var].isel(valid_time=time_idxs).values if "valid_time" in p_slice else p_slice[pm10_var].isel(time=time_idxs).values
            if np.nanmean(pm10_vals) < 0.001:
                pm10_vals = pm10_vals * 1e9
            mean_pm10 = float(np.nanmean(pm10_vals))

            points_data.append({
                "lat": round(lat_val, 2),
                "lon": round(lon_val, 2),
                "pm25": round(mean_pm25, 1),
                "pm10": round(mean_pm10, 1)
            })

        output["days"].append({
            "date": day_str,
            "points_count": len(points_data),
            "points": points_data
        })

    os.makedirs("data", exist_ok=True)
    out_file = "data/air_quality_forecast.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[CAMS] ذخیره‌سازی داده‌های نقطه‌ای با موفقیت انجام شد: {out_file}")

if __name__ == "__main__":
    process_cams_to_points()
