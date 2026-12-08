import json
import psutil
from common import system_info, save_json

info = system_info()
info["cpu_load_percent_before"] = psutil.cpu_percent(interval=2.0)
save_json("system_info.json", info)
print(json.dumps(info, indent=2, ensure_ascii=False))

if info["battery_plugged_in"] is False:
    print("\n!!! Laptop is on battery: plug in the charger and select the 'Best performance' power mode.")
if info["cpu_load_percent_before"] > 15:
    print("\n!!! CPU is already busy (>15%): close the browser, IDE extensions, messengers, etc.")