"""把 NBT 結構檔放進 Minecraft 世界（用 GDMC-HTTP 的 POST /structure）

使用前：
1. Minecraft 1.21.11 + GDMC-HTTP 開著單人世界
2. 遊戲裡設定建築範圍，例如：/buildarea set ~ ~ ~ ~32 ~32 ~32
3. 執行：
   venv\\Scripts\\python.exe place_nbt.py                 （放 b.nbt，不旋轉）
   venv\\Scripts\\python.exe place_nbt.py b.nbt 1         （順時針轉 90°）
   rotate：0=不轉, 1=順時針 90°, 2=180°, 3=逆時針 90°
"""

import sys
import requests

HOST = "http://localhost:9000"

nbtPath = sys.argv[1] if len(sys.argv) > 1 else "b.nbt"
rotate = int(sys.argv[2]) if len(sys.argv) > 2 else 0

# 1. 讀建築範圍
area = requests.get(f"{HOST}/buildarea").json()
cx = (area["xFrom"] + area["xTo"]) // 2
cz = (area["zFrom"] + area["zTo"]) // 2

# 2. 查中心點的地面高度（忽略樹葉、花草、樹幹）
heights = requests.get(
    f"{HOST}/heightmap",
    params={"type": "MOTION_BLOCKING_NO_PLANTS", "x": cx, "z": cz, "dx": 1, "dz": 1},
).json()
groundY = heights[0][0]  # 地面上方第一格空氣的高度
print("放置位置：", (cx, groundY, cz))

# 3. 送出 NBT 檔
with open(nbtPath, "rb") as f:
    nbtData = f.read()

resp = requests.post(
    f"{HOST}/structure",
    params={"x": cx, "y": groundY, "z": cz, "rotate": rotate, "entities": "true"},
    data=nbtData,
    headers={"Content-Encoding": "gzip"},  # 結構方塊存出來的檔案都是 gzip 壓縮
)
print("回應：", resp.status_code, resp.text)
if resp.ok and resp.json().get("status") == 1:
    print("完成！")
else:
    print("放置失敗，請檢查上面的回應訊息")
