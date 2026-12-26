"""GDMC 入門範例（gdpc）

使用前：
1. 用安裝了 GDMC-HTTP mod 的 Minecraft 1.21.11 開一個單人世界
2. 在遊戲裡設定建築範圍，例如：/buildarea set ~ ~ ~ ~32 ~32 ~32
3. 執行：venv\\Scripts\\python.exe main.py
"""

from gdpc import Editor, Block
from gdpc import geometry as geo

# buffering=True：先把方塊存起來再一次送出，速度快很多
editor = Editor(buffering=True)

# 1. 確認有連上 GDMC-HTTP
editor.checkConnection()
print("Minecraft 版本：", editor.getMinecraftVersion())

# 2. 執行遊戲指令
editor.runCommand("say Hello from gdpc!")

# 3. 讀取建築範圍
buildArea = editor.getBuildArea()
print("建築範圍：", buildArea.begin, "到", buildArea.last)

# 4. 載入地形資料，找出建築範圍中心點的地面高度
worldSlice = editor.loadWorldSlice(buildArea.toRect())
heightmap = worldSlice.heightmaps["MOTION_BLOCKING_NO_LEAVES"]
cx, cz = buildArea.toRect().middle
# heightmap 用的是相對於建築範圍起點的座標
groundY = heightmap[cx - buildArea.begin.x, cz - buildArea.begin.z]
print("中心點：", (cx, groundY, cz))

# 5. 放一個方塊
editor.placeBlock((cx, groundY, cz), Block("diamond_block"))

# 6. 蓋一個 7x5x7 的空心石磚小屋，放在鑽石方塊旁邊
x0, z0 = cx + 2, cz + 2
geo.placeCuboidHollow(
    editor,
    (x0, groundY, z0),          # 一角
    (x0 + 6, groundY + 4, z0 + 6),  # 對角
    Block("stone_bricks"),
)
# 在牆上開一扇門
geo.placeCuboid(editor, (x0 + 3, groundY + 1, z0), (x0 + 3, groundY + 2, z0), Block("air"))

# 把還沒送出的方塊全部送出
editor.flushBuffer()
print("完成！")
