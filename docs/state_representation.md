# 第 4 步：状态表示与地图栅格化（ba_state）

> 公开版本说明：本文中的地图数量、数据规模、指标和运行状态是历史本地实验记录。原始回放、游戏资源、提取后的地图、训练数据及 `out/` 生成产物不随仓库分发，需自行准备或生成；相对路径均以项目根目录为基准。`path/to/broken_arrow` 为游戏安装目录占位符，运行前请替换。

胜率预测和移动模仿学习共用这一套状态表示。代码在 `ba_state/`，只读 `ba_replay` 的输出表，不改它。

标记：**[已验证]** 用数据核对过；**[推断]** 合理但没有直接证据；**[假设]** 人为设定的参数，可调。

## 1. 用法

```
# 0) 一次性：从游戏文件提取地图（需要 pip install UnityPy；公开仓库不含已提取地图，首次运行需自行提取）
python -m ba_state.mapbake "path/to/broken_arrow" -o maps

# 1) 生成快照（输入 out\all，输出 out\state）
python -m ba_state.featurize out/all -o out/state --game-dir "path/to/broken_arrow"
#    可选：--dt 5（快照间隔秒） --cell 75（栅格米数） --vision-radius 2000 --fights 10008000,10008026 --skip-existing

# 2) 训练时按需栅格化
from ba_state.raster import Replay
r = Replay("out/state/10008000.npz", "out/state/maps")
x = r.grid(t, side=0, fog=True)       # [25, Gz, Gx]
e = r.entities(t, side=0, fog=True)   # [N, 38]
```

依赖：numpy、pandas；只有提取地图那一步需要 UnityPy。第一次运行会把大表按局拆成 `out/state/_tables/<表>/<局>.pkl`，之后每局单独读，内存小，可以断点续跑。

## 2. 地图数据从哪来

只读游戏安装目录里的资源文件，没有碰 exe、dll 或反作弊。

| 来源 | 文件 | 内容 | 状态 |
| --- | --- | --- | --- |
| 地图烘焙纹理 | `BrokenArrow_Data/StreamingAssets/aa/PC/mapsettings_assets_mapsettings<图>_*.bundle` 里的 `<图>_bake` 纹理 | 每 3 m 一个像素：表面高度（含建筑屋顶）、地形类型、表面类别 | 20 张图有；Coal Mountain、Daugavpils、Kadaga 没有（大概在 DLC 包里） |
| 导航网格 | `BrokenArrow_Data/StreamingAssets/Navigation/<图>.ng` | 每 30 m 一个格：地面高度、8 邻接可通行边、每条边的地形标志 | 22 张图都有，用来兜底和算可通行性 |
| 地图设置 | 同一个 bundle 里的 MapSettings | MapSize（9000×9000、9000×6000、12000×6000）、小地图图片 | |

编码细节：

- 坐标系 **[已验证]**：x、z 单位是米，原点在地图角上，范围 0..MapSize；y 是高度。栅格下标 `[iz, ix] = [z // cell, x // cell]`。
- 烘焙纹理 R 通道：`高度(米) = (R − 0.1) × 1000` **[已验证]**。和导航网格高度逐格完全一致；在全部 30 局里，97% 的地面单位位置高度和这个高度相差不到 3 m（非正方形地图也一样）。
- G 通道 `round(G×30)` 是地形 id **[id 已验证，名称是推断]**：1 开阔地、2 森林、3 建筑、4 硬地面/机场、6 道路、8 其他。
- A 通道 `round(A×256)` 是表面类别 **[推断]**：0 是建筑或构筑物（这里表面比地面高约 8 m，说明高度含屋顶），4 是森林。
- 森林**不在**高度图里（森林像素的表面高度就是地面高度），所以视线模型给森林额外加了一层遮挡。
- 导航网格 `.ng` 是 protobuf **[已验证]**：节点字段 6 是地面高度；边的标志位 8 是道路、16 是森林（看图得出的推断），没有任何边的格子不可通行。
- 没有水的图层。一开始假设"高度 ≤ 100 m 就是水"，但 34% 的地面单位站在这种格子上（Coal Mountain 是 92%），100 m 其实是每张图的基准地面，所以把这个通道删了。

## 3. 地图通道（静态，每张图算一次）

默认 75 m 一格：9 km 的图是 120×120，12 km×6 km 的是 80×160。存在 `out/state/maps/<图>_c75.npz`。

| 通道 | 含义 |
| --- | --- |
| ground_m | 格内平均地面高度 |
| relief_m | 格内表面高度的最大值减最小值（建筑、悬崖） |
| slope | 地面坡度 |
| prominence_m | 比周围 1 km 平均高出多少（制高点） |
| open/forest/building/road/hard/other_frac | 各地形所占比例 |
| blocked_frac | 不可通行导航格的比例 |
| in_map | 是否在地图范围内 |
| openness | 从这个格子能看到 2 km 圆内多大比例（用下面的视线模型算） |

## 4. 视野近似（回放里没有视野数据）

- 视线模型 **[假设]**：在 75 m 栅格上，观察者眼高为地面 +3 m，目标高为地面 +2 m；连线必须高于途经每个格子的遮挡高度，遮挡高度 = 格内平均表面高度（含建筑）+ 15 m × 森林比例。观察者和目标所在的格子本身不算遮挡。半径 2 km。每个格子的视野结果会缓存。
- 空中单位：离地高度 > 20 m 就算空中 **[推断]**，看到半径内所有格子，不受遮挡。
- 每一方的视野 = 己方所有未上车单位的视野取并集。每个快照都存了双方的视野位图。
- **验证**：全部 30 局共约 25 万次开火里，80.5% 的目标在开火方的近似视野内；随机取一个格子在视野内的概率只有 46.9%。所以这个模型有信息量，但还漏了约 20%（远程炮、导弹、光学更好的侦察单位，以及固定半径本身的问题）。等有了单位名称表和光学参数，可以按单位类型改半径。
- 战争迷雾模式（`fog=True`）：敌方单位只有在己方视野内，或者过去 30 秒内开过火，才会出现；敌方的油量、弹药、目的地设为 NaN。

## 5. 实体特征（每个快照、每个存活单位一行，38 列）

`team, player_slot, unit_type_id, cost, x, z, y, agl（离地高度）, is_air, heading_sin/cos, speed, moving, hp, hp0, hp_frac, fuel, supply, ammo_frac, crit_optics/mobility/targeting/loading, embarked, age_s, since_fired_s, since_hit_s, shots_30s, targeted_30s, has_target, dest_dx/dz（离当前路径终点的距离）, path_age_s, terrain, in_forest, in_building, on_road, seen_by_enemy`

- 存活区间 = 第一次出现位置（或出生时间）到移除（或阵亡）时间。
- 位置只在单位移动时更新，所以用前向填充；上车的单位用载具的位置 **[推断：上下车事件本身是推断]**。
- 所有特征只用快照时刻 t 及以前的数据（按时间对齐的 as-of 连接），没有未来信息。
- `speed > 150 m/s` 当成瞬移或解码错误，记为 NaN。
- `ammo_frac` = 各武器当前弹药之和 ÷ 各武器出现过的最大弹药数之和（只有部分单位有 loadout 记录）。
- `unit_type_id` 应该做 embedding。还没有名称表，所以 cost、hp0、is_air 是主要的类型线索。

## 6. 全局特征（每个快照 35 维）

`t_s`，以及双方各一组：`n_alive, cost_alive, hp_cost_alive, n_air, cost_deployed, cost_lost, n_lost, shots_30s, seen_frac, vision_frac, elo_mean, eco_f1..f6`。

- 经济表的玩家 id 是原始数字，参与者表里的是哈希。两者的对应关系靠"部署命令之后 15 秒内、100 m 内出现的同类型单位"来匹配，30 局里 27 局匹配上了全部 10 名玩家（另外 3 局是 8–9 名）**[推断]**。
- 顺带核对出：`eco_f2` 每个快照都和本方 `cost_lost` 一致，所以 f2 是本方损失总价值 **[已验证]**；f1 和对方的 `cost_lost` 很接近，推断是本方摧毁的总价值。f3–f6 的含义还不知道（f5 像是可用的补给点数）。

## 7. 时间采样与输出文件

- 从开战（t=0）到结束，每 `dt=5 s` 一个快照，45 分钟的局是 541 个。部署阶段（t<0）不出快照，但部署命令照样记在 actions 里。
- `out/state/<fight_id>.npz`：`times[T]`、`entity[T,N,38]`（不足 N 的用 NaN 补）、`entity_net_id[T,N]`（补 −1）、`glob[T,35]`、`vision`（[T,2,Gz,Gx] 按位压缩）、`label_winner`（0 Alpha / 1 Bravo / −1 平局）、`label_victory_level`、`label_points`、`map_name`。每局 0.4–7 MB。
- `out/state/actions.csv`（模仿学习的标签）：`kind=move` 是同一时刻、同一玩家、同一批单位的路径命令（一行 = 一次编队移动），带目标点和散布；`kind=deploy` 是部署（类型、位置）。`snap_idx` 是动作之前最近的那个快照。30 局共约 32 万条移动、1.3 万条部署。注意：其中一部分路径可能是游戏自动寻路（重新规划路线），不是玩家下的命令 **[待确认]**。
- `out/state/index.csv`：每局一行，含地图、T、N、胜方、动作数等。

## 8. 两个模型怎么用

- **胜率预测**：输入 = 静态地图通道 + 动态栅格（`grid(t, side, fog=False)`），加上实体集合（Transformer 或 DeepSets）和全局特征。标签 = 胜方。用 `side` 让模型轮流坐在双方的位置上，标签随之翻转，这样一个模型能服务两边，数据量也翻倍。
- **合理性检查**：只用一个启发式（存活兵力价值差 + 损失价值差）判断胜方，在比赛进行到 25%、50%、75%、90% 时的准确率分别是 79%、79%、93%、90%（29 局，平局除外）。说明这些特征里有信号，也给模型定了一个最低要达到的基线。
- **模仿学习**：用 `fog=True` 的输入（和人类玩家看到的信息一致），标签取 actions.csv 里该玩家在 (t, t+dt] 内的命令，目标点可以离散到 75 m 栅格上。

## 9. 已知限制和下一步

1. 占领区（objective zones）的位置和归属还没找到：回放的实体流里没有，MapSettings 里也没有。它们很可能在地图场景文件或 DLC 包里，或者在 `0x00 51` 这类全局消息里。胜率模型很需要这个，建议作为解析线程的下一个目标。
2. Coal Mountain、Daugavpils、Kadaga 只有 30 m 的导航网格（没有建筑高度和精细地形），视线模型在这几张图上更粗糙。
3. 视野半径和森林遮挡是固定参数；接入单位名称表或光学参数后应该按单位类型设置。
4. 地图文件来自游戏安装目录，`maps/*.npz` 已加进 .gitignore，不要上传到公开仓库。
