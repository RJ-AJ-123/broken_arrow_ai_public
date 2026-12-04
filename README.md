# Broken Arrow AI

面向 Broken Arrow 的回放驱动 AI 研究项目，包含回放解析、状态表示与地图栅格化、数据审计和离线胜率预测基线。当前成果用于离线研究，尚未实现完整对弈 AI。

## 公开仓库包含什么

仓库提供研究代码、配置、测试和文档。**原始回放、游戏资源、提取后的地图（`maps/*.npz`）、训练数据及生成产物（`data/`、`out/` 下的导出表、状态快照、审计报告和模型）不随仓库分发。** 文档中的局数、地图数量、指标和文件大小是历史本地实验记录，不代表克隆后已有这些文件，也不保证在不同游戏版本或数据集上复现相同结果。

请自行准备可使用的回放和本地游戏安装文件。`maps/index.json` 即使存在，也只是索引，不能替代地图数据；首次运行地图相关流程需要自行提取。所有命令从项目根目录执行，`path/to/replays` 和 `path/to/broken_arrow` 是占位路径，请替换为自己的路径；路径含空格时保留引号。

## 环境与依赖

需要 Python 3.10+。回放导出 CSV 只使用标准库；Parquet 导出需要 pandas 和 pyarrow；状态表示、胜率基线需要 numpy 和 pandas；地图烘焙纹理提取另需 UnityPy。按需安装：

```powershell
python -m pip install -r requirements.txt
python -m pip install pyarrow   # 可选：Parquet 导出
python -m pip install UnityPy   # 可选：地图提取
```

建议先用 `python -m venv .venv` 创建虚拟环境。PowerShell 激活命令为 `.\.venv\Scripts\Activate.ps1`，Linux/macOS 为 `source .venv/bin/activate`。全部可选依赖也可通过 `python -m pip install -r requirements-optional.txt` 安装。所有命令从仓库根目录运行；非 Windows 系统请显式指定回放路径。

## 快速验证（无需真实数据）

```powershell
python -m unittest discover -s tests -p "test*.py" -v
python -m ba_wp.synth -o out/wp/synth_tables
python -m ba_wp.train --config configs/wp/synthetic.json
```

该流程仅使用 CPU 和合成数据，输出到 `out/wp/wp_synthetic_smoke/`，可独立于游戏和私有仓库运行。合成指标仅用于检查管线。真实训练使用 `python -m ba_wp.train --config configs/wp/main.json`，需要先生成 `out/all`。

## 项目目录

```text
ba_replay/                 回放解析与表格导出
ba_state/                  地图提取、导航网格与状态特征
ba_wp/                     审计、合成数据、离线训练与评估
configs/wp/                真实数据与合成数据配置
tests/                     合成样本单元测试与端到端测试
docs/                      技术文档及历史研究结果
maps/index.json            历史地图元数据索引，不含地图数组
requirements.txt           核心依赖
requirements-optional.txt  Parquet 和地图提取依赖
LICENSE                    Apache License 2.0 全文
data/                      用户自行准备的数据（Git 忽略）
out/                       本地生成产物（Git 忽略）
```

## 回放导出（Windows 示例）

```
cd broken_arrow_ai_public
python -m ba_replay.cli                 # 读取游戏下载目录里的全部回放，输出到 .\out
python -m ba_replay.cli "path/to/replays" -o out --format parquet   # Parquet 需要 pandas + pyarrow
python -m ba_replay.cli --no-anonymize  # 保留真实玩家 id 和昵称（默认会换成加盐哈希）
```

未传入回放路径时，默认读取当前用户的游戏下载目录（需已有回放）：`%USERPROFILE%\AppData\LocalLow\SteelBalalaikaStudio\BrokenArrow\Downloads\Replays\`

## 输出表

| 表 | 一行代表 | 主要列 |
| --- | --- | --- |
| matches | 一局 | 地图、日期、时长、胜方（Alpha/Bravo/Draw）、双方积分、ELO 区间、单位数、阵亡数 |
| participants | 一名玩家 | 阵营、国家、是否获胜、两个专精 id、赛前/赛后分、击毁、损失、伤害、补给等全部数值统计 |
| units | 一个单位 | net_id、所属玩家、单位类型 id、改装选项、造价、出生/阵亡时间（相对开战秒数）、伤害、击杀 |
| deaths | 一次击杀 | 时间、凶手/受害者的 net_id、单位类型、玩家、阵营 |

时间列 `*_s` 都是相对 `FightStatistic.StartTime`（开战时刻）的秒数。

## 已知限制 / 推断

- `WinnerTeam` 0=Alpha，1=Bravo；101 出现在双方积分相同的一局，推断为平局。
- `Country` 1=Russia、2=USA，依据 players.json 对照推断。
- `source=transferred` 是从队友那里转来的单位，和原主人的 `own` 记录是同一个 net_id 的重复。
- 单位类型 id、专精 id、改装 id 还没有对应的名称表。
- `stream/session.bin` 的已解码内容见下文各阶段记录；`checkpoints/*.bin`（每 60 秒的世界快照）尚未解析。

## 第 2 步：解码 session.bin（`--stream`）

```
python -m ba_replay.cli --stream
```

额外输出 5 张表（时间 `t_s` 同样是相对开战的秒数）：

| 表 | 内容 | 可信度 |
| --- | --- | --- |
| positions | 单位位置 x, y(高度), z，单位移动时才有更新，静止时需前向填充 | 高 |
| paths | 移动路径（航点列表）。同一时刻多个单位共享同一路径 = 一次编队移动命令，可用于研究移动行为；不能直接视为已验证的玩家命令标签 | 高 |
| headings | 朝向角（度） | 中 |
| targets | 一个目标/目的地点，含义待确认 | 中 |
| removals | 单位被移除（阵亡），与 DeathTime 误差 < 1 s | 高 |

格式说明和组件编号见 `ba_replay/stream.py` 顶部注释。全部只靠分析回放数据得出，没有反编译游戏程序。

以下为第 2 步时的记录，后续修正及新增字段见第 3、4 步：
- 流时间比开战早约 60 s（部署阶段），每个回放用阵亡时间自动校准。
- 约 3% 的 0xD1 消息字节属于尚未理解的组件，解析器会跳过并重新同步，可能有零星错误点（速度 p99 很高，部分是飞机，部分可能是错点）。
- 血量、弹药、视野、攻击命令所在的组件（33/34/36/37/39/40/100…）还没解出。
- 0xD6 消息是玩家摄像机位置（每个玩家在看哪里），还没导出。

## 第 3 步：血量、弹药、开火、受损、上下车、经济（同样用 `--stream`）

| 表 | 来源消息 | 内容 | 可信度 |
| --- | --- | --- | --- |
| unit_props | 0xDD 属性更新 | 长表 `prop, value`：`hp`（血量）、`fuel`（推断为燃料）、`supply`（后勤车补给量）、`air_resource`（飞机专有，含义未定）、`prop2`（未知） | hp 高，其余中/低 |
| shots | RPC 0x64 | 每次开火：射手、目标、武器 id、射击计数、**剩余弹药**；`f1`/`f2` 含义未定 | 高（目标全部是敌方单位，弹药逐发递减） |
| criticals | RPC 0x18 | 子系统损伤 JSON：optics / mobility / targeting / loading | 高（游戏自己的字段名） |
| transport | RPC 0x33 / 0x32 | 上车（带载具 net_id）/ 下车 | 中（推断） |
| economy | 0x78 | 每 5 秒每名玩家一条，`f1..f6` 含义未定（像补给/收入） | 字段含义未知 |

依据：
- `hp` 的初始值是 10、14、20、35 等，和单位类型对应，只减不增；阵亡单位的扣血总量约有一半和官方 TotalDamageReceived 完全一致，其余是过量伤害被计入统计。
- `fuel` 的下降有 60% 发生在单位移动的 ±1.5 秒内，和开火无关。
- `shots` 里 90.7% 带目标，目标全部是敌方单位；同一武器的剩余弹药 88% 的时候逐发递减，其余是补给后回满。

### 视野

没有找到显式的视野或侦测字段。试过 3 个候选（0xD4 消息、RPC 0x32/0x33、组件 16/25/39），都和"被敌方攻击之前一定先被发现"这个约束对不上。回放由服务器以全知视角录制，各方视野很可能需要自己算：用位置、地形视线、单位光学参数（以及 `criticals.optics` 受损）去近似。

## 第 4 步：解析器修正 + 部署命令、攻击目标、弹药库存

- 修正：0xD1 里的组件类型是 **1 字节**，不是 varint；实体组件数上限放宽到 64。未解析字节从约 3% 降到约 0.2%。
- 新表（`--stream`）：

| 表 | 来源 | 内容 | 可信度 |
| --- | --- | --- | --- |
| deploys | 0xD2 生成消息里的 `GhostRoot` | **部署命令**：玩家、单位类型、改装、位置。同类型单位约 3 秒后在该点生成（161 个里有 154 个对上） | 高 |
| target_assign | 组件 100 | 单位当前攻击目标的设定（set）/清除（clear）。14.1 万次设定，目标 100% 为敌方 | 高 |
| ammo | 实体 0 的组件 181 / 182 | 每个武器的弹药库存变化（补给时逐步回升），以及初始装载 | 高 |

- 视野：仍然没有。回放是观战者（全知）视角录的，服务器不需要也没有记录每一方能看到什么。需要的话可以用位置 + 地形视线 + 光学参数近似。

## 地图提取与状态表示

首次使用地图相关流程时，从自己的游戏安装目录提取地图，然后从回放导出表生成状态快照：

```powershell
python -m ba_replay.cli "path/to/replays" -o out/all --stream
python -m ba_state.mapbake "path/to/broken_arrow" -o maps
python -m ba_state.featurize out/all -o out/state --game-dir "path/to/broken_arrow"
```

地图提取会生成 `maps/*.npz` 和 `maps/index.json`；可提取内容取决于本地游戏版本与已安装资源，不保证固定数量。生成文件仅保存在本地，不随公开仓库提供。

详细特征、地图来源及近似视野模型见 [状态表示文档](docs/state_representation.md)。数据审计、测试和离线胜率基线运行方法见 [阶段 0/1 文档](docs/wp_phase01.md)。移动路径是寻路/执行状态，不能直接视为玩家命令；阶段 0/1 文档记录了后续审计证据。

## 批量结果（历史本地实验）

历史本地实验中，`out/all/` 是 30 局（去重后）合并的结果，共 248 MB CSV。主要规模：343 万个位置点、28.7 万发开火、14.1 万次攻击目标设定、1.2 万条部署命令、39.4 万条移动路径。

这些导出文件未包含在公开仓库中，需要用自己的回放重新生成。

## 数据隐私与接口范围

公开源码仅处理用户提供的本地回放和游戏资源，不包含回放下载器、私有采集接口或内部服务依赖。原始回放、训练数据、地图数组和模型产物不随仓库分发。发布数据前请检查实际待提交文件。

默认哈希替换适用于 JSON 导出的玩家 ID 和昵称，**不代表全部数据已匿名化**：`--stream` 的 `economy`、`deploys` 表仍保留原始玩家 ID，比赛 ID、时间等元数据也可能用于关联。默认 `--salt` 是公开固定值；对外共享前需要审查和清理标识符，使用自己的盐值。`--no-anonymize` 会保留真实玩家身份。

## 许可证

项目代码采用 Apache License 2.0，详见 [LICENSE](LICENSE)。该许可证不授予游戏资源或第三方回放数据的使用或再分发权利。
