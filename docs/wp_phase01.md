# 阶段 0/1：数据审计与离线胜率基线（ba_wp）

> 公开版本说明：本文中的地图数量、数据规模、指标和运行状态是历史本地实验记录。原始回放、游戏资源、提取后的地图、训练数据及 `out/` 生成产物不随仓库分发，需自行准备或生成；相对路径均以项目根目录为基准。`path/to/broken_arrow` 为游戏安装目录占位符，运行前请替换。

日期：2026-12-04　代码：`ba_wp/`（新模块，未改动 `ba_replay/`、`ba_state/`）
状态标记：**已实现** = 代码存在；**已运行** = 在真实数据上跑过；**已验证** = 测试通过或结果与独立来源核对一致；**未运行/阻塞** = 没有做。

---

## 1. 历史开发环境（当时的检查结果）

| 项 | 实际情况 |
| --- | --- |
| 版本控制 | 文件夹不是 git 仓库，没有 AGENTS.md / CLAUDE.md，原本没有任何测试 |
| 依赖 | `ba_replay` 只用标准库；`ba_state` 用 numpy + pandas；**没有** scikit-learn / pytest / pyarrow。ba_wp 只用 numpy + pandas，测试用 unittest |
| 解析器 | `ba_replay`（model.py / stream.py / cli.py），没有版本号，用源码 sha256 代替（见 `out/wp/audit/audit_summary.json` → `parser_sources_sha256`） |
| 状态表示 | `ba_state`（另一线程刚完成）：每 5 秒快照，实体表含全知字段和基于 2 km 视线假设的 `seen_by_enemy`。**本阶段没有使用它**，因为它的实体/全局特征混有敌方信息，需要按白名单过滤后才能进主实验 |
| 并发 | 解析线程和状态线程同时在这个文件夹工作；`data/replays` 在审计期间从 44 个增加到 52 个。所有结果都记录了输入文件 sha256，换数据后要重跑 |

### 历史数字核对（已验证）

项目文档中的"13 局 / 7,917 单位 / 138 万位置点 / 16.6 万路径 / 11.2 万开火 / 4,277 阵亡"与 `out/elo1900/` 逐行计数**完全一致**（7,917 / 1,379,471 / 166,160 / 112,160 / 4,277）。注意 7,917 是 `units` 表行数，其中含 `transferred` 重复行，不是独立单位数。

当前主数据是 `out/all/`：30 局，18,872 单位行（18,705 个独立单位，167 行转移重复），3,430,934 位置点，393,965 路径，286,655 开火，10,276 阵亡。`out/elo1900`（13 局）和 `out/`（2 局）都是 `out/all` 的子集，是**重复导出**，不能与 `out/all` 合并使用。

---

## 2. 阶段 0：数据审计

运行：`python3 -m ba_wp.audit --tables out/all --replays data/replays --exports out/all out/elo1900 out -o out/wp/audit`　退出码 0（已运行）

### 2.1 数据清单

| 产物 | 内容 |
| --- | --- |
| `replay_inventory.csv` | 52 个回放 zip：sha256、fight_id、地图、版本、胜方代码、时长、是否有 session.bin、是否已在 out/all |
| `table_inventory.csv` | 3 个导出目录 × 每张表的行数、对局数、列名、sha256 |
| `field_profile.csv` | 每列缺失率、唯一值数、范围（大表抽样前 30 万行，已标注 sampled） |
| `match_labels.csv` | 每局标签状态与一致性检查 |
| `time_alignment.csv` | 每局 stream 移除时间 vs replay_model 阵亡时间 |
| `path_audit.json` | 移动路径性质的证据 |
| `field_dictionary.csv` / `feature_whitelist.csv` | 字段字典与特征白名单（源：`ba_wp/fields.py`） |

关键事实：
- 回放：52 个文件，52 个不同 fight_id，**没有重复 sha256，没有重复 fight_id**，全部可读，全部含 `stream/session.bin`，游戏版本只有一个（build `01.12.2026 10:22:45`，client 1.3.0，format 1）。
- **23 个回放还没导出进 out/all**（解析线程负责）；out/all 里的 10007737 在 `data/replays` 中没有原文件（来自游戏下载目录，本线程无权访问该目录，未核对哈希）。
- out/all 内部：无重复 fight_id，无内容重复（地图+开战时间+时长）。
- 单位类型 id 388 种，没有名称表 → 不使用类型属性；模型里没有用到类型 id。

### 2.2 字段字典与关键约定

完整字典见 `field_dictionary.csv`（表、列、含义、来源消息、单位、信息权限、最早可用时间、是否推断）。要点：
- **时间**：所有 `t_s` / `*_s` 是相对 `FightStatistic.StartTime` 的秒数。stream 时间比开战早约 60 s，解析器用"移除时间 vs 阵亡时间"的中位数逐局校准。`spawn_s` / `death_s` / `deaths.t_s` 是**整数秒**。
- **坐标**：x、z 为水平坐标（米，推断），y 为高度。
- **玩家 id**：`participants` / `units` 中是加盐哈希；`economy.player_id` 与 `deploys.player_id` 是**原始 id**（未匿名），归为身份字段。
- **推断字段**：WinnerTeam=101 为平局、Country 1/2、hp/fuel/supply、上下车、`targets`、`economy f1..f6`（含义未知）。

### 2.3 标签核对

| 项 | 结果 |
| --- | --- |
| 标签状态 | 29 局有胜负（Alpha 17 / Bravo 12），1 局平局（10008085，代码 101，双方 5:5 分） |
| participants.won 与胜方一致 | 30/30 一致 |
| 比分与胜方矛盾 | 2 局：10008105（Bravo 胜，比分 2:1 Alpha 领先）、10008300（Alpha 胜，比分 0:3）。说明 `TeamMatchPoints` 的含义不是简单"终局比分"，**比分字段未被理解，不作为标签或特征** |
| 结束原因 | 12 局打满 2700 s（reason 2），18 局提前结束（reason 3）。"中断"无法和正常提前结束区分 |
| 逃兵 | 4 局有 deserter=True，保留并在 `match_labels.csv` 标记，未单独处理 |
| 平局处理 | 主实验**排除**平局（只有 1 局，无法学习），在 `fights.csv` 中记为 `draw` |

### 2.4 时间对齐

stream 移除时间与 replay_model 阵亡时间：每局中位绝对误差约 0.2 s，最差一局 p90 = 0.6 s，100% 在 1 s 内。**注意这是循环论证的一部分**：偏移量本身就是用这些阵亡时间校准的，所以只证明了"校准后内部一致"，不能证明绝对时间正确。整数秒的 death_s 自带 ±0.5 s 量化误差。

### 2.5 信息权限：TrueState / Observation / BeliefState

- **TrueState**（`ba_wp/data.py: TrueState`）：一局的全部表，服务器全知。
- **Observation**（`ba_wp/observation.py: observe(ts, team)`）：只复制白名单列：公开赛前信息（地图、阵营）、己方单位（net_id、造价、出生时间）、己方单位的阵亡/移除、己方单位血量、己方开火。**不含任何敌方行**。己方击杀单独放在 `kills_assumed` 字段，标记为实验假设。
- **BeliefState**（`belief_features(obs, times)`）：每个 t 只读取 time ≤ t 的观测行；含信息年龄特征（距上次己方损失/开火的秒数，事件发生前为缺失）。本阶段**不对敌方状态做任何估计**。
- 视角：以队伍为单位（同队 5 人共享己方单位信息）。同队玩家特征相同，所以每局 2 个视角；个人经济未使用（字段含义未知）。

权限类别和完整白名单见 `ba_wp/fields.py`。默认排除：敌方位置/血量/开火、开火目标 id 和攻击目标 id（会暴露敌方单位）、经济、`elo_low/elo_high`（混有敌方分数）、全部赛后统计、比分、时长、玩家 id/文件名/回放编号。代码层面有两道检查：`features_for()` 拒绝权限不够的特征组，`check_feature_names()` 拒绝禁止列和白名单外的列。

**视野**：回放没有视野字段。`ba_state` 的 `seen_by_enemy` 是 2 km 视线近似（假设值），本阶段**没有使用**；如果以后使用，只能作为显式标注的实验配置。

### 2.6 因果性规则（已实现并有测试）

- 每个特征只用 time ≤ t 的行；出生在 t 时刻的单位在 t 可见，阵亡在 t 时刻的单位在 t 不再存活。
- 血量前向填充只在同一单位内部，单位死亡/移除后不再计入；没有记录前为缺失，不反向填充。
- 退款移除结束单位生命，但不算损失；同一阵亡事件重复出现只算一次（测试曾发现击杀重复计数的真实 bug，已修复）。
- 快照时间：t = 60, 120, … 且 t < duration_s。duration_s 只决定"哪些时刻存在快照"（真实对局中对局结束后就没有快照），**不作为特征**。这意味着后期快照只来自长对局，按时间段的指标会受这种选择影响。

### 2.7 移动路径审计（结论：不是命令标签）

全部 30 局 393,965 条路径记录（另在 4 局上与位置对齐）：

| 证据 | 数值 |
| --- | --- |
| 同一单位相邻两次路径更新的间隔 | 中位数 **10.0 s**；36% 落在 9.5–10.5 s；26.5% ≤ 1 s |
| 航点间距 | 中位 20.4 m（p10 18.3 m）→ 像导航网格/寻路输出 |
| 相邻更新目的地不变（<1 m） | 15.6% |
| 同一路径在同一时刻被多个单位共享 | 1.4%（ba_state 把"同时刻同路径"当作编队命令，这类情况很少） |
| 同一航点列表被别的单位用过 | 24.6%，跨越时间中位 750 s（同一路线被反复使用，不是同一次命令） |
| 路径起点与该单位最新位置的距离 | 中位 14.5 m，p90 260 m，p99 2.2 km |
| 路径之后下一次位置更新的延迟 | 中位 0.6 s，p90 1.0 s |

解释：路径是服务器的**寻路/执行状态**，在单位移动时约每 10 秒按滚动方式重发，大多数更新的起点落在上一条路径上。玩家命令最多只能从"目的地变化"和"同时刻多个单位同目的地"去推测，但没有真实命令日志可以核对，所以**不把路径称为命令标签，也没有实现行为克隆**。`ba_state/actions.csv` 中的 `move` 行同样应视为推断。

---

## 3. 阶段 1：离线胜率基线

运行：`python3 -m ba_wp.train --config configs/wp/main.json`　退出码 0，含读表共 11.7 s（已运行）

### 3.1 设置

- 数据：out/all 30 局 → 29 局有胜负（平局 1 局排除）→ 29 个分组（无重复）→ 每局 2 个视角 × 每 60 s 一个快照 = **1,738 个快照**（每局 18–88 个，中位 60）。
- 切分：先按对局分组（回放 sha256、fight_id、内容指纹任一相同即同组），再按胜方分层，**k = min(5, 少数类局数) = 5 折**，种子 20261204，清单 sha256 `a380247f…`（`split_manifest.json`）。每折 5–6 局，每折 Alpha 胜 3–4 局。
- 加权：每局总权重 1，平均分到它的所有视角和快照，训练和评估都一样，长对局不会占更大权重。
- 预处理（只在训练折拟合）：中位数填补 + 缺失指示 + 标准化；地图词表（出现 ≥2 次才入表，其余 → UNK）。
- 模型（超参数在配置中预先固定，**没有调参**）：常数（训练折加权胜率）、L2 逻辑回归（λ=10）、梯度提升树（numpy 实现，深度 2，100 棵，学习率 0.05，16 个分位数分箱）。
- 常数基线：因为每局两个视角一胜一负，训练折胜率恒为 0.5，常数基线就是 0.5（log loss = ln2 = 0.693）。
- 校准：没有做。

### 3.2 结果（按对局等权，5 折交叉验证的折外预测，探索性）

主实验（受限观测：时间、地图、阵营、己方兵力、己方活动，共 16 个特征）：

| 模型 | Log Loss | Brier | 准确率 | AUROC | Log Loss 相对常数的差（按对局 bootstrap 95% CI） |
| --- | --- | --- | --- | --- | --- |
| 常数 | 0.693 | 0.250 | 0.50 | 0.50 | — |
| 逻辑回归 | **0.574** | **0.197** | 0.68 | 0.77 | −0.119 [−0.199, −0.044] |
| 梯度提升树 | 0.602 | 0.207 | 0.69 | 0.74 | −0.091 [−0.157, −0.026] |

按已过去时间（逻辑回归 Log Loss / 参与局数）：0–5 分钟 0.697（29 局，与常数相同）；5–10 分钟 0.614（29）；10–20 分钟 0.534（27）；20–30 分钟 0.508（21）；30–45 分钟 0.586（15）。各折逻辑回归 Log Loss 0.50–0.64。

消融（同一切分，单独报告，**不与主实验混报**）：

| 特征集 | 逻辑回归 LL | 树 LL | 说明 |
| --- | --- | --- | --- |
| 只有时间+地图+阵营 | 0.685 | 0.712 | 与常数无显著差别，CI 跨 0 |
| 主实验 + 己方赛前平均分 | 0.588 | 0.661 | 没有改善 |
| 主实验 + 己方击杀数【实验假设】 | 0.471 | 0.579 | 类比分强特征；假设玩家在击杀发生时就知道。**不属于主实验** |

全知诊断实验：**没有运行**（配置中 `omniscient_diagnostic` 模式会直接报错）。本阶段的问题不需要它。

### 3.3 如何解读

- 29 局很少，bootstrap 区间很宽，结论不稳定。所有数字都是交叉验证的探索性结果，**没有冻结独立测试集**；数据扩大后应先冻结测试集再比较。
- 逻辑回归在主实验中优于树模型，这是在小样本下的观察，不应据此定型。
- 这些是离线预测指标，**不能说明策略水平、真实对弈胜率或超过玩家**。
- 已知偏差：后期快照只来自长对局；己方损失多可能同时反映"对手强"和"进攻更积极"，模型无法区分；占点状态（胜负的主要机制）在已解码数据中不存在。

---

## 4. 测试

运行：`python3 -m unittest discover -s tests -p "test_wp_*.py" -v`　17 个测试，**全部通过**（容器 Python 3.13 / numpy 2.5 / pandas 3.0 和用户机器 Linux VM Python 3.10.12 / numpy 2.2.6 / pandas 2.3.3 都已运行）。**全部是合成样本测试**，不是真实数据验证。

| 要求 | 测试 |
| --- | --- |
| 同局所有视角/重复回放同折 | `test_all_views_and_snapshots_same_fold`、`test_duplicates_grouped_and_same_fold`、e2e 中重复对局 9002 被合并且不进入评估 |
| 修改 t 之后的数据不改变 t 时刻特征 | `test_future_rows_do_not_change_past_features`（同时改胜方和时长） |
| 修改隐藏敌情不影响受限观测 | `test_hidden_enemy_does_not_change_observation` |
| 标签、赛后字段、禁止字段不进特征 | `test_labels_and_forbidden_fields_never_features`、`test_restricted_feature_set_excludes_enemy_kills` |
| 预处理只在训练折拟合；未知类别、缺失值 | `test_fit_on_train_only_unknown_and_missing`、`test_cv_preprocessing_ignores_held_out_values` |
| 时间排序、重复事件、出生/阵亡、填充边界 | `test_spawn_death_refund_boundaries`、`test_hp_forward_fill_stays_in_unit_lifetime`、`test_row_order_and_info_age`、`test_snapshot_times_stop_before_end` |
| 固定种子与切分清单可复现 | `test_reproducible`、`test_k_limited_by_minority_class`、e2e 两次运行哈希一致 |
| CPU 端到端训练/评估/保存/加载一致 | `test_cpu_train_eval_save_load`（重载后预测差为 0；未见地图走 UNK） |

测试能发现真实错误的证据：故意引入三处错误（血量用未来记录、阵亡后仍算存活、把敌方单位当己方），每次都有 2 个测试失败；另外测试在开发中发现了击杀重复计数的真实 bug。

真实数据上：最终模型保存后重新加载，三个模型在 1,738 个快照上的预测差都是 0.0（已验证）。

---

## 5. 产物位置（相对于项目根目录）

| 产物 | 路径 |
| --- | --- |
| 代码 | `ba_wp/`（fields、data、observation、dataset、split、models、metrics、train、audit、synth） |
| 配置 | `configs/wp/main.json`（真实数据）、`configs/wp/synthetic.json`（合成 smoke） |
| 测试 | `tests/test_wp_baseline.py` |
| 审计产物 | `out/wp/audit/` |
| 切分清单 | `out/wp/wp_v0_restricted/split_manifest.json`、`fights.csv`（每局标签状态、分组、折） |
| 指标与哈希 | `out/wp/wp_v0_restricted/report.json`（输入表 sha256、特征矩阵 sha256 `ef2618bf…`、标签 sha256 `944ad931…`、依赖版本、逐折/逐时间段/bootstrap） |
| 逐快照 / 逐局预测 | `out/wp/wp_v0_restricted/<实验>/oof_predictions_by_snapshot.csv`、`oof_metrics_by_fight.csv` |
| 模型与预处理 | `out/wp/wp_v0_restricted/main/final_models/{constant,logistic,gbt}.json`（全部 29 局训练，仅供检查，未经独立测试） |

## 6. 运行说明

先自行准备回放并生成 `out/all`（见 README）。下列审计命令沿用历史实验的三个导出目录；若仅有 `out/all`，请将 `--exports out/all out/elo1900 out` 改为 `--exports out/all`。`data/replays` 为自行准备的本地回放目录，真实数据训练依赖本地导出表。

```
cd broken_arrow_ai_public
python -m unittest discover -s tests -p "test_wp_*.py" -v
python -m ba_wp.audit --tables out/all --replays data/replays --exports out/all out/elo1900 out -o out/wp/audit
python -m ba_wp.train --config configs/wp/main.json
```

依赖：Python ≥ 3.10、numpy、pandas，使用 `python -m pip install -r requirements.txt` 安装。上述实验环境是历史记录。无需真实数据时，先运行 `python -m ba_wp.synth`，再运行 `python -m ba_wp.train --config configs/wp/synthetic.json`。

## 7. 未完成 / 阻塞

- 23 个新回放还没导出进 out/all（需要解析线程重跑 `ba_replay.cli --stream`），之后重跑 audit 和 train。
- 10007737 的原始回放文件不在仓库中，哈希未核对。
- 没有视野数据、没有占点/比分时间序列、没有单位名称表；比分字段含义存疑（2 局与胜方矛盾）。
- 没有冻结独立测试集；没有校准；没有超参数搜索（是有意的，样本太少）。
- 没有使用 `ba_state` 快照；如要复用，需要按 `fields.py` 的白名单过滤其实体/全局特征。
- 未实施：在线强化学习、自博弈、世界模型、行为克隆。
