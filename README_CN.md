# leakguard-split · v0.2.0

按实体、时间和地理距离切分训练集与验证集，也能独立检查已有切分中的泄漏风险。

在 [UCI 录音五折实验](benchmarks/README.md)中，随机按行切分时 **195/195** 条验证录音与训练集共享编号前缀，按前缀分组后为 **0/195**。同一套 1 近邻流程的准确率从 **94.36%** 降到 **74.36%**。前缀是这份数据的分组依据，通过检查仍可能有未记录的关联。

[English](README.md) · [审计样例](examples/report/audit.md) · [基准方法和数据出处](benchmarks/README.md) · [Changelog](CHANGELOG.md) · [离线教学页](docs/leakguard_playground.html) · [引用](CITATION.cff)

## 30 秒试跑

在仓库根目录用 Python 3.10+ 安装，依赖 NumPy 和 scikit-learn。首次安装耗时另计，运行时可离线使用。

```bash
python -m pip install .
leakguard demo --out audit-out/demo
leakguard audit audit-out/demo/demo.csv --gap 1 --radius-km 10 --out audit-out/check
leakguard split audit-out/demo/demo.csv --n-splits 2 --fold 1 --gap 1 --radius-km 10 --out audit-out/fold1
```

三条命令都应返回 `PASS`，退出码为 `0`。终端逐项显示结论，每个输出目录含 `audit.json`、`audit.md` 和离线 `audit.html`。
想先看切分效果，可以直接下载并打开[交互教学页](docs/leakguard_playground.html)，或将该文件放到 GitHub Pages。
用固定的 24 帧合成样例切换四种策略，拖动间隔和半径，观察训练集如何缩小。全程离线。

初始随机切分会触发 `FAIL`。保持默认阈值，切换到第 4 种策略，三项冲突都归零。

![随机切分示例中有三个站点同时出现在训练集与验证集。](docs/leakguard_playground.png)

图片感知哈希另需 `python -m pip install ".[image]"`。

- `audit` 自动识别 UTF-8 CSV 的 `group,time,end,lat,lon,label,split` 列。需要 `split` 和至少一个元数据维度。
  列名不同时用 `--group site_id --time captured --end stop --lat latitude --lon longitude --label species --split side` 指定对应列，按需选用。
  `split` 接受 `train`、`val` 或 `validation`，以及不计入两侧的 `excluded`。空字段、未知分区和缺失的显式指定列会报错。
- 时间用同一单位的数字，或统一使用 ISO 日期时间（最多六位小数，间隔以秒计）。带时区的值会转到 UTC，不能与无时区值混用。
  `end` 可省略。空间检查需要经纬度和正数 `--radius-km`（也可写 `--min-spatial-km`），默认半径为 0，显示 `SKIP`。
- `split` 需要组列，默认两折、输出第 0 折。时间列触发前向验证，持续采样可加 `--panel`。它在输出目录新建或替换 `split.csv`，
  保留原顺序和输入数据列，重新填写分区，把未使用行标为 `excluded`。**该文件含原始数据**，请独立保管。复查时传相同阈值。

## 五行上手

```python
from leakguard_split import GroupTemporalPurgedSplit, audit_split
X, sites = [[1], [2], [3], [4], [5], [6]], ["A", "A", "B", "B", "C", "C"]
train, val = next(GroupTemporalPurgedSplit(3).split(X, groups=sites))
report = audit_split(train, val, groups=sites, output_dir="audit-out")
print(report.status, report.exit_code)
```

运行后得到 `PASS`，退出码为 `0`。本例只检查行号和站点是否重叠。用浏览器直接打开
`audit-out/audit.html` 即可查看，未检查的项目会标为 `SKIP`。每一折请用不同的输出目录。

## 先选要验证的问题

| 目标 | 设置 | 验证范围 |
| --- | --- | --- |
| 换一批设备、受试者或站点 | `GroupTemporalPurgedSplit(5)` | 大组优先分给样本最少的折，同大小按首次出现排序。每组验证一次。 |
| 用早期数据预测未来新批次 | `GroupTemporalPurgedSplit(5, timestamps=t, end_times=end, gap=24)` | 按起始时间去重、排序、分成六个连续块。首块只用于积累历史，其余各行验证一次。 |
| 固定站点持续采样，验证未来的留出站点 | 在时间参数外加 `panel=True` | 每个时间块只验证配对的一组站点，部分行不会进入验证集。 |

切分器继承 `BaseCrossValidator`。在 `split(X, y, groups)`、`GridSearchCV.fit` 或
`cross_val_score` 中传入 `groups`。开启 scikit-learn 元数据路由时，给
`cross_val_score` 传 `params={"groups": sites}`。所有元数据必须与 X 逐行对应。
如果先取子集，要同步取元数据子集并重新创建切分器。时间模式不会让所有样本都进入验证集，
不适用于要求完整分区的 `cross_val_predict`。

- **实体隔离**。每折都从训练集中排除出现在该折验证集的所有组。必须提供稳定的分组键。
  如果设备和站点都要独立隔离，可将设备与站点关联图的连通分量编号作为组键。
- **时间隔离**。只保留满足 **训练窗结束时间 + gap < 最早验证起点** 的训练行。
  窗口按闭区间处理，接触边界也算冲突。结束时间默认等于起点，使用滑窗或预测未来标签时，
  应把特征、标签涉及的最晚时间传给 `end_times`。数值时间与间隔须同单位。
  NumPy `datetime64` 配合 `timedelta` 或 `np.timedelta64` 使用，先自行统一时区。
  当间隔为正时，浮点加法结果只比验证边界小一个可表示步长，也会被保守排除。需要精确计时时优先用整数刻度。
- **空间隔离**。任意模式均可加 `coords=lat_lon, min_spatial_km=2`。每行给出纬度、经度，
  单位为度。使用球面距离和 BallTree，剔除离任一验证样本小于 2 公里的训练样本。
  对精确测绘任务要考虑球面近似误差。
- **样本不足**。空折直接报错。切分器不会自动放宽限制，也不保证各折类别平衡。
  运行 `python examples/stations.py` 可查看持续采样、相邻站点和滑窗同时存在时的完整示例。

## 检查手头已有的切分

```python
from leakguard_split import NearDuplicateGuard, audit_split

guard = NearDuplicateGuard("cosine", threshold=0.999).fit(features)
report = audit_split(train, val, groups=sites, timestamps=t, end_times=end, gap=24,
                     coords=lat_lon, min_spatial_km=2, y=classes, guard=guard,
                     output_dir="audit-out")
raise SystemExit(report.exit_code)
```

这里的 `features`、`sites`、`t`、`end`、`lat_lon`、`classes` 均为完整数据集对应的数组。
`train` 和 `val` 是从 0 开始的整数行号。对原始顺序的数据运行一次 `fit` 后，可在各折重用
`guard.find(train, val)` 或直接将 `guard` 传给审计函数。每个检测器选一种方法。

| 方法 | 输入 | 跨折命中条件 |
| --- | --- | --- |
| `content`（默认） | 路径或字节串序列 | 文件内容的 SHA-256 相同 |
| `dhash` | 图片路径或编码后的图片字节串，需要 Pillow | 64 位差值哈希，默认汉明距离不超过 4 |
| `cosine` | 稠密有限非零特征向量 | 默认余弦相似度至少为 0.995，数值容差 1e-12 |

后两种方法按每边 256 行分块，仍要比较所有跨折样本对。耗时随两侧样本数的乘积增长。
报告保留命中总数和最多十对行号。相似背景、纯色图片都可能误报，请结合数据校准阈值并人工复查。
工具不会自动删文件。

### 用命令行接入 CI

```bash
leakguard audit examples/contaminated.json --out audit-out
```

[这个故意引入泄漏的样例](examples/contaminated.json) 会返回 **1**。
它有一个重复相机编号、两个违反时间条件的训练窗、两条过近的训练记录，以及一对相似特征（1 → 4）。
查看 [Markdown](examples/report/audit.md)、[离线 HTML](examples/report/audit.html)
和 [JSON](examples/report/audit.json)。JSON 输入支持数值时间和可选的 `features`、`cosine_threshold`，
涉及文件、图片和日期时间数组时请使用 Python 接口。

如需测试仅触发警告的情况，可运行 `leakguard audit examples/holdout.csv --group site_id --radius-km 10`。
[这份六行 CSV](examples/holdout.csv) 通过实体、时间和空间检查，类别占比相差 50 个百分点，命令返回 **2**。

| 结果 | 退出码 | 触发条件 |
| --- | ---: | --- |
| PASS | 0 | 本次启用的检查都通过 |
| WARN | 2 | 各类别占比的总变差距离超过 `max_prior_shift`，默认 0.10 |
| FAIL | 1 | 行号或实体重叠、时间冲突、距离过近或重复命中 |
| 输入输出错误 | 3 | 命令行无法读取、校验或写入本次报告 |

`FAIL` 优先于 `WARN`。总变差距离等于训练集与验证集各类别占比之差的绝对值之和的一半。
`y` 仅用于分类标签。分布变化本身不能证明泄漏。报告不展示原始类别、组名或文件路径。
还需单独核查特征来源，并在每折训练集内拟合预处理步骤。

**从 0.1 升级时请交换 CI 中 WARN 和 FAIL 的退出码判断。** Python 接口、命令行与 JSON 报告（schema 2）已同步。
旧命令 `python -m leakguard_split examples/contaminated.json` 仍可用。
在 GitHub Actions 中安装包后加入下列步骤，替换成自己的 CSV 路径。默认任何非零退出码都会让该步骤失败。

```yaml
- name: Audit holdout
  run: leakguard audit data/split.csv --group site_id --radius-km 10 --out audit-out
```

## 三种泄漏风险

![编号、空间、连拍三类验证行暴露率](benchmarks/multi_domain_leakage.svg)

五折验证中，随机按行切分有 195/195 条录音与训练集共享编号前缀，509/1,371 个站点在训练站点 10 公里以内，
768/816 帧在训练集中有同一连拍序列的其他帧。分别按编号分组、加空间缓冲、按连拍分组后，三项都降为 0。
空间实验固定验证折，五折合计剔除 801 次训练行。其他泄漏形式仍可能存在。
这些计数反映重新切分的结果，不评价原数据集自带的切分或模型表现。

`python benchmarks/multi_domain_leakage.py` 默认用公开 UCI 数据和内置合成站点、连拍样例，另存为 `*_sample`。
图中真实站点和相机结果需要另行提供两份本地元数据。[方法与数据说明](benchmarks/README.md) · [汇总计数](benchmarks/multi_domain_leakage.json)

## 同一批真实录音，两种验证结果

![随机五折和按编号分组五折的准确率与平衡准确率](benchmarks/random_vs_grouped.svg)

[UCI Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons) 数据中，随机五折的 195 条验证录音，
每条在训练集里都有相同前缀的录音，按编号分组后为 0 条。
每折只在训练集拟合标准化与 1 近邻，合并全部折外预测计算准确率。
随机切分正确 184 条（**94.36%**），按编号分组正确 145 条（**74.36%**），相差 **20.00 个百分点**。
这个差距受数据、类别构成和折分配影响，不能直接推广到其他任务。
官网文字提到 31 人，实际 CSV 可提取 32 个不同编号前缀，本实验只按可核对的前缀分组。

```bash
python benchmarks/random_vs_grouped.py
python -m pip install ".[test]"
python -m pytest -q --cov=leakguard_split --cov-branch --cov-report=term-missing
```

[逐折计数](benchmarks/results.json) · [数据说明](benchmarks/README.md)。
代码采用 [MIT](LICENSE)。原始 CSV 未修改，由 M. Little（2007）提供，
[DOI 10.24432/C59C74](https://doi.org/10.24432/C59C74)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
