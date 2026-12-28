# meteor-shower-editor

[English](./README.md) | 简体中文

面向**无赤道仪流星雨 RAW 序列**（索尼 `.ARW` 及其他 Siril 支持的 RAW 格式）的 AI Agent **Skill**（兼容 Antigravity / Claude Code / Codex）及独立 Python + Siril 后期工具集。

它能将成百上千张星空 RAW 原始素材，全自动转化为**全分辨率 16-bit 线性分层 TIFF**（降噪背景星空堆栈、无星点空洞且无噪点框的纯流星图层、固定地景山脊与羽化蒙版），直接拖入 **Photoshop / Lightroom** 完成最终审美调色。

## 核心特性

- **极速流星初筛**：直接解析 `.ARW` 内嵌 JPEG 预览（约 0.05–0.08 秒/张，无需先解 RAW，数分钟扫完数千张）。
- **高精度区分飞机 / 卫星与流星**：
  - 未膨胀高通曲线上的**真实暗间隙频闪检测** + 自相关周期评分
  - **红绿振荡判据**（区分飞机交替频闪，不会误杀连续粉红/品红火流星！）
  - 平行双机翼轨迹检测与多帧共线检测
  - 独立评估每条亮线：**当一帧同时包含流星和飞机时仍保留该帧**，并在合成阶段自动遮罩剔除飞机轨迹
- **可视化人工/多模态 AI 复核接触表**：输出拉伸 RGB 与差分残差并排对照图（不遮挡流星本体），并支持 `--rescue-green` 召回因辐射点密集而被误标多帧重合的绿色流星。
- **量化机位稳定性与地球自转评估**：提前测算每组序列的地景偏移、星空飘移、场旋角度与重叠率，优先挑选最稳的序列处理。
- **精确 3D 天球极轴 `SO(3)` + 径向胡子型畸变 `(k1, k2, k3)` 求解**：针对超广角定焦（如三阳 14mm T3.1）跨 2～3 小时无赤道仪拍摄，实测星点中位配准误差仅 **~0.16 px**，无需手工打控制点。
- **Siril 1.4 CLI 全分辨率 16-bit 线性分层渲染**：
  - 分带低内存 **Sigma 裁剪均值** 星空背景（61MP 下峰值内存依然友好，自动剔除飞机、卫星、流星）
  - 通过 `对齐单帧 - 超净背景堆栈` 提取流星（**零星点空洞**、完整保留等离子体色彩）
  - **核心锚定柔和辉光掩膜**：彻底避免白平衡放大彩噪导致的“紫色长条噪点框”，同时 100% 保留亮火流星柔和的绿/金/紫辉光
  - 自动生成固定地景中值堆栈与羽化蒙版，并支持天文暮光（蓝调时刻）流星的梯度扣除
  - 全程兼容 Windows 中文/非 ASCII 路径与只读 SD 卡 RAW 属性

## 环境依赖

- Python 3.10+
- `numpy`、`opencv-python`、`Pillow`：
  ```bash
  pip install -r requirements.txt
  ```
- [Siril](https://siril.org/) 1.2+ / 1.4（将 `siril-cli` 加入系统 `PATH`，或通过 `--siril "C:/Program Files/Siril/bin/siril-cli.exe"` 指定路径）

## 快速上手

```bash
# 1. 初筛某个星空序列（仅读取内嵌预览，绝不修改原始 RAW）
python scripts/detect_meteors.py \
  --base "/path/to/dataset" \
  --seq "night2/milkyway" \
  --camera "A7R4" \
  --out "work/scan_A7R4.json"

# 2. 生成拉伸 RGB + 残差放大复核接触表
python scripts/make_review_sheets.py \
  --base "/path/to/dataset" \
  --scan "work/scan_A7R4.json" \
  --camera "A7R4" \
  --out "work/sheets"

# （可选）召回因辐射点密集而误判为多帧重合的绿色流星
python scripts/make_review_sheets.py \
  --base "/path/to/dataset" \
  --scan "work/scan_A7R4.json" \
  --camera "A7R4" \
  --out "work/sheets" \
  --rescue-green

# 3. 量化评估各序列机位地景偏移与星空重叠率
python scripts/measure_drift.py \
  --base "/path/to/dataset" \
  --confirmed "/path/to/confirmed_meteors" \
  --seq "night2/milkyway" "night1/sky"

# 4. 求解精确天球极轴 SO(3) + 镜头径向畸变模型
python scripts/solve_sky_model.py \
  --seq-dir "/path/to/dataset/night2/milkyway" \
  --out "work/solve_milkyway" \
  --focal-mm 14 --sensor-width-mm 36 --has-horizon

# 4b.（建议每种机身跑一次）校准内嵌预览 -> 全尺寸 RAW 的传感器边缘偏移
python scripts/solve_sky_model.py \
  --seq-dir "/path/to/dataset/night2/milkyway" \
  --out "work/solve_milkyway" \
  --check-raw-tif "/path/to/sample_siril_decoded.tif" \
  --sample-raw "DSC00001.ARW"

# 5. 渲染全分辨率 16-bit 线性分层 TIFF（可直接拖入 PS/LR）
python scripts/render_16bit_layers.py \
  --seq-dir "/path/to/dataset/night2/milkyway" \
  --confirmed-dir "/path/to/confirmed_meteors" \
  --solve-dir "work/solve_milkyway" \
  --scan "work/scan_A7R4.json" \
  --seq-key "night2/milkyway" \
  --out-dir "output/milkyway_layered" \
  --siril "C:/Program Files/Siril/bin/siril-cli.exe" \
  --bg-frames 24
```

## 输出分层文件说明

| 文件 | 说明 |
| :--- | :--- |
| `01_background_sky_16bit_linear.tif` | Sigma 裁剪均值降噪星空背景（零飞机/卫星/流星） |
| `02_meteors_only_16bit_linear.tif` | 纯流星黑底图层（PS 设 **线性减淡(添加)** / **滤色** / **变亮**） |
| `03_foreground_ridge_16bit_linear.tif` | 固定地景中值堆栈（同款畸变校正，与星空像素级对齐） |
| `04_foreground_mask.png` | 羽化山脊蒙版（白=地景，黑=星空） |
| `05_composite_stretched_16bit.tif` | 基础 `arcsinh` 拉伸合成成品 |
| `06_composite_preview.jpg` | 快速预览图（2400px 宽） |
| `README_PS.txt` | 拟合精度、白平衡系数与 Photoshop 图层顺序说明 |

## 作为 AI Agent Skill 安装使用

- **Antigravity**：将本仓库文件夹复制到 `<你的工作区>/.agents/skills/meteor-shower-editor/`（项目级）或 `~/.gemini/config/skills/meteor-shower-editor/`（全局）。
- **其他兼容 Skill 规范的 Agent**：保持 `SKILL.md`、`scripts/` 和 `references/` 位于同一根目录即可。

## 目录结构

```text
meteor-shower-editor/
├── SKILL.md                          # Agent Skill 定义与五阶段流程
├── README.md                         # 英文说明
├── README.zh-CN.md                   # 中文说明
├── requirements.txt                  # Python 依赖
├── LICENSE                           # MIT 许可证
├── .gitignore                        # 自动忽略 RAW/TIFF/JPG/临时目录
├── scripts/
│   ├── arw_utils.py                  # 内嵌预览、EXIF、中文路径 I/O、安全清理
│   ├── detect_meteors.py             # 阶段 1：极速初筛与飞机/卫星分类
│   ├── make_review_sheets.py         # 阶段 2：人工/AI 复核接触表生成
│   ├── measure_drift.py              # 阶段 3：机位偏移与自转重叠率评估
│   ├── solve_sky_model.py            # 阶段 4：SO(3) 极轴与径向畸变求解
│   └── render_16bit_layers.py        # 阶段 5：Siril + 16-bit 分层 TIFF 渲染
└── references/
    ├── troubleshooting.md            # 实战踩坑与解决方案汇总
    └── photoshop_workflow.md         # PS/LR 混合模式与调色指南
```

## 致谢与协议

流星初筛与飞机轨迹特征分析思路参考了 [shin3tky/detect_meteors](https://github.com/shin3tky/detect_meteors)（帧间差分 + 霍夫变换 + 航迹评分），在此基础上新增了未膨胀真实暗间隙频闪判据、红绿振荡区分火流星、辐射点误判召回、天球极轴 `SO(3)` 畸变建模及无噪点框 16-bit 分层提取流程。

本项目采用 **MIT 协议** 开源。
