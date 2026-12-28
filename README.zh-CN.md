# meteor-shower-editor

[English](./README.md) | 简体中文

面向**无赤道仪流星雨 RAW 序列**（索尼 `.ARW` 及其他 Siril 支持的 RAW 格式）的 AI Agent **Skill**（兼容 Antigravity / Claude Code / Codex）及独立 Python + Siril 全流程后期工具集。

涵盖从**数千张星空 RAW 极速筛选 → 3D 天球自转配准堆栈 → 光学平场与边角星点圆化 → 无黑点天文缩星 → 高细节夜景地景降噪与树冠去白边 → PS 逐像素一致即开即用分层 → 无损补全 EXIF、画廊边框装裱与水印输出**的完整闭环。

## 核心特性

- **极速流星初筛**：直接解析 `.ARW` 内嵌 JPEG 预览（约 0.05–0.08 秒/张，无需先解 RAW，数分钟扫完数千张）。
- **高精度区分飞机 / 卫星与流星**：
  - 未膨胀高通曲线上的**真实暗间隙频闪检测** + 自相关周期评分
  - **红绿振荡判据**（区分飞机交替频闪，不误杀连续粉红/品红火流星）
  - 平行双机翼轨迹检测与多帧共线检测
  - 独立评估每条亮线：**流星与飞机同框时仍保留该帧**，并在合成阶段自动遮罩剔除飞机轨迹
- **可视化人工/多模态 AI 复核接触表**：拉伸 RGB 与残差并排对照，支持 `--rescue-green` 召回因辐射点密集而被误标的绿色流星。
- **精确 3D 天球极轴 `SO(3)` + 径向胡子型畸变 `(k1, k2, k3)` 求解**：超广角定焦（如三阳 14mm T3.1）跨 2～3 小时无赤道仪拍摄星点中位误差仅 **~0.16 px**。
- **Siril 1.4 CLI 全分辨率 16-bit 线性分层渲染**：
  - 分带低内存 **Sigma 裁剪均值** 星空背景（自动剔除飞机、卫星、流星）
  - `对齐单帧 - 超净背景堆栈` 提取纯流星（**零星点空洞**）+ 核心锚定柔和辉光掩膜（**零紫色噪点框**，100% 保留火流星色彩辉光）
- **天空光学精修 (`scripts/polish_sky.py`)**：
  - **二次曲面 + 高斯 RBF 光学平场**：消除超广角四角严重暗角，自动避开银河主带与地景
  - **经验 PSF 守恒通量 Moffat 边角星点圆化**：修复无赤道仪 25s 长曝光在近天赤道边角产生的拖尾与彗差，银河主带 100% 原始无损
  - **零黑点双尺度天文缩星**：采用迭代 Sigma-Clipped 局部均值 + 严格星点掩膜（告别传统形态学开运算导致的黑色小圆坑），显著突出银河暗尘埃带与流星
  - **成片左右顶角洋红/紫红偏色精修**：直接作用于 PS 调色后的成片 JPG/TIFF，高光保护不伤星点与流星
- **高细节夜景地景 & PS 即开即用分层 (`scripts/polish_foreground.py` + `scripts/export_ps_layers.py`)**：
  - 有符号线性暗电平扣除 + 3×3/5×5 坏点簇剔除 + 保白高光重建（彻底消除手电/灯光品红溢出）
  - 三尺度亮度引导彩噪消除 + 多线程有符号 `arcsinh`-Anscombe 分域 NLM 降噪，全程 `float32` 直出（告别暗部糊涂抹与紫红彩噪块）
  - **树冠边缘前景去色边（Color Decontamination）**：清除原片亮天空渗入半透明树梢导致的白边/灰雾，暗部扎实不发白
  - 导出**逐像素匹配合成成品的 PS 即开即用拉伸分层**（`PS_01 + PS_02` 设「线性减淡(添加)」误差 `< 0.6/65535`）+ **16-bit RGBA 透明直出地景 PNG**
- **成片出版收尾 (`scripts/finish_export.py`)**：
  - **纯无损 JPEG APP1 EXIF 注入**（0% 二次压缩，像素 MD5 逐字节校验），支持从源 RAW 读取机身/曝光/时间并补全手动电影镜头参数
  - **画廊黑细边 + 纯白外留白装裱**（原图 1:1 零缩放，支持对称或上下拓宽展陈比例）
  - **透明 PNG 水印排版**：支持白框纯黑字、白框三层立体浮雕阴影白字、无边框暗底柔和投影白字三种模式

## 环境依赖

- Python 3.10+，`numpy`、`opencv-python`、`Pillow`：
  ```bash
  pip install -r requirements.txt
  ```
- [Siril](https://siril.org/) 1.2+ / 1.4（将 `siril-cli` 加入系统 `PATH`，或通过 `--siril` 指定路径）

## 快速上手

```bash
# 1. 初筛星空序列（仅读内嵌预览，绝不修改原始 RAW）
python scripts/detect_meteors.py \
  --base "/path/to/dataset" --seq "night2/milkyway" --camera "A7R4" --out "work/scan_A7R4.json"

# 2. 生成拉伸 RGB + 残差放大复核接触表
python scripts/make_review_sheets.py \
  --base "/path/to/dataset" --scan "work/scan_A7R4.json" --camera "A7R4" --out "work/sheets"

# 3. 量化评估各序列机位地景偏移与星空重叠率
python scripts/measure_drift.py \
  --base "/path/to/dataset" --confirmed "/path/to/confirmed_meteors" --seq "night2/milkyway" "night1/sky"

# 4. 求解精确天球极轴 SO(3) + 镜头径向畸变模型
python scripts/solve_sky_model.py \
  --seq-dir "/path/to/dataset/night2/milkyway" --out "work/solve_milkyway" \
  --focal-mm 14 --sensor-width-mm 36 --has-horizon

# 5. 渲染全分辨率 16-bit 线性分层 TIFF
python scripts/render_16bit_layers.py \
  --seq-dir "/path/to/dataset/night2/milkyway" --confirmed-dir "/path/to/confirmed_meteors" \
  --solve-dir "work/solve_milkyway" --scan "work/scan_A7R4.json" --seq-key "night2/milkyway" \
  --out-dir "output/milkyway_layered" --siril "siril-cli" --bg-frames 24

# 6. 天空精修：RBF 光学平场去暗角 + 边角 Moffat 圆星（如需另出缩星版可加 --star-reduce）
python scripts/polish_sky.py \
  --input "output/milkyway_layered/01_background_sky_16bit_linear.tif" \
  --output "output/milkyway_layered/01_background_sky_polished.tif" \
  --mask "output/milkyway_layered/04_foreground_mask.png" \
  --flat-field --round-corners --mw-x-top 5150 --mw-slope -0.30

# 7. 高细节夜景地景降噪 + 树冠去白边 + 导出 PS 逐像素一致即开即用分层
python scripts/polish_foreground.py \
  --raw "/path/to/foreground.ARW" --siril "siril-cli" \
  --mask "output/milkyway_layered/04_foreground_mask.png" --preset crisp \
  --out-stretched "output/milkyway_layered/PS_ready/PS_03_foreground_stretched.tif" \
  --out-rgba "output/milkyway_layered/PS_ready/PS_03_foreground_cutout_16bit.png"

python scripts/export_ps_layers.py \
  --sky "output/milkyway_layered/01_background_sky_polished.tif" \
  --meteors "output/milkyway_layered/02_meteors_only_16bit_linear.tif" \
  --fg "output/milkyway_layered/PS_ready/PS_03_foreground_stretched.tif" --fg-is-stretched \
  --mask "output/milkyway_layered/04_foreground_mask.png" \
  --out-dir "output/milkyway_layered/PS_ready"

# 8. 成片顶角色偏修正 + 纯无损补全 EXIF + 宽白框黑细边 + 纯黑水印输出
python scripts/polish_sky.py \
  --input "final/graded.jpg" --output "final/graded_clean.jpg" --fix-corner-cast

python scripts/finish_export.py \
  --input "final/graded_clean.jpg" --output "final/graded_gallery_watermarked.jpg" \
  --border-black 69 --border-white-lr 500 --border-white-tb 860 \
  --watermark "assets/signature.png" --wm-mode black --wm-height 224 \
  --source-raw "/path/to/sky_ref.ARW" \
  --lens-make "Samyang" --lens-model "Samyang 14mm T3.1 Cine" --focal-mm 14 --fnumber 3.1 --artist "YOUR_NAME"
```

## 作为 AI Agent Skill 安装使用

- **Antigravity**：将本仓库文件夹复制到 `<你的工作区>/.agents/skills/meteor-shower-editor/`（项目级）或 `~/.gemini/config/skills/meteor-shower-editor/`（全局）。
- **其他兼容 Skill 规范的 Agent**：保持 `SKILL.md`、`scripts/` 和 `references/` 位于同一根目录即可。

## 目录结构

```text
meteor-shower-editor/
├── SKILL.md                          # Agent Skill 定义与八阶段全流程规范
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
│   ├── render_16bit_layers.py        # 阶段 5：Siril + 16-bit 分层 TIFF 渲染
│   ├── polish_sky.py                 # 阶段 6：RBF 平场、Moffat 边角圆星、零黑点缩星、顶角色偏修正
│   ├── polish_foreground.py          # 阶段 7a：有符号 RAW NLM 高细节地景降噪与树冠去白边
│   ├── export_ps_layers.py           # 阶段 7b：PS 逐像素一致拉伸分层与 16-bit RGBA 透明直出
│   └── finish_export.py              # 阶段 8：纯无损 EXIF 注入、画廊白框黑边装裱与透明水印合成
└── references/
    ├── troubleshooting.md            # 14 条实战踩坑与解决方案汇总
    └── photoshop_workflow.md         # PS/LR 分层混合模式与调色指南
```

## 致谢与协议

流星初筛与飞机轨迹特征分析思路参考了 [shin3tky/detect_meteors](https://github.com/shin3tky/detect_meteors)（帧间差分 + 霍夫变换 + 航迹评分），在此基础上扩展了未膨胀真实暗间隙频闪判据、红绿振荡区分火流星、辐射点召回、天球极轴 `SO(3)` 畸变建模、无噪点框 16-bit 分层提取、RBF 光学平场、经验 PSF 边角圆星、零黑点天文缩星、有符号高细节地景降噪去色边及无损 EXIF/画廊装裱全流程。

本项目采用 **MIT 协议** 开源。
