# 后台运行配置全量索引（`phone-texture-config/v1`）

> 对应版本：**六面工坊 0.2.11 / 引擎 1.6.11**
> 规范来源：[phone_texture/runtime_config.py](../phone_texture/runtime_config.py) · 机器校验文件：[phone_texture/config_schema.json](../phone_texture/config_schema.json)
>
> `config_schema.json` 是面向表单校验与 IDE 自动补全的 JSON Schema Draft 2020-12 文件（含 `color_overrides` 展开定义）；本文档是面向研发与运维的**人类可读全量索引**，涵盖全部 **8 个配置段、140 项严格校验参数 + 4 色系分层覆写**。

---

## 快速上手与顶层结构速览

### 1. 常用 CLI 命令

```bash
# 导出完整 JSON Schema（供前端表单/后端校验器自动拉取）
phone-texture config-schema

# 导出全部 140 项参数的默认配置 JSON
phone-texture config-schema --defaults

# 启动前离线校验配置文件（未知键/类型错误/越界均返回退出码 2）
phone-texture config-schema --validate ./backend-config.json

# 批跑与后置自检加载配置（显式 CLI 参数优先级高于配置文件）
phone-texture auto ./raw_skus --model iphone17promax --config ./backend-config.json
phone-texture qa ./output_skus --model iphone17promax --config ./backend-config.json
```

> **设计不变量**：所有配置项均为可选局部覆写；不传 `--config` 或传入全默认值时，产出与无配置运行 **100% 逐字节一致**。校验采用 **Fail-Closed**：未知键、类型不符（如 `bool` 当 `int`）或数值越界会在任何耗时推理前立即报错。

### 2. 顶层配置段总览

| 顶层键 | 参数数 | 核心职责 | 支持按色系覆写 |
| :--- | :---: | :--- | :---: |
| `schema` | 1（固定） | 协议版本号，固定为 `"phone-texture-config/v1"` | — |
| [`pipeline`](#一pipeline流程门禁降级与并发13-项) | 13 | 槽位核验、失败降级、调光挡位、保护策略、Post-QA 开关与并发 | 否 |
| [`geometry`](#二geometry抠图透视支架镜头对齐与去泛白18-项) | 18 | BiRefNet 分辨率、透视纠偏、支架/贴纸边界、镜头偏移上限、底背贴纸接缝对齐、底面弹性、边缘去泛白 | 否 |
| [`lighting`](#三lighting光照提亮银橙专项暗晕防护与四边暗斑40-项) | 40 | 全局/按面调光系数、死区、高调银色、橙机色保、镜头内圈防黑点与周圈防发白调优、侧框粗糙纹理抑制、露白暗晕防护、四边暗斑 | **是** |
| [`structure`](#四structure侧框结构对齐3-项) | 3 | 侧框中段按键/卡槽刚性平移开关，以及天线位置/宽度校验像素容差 | 否 |
| [`seams`](#五seams四角-uv-接缝校色与端帽精细化10-项) | 10 | 四角 UV 接缝容差、带宽/平滑核、局部接缝兜底、端帽色偏与反光压制 | **是** |
| [`iphone17`](#六iphone17标准版玻璃背板专属调优3-项) | 3 | 标准版双摄配准容差、中段锚点分位与端帽去暗影力度 | **是** |
| [`color_overrides`](#七color_overrides4-色系自动分桶与分层覆写) | 4 桶 | 按源图机身色系自动覆写 `lighting` / `seams` / `iphone17` 子集 | — |
| [`post_qa`](#八post_qa自动化视觉像素自检4-项主控--49-项阈值) | 4 + 49 | 5 维像素级视觉自检开关、审查板、门禁退出码及全部 49 项分级阈值 | 否 |

---

## 一、`pipeline`（流程门禁、降级与并发，13 项）

| 参数名 | 类型 | 默认值 | 允许范围 / 枚举 | 作用说明 |
| :--- | :--- | :---: | :--- | :--- |
| `verify_slot_consistency` | `bool` | `true` | `true \| false` | 处理前六面方向/槽位一致性前置校验 |
| `fail_fast_slots` | `bool` | `false` | `true \| false` | `false` 仅隔离错槽单台记 `FAIL` 不中断同批；`true` 遇首台错槽即中止整批 |
| `review_fallback` | `string` | `"preserve-source"` | `"preserve-source" \| "fail"` | 可选阶段门禁未过时的策略：保留源图继续或直接判失败 |
| `lighting_profile` | `string` | `"accepted-shadow-lift-v2"` | `"baseline" \| "accepted-shadow-lift-v1" \| "accepted-shadow-lift-v2"` | 铝金属调光方案挡位 |
| `protection_policy` | `string` | `"none"` | `"none" \| "sticker_only"` | 贴纸硬像素保护策略（`none` 与机身统一调光，`sticker_only` 强制锁死贴纸原像素） |
| `bottom_alignment` | `string` | `"appearance"` | `"appearance" \| "off"` | 底面 Type-C 接口/喇叭孔非阻断式外观对齐开关 |
| `post_qa` | `bool` | `true` | `true \| false` | 出图后是否自动运行独立 5 维像素 Post-QA（与 `post_qa.enabled` 联动） |
| `debug_evidence` | `bool` | `false` | `true \| false` | 是否导出局部放大诊断中间图（排查疑难机用，线上默认关闭省盘） |
| `device` | `string` | `"auto"` | `"auto" \| "cpu" \| "mps" \| "cuda"` | BiRefNet 抠图推理设备 |
| `jobs` | `int` | `1` | `1 ~ 10` | 并行处理的 SKU 进程数（`5~10` 需配合实验并发开关） |
| `cpu_threads` | `int` | `1` | `1 ~ 8` | 单进程 PyTorch 线程数 |
| `inference_slots` | `int \| null` | `null` | `1 ~ 4` 或 `null` | 同时并发执行 BiRefNet 前向推理的最大槽位数（`null` 自动） |
| `iphone17_continue_review` | `bool` | `true` | `true \| false` | 标准版 iPhone 17 批跑遇严格校验失败时，是否继续抢救降级复核图 |

---

## 二、`geometry`（抠图、透视、支架、镜头对齐与去泛白，18 项）

| 参数名 | 类型 | 默认值 | 允许范围 | 作用说明 |
| :--- | :--- | :---: | :--- | :--- |
| `birefnet_front_max_side` | `int` | `1536` | `512 ~ 2048`（32 的倍数） | 正面 BiRefNet 抠图最大推理边长 |
| `birefnet_other_max_side` | `int` | `1024` | `512 ~ 2048`（32 的倍数） | 背面与四侧框 BiRefNet 最大推理边长 |
| `planar_perspective_enabled` | `bool` | `true` | `bool` | 正/背面非阻断式平面梯形透视纠偏开关 |
| `planar_perspective_min_taper_px` | `number` | `3.0` | `0.5 ~ 12.0` | 梯形锥度噪声死区（小于此值跳过透视变换） |
| `separate_support_edge` | `bool` | `true` | `bool` | 左右侧框底部支架接触边 1px 外缘分离开关 |
| `reconstruct_paper_tail` | `bool` | `true` | `bool` | `sticker_only` 策略下保留背面下垂质检贴纸尾部 |
| `bottom_allow_local_contrast` | `bool` | `true` | `bool` | 底面接口对齐在暗色机身上允许局部对比度增强重试 |
| `trim_frame_stand_lip_enabled` | `bool` | `true` | `bool` | 顶/底框中段支架唇灰边裁剪开关（OPT-07） |
| `iphone17_back_side_align_enabled` | `bool` | `true` | `bool` | 标准版 iPhone 17 背面左右窄边 UV 边缘归一开关 |
| `iphone17_back_side_target_edge_px` | `number` | `1.5` | `0.0 ~ 6.0` | 标准版背面左右边缘归一的目标内缩留白（px） |
| `back_lens_registration_enabled` | `bool` | `true` | `bool` | Pro/Pro Max 标准画布三摄镜头自动配准开关 |
| `back_lens_max_shift_px` | `number` | `8.0` | `2.0 ~ 24.0` | 三摄配准单轴允许最大偏移（px）；超限保守跳过，适当放宽至 `12~16` 可救回轻微拍偏机 |
| `back_bottom_sticker_align_enabled` | `bool` | `true` | `bool` | 基于官方 3D GLB 底背接缝 UV 的背面底部质检标签刚性水平对齐开关（不改底面充电口/喇叭孔） |
| `back_bottom_sticker_max_shift_permille` | `number` | `18.0` | `3.0 ~ 30.0` | 背面底部标签对齐允许的最大水平位移上限（占背图宽度的千分比，超限保守跳过） |
| `bottom_max_stretch_ratio` | `number` | `1.4` | `1.15 ~ 1.8` | 底面接口对齐允许的最大局部水平拉伸导数（默认保留 `[0.65, 1.4]`） |
| `bottom_max_port_width_delta` | `number` | `0.2` | `0.05 ~ 0.4` | 底面 Type-C 端口对齐后允许的最大相对宽变比例 |
| `alpha_edge_decontaminate_enabled` | `bool` | `false` | `bool` | 半透明边沿（`0 < alpha < 240`）灯箱白/灰边去背色开关（不改 Alpha 及不透明内部） |
| `alpha_edge_decontaminate_strength` | `number` | `0.75` | `0.0 ~ 1.0` | 边沿去泛白向最近不透明前景 RGB 混合的强度 |

---

## 三、`lighting`（光照提亮、银橙专项、暗晕防护与四边暗斑，40 项）

| 参数名 | 类型 | 默认值 | 允许范围 | 作用说明 |
| :--- | :--- | :---: | :--- | :--- |
| `strength_scale` | `number` | `1.0` | `0.5 ~ 1.15` | 全局明度调光强度系数（与 `strength[0]` 相乘后截断在 `[0, 1]`） |
| `face_strength_scale` | `object` | `{}` | 键为 6 面名，值 `0.5 ~ 1.15` | 按面独立调光系数（与 `strength_scale` 相乘），例：`{"back": 0.9, "bottom": 1.05}` |
| `lightness_deadband` | `number[2]` | `[0.0, 0.0]` | `[0,0]` 或 `0 <= s < e <= 10` | `L*` 变化平滑死区，抑制已曝光良好区域的微小改动 |
| `high_key_neutral_darken_enabled` | `bool` | `true` | `bool` | 过曝银/白边框温和压暗目标开关（OPT-08） |
| `high_key_max_effective_darken_L` | `number` | `3.2` | `0.0 ~ 4.8` | 高调中性色最大有效压暗量（`L*`） |
| `high_key_min_p85_L` | `number` | `93.0` | `85.0 ~ 99.0` | 触发 OPT-08 所需的源图 `p85 L*` 下限 |
| `high_key_max_median_chroma` | `number` | `6.5` | `2.0 ~ 15.0` | 触发 OPT-08 允许的源图中位彩度上限 |
| `high_key_anchor_percentile` | `int` | `65` | `50 ~ 85` | 高调中性色选取目标锚点的源图分位数 |
| `clipped_highlight_chroma_enabled` | `bool` | `true` | `bool` | 橙/彩色边框 R 通道饱和高光压暗发绿修复开关（ALG-01 v2） |
| `clipped_highlight_chroma_min_C` | `number` | `24.0` | `15.0 ~ 45.0` | 触发 ALG-01 v2 的未截断机身最低彩度 |
| `rear_shadow_correction_enabled` | `bool` | `true` | `bool` | V2 背面镜头凸台阴影补偿主开关 |
| `rear_shadow_strength` | `number` | `1.0` | `0.0 ~ 1.0` | `rear_shadow` 镜头主阴影提亮场缩放系数（调低如 `0.65~0.85` 可减轻镜头周圈过提） |
| `rear_shadow_max_lift_L` | `number` | `35.0` | `0.0 ~ 35.0` | `rear_shadow` 镜头阴影单像素最大提亮天花板（`L*`；深蓝机适当下调可防深影发灰） |
| `rear_shadow_joint_strength` | `number` | `1.0` | `0.0 ~ 1.0` | 贴镜圈窄缝（`0~12px`）按 `p75` 额外提亮的权重系数（`0` 关闭窄缝额外提亮） |
| `camera_metal_enabled` | `bool` | `true` | `bool` | V2 三摄金属环与凸台金属匀光主开关 |
| `camera_ring_inner_spike_guard_enabled` | `bool` | `true` | `bool` | 镜头金属环 65° 内圈中值回弹保护开关（防暗蓝阴影凹槽外跳导致内缘出现黑块） |
| `camera_ring_inner_spike_max_jump_px` | `number` | `1.5` | `0.5 ~ 6.0` | 镜头内边界相对 65° 平滑内圈的外跳回弹触发阈值（px） |
| `lens_exterior_strength` | `number` | `1.0` | `0.0 ~ 1.0` | `camera_metal._align_exterior` 与 `lens_exterior.lift` 镜头外圈二次提亮强度系数 |
| `plateau_shadow_align_enabled` | `bool` | `true` | `bool` | 三摄凸台全局参考平面投影对齐开关 |
| `plateau_shadow_max_lift_L` | `number` | `22.0` | `0.0 ~ 34.0` | 凸台投影对齐最大明度提亮天花板（`L*`；`0` 等价关闭） |
| `lens_shadow_target_offset_L` | `number` | `0.0` | `-3.0 ~ +1.5` | `rear_shadow` 与 `plateau_shadow_align` 参考平面目标明度偏置（`L*`；负值可让镜头周圈略柔和、防止反超背板） |
| `lens_halo_chroma_recovery` | `number` | `0.0` | `0.0 ~ 1.0` | 镜头周圈除影后低频彩度（`a*/b*`）补回强度（`0` 关闭；仅对彩色深影提亮区补饱和，保护高频划痕与中性银色） |
| `lens_halo_overshoot_pullback` | `number` | `0.0` | `0.0 ~ 1.0` | 镜头周圈提亮过冲柔和回压强度（`0` 关闭；仅回调高于稳定凸台且确实被提亮过的区域，不压暗原图真实亮磕碰） |
| `lens_rim_continuity_enabled` | `bool` | `true` | `bool` | 镜头外圈沟槽连续性检查与补光开关 |
| `flash_lip_enabled` | `bool` | `true` | `bool` | 三摄闪光灯金属环暗唇提亮开关 |
| `rear_rim_spots_enabled` | `bool` | `true` | `bool` | 背面铝框局部残余暗斑均衡开关 |
| `rear_rim_spots_sides` | `string[]` | `["top"]` | `top/bottom/left/right` 非空无重复子集 | `rear_rim_spots` 巡检边集合（可扩展至四边） |
| `rear_rim_spots_min_delta_L` | `number` | `2.3` | `1.2 ~ 6.0` | 触发 `rear_rim_spots` 均衡的最低放大暗斑差值（`L*`） |
| `warm_metal_mottle_filter_enabled` | `bool` | `true` | `bool` | 暖色高饱和背面凸台暗斑与细噪平滑开关 |
| `side_mottle_filter_enabled` | `bool` | `true` | `bool` | 左右侧框自适应保边粗糙纹理/颗粒抑制主开关（保护划痕、露白磕碰、天线与蓝宝石相机控制键） |
| `side_mottle_trigger_rms_L` | `number` | `1.65` | `0.5 ~ 6.0` | 触发侧框粗糙纹理抑制的源图纵向高频粗糙度 `p90` 阈值（`L*`；低于此值的正常光滑边框零改动） |
| `side_mottle_fine_strength` | `number` | `0.85` | `0.0 ~ 1.0` | 触发侧框细颗粒明度噪点（砂纸感）的抑制权重（`0` 关闭） |
| `side_mottle_mid_strength` | `number` | `0.75` | `0.0 ~ 1.0` | 触发侧框中尺度斑驳及 `R=255` 色域菱形坑的抑制权重（`0` 关闭） |
| `side_mottle_chroma_strength` | `number` | `0.72` | `0.0 ~ 1.0` | 触发侧框局部色度（`a*/b*`）细碎斑点的抑制权重（保持机身主色相不漂移） |
| `side_mottle_edge_guard_L` | `number` | `10.0` | `4.0 ~ 25.0` | 保护真实划痕、凹坑与露白掉漆不被平滑的最低局部明度对比度门限（`L*`） |
| `gamut_seed_quantile` | `number` | `15.0` | `1.0 ~ 40.0` | 色域限幅连续传播的局部抗噪分位数（防细小反光点打暗坑） |
| `gamut_seed_window` | `int` | `9` | `3 ~ 19` 的奇数 | 局部限幅分位数滤波窗口尺寸（px） |
| `bright_chip_halo_guard_enabled` | `bool` | `true` | `bool` | 露白磕碰孤点与深色底面白色贴纸的暗晕防扩散保护开关 |
| `bright_chip_contrast_L` | `number` | `22.0` | `10.0 ~ 45.0` | 判定孤立露白点 / 高反差底面贴纸的最小源图明度差（`L*`） |
| `rear_upper_join_max_step_L` | `number` | `1.25` | `0.8 ~ 3.0` | 背面中上拼接带最大允许新增步长（`L*`）；适当放宽可减少降级调光 |

---

## 四、`structure`（侧框结构对齐，3 项）

| 参数名 | 类型 | 默认值 | 允许范围 | 作用说明 |
| :--- | :--- | :---: | :--- | :--- |
| `rigid_middle_shift_enabled` | `bool` | `true` | `bool` | 当左右侧框上下天线存在同向纵向位移时，中段按键/卡槽做整像素刚性平移（OPT-06） |
| `antenna_position_tolerance_px` | `number` | `2.5` | `1.0 ~ 5.0` | 结构对齐验收时，侧框天线左端/中段/右端及背面参考点的单边位置误差容差（px） |
| `antenna_width_tolerance_px` | `number` | `3.5` | `1.5 ~ 6.0` | 结构对齐验收时，侧框天线上下双边宽度差（弧面反光易引入双边同向/反向微展宽）容差（px）；设为 `2.5` 可切回历史最严模式 |

---

## 五、`seams`（四角 UV 接缝校色与端帽精细化，10 项）

| 参数名 | 类型 | 默认值 | 允许范围 | 作用说明 |
| :--- | :--- | :---: | :--- | :--- |
| `frame_end_color_enabled` | `bool` | `true` | `bool` | 接缝校色后的宽范围边框端帽明度/色温精修开关 |
| `frame_end_saturation_max_strength` | `number` | `0.12` | `0.0 ~ 0.12` | A1.5 彩色边框端帽饱和度补偿上限（`0.0` 关闭） |
| `maximum_p95_deltaE76` | `number` | `2.0` | `1.0 ~ 5.0` | 四角 UV 接缝校色后允许的最大 `p95 ΔE76` 残差 |
| `allow_partial_seam` | `bool` | `true` | `bool` | 单面异常时是否对剩余合格边框执行解耦局部接缝与端帽校色（OPT-01） |
| `continuity_warning_limit_deltaE76` | `number` | `8.0` | `3.0 ~ 15.0` | 接缝平滑放宽时带告警放行的最大修正步长上限（`ΔE76`） |
| `end_color_glare_compression_enabled` | `bool` | `true` | `bool` | 暗色阳极边框（`L* < 55`）四角反光过曝热点局部压制开关 |
| `end_color_max_hue_shift_deg` | `number` | `6.0` | `2.0 ~ 20.0` | 彩色边框端帽色域投影允许的最大色相偏移角度（度） |
| `width_units` | `number \| null` | `null` | `0.06 ~ 0.50` 或 `null` | 覆写 UV 接缝过渡带宽（`null` 沿用默认：Pro/ProMax `0.20`、iPhone 17 `0.18`） |
| `sigma` | `number \| null` | `null` | `1.0 ~ 8.0` 或 `null` | 覆写接缝低频采样平滑核（`null` 沿用默认：Pro/ProMax `4.0`、iPhone 17 `2.0`） |
| `guard_pixels` | `int \| null` | `null` | `4 ~ 40` 或 `null` | 覆写接缝边界安全保护距离（px，`null` 沿用默认 `18`） |

---

## 六、`iphone17`（标准版玻璃背板专属调优，3 项）

| 参数名 | 类型 | 默认值 | 允许范围 | 作用说明 |
| :--- | :--- | :---: | :--- | :--- |
| `camera_center_tolerance` | `number` | `0.30` | `0.10 ~ 0.60` | 标准版双摄中心配准允许的最大残留误差（px） |
| `endcap_mid_body_quantile` | `number` | `0.45` | `0.25 ~ 0.65` | 标准版边框中段锚点采样分位（用于确定端帽目标亮度） |
| `endcap_lift_strength` | `number` | `0.90` | `0.0 ~ 1.15` | 标准版跨天线端帽去暗影力度（`0.0` 关闭端帽提亮） |

---

## 七、`color_overrides`（4 色系自动分桶与分层覆写）

引擎在几何阶段结束后，会自动对预调光 `back.png` 中段不透明机身做纯源图 Lab 分类（结果记录在 `stage-report.json` / `report.json` 的 `color_family` 与 `applied_color_override` 字段）：

| 色系桶键名 | 自动判定规则（源图 `back` 中段 Lab） | 涵盖典型颜色 |
| :--- | :--- | :--- |
| `dark_anodized` | `L_p50 < 56.0` | 深蓝 Pro / Pro Max、黑色标准版 iPhone 17 |
| `warm_saturated` | `C_p50 >= 25.0` 且 `a_p50 >= 12.0` 且 `b_p50 >= 12.0` | 宇宙橙 Pro / Pro Max、金色/珊瑚色系 |
| `high_key_silver` | `L_p50 >= 81.0` 且 `C_p50 <= 13.5` 且 `|a_p50| <= 7.0` 且 `b_p50 <= 5.0` | 银色 Pro / Pro Max、白色标准版 iPhone 17 |
| `pastel_or_mid` | 其余色系 | 鼠尾草绿、雾蓝、薰衣草紫、自然钛等中明度/柔和浅彩 |

- **可覆写范围**：每个色系桶下仅允许 `lighting`、`seams`、`iphone17` 三个子段，字段名与校验范围完全复用顶层规则。
- **合并行为**：标量直接覆盖；`lighting.face_strength_scale` 与顶层做字典浅合并（不丢失基础配置中其他面的系数）。

---

## 八、`post_qa`（自动化视觉像素自检：4 项主控 + 49 项阈值）

### 8.1 主控开关（4 项）

| 参数名 | 类型 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- |
| `enabled` | `bool` | `true` | 是否运行 Post-QA 像素自检（与 `pipeline.post_qa` 联动） |
| `render_boards` | `bool` | `true` | 是否为 `REVIEW` / `FAIL` 机生成定向视觉对比审查板 PNG |
| `strict` | `bool` | `false` | `true` 时将 `REVIEW` 视为门禁不通过 |
| `gate_auto_exit` | `bool` | `false` | `true` 时 `phone-texture auto` 在 Post-QA 判 `FAIL`（或 `strict` 下 `REVIEW`）返回退出码 `2` |

### 8.2 `post_qa.thresholds`（49 项分级阈值）

> 也可单独通过 `--qa-thresholds-json` 传入平铺 JSON，与主配置里的 `post_qa.thresholds` 自动合并。

#### A. 几何与 Alpha 形态硬失败门禁（13 项）

| 阈值键 | 默认值 | 校验范围 | 说明 |
| :--- | :---: | :---: | :--- |
| `plate_aspect_fail_min` | `0.43` | `0 ~ 500` | 正/背面宽长比下限（过窄判裁切/误抠） |
| `plate_aspect_fail_max` | `0.56` | `0 ~ 500` | 正/背面宽长比上限（过宽判带支架/背景残留） |
| `cap_aspect_fail_min` | `6.6` | `0 ~ 500` | 顶/底面长宽比下限 |
| `cap_aspect_fail_max` | `10.5` | `0 ~ 500` | 顶/底面长宽比上限 |
| `side_aspect_fail_min` | `13.0` | `0 ~ 500` | 左/右侧面长宽比下限 |
| `side_aspect_fail_max` | `22.0` | `0 ~ 500` | 左/右侧面长宽比上限 |
| `hole_inset_fail_px` | `40` | `1 ~ 100000` | 内缩安全区内部空洞像素数上限（检出抠破） |
| `hole_total_fail_px` | `150` | `1 ~ 100000` | 单面内部透明空洞总像素上限 |
| `plate_bot_prot_fail_px` | `11.0` | `0 ~ 500` | 正/背面底边异常凸出（未去净支架）像素上限 |
| `plate_wedge_fail_pct` | `12.0` | `0 ~ 500` | 正/背面楔形梯形畸变占比上限（%） |
| `plate_slope_fail_px` | `18.0` | `0 ~ 500` | 正/背面边缘明显斜率残留像素上限 |
| `frame_lip_fail_px` | `3.8` | `0 ~ 500` | 顶/底框中段支架唇残留厚度上限（px） |
| `frame_notch_fail_px` | `12.0` | `0 ~ 500` | 边框外轮廓缺口深度上限（px） |

#### B. 光照、端帽发黑、过曝与背面阴影门禁（19 项）

| 阈值键 | 默认值 | 校验范围 | 说明 |
| :--- | :---: | :---: | :--- |
| `endcap_chromatic_min_C` | `12.0` | `0 ~ 500` | 判定边框为“有彩色机身”的最低彩度门限 |
| `endcap_dark_fail_L` | `24.0` | `0 ~ 500` | 通用端帽相对中段偏暗上限（`ΔL`） |
| `endcap_dark_silver_tip_max_L` | `62.0` | `0 ~ 500` | 银/浅色端帽顶端绝对暗度触发上限（`L*`） |
| `endcap_dark_chroma_fail_L` | `17.5` | `0 ~ 500` | 有彩色端帽偏暗+失饱和联合检出的 `ΔL` 下限 |
| `endcap_dark_chroma_fail_C` | `11.5` | `0 ~ 500` | 有彩色端帽偏暗+失饱和联合检出的 `ΔC` 下限 |
| `endcap_dark_desat_fail_L` | `10.5` | `0 ~ 500` | 有彩色端帽强失饱和偏灰的 `ΔL` 下限 |
| `endcap_dark_desat_fail_C` | `15.0` | `0 ~ 500` | 有彩色端帽强失饱和偏灰的 `ΔC` 下限 |
| `endcap_charcoal_tip_max_L` | `20.0` | `0 ~ 500` | 彩色炭黑暗帽保底检出的顶端 `L*` 上限（QA-03） |
| `endcap_charcoal_fail_L` | `14.0` | `0 ~ 500` | 彩色炭黑暗帽相对中段 `ΔL` 下限（QA-03） |
| `endcap_charcoal_fail_C` | `7.0` | `0 ~ 500` | 彩色炭黑暗帽相对中段 `ΔC` 下限（QA-03） |
| `endcap_bright_fail_L` | `15.0` | `0 ~ 500` | 端帽相对中段过亮反冲上限（`ΔL`） |
| `overexp_w242_fail_pct` | `62.0` | `0 ~ 500` | 单面近白像素（`min(RGB) >= 242`）面积占比上限（%） |
| `overexp_w250_fail_pct` | `22.0` | `0 ~ 500` | 单面死白像素（`min(RGB) >= 250`）面积占比上限（%） |
| `back_shadow_pro_fail_L` | `6.5` | `0 ~ 500` | Pro/ProMax 背面镜头区阴影差上限（`ΔL`） |
| `back_rim_shadow_fail_L` | `19.0` | `0 ~ 500` | 背面外圈边沿阴影差上限（`ΔL`） |
| `back_shadow_std_fail_L` | `16.0` | `0 ~ 500` | 标准版背面阴影差上限（`ΔL`） |
| `lens_core_fail_L` | `28.0` | `0 ~ 500` | 镜头镜片核心被误提亮的绝对亮度上限（`L*`） |
| `lens_spread_fail_L` | `12.0` | `0 ~ 500` | 三摄三颗镜片间亮度离散度上限（`ΔL`） |
| `ccb_contrast_fail_L` | `6.0` | `0 ~ 500` | 凸台底边色差/台阶反差上限（`ΔL`） |

#### C. 色彩保真、高光发绿与跨面一致性门禁（10 项）

| 阈值键 | 默认值 | 校验范围 | 说明 |
| :--- | :---: | :---: | :--- |
| `clip_hue_min_C` | `18.0` | `0 ~ 500` | R 通道截断色偏检出的机身最低彩度 |
| `clip_hue_fail_pct` | `2.8` | `0 ~ 500` | 截断高光变绿/芥末黄像素占比上限（%） |
| `clip_da_p05_fail` | `-11.0` | `-80.0 ~ 0.0` | 截断高光区 `a*` 通道 `p05` 负向偏移下限 |
| `gy_hue_shift_min_a` | `18.0` | `0 ~ 500` | 橙/红橙边框高光发绿斑块检出的最低源图 `a*`（QA-04） |
| `gy_hue_shift_fail_pct` | `8.0` | `0 ~ 500` | 橙机压暗高光发绿斑块占比上限（%，QA-04） |
| `gy_da_p05_fail` | `-14.0` | `-80.0 ~ 0.0` | 橙机压暗高光区 `a*` 通道 `p05` 偏移下限（QA-04） |
| `cross_frame_fail_dL` | `22.0` | `0 ~ 500` | 四侧框间极端跨面明度断层上限（`ΔL`） |
| `cross_frame_fail_dE_ab` | `18.0` | `0 ~ 500` | 四侧框间极端跨面色度断层上限（`ΔE_ab`） |
| `raw_oxidized_dE_ab_exempt` | `8.0` | `0 ~ 500` | 原图已明显氧化偏色机型的跨面色差豁免门限 |
| `raw_wb_cast_review_chroma` | `null` | `1.0 ~ 50.0` 或 `null` | 可选：原图白底灯箱彩度超过此值时产出 `REVIEW` 告警（`null` 关闭） |

#### D. 侧框天线与批次级结构错位门禁（7 项）

| 阈值键 | 默认值 | 校验范围 | 说明 |
| :--- | :---: | :---: | :--- |
| `side_lag_min_batch_skus` | `5` | `2 ~ 100000` | 启用同批中位参考比对所需的最少 SKU 数量 |
| `side_lag_max_lag_permille` | `45` | `5 ~ 100000` | 互相关搜索的最大纵向滞后（千分比） |
| `side_lag_pro_fail` | `18` | `1 ~ 100000` | Pro/ProMax 侧框结构错位判 `FAIL` 门限（千分比） |
| `side_lag_pro_min_corr` | `0.8` | `0.1 ~ 1.0` | Pro/ProMax 侧框错位互相关置信度下限 |
| `side_lag_std_fail` | `28` | `1 ~ 100000` | 标准版 iPhone 17 侧框结构错位判 `FAIL` 门限（千分比） |
| `side_lag_std_min_corr` | `0.8` | `0.1 ~ 1.0` | 标准版侧框错位互相关置信度下限 |
| `antenna_misalign_fail_permille` | `4.5` | `1.5 ~ 25.0` | 单台背面边框天线与左右侧框天线归一化纵坐标偏差判 `FAIL` 门限（千分比，`side_antenna_misaligned`） |

---

## 九、高频场景配置模板（可直接复用）

### 模板 1：分色系精细运维（深蓝多提亮、银色防发灰、橙色稳色相）

```json
{
  "schema": "phone-texture-config/v1",
  "geometry": {
    "back_lens_max_shift_px": 12.0
  },
  "color_overrides": {
    "dark_anodized": {
      "lighting": {
        "strength_scale": 1.05,
        "face_strength_scale": { "back": 1.0, "bottom": 1.05 }
      }
    },
    "high_key_silver": {
      "lighting": {
        "high_key_max_effective_darken_L": 2.8
      }
    },
    "warm_saturated": {
      "seams": {
        "end_color_max_hue_shift_deg": 5.0
      }
    }
  }
}
```

### 模板 2：换新灯箱/强白底摄影棚（开启边缘去泛白 + 四边暗斑巡检 + 白平衡预警）

```json
{
  "schema": "phone-texture-config/v1",
  "geometry": {
    "alpha_edge_decontaminate_enabled": true,
    "alpha_edge_decontaminate_strength": 0.75
  },
  "lighting": {
    "rear_rim_spots_sides": ["top", "bottom", "left", "right"]
  },
  "post_qa": {
    "thresholds": {
      "raw_wb_cast_review_chroma": 8.0
    }
  }
}
```

### 模板 3：CI / 生产回填严格门禁模式

```json
{
  "schema": "phone-texture-config/v1",
  "pipeline": {
    "verify_slot_consistency": true,
    "fail_fast_slots": false,
    "jobs": 4
  },
  "post_qa": {
    "enabled": true,
    "render_boards": true,
    "strict": false,
    "gate_auto_exit": true
  }
}
```
