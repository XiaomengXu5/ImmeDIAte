# Orbitrap Astral 实时伴随式 GPU-DIA 搜库引擎（RT-GPU-DIA）v2.1 工程技术规格书

> **版本状态**：`v2.1`（完成 Pre-Flight Code & Spec Review 终审，合入工程/法务/硬件核心补丁与底层边界条件加固）  
> **目标平台**：高通量 **Thermo Orbitrap Astral（180–300 SPD，5–8 min，2 Th / 可变窗 – 3 ms nDIA，兼容有无 FAIMS Pro Duo）** 多机大队列平台  
> **核心出口**：锚定标准胰酶切大队列的两大行业刚需——  
> 1. **实时物理因果质控与安全闭环止损（Zero-Waste Acquisition）**：单针结束 **`15–25 秒`内**完成 8,000+ 蛋白定量与四路物理故障归因，兼容有无 FAIMS 离子源，带硬件防呆熔断器，区分“立刻停机（堵针/PEG）”与“继续跑并在队尾限次补打（漏吸）”；  
> 2. **大队列零等待与临床增量扩容（Zero-Wait & Frozen-Reference Incremental Cohort）**：队列结束 **`1–2 分钟`内**零重读 `.raw` 输出全队列终稿矩阵（与 DIA-NN 2.x 相关性 $R > 0.985$，Entrapment 实测 FDP $\le 1\%$），支持跨月临床增量并库、历史报告冻结不变与漂移预警。

---

## 一、开源复用边界与 Clean-Room 法务红线

- **清晰依赖合规与 MITNC-1.0 发布**：项目本体以 `MIT + NO CLAUDE License (MITNC-1.0)` 许可发布；外部运行/构建依赖仅采用标准 OSI 开源组件（`AlphaPeptDeep`、`DirectLFQ`、`AlphaKraken`、`Polars`、`PyTorch`、`Triton`）。
- **Clean-Room 隔离原则**：任何附带 Mandatory Grant-Back 等非标准附加条款的第三方源可用搜索引擎，仅允许在独立沙箱中作为外部黑盒 Benchmark 对照运行，严禁参考、复制或链接其任何源码。
- **厂商 SDK 合规原则**：Thermo `RawFileReader` 仅通过 `.NET 8` 官方 NuGet 包在编译期拉取，仓库内不存放任何厂商二进制 `.dll`，运行期需显式传入 `--accept-thermo-license`。

---

## 二、模块 1：底层数据解耦、Astral 兼容避坑与 `/dev/shm`（`.csrbin`）零拷贝协议

### 1. 五大工程防线
1. **双重落盘校验**：Xcalibur Post-Acquisition Hook / 文件稳定校验 + `rawFile.InAcquisition == false && !rawFile.IsError`。
2. **多线程安全读取**：通过 `RawFileReaderFactory.CreateThreadManager(path)` + 线程私有 `CreateThreadAccessor()` 并发解码。
3. **混合分析器（FTMS + ASTMS）兼容回退**：优先读取 `GetCentroidStream(scan, false)`；若为空但 `scanStats.IsCentroidScan == true`（或无 FT 标签流），自动回退读取 `GetSegmentedScanFromScanNumber(scan, scanStats)`。
4. **动态隔离窗边界表 `bucket_bounds`**：严禁硬编码 `(mz - 380) / 2`。从扫描头动态提取唯一隔离窗 `[iso_lo, iso_hi]`，重叠窗下前体按最近窗口中心 `argmin_b |prec_mz - 0.5*(lo_b + hi_b)|` 唯一归桶。
5. **87 列（`86 + 1` 哨兵）`16 Da uint16` 粗格索引**：覆盖 `150–1526 m/z` 共 86 个 `16 Da` 粗格，第 87 列存放单谱总峰数哨兵，彻底消除末格 `b + 1` 越界，并支持 `[bin_lo, bin_hi + 1)` 跨粗格边界零漏峰查找。

### 2. 二进制布局规范（`RTDIAV21`，64-Byte 对齐）
详见 [`protocol/shm_header_v21.h`](../protocol/shm_header_v21.h)。同一个二进制结构同时兼容：
- **开发/云端文件模式**：`sample.csrbin`（`mmap` + `pin_memory()`）；
- **生产环境环形共享内存模式**：`/dev/shm/rtdia_slot_k`（`cudaHostRegister` + Unix Domain Socket 16 字节消息屏障）。

---

## 三、模块 2：Triton `[16×16]` 双趟无溢出融合核与 MS1 伴随微核

1. **8 min 窄峰积分铁律**：寻峰定位采用 `[0.25, 0.5, 0.25]` 轻量平滑找 `Top-3` 局部极大值扫描号 `(a0, a1, a2)`；**碎片定量严格使用未平滑原始强度积分**。
2. **500 锚点 RANSAC 二维 `(RT, ppm)` 校准**：拟合单调 RT 映射与质量偏移，动态收紧容差至 `±4–5 ppm`（MS2）/ `±2.5 ppm`（MS1）；高置信锚点 `< 80` 时 `0.5 s` 内安全短路至 QC 模块。
3. **双趟零溢出流式内核（`[BLOCK_P=16 × BLOCK_F=16]`，256 线程）**：
   - 全桶通过 `block_to_bucket[bid]` 单次发射；
   - `f_offs < 12` 掩码使 12 条碎片在同一半 Warp 内单轮 `tl.sum(..., axis=1)` 完成点积归约；
   - **Pass 1** 用 3 个滑动标量寄存器定位 `Top-3` 顶点整数下标；**Pass 2** 在 L1/SRAM 热缓存内对 `|s - a_k| <= 2` 做掩码累加，彻底杜绝动态下标导致的 Local Memory Spill（验收标准：`compiled_kernel.n_spills == 0`）；
   - 紧接 `1.5 ms` `ms1_apex_verify_kernel` 提取 `M-1`、`M0/M+1/M+2` 同位素一致性与 `ms1_area_m0`。

---

## 四、模块 3：定量精度铁律与对称 `.gpuquant` 协议

1. **Stage 1 库比例补偿**：剔除 $r < 0.7$ 受干扰碎片后按 $\hat{Q}_{\text{stage1}} = \sum_{i \in \text{clean}} I_i^{\text{raw}} / \sum_{i \in \text{clean}} L_i$ 补偿。
2. **对称 1:1 Target/Decoy `Top-3 Apex Sketching`**：Target 与伪反转 1:1 Decoy 以完全对称门槛（`≥ 2` 非零匹配碎片）保存 `Top-3` 候选峰的 32 维扁平 `float16` 特征与校准 RT（Decoy 定量面积置零，RLE+Zstd 零体积膨胀），并将本针校准参数写入 Parquet Key-Value Footer。
3. **Stage 2 终稿引擎**：对称 RT 收紧多峰选择 + Global Picked-Protein Group FDR + 全队列一致洁净碎片子集 + `DirectLFQ` / GPU Batched Cholesky `MaxLFQ` / 临床 `Frozen-Reference + Bridging QC + Mahalanobis Drift` 门控。

---

## 五、模块 4：FAIMS 兼容四路物理因果 QC 与安全熔断器

- 利用每针 `0.0–0.8 min` 进梯度前平衡段自适应学习持久化溶剂背景离子簇，联立 `% MS1 scans at MaxIIT`、进样压力脉冲 `ΔP_inject`、PEG 等间距峰与漏切/氧化指标，精准区分：**① 喷针堵塞/断喷（停机）**、**② 单孔漏吸/空瓶（不停机、限补 1 次）**、**③ PEG/去垢剂污染（停机插强洗）**、**④ 柱老化 vs. 前处理异常**、**⑤ Blank 洗针残留率监控**。
- **安全熔断器**：单孔最多补打 1 次；连续 2 孔判为“漏吸”自动升级为“进样器堵塞”紧急暂停队列。
