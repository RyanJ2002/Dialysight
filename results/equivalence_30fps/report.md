# CPU / Hailo 等價驗證

- CPU dump：`results\equivalence\cpu.json`（9019 frames）
- Hailo dump：`results\equivalence\hailo.json`（9019 frames）
- 影片：`data\clips\demo.mp4`，30.00 fps，720x1280

## 結論

✅ **事件完全一致**：兩邊都是 3 次警報，起始時間最大差 0.23 秒。

關鍵點層存在 INT8 量化造成的像素級差異（見下），事件層不受影響。

## 第一層　關鍵點

| 項目 | 值 |
|---|---|
| 比較的關鍵點數 | 153,323 |
| 兩邊都有效 | 148,682 |
| 有效性翻轉 | 136（0.089%）|

| 位移 | 中位數 | p95 | 最大 |
|---|---|---|---|
| 全 17 點 | 7.91 px | 21.49 px | 444.02 px |
| 特徵用 6 點 | 9.52 px | 22.03 px | 444.02 px |

> 特徵用 6 點 = 右腕、右肩、右肘、左肩、左髖、右髖。全 17 點的平均會被臉部細節稀釋，但事件只由這 6 點決定。

## DialySight（`default.yaml`）

### 第二層　特徵

| 項目 | 中位數 | p95 | 最大 |
|---|---|---|---|
| 平滑後特徵值 | 0.002163 | 0.013055 | 0.14657 |
| 相對基準偏離量 | 0.001827 | 0.016751 | 0.137865 |

### 第三層　事件

- CPU **3** 次（慢 1 / 快 2）
- Hailo **3** 次（慢 1 / 快 2）
- 配對成功 3 組，起始時間最大差 **0.23 秒**

| 通道 | 特徵 | CPU 起始 | Hailo 起始 | Δ起始 | Δ峰值 |
|---|---|---|---|---|---|
| fast | arm_displacement | 137.37 | 137.14 | 0.23 | 0.017 |
| fast | arm_displacement | 276.41 | 276.48 | 0.07 | 0.0134 |
| slow | arm_displacement | 277.11 | 277.11 | 0.0 | 0.0154 |

## 對照組（`baseline.yaml`）

### 第二層　特徵

| 項目 | 中位數 | p95 | 最大 |
|---|---|---|---|
| 平滑後特徵值 | 0.002508 | 0.014222 | 0.164579 |
| 相對基準偏離量 | 0.002585 | 0.016729 | 0.15867 |

### 第三層　事件

- CPU **29** 次（慢 29 / 快 0）
- Hailo **37** 次（慢 37 / 快 0）
- 配對成功 24 組，起始時間最大差 **0.77 秒**

| 通道 | 特徵 | CPU 起始 | Hailo 起始 | Δ起始 | Δ峰值 |
|---|---|---|---|---|---|
| baseline | arm_displacement | 136.11 | 136.11 | 0.0 | 0.0248 |
| baseline | arm_displacement | 136.37 | 136.37 | 0.0 | 0.0219 |
| baseline | arm_displacement | 137.14 | 137.11 | 0.03 | 0.0408 |
| baseline | arm_displacement | 138.07 | 138.37 | 0.3 | 0.0641 |
| baseline | arm_displacement | 143.67 | 143.41 | 0.26 | 0.0321 |
| baseline | arm_displacement | 144.37 | 144.41 | 0.04 | 0.0011 |
| baseline | arm_displacement | 144.51 | 144.57 | 0.06 | 0.006 |
| baseline | arm_displacement | 164.91 | 164.84 | 0.07 | 0.0261 |
| baseline | arm_displacement | 165.91 | 165.94 | 0.03 | 0.0135 |
| baseline | arm_displacement | 167.24 | 167.28 | 0.04 | 0.0154 |
| baseline | arm_displacement | 168.74 | 168.81 | 0.07 | 0.0003 |
| baseline | arm_displacement | 168.88 | 168.88 | 0.0 | 0.0299 |
| baseline | arm_displacement | 169.58 | 169.54 | 0.04 | 0.0458 |
| baseline | arm_displacement | 172.84 | 173.28 | 0.44 | 0.0151 |
| baseline | arm_displacement | 177.48 | 177.48 | 0.0 | 0.0039 |
| baseline | arm_displacement | 177.64 | 177.71 | 0.07 | 0.0506 |
| baseline | arm_displacement | 177.91 | 178.11 | 0.2 | 0.0024 |
| baseline | arm_displacement | 178.11 | 177.34 | 0.77 | 0.0308 |
| baseline | arm_displacement | 186.24 | 186.24 | 0.0 | 0.0075 |
| baseline | arm_displacement | 186.68 | 186.74 | 0.06 | 0.0198 |
| baseline | arm_displacement | 186.84 | 186.84 | 0.0 | 0.0415 |
| baseline | arm_displacement | 276.41 | 276.48 | 0.07 | 0.0049 |
| baseline | arm_displacement | 277.01 | 276.98 | 0.03 | 0.0097 |
| baseline | arm_displacement | 295.15 | 295.28 | 0.13 | 0.009 |

**只有 CPU 偵測到：**

- baseline/arm_displacement @ 138.54s （峰值 0.1603）
- baseline/arm_displacement @ 150.04s （峰值 0.1581）
- baseline/arm_displacement @ 150.17s （峰值 0.1572）
- baseline/arm_displacement @ 169.74s （峰值 0.2151）
- baseline/arm_displacement @ 187.14s （峰值 0.1798）

**只有 Hailo 偵測到：**

- baseline/arm_displacement @ 136.61s （峰值 0.1678）
- baseline/arm_displacement @ 137.01s （峰值 0.2143）
- baseline/arm_displacement @ 137.27s （峰值 0.2228）
- baseline/arm_displacement @ 142.31s （峰值 0.2029）
- baseline/arm_displacement @ 142.51s （峰值 0.2183）
- baseline/arm_displacement @ 143.21s （峰值 0.1853）
- baseline/arm_displacement @ 143.34s （峰值 0.2147）
- baseline/arm_displacement @ 144.74s （峰值 0.1937）
- baseline/arm_displacement @ 164.48s （峰值 0.1686）
- baseline/arm_displacement @ 165.04s （峰值 0.1766）
- baseline/arm_displacement @ 166.01s （峰值 0.1982）
- baseline/arm_displacement @ 170.91s （峰值 0.198）
- baseline/arm_displacement @ 277.05s （峰值 0.1635）

