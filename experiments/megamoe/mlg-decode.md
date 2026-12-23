# MLG 模型接入与验证

## 分层混跑

在同一进程、同一 wheel 中使用同一个 `SymmBuffer`。模型参数为 H7168、I3072、E576、TopK8、一个 FP8 共享专家。固定各 rank 的输入行数，使用 MTE、`mma_type="fp8xfp4"`、`activation="swiglu_soft_clamp"` 和 `mixed_a4w4=True`。路由权重在 GMM2 后应用。按两种精度的独立工作区和通信窗口预算显存。

1. 在图捕获前，所有 rank 以相同顺序调用 `prepare(B)` 和 `prepare_a4(B)` 预热将用到的批次。容量至少覆盖实际传入的最大行数，包含图填充。
2. 每层更新 `x`、`x_sf`、`topk_idx`、`topk_weights` 的前 B 行及对应权重。A8 层沿用原调用。A4 层仍需 FP8 共享输入，另更新 `x_A4` 和 `x_A4_sf`，路由权重用 `transform_mlg_a4_weights` 转换。
3. 两者均调用 `fp8_fp4_mega_moe`，设置 `activation="swiglu_soft_clamp"`、`activation_clamp=7.0`。仅 A4 层传 `y_fp4=buf.x_A4[:B]`，不用 `x`、`timer` 或累计统计。输出为独立的 BF16 `y`。

## Decode 选择

[SelectMlgDecode](csrc/kernels/mega_moe/quantized/common/mega_moe_peermem.hpp) 按算子实际输入行数 B 选择，不能直接用模型请求并发数判断。EP64、每卡 9 个专家、32 AIC 和 64 AIV 的 A8W4 模型在满足上述形状、固定行数及 MTE rail 条件时，允许 **1 ≤ B ≤ min(256, 每卡容量)**。短路由每个索引占 11 位，TopK8 时最大索引为 2047。容量不再限于 3072。大批次切换到非 rail 协议时仍保留同一窗口内的计数及 rail 空间，避免移动输入和归并区域。所有 rank 必须使用相同构建。

超出专用路径范围的有效输入沿用通用计划。EP8、16、32 不进入 EP64 的专用调度。N111 的路由 GMM1 双槽 UB 优化独立判断，保留 GM 回退。A4W4 走独立计划。

## 路由前乘预取试验

独立 A8W4 模型保持 `route_weight_before_quant=True`。EP64 MLG Decode 中，单个路由切片有 1 至 96 行且元数据已发布时，先取得激活 UB 使用权并读取路由权重，再等待 GMM1 的 FIX 完成。阈值按切片行数判断，模型 BS 可以大于 96。多段切片和后乘沿用原等待顺序，无需调整容量或路由。上文混跑使用后乘，不触发本项。

本版仅做离线检查，未验证设备事件可见性、精度、性能或频率。复测时用不等权和偏斜路由让专家跨越 95、96、97 行，交替短批与长批，验证无陈旧值或挂起。EP128 仅白盒。

## 验证边界

|版本|范围|证据|
|---|---|---|
|N111 放宽选择条件前|EP8、16、32、64|同一 wheel 的 A8W4 合成用例，容量 3072，BS 24、32、64、96、128、256、512、768、1024、2048、3072。各 EP 的混跑另以容量 96 验证 142 步|
|N111 放宽选择条件前|EP8 服务联调|裁剪 E72、均衡路由、A8W4、MTP5，C4、8、16、20 完成，C32 因 KV 容量未取得稳态。C16 仍观察到低频|
|本次放宽选择条件|EP64 主机测试|13 档容量逐行覆盖 0 到容量加一，检查分支、索引和非目标配置回退。新增 BS、容量跨 3072、频率与整网精度仍需上板验证|
|EP128|仅白盒|576 个专家不能均分至 128 卡。混跑入口尚未实现填槽与路由映射，未上板|

建议在同一 EP64 会话上复测 BS 1、7、48、96、120、192、255、256、257 再回 48，分别使用容量 3072 和 4096。比较参考输出和混跑重放，检查长短批次切换与逐卡频率。

主机选择测试无需占卡。在本目录加载 CANN 9.3.0 环境后执行

```bash
C="$ASCEND_HOME_PATH"
g++ -std=c++17 -I"$C/include" -I"$C/include/op_common" \
    -I"$C/compiler/tikcpp/tikcfw" -I"$C/compiler/tikcpp/tikcfw/impl" \
    -I"$C/compiler/tikcpp/tikcfw/interface" -I"$C/aarch64-linux/ascendc/include/highlevel_api" \
    tests/test_mlg_decode.cpp -o /tmp/test_mlg_decode
/tmp/test_mlg_decode
```
