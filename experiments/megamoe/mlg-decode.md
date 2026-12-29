# MLG 模型接入与验证

## 分层混跑

在同一进程、同一 wheel 中使用同一个 `SymmBuffer`。模型参数为 H7168、I3072、E576、TopK8、一个 FP8 共享专家。固定各 rank 的输入行数，使用 MTE、`mma_type="fp8xfp4"`、`activation="swiglu_soft_clamp"` 和 `mixed_a4w4=True`。路由权重在 GMM2 后应用。按两种精度的独立工作区和通信窗口预算显存。

1. 在图捕获前，所有 rank 以相同顺序调用 `prepare(B)` 和 `prepare_a4(B)` 预热将用到的批次。容量至少覆盖实际传入的最大行数，包含图填充。
2. 每层更新 `x`、`x_sf`、`topk_idx`、`topk_weights` 的前 B 行及对应权重。A8 层沿用原调用。A4 层仍需 FP8 共享输入，另更新 `x_A4` 和 `x_A4_sf`，路由权重用 `transform_mlg_a4_weights` 转换。
3. 两者均调用 `fp8_fp4_mega_moe`，设置 `activation="swiglu_soft_clamp"`、`activation_clamp=7.0`。仅 A4 层传 `y_fp4=buf.x_A4[:B]`，不用 `x`、`timer` 或累计统计。输出为独立的 BF16 `y`。

## Decode 选择

[SelectMlgDecode](csrc/kernels/mega_moe/quantized/common/mega_moe_peermem.hpp) 按算子实际输入行数 B 选择，不能直接用模型请求并发数判断。EP8、16、32、64 的 576 专家布局，在满足 H7168、hidden_dim6144、TopK8、一个 FP8 共享专家、A8W4、固定 token count、32 AIC、64 AIV 和 MTE rail 条件时，允许 **1 ≤ B ≤ min(1024, 每卡容量)**。四种映射分别是每卡 72、36、18、9 个专家。所有 rank 必须使用相同构建。

Decode 的计数表统一使用 source-major MTE 布局。EP64 且 B×TopK≤2048 时继续使用 11 位双路由内联编码。EP8、16、32 以及 EP64 的更大 BS 使用普通 GM route 表，并跳过 EP64 专用的 pair-count 恢复和 clipped single-interval 读取。这样 BS1024 仍能进入 MLG，同时不会把 EP64 的计数布局套到其他 EP。

MLG 的 routed-GMM1 双槽 UB 优化由 `UseMlgG1Wave` 独立选择，四种 EP 在 **1 ≤ B ≤ 1024** 时均可进入。单个专家 tile 超过双槽 UB 的 96 行容量时，`RoutedG1Ub::Direct` 自动回退到原有 GM 读路径。A4W4 走独立计划。

## 验证边界

|版本|范围|证据|
|---|---|---|
|N111 放宽选择条件前|EP8、16、32、64|同一 wheel 的 A8W4 合成用例，容量 3072，BS 24、32、64、96、128、256、512、768、1024、2048、3072。各 EP 的混跑另以容量 96 验证 142 步|
|N111 放宽选择条件前|EP8 服务联调|裁剪 E72、均衡路由、A8W4、MTP5，C4、8、16、20 完成，C32 因 KV 容量未取得稳态。C16 仍观察到低频|
|本次放宽选择条件|EP8、16、32、64|主机白盒逐行覆盖 13 档容量，检查四种专家映射在 BS1024 命中、BS1025 回退，并检查 EP64 内联路由边界与普通 GM route 回退。|
|本次 MLG Wave 入口放宽|EP8、16、32、64|主机白盒覆盖四种 576 专家映射，BS1024 命中、1025 回退，并检查 variableTokenCounts、路由权重预取和错误形状回退。设备侧四 EP 的精度、timer 和性能仍需上板验证|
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
