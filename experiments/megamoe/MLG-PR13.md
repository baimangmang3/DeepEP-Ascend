# MLG 模型接入与候选验证

候选基于 [Ascend/DeepEP PR #13](https://github.com/Ascend/DeepEP/pull/13) 的 `f19a3230f516ba226e03f1781dd313a99b63b824`。保留 Hybrid LL 的分发、面板流水、回传及普通 Wave 路径。与原生 MLG `1c70722` 分支独立，不叠加 TileLang 试验。先做同模型对照，暂不替换服务。

## 环境和安装

在独立的 Linux aarch64、Ascend 950、CPython 3.12 环境使用与构建一致的 torch 2.13.0、torch-npu 2.13.0 和 CANN 9.3.0。加载匹配的 CANN 环境和驱动。随包提供原生扩展及 SHMEM，运行无需另编 CATLASS。清理外部 SHMEM 预加载和旧源码 PYTHONPATH。和历史包的分发名相同，不能在同一环境混装或复用旧进程。切回时恢复整套原镜像和 wheel 并重启进程。

在交付目录执行以下主机检查。安装命令只用于已装齐框架依赖的独立环境。

```bash
sha256sum -c SHA256SUMS
python -m pip install --no-index --no-deps --force-reinstall ./*1mlgpr13f19a323*.whl
python check_install.py
```

扩展协议 16。先导入框架，再加载包内 SHMEM、设备库及 DeepEP 扩展。主机检查打印实际加载位置，若指向历史包或外部 libshmem，请先退出该进程排查。

## 模型与输入

本候选对齐 H=7168、I=3072、576 个逻辑路由专家、TopK=8，每卡 1 个 FP8 共享专家，SwiGLU soft clamp=7。A8W4 与 A8W8 共用 wheel，分别创建会话。A8W4 量化前乘需与模型配置完全一致。LL 与 Wave 的 MLG 前乘路径均按 BF16 舍入激活，再用 FP32 乘路由权重、量化。共享激活做相同舍入，不乘路由权重。不能为了命中 LL 改动模型原有乘权语义。A8W8 使用普通 MX Wave，前乘关闭。未给 A4W4 新增 soft clamp。

```python
from deep_ep_experimental.megamoe.mlg_inference import MlgInference

# 各 rank 按相同顺序初始化。在图外完成权重准备和实际前向预热。
moe = MlgInference(ep_group, "A8W4", capacity=256, preweight=True, clamp=7.0)
local_ids = moe.layout.local_expert_ids(ep_group.rank())
layer = moe.prepare_layer(w1_pair, w2_pair, shared_w1_pair, shared_w2_pair)
moe.prepare(common_bs)
y = moe.forward(layer, x, x_sf, ids, gates, padded_bs=common_bs, check=True)
print(moe.buffer.uses_ll, moe.buffer.last_launched_ll, moe.buffer.last_launched_backend)
# 稳态重复使用 layer，图内关闭 check。所有请求结束后，各 rank 同序销毁。
moe.destroy()
```

- 先按 local_ids 读取本卡路由专家。权重对为原始 ND 权重与 E8M0 scale。两层 (N,K) 分别为 (6144,7168)、(7168,3072)。FP4 为 int8/uint8 [E_local,N,K/2]，FP8 为 E4M3FN [E_local,N,K]，scale 为 [E_local,N,K/64,2]。共享的 E_local=1。禁止将上一版本的 NZ 或已重排权重作为 ND 输入。
- x 为 E4M3FN [B,7168]，x_sf 为 E8M0 [B,224]，ids 为 int32 [B,8]，每行是互异的全局逻辑 ID 0 至 575。gates 为 FP32 [B,8]，输出 BF16 [B,7168]。各输入放在当前 rank 的设备上。
- 每层只准备一次。LL 面板缓存在对应层，首次调用会额外转换和占用显存，需逐层预热并检查整模峰值。换权或修改 scale 时用原始权重新 prepare_layer，更新引用并重新预热。禁止在途修改，推理张量可能没有版本计数。
- 每步各 rank 预先约定相同的正数 common_bs。若一张卡 93、另一张 104，取组内最大值 104，短卡补零，返回本卡有效行。空 rank 也要参与，全部为空时各卡一致跳过。check=True 有同步，只用于图外调试。

## 路径选择与容量

- A8W4 前乘、固定补齐行数、EP8/16/32/64、capacity ≤1024 才可申请本候选 LL。设置 DEEPEP_MEGAMOE_BACKEND=auto。跨机每机 8 卡，须满足设备、UDMA、HCCL 组与 rank 顺序及资源要求，使用 DEEPEP_MEGAMOE_RESOURCE_MODE=dedicated。单机还受上游后端选择影响。强制 mte 会禁用 LL，可作同代码 Wave 对照。
- 建议 Decode 使用 capacity=256。设置 4096 即使实际 BS96 也走 Wave。超容量的正 BS 会按相同分块调用，如 4096/256 是 16 次。Prefill 可另建 Wave 会话，按显存选择容量。EP64 A8W4 前乘 capacity=4096 的工作区上界约 72.9 GiB/卡，另有模型、通信及缓存开销。容量检查不代表可分配。
- uses_ll 表示窗口已注册，last_launched_ll 仅代表最后一次实际调用。逐档单块复核并核对 profiler 内核，不能用窗口状态代替命中。LL 不满足条件时检查 Wave 路径，注册或初始化错误需直接排查。
- EP128 仅白盒，Decode BS≤2048。每机 36 个真实专家，前四卡各 5 个、后四卡各 4 个。每卡补齐 5 个物理槽，共 640 槽。封装映射逻辑 ID，填充槽不参与路由。不要将 640 当作模型逻辑专家总数，也不要用普通 576 等分 benchmark 验证此档。

## 原适配版的离线验证

- 314 项 MegaMoE 主机测试和 21 项加载器测试通过。隔离安装、包内 SHMEM、扩展导入、主机容量接口通过。未执行 NPU 工作负载。
- CPU 白盒使用窄张量及模拟前向检查形状、补齐、分块、专家映射，使用实际 H/I 调用主机容量接口。EP8/16/32/64 两种精度覆盖 BS 1、7、16、23、24、32、48、64、96、120、128、192、255、256、257、512、768、1024、2048、3072、4096。EP128 截至 2048。共 206 组，满行、少一行、空 rank 合计 618 次检查。交付目录中 whitebox13.csv 和 sizing13.csv 分列封装与容量结果，LL 请求值仅用于估算。

## MLG 面板双缓冲开发版

A8W4 前乘、soft clamp、Hybrid LL 路径下，对实际 BS 65 至 128 且有效行数不超过 128 的上投影面板，两个原有 64 KiB 槽按全任务序号交错使用。AIC 和 AIV1 采用相同序号，包含中间的 GMM2。超过 128 行的热专家仍用上下半块。保留原有 FIX 完成及 UB 归还协议。没有新增模型参数，权重格式、量化、精度和 workspace 接口保持不变。

重复测试请以同一进程配置、同输入对照父版 e21f513。固定 EP64、BS96、capacity=256、A8W4 前乘、均衡路由，PyTorch 2.13.0，每次清 L2 并跨卡对齐，取 64 卡最慢值。独立两轮每轮 2 块，每块预热 10 次、采样 30 次，timer 关闭。父版 LL 的 P50/P95 为 223.9950/226.9203 µs，开发版为 219.7045/223.0679 µs。开发版数据来自替换同一 wheel 内单独重编的设备库。每卡抽查 8 行，逐卡通过重复前向，输出摘要与父版一致。不能外推为整网或其他形状性能。

### 本轮回归边界

- EP64 A8W4 前乘 BS96 的两轮计时输出逐卡摘要一致。以第一轮 64 卡输出离线复算全部 6,144 行 CPU 参考，逐行相对 L2 最大 0.6425%，P99 0.1787%，2% 门限内全部通过。
- 以相同内核重新编译完整 wheel，在 EP16 和 EP32 分别使用同一 A8W4 前乘会话和 capacity=256。BS 1、16、32、64、65、93、96、104、127、128、129、192、256、257、512，另测 BS96 随机和热专家，再回到均衡。104 档用不同 rank 的 93 和 104 行补齐，257 和 512 行使用多块。18 组逐卡输出重放一致，每次每卡固定一行对 CPU 参考，最大相对 L2 在 EP16 为 0.0561%，在 EP32 为 0.1725%。最后一块均命中 LL。这组未计时。
- 该 wheel 的 Python 封装在 PyTorch 2.13 上另做 CPU 自检，模拟通信与底层执行，覆盖 A8W4/A8W8、EP8/16/32/64/128、跨容量、空 rank 和虚槽。EP128 只做白盒，未上板。尚未完成的设备验证包括 EP8、A8W8、4096 容量和整网。不要用 CPU 自检或单算子结果替代模型验证。
