# POD MLG timing on DeepEP

The opt-in Ascend C path uses POD timer v11 from release/v0.1.0 (d488218), adapted for SHMEM. Use a fresh tensor from `buf.allocate_timer(bs=96)`. Pass `timer=None` for performance runs. Sync the stream before reading device timestamps. Clear a reused timer before the final diagnostic replay so that old slots cannot appear as new observations.

```python
from deep_ep_experimental.megamoe.timer.pod_mlg import export_trace
torch.npu.synchronize()
export_trace(timer.cpu().numpy().reshape(-1), "./trace", rank=rank)
```

The dedicated decoder also reads v9 captures. Each logical block uses one AIC and two AIV lanes. The decoder resolves dispatch against the publishing lane and identifies the input block for each GMM wait. SwiGLU ends at the producer's readiness publication. AIV_COMBINE_BLOCK covers local MTE row submissions. AIV_COMBINE_URMA_SEND spans a remote SHMEM put. AIV_COMBINE_CQE_WAIT covers an existing QP quiet. AIV_COMBINE_MTE_DRAIN measures the existing MTE drain before reusing UB. AIV_COMBINE_MTE_PREFIX applies only to explicit prefix publications. Sentinel mode can have zero such records.

These spans can overlap. No extra MTE drain, remote completion or checkpoint is issued to time an individual block. Compare the median of the per-invocation maximum across ranks with timing disabled. Report instrumented overhead separately. The conventional W4A8 decoder remains available for the default backend.
