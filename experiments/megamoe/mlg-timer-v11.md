# Low-overhead W4A8 profiling

The wave scheduler keeps the native DeepEP slot layout and adopts the passive observation boundaries from POD release/v0.1.0 (d488218). It already observes existing Dispatch and SwiGLU synchronization, GMM waits and FIX drains. Keep the same publications and waits when tracing. The four new events separate submission from completion.

| Event | Native boundary |
| --- | --- |
| AIV_COMBINE_URMA_SEND | SHMEM batch submission or final ordered marker submission. Deferred rows stay in the outer ISSUE span. A batch may cross experts, so only the submitting wave is tagged. |
| AIV_COMBINE_CQE_WAIT | Existing SHMEM quiet for posted queues |
| AIV_COMBINE_MTE_PREFIX | Direct publication of an epoch to a peer without a posted batch |
| AIV_COMBINE_MTE_DRAIN | Existing Combine row-buffer drain |

AIV_COMBINE_WAIT still records input dependencies. AIV_COMBINE_ISSUE includes the peer work it schedules. Do not add nested spans. No timing-only barriers, checkpoints or queue drains are required. Call `buf.allocate_timer(bs=bs)` with the current wheel. The host decoder accepts both historical 16- and 31-family traces and the new 35-family layout. The new format requires the matching device and host package. Timing off remains the benchmark reference.

The A8W4 launcher follows eefa28a and selects an inactive compile-time timer for a null trace pointer. Trace-on and trace-off use the same scheduling and communication policy. The measured difference includes the cost of using the instrumented specialization.
