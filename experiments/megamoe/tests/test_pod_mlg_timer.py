# Adapted from POD timer v11 (d488218). See csrc/kernels/mega_moe/pod_mlg/LICENSE.POD.
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory


TIMER_MODULE = Path(__file__).resolve().parents[1] / 'python/deep_ep_experimental/megamoe/timer/pod_mlg.py'
spec = importlib.util.spec_from_file_location('megamoe_timer', TIMER_MODULE)
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class Raw:
    """Sparse stand-in for the full device tensor."""

    def __init__(self):
        self.data = {}
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.COUNTERS_PER_CORE
            self.data.update({
                base: 1000,
                base + 1: 6000,
                base + timer.VERSION_OFFSET: timer.TIMER_PROTOCOL_VERSION,
            })

    def __len__(self):
        return timer.TOTAL_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def event(self, lane, family, start, end, count=1, tile=0, rows=1, n=0, phase=0, pairs=0, urma=False, shared=False):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end
        if family in timer.WORK_FAMILIES:
            tag = timer.WORK_TAG_BASE + (lane // 3) * timer.WORK_TAGS_PER_CORE + timer.WORK_FAMILIES.index(family) * timer.MAX_DYNAMIC_ITER
            self.data[tag] = tile | n << 24 | rows << 40 | phase << 50 | pairs << 52 | int(urma) << 56
        if family in timer.OBS_FAMILIES:
            group = (lane // 3) * len(timer.OBS_FAMILIES) + timer.OBS_FAMILIES.index(family)
            self.data[timer.OBS_TAG_BASE + group * timer.MAX_DYNAMIC_ITER] = ((tile + 1) << 1) | shared
        if family in timer.TAG_FAMILIES:
            tag = timer.N_TIMING_COUNT_END + lane * timer.TAGS_PER_CORE + timer.TAG_FAMILIES.index(family) * timer.MAX_TAGGED_ITER
            self.data[tag] = (tile + 1) * 2 + rows - 1


class TimerTests(unittest.TestCase):
    def test_export_preserves_lanes_ranges_and_event_kinds(self):
        raw = Raw()
        raw.event(0, 'AIC_SHARED_GMM1_ISSUE', 1500, 2000)
        raw.event(0, 'AIC_GMM1_WAIT', 3800, 4100, tile=7)
        raw.event(3, 'AIC_GMM1_WAIT', 3900, 4200, tile=7)
        raw.event(3, 'AIC_GMM2_WAIT', 3300, 4000, tile=6)
        raw.event(6, 'AIC_GMM2_WAIT', 2000, 2100, tile=0, shared=True)
        raw.data[4], raw.data[5] = 1050, 1100  # Fixed AIC_METADATA_WAIT.
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        raw.event(2, 'AIV_DISPATCH_SYNC', 3800, 3870, tile=7)
        raw.event(2, 'AIV_DISPATCH_BLOCK', 3250, 3900, tile=7, rows=8, pairs=2)
        raw.event(2, 'AIV_SWIGLU_TILE', 3300, 3700, tile=6, n=13, rows=256)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 1700, 2000, tile=0, n=1, rows=17)
        raw.event(2, 'AIV1_SCHED_POLL', 2150, 3050)
        raw.event(5, 'AIV_COMBINE_BLOCK', 3550, 5100, tile=4, phase=2, rows=3)
        raw.event(5, 'AIV_COMBINE_MTE_DRAIN', 5100, 5200)
        raw.event(5, 'AIV_COMBINE_URMA_SEND', 3100, 3450)
        raw.event(5, 'AIV_COMBINE_CQE_WAIT', 5000, 5400)
        with TemporaryDirectory() as directory:
            count = timer.export_trace(raw, directory, 12)
            stem = Path(directory) / 'rank0012_timer'
            result = json.loads(stem.with_suffix('.json').read_text())
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(count, len(rows))
        self.assertEqual(result['metadata']['raw_event_count'], count)
        self.assertEqual(result['metadata']['kernel_span_us'], 5)
        tracks = [e for e in result['traceEvents'] if e['name'] == 'thread_name']
        self.assertEqual([e['tid'] for e in tracks], list(range(192)))
        self.assertEqual([e['args']['name'] for e in tracks[:5]],
                         ['group_00_AIC_0', 'group_00_AIV_0', 'group_00_AIV_1_Dispatch',
                          'group_00_AIV_1_SwiGLU', 'group_00_AIV_1_Combine'])
        order = [e['args']['sort_index'] for e in result['traceEvents'] if e['name'] == 'thread_sort_index']
        self.assertEqual(order, list(range(192)))
        events = [e for e in result['traceEvents'] if e['ph'] in ('X', 'i')]
        self.assertEqual(result['metadata']['visible_event_count'], len(events))
        self.assertFalse(any('_WAIT' in e['name'] for e in events if e['tid'] % 6 == 0))
        self.assertEqual({r['family'] for r in rows if r['lane'] == 'AIC' and r['family'].endswith('_WAIT')},
                         {'AIC_METADATA_WAIT', 'AIC_GMM1_WAIT', 'AIC_GMM2_WAIT'})
        by_name = {e['name']: e for e in events}
        self.assertNotIn('AIV1_SCHED_POLL_0', by_name)
        dispatch = by_name['AIV_DISPATCH_BLOCK_0']
        self.assertEqual((dispatch['tid'], dispatch['ts'], dispatch['dur']), (2, 2.25, 0.62))
        self.assertEqual((dispatch['args']['m_block'], dispatch['args']['dispatch_pairs']), (7, 2))
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['args']['n_block'], 13)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['tid'], 3)
        combine = by_name['AIV_COMBINE_BLOCK_0']
        self.assertEqual((combine['tid'], combine['args']['pass_id'], combine['args']['completion']), (10, 2, 'AIV1_mte_row_stores_submitted'))

        self.assertEqual(combine['dur'], 1.55)
        self.assertEqual(dispatch['args']['producer_end_cycle'], 3900)
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['dur'], 0.4)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['dur'], 0.3)
        self.assertEqual(by_name['AIV_COMBINE_URMA_SEND_0']['dur'], 0.35)
        self.assertEqual(by_name['AIV_COMBINE_CQE_WAIT_0']['tid'], 11)

    def test_mte_uses_only_the_senders_own_covering_window(self):
        raw = Raw()
        for lane, end, local_progress in ((2, 4520, False), (5, 4200, False), (8, 4400, True)):
            raw.event(lane, 'AIV_COMBINE_MTE_PREFIX', 4000, end, tile=8, shared=local_progress)
            raw.event(lane, 'AIV_COMBINE_BLOCK', 3100, 3400, tile=4)
        raw.event(11, 'AIV_COMBINE_MTE_PREFIX', 2000, 2500, tile=4)
        raw.event(11, 'AIV_COMBINE_BLOCK', 3100, 3400, tile=4)
        blocks = [e for e in timer._decode(raw, 0)[1] if e[3] == 'AIV_COMBINE_BLOCK']
        self.assertEqual([e[6] for e in blocks], [4520, 4200, 4400, 3400])
        self.assertEqual(blocks[2][9]['completion'], 'AIV1_combine_sent_submitted')
        self.assertEqual(blocks[3][9]['completion'], 'AIV1_mte_row_stores_submitted')

    def test_swiglu_ends_on_its_own_lane_without_a_gmm2_observation(self):
        raw = Raw()
        raw.event(2, 'AIV_SWIGLU_TILE', 1500, 1800, tile=0, n=0)
        raw.event(5, 'AIV_SWIGLU_TILE', 1520, 1920, tile=0, n=1)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 2000, 2290, tile=0)
        events = [e for e in timer._decode(raw, 0)[1] if 'SWIGLU_TILE' in e[3]]
        self.assertEqual(sorted(e[6] for e in events), [1800, 1920, 2290])
        for event in events:
            self.assertEqual(event[6], event[9]['producer_end_cycle'])
            self.assertEqual(event[9]['completion'], 'AIV1_linear1_ready_submitted')

    def test_mixed_dispatch_passes_share_the_cores_publication_beyond_early_tags(self):
        args = dict(m_block=300)
        events = [(0, 0, 'AIV1', 'AIV_DISPATCH_BLOCK', 0, 1000, 1100, 300, 1, dict(args, pass_id=0)),
                  (0, 0, 'AIV1', 'AIV_DISPATCH_BLOCK', 1, 2100, 2310, 300, 1, dict(args, pass_id=1)),
                  (0, 0, 'AIV1', 'AIV_DISPATCH_SYNC', 300, 2260, 2300, None, None, {}),
                  (0, 1, 'AIV1', 'AIV_DISPATCH_SYNC', 300, 2560, 2600, None, None, {})]
        timer._resolve_publications(events)
        self.assertEqual([e[6] for e in events[:2]], [2300, 2300])

    def test_dispatch_requires_its_own_publication(self):
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1500, 1800, tile=0)
        raw.event(5, 'AIV_DISPATCH_SYNC', 1600, 1700, tile=0)
        raw.event(0, 'AIC_GMM1_WAIT', 1800, 2000, tile=0)
        with self.assertRaisesRegex(ValueError, 'AIV1_dispatched_submitted'):
            timer.decode(raw)

    def test_legacy_dispatch_keeps_issue_semantics(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V4_BUFFER_SIZE
        raw = Legacy()
        raw.data.clear()
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.V8_COUNTERS_PER_CORE
            raw.data[base], raw.data[base + 1] = 1000, 6000
            raw.data[base + timer.V8_COUNTERS_PER_CORE - 1] = 4
        raw.data[timer.V8_COUNTERS_PER_CORE * timer.N_CORE_COUNT + 2 * timer.DYNAMIC_ITER_PER_CORE + 1] = 1
        offset = 2 * timer.V8_COUNTERS_PER_CORE + 2 * (len(timer.FIXED_NAMES) + timer.MAX_DYNAMIC_ITER)
        raw.data[offset], raw.data[offset + 1] = 1200, 1600
        raw.data[timer.OLD_COUNT_END + 9 * timer.MAX_TAGGED_ITER] = 17
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            result = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(result['metadata']['timer_protocol'], 4)
        issue = next(e for e in result['traceEvents'] if e['name'] == 'AIV_DISPATCH_ISSUE_0')
        self.assertEqual((issue['tid'], issue['cat'], issue['args']['dispatch_rows']), (2, 'issue', 2))

    def test_v8_combine_preserves_cq_completion(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V8_BUFFER_SIZE

        raw = Legacy()
        raw.data.clear()
        stride = timer.V8_COUNTERS_PER_CORE
        for lane in range(timer.N_CORE_COUNT):
            base = lane * stride
            raw.data[base], raw.data[base + 1], raw.data[base + stride - 1] = 1000, 6000, 8
        family = timer.DYNAMIC_NAMES_V8.index('AIV_COMBINE_BLOCK')
        raw.data[timer.N_CORE_COUNT * stride + 2 * timer.DYNAMIC_ITER_PER_CORE + family] = 1
        slot = 2 * stride + 2 * (len(timer.FIXED_NAMES) + family * timer.MAX_DYNAMIC_ITER)
        raw.data[slot], raw.data[slot + 1] = 1100, 1600
        tag = timer.OLD_COUNT_END + timer.N_CORE_COUNT * timer.TAGS_PER_CORE + 3 * timer.MAX_DYNAMIC_ITER
        raw.data[tag] = (1 << 56) | (2 << 40) | 5
        version, events = timer._decode(raw, 0)
        self.assertEqual(version, 8)
        self.assertEqual(next(e for e in events if e[3] == 'AIV_COMBINE_BLOCK')[9]['completion'], 'CQ+MTE3')

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.TIMER_PROTOCOL_VERSION
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, 'AIV_DISPATCH_BLOCK', 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 0)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)

    def test_dispatch_capture_rejects_missing_tile_tag(self):
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_WAIT', 1600, 1800)
        raw.data[timer.N_TIMING_COUNT_END + 2 * timer.TAGS_PER_CORE] = 0
        with self.assertRaisesRegex(ValueError, 'invalid .* tile tag'):
            timer.decode(raw)


if __name__ == '__main__':
    unittest.main()
