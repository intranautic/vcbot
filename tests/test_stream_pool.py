import unittest
from unittest.mock import Mock, patch

from vcbot import transcription, whisper_backend


class StreamPoolTests(unittest.TestCase):
    def test_reuses_idle_model_and_evicts_it_for_another_name(self):
        pool = transcription.StreamPool(1)
        tiny, base = object(), object()
        with patch.object(transcription, "whisper_load", side_effect=[tiny, base]) as load:
            self.assertEqual(pool.run("tiny", id), id(tiny))
            self.assertEqual(pool.run("tiny", id), id(tiny))
            self.assertEqual(pool.run("base", id), id(base))
        self.assertEqual([call.args for call in load.call_args_list], [("tiny", "cpu"), ("base", "cpu")])

    def test_failed_load_releases_capacity_and_memory_estimate(self):
        budget = Mock(device=whisper_backend.ROCM_DEVICE)
        budget.allows.side_effect = lambda estimate: estimate <= whisper_backend.GIB
        pool = transcription.StreamPool(1, budget)
        model = object()
        with patch.object(transcription, "whisper_load", side_effect=[RuntimeError("load failed"), model]):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                pool.run("tiny", id)
            self.assertEqual(pool.run("tiny", id), id(model))

    def test_inference_failure_returns_model_to_pool(self):
        pool = transcription.StreamPool(1)
        model = object()
        with patch.object(transcription, "whisper_load", return_value=model) as load:
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                pool.run("tiny", Mock(side_effect=RuntimeError("inference failed")))
            self.assertEqual(pool.run("tiny", id), id(model))
        load.assert_called_once_with("tiny", "cpu")

    def test_rejects_model_that_exceeds_gpu_budget_before_loading(self):
        budget = Mock(device=whisper_backend.ROCM_DEVICE)
        budget.allows.return_value = False
        budget.error.return_value = whisper_backend.WhisperMemoryError("budget exceeded")
        pool = transcription.StreamPool(1, budget)
        with patch.object(transcription, "whisper_load") as load, \
             self.assertRaisesRegex(whisper_backend.WhisperMemoryError, "budget exceeded"):
            pool.run("turbo", id)
        budget.allows.assert_called_once_with(6 * whisper_backend.GIB)
        load.assert_not_called()

    def test_evicts_an_idle_model_and_reloads_it_on_demand(self):
        pool = transcription.StreamPool(2)
        tiny, base, replacement = object(), object(), object()
        with patch.object(transcription, "whisper_load", side_effect=[tiny, base, replacement]) as load:
            self.assertEqual(pool.run("tiny", id), id(tiny))
            self.assertEqual(pool.run("base", id), id(base))
            self.assertEqual(pool.evict("tiny"), 1)
            self.assertEqual(pool.run("tiny", id), id(replacement))
            self.assertEqual(pool.evict("missing"), 0)
        self.assertEqual([call.args for call in load.call_args_list], [
            ("tiny", "cpu"), ("base", "cpu"), ("tiny", "cpu"),
        ])

    def test_evicts_only_models_idle_for_the_configured_time(self):
        pool = transcription.StreamPool(2)
        tiny, base, replacement = object(), object(), object()
        with patch.object(transcription, "whisper_load", side_effect=[tiny, base, replacement]), \
             patch.object(transcription, "perf_counter", side_effect=[0, 10, 16, 20]):
            self.assertEqual(pool.run("tiny", id), id(tiny))
            self.assertEqual(pool.run("base", id), id(base))
            self.assertEqual(pool.evict_idle(5, now=12), 1)
            self.assertEqual(pool.evict_idle(5, now=12), 0)
            self.assertEqual(pool.run("base", id), id(base))
            self.assertEqual(pool.run("tiny", id), id(replacement))
        self.assertEqual(pool.evict_idle(5, now=20.1), 0)
