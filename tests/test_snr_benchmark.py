import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.dual_repvgg import (DualBranchRepVGG, DualBranchRepVGG2D, FrequencyBranch,
                                FrequencyBranch2D)
from models.dscnn2d import DSCNN2D
from models.repvgg2d import RepVGGBlock2D
from models.repvgg_standard import A0_BLOCKS, StandardRepVGG1D, StandardRepVGGBlock
from models.scalogram import MorletScalogram, ScalogramSplit, band_omega0
from snr_benchmark import CHALLENGER, CHALLENGERS, data
from snr_benchmark.models import build_model
from snr_benchmark.summarize import summarize
from snr_benchmark.seeds import across_seeds, met
from snr_benchmark.tone_bound import (TONE_FREQS, expected_errors, line_statistic, pair_error_rate,
                                      tone_log_ratio, tone_pair_errors)
from snr_benchmark.train_eval import (Recipe, ema_decay, ema_update, forward_model,
                                      train_and_evaluate)


class EmaTests(unittest.TestCase):
    def test_warmup_leaves_initialisation_quickly_then_keeps_decay(self):
        model = torch.nn.Linear(3, 2)
        ema = copy.deepcopy(model)
        with torch.no_grad():
            model.weight.fill_(1.0)
            model.bias.fill_(1.0)
        for updates in range(1, 11):
            ema_update(ema, model, 0.999, updates)
        torch.testing.assert_close(ema.state_dict(), model.state_dict(), atol=1e-3, rtol=0)
        # The ramp only reaches the configured decay after about 9000 updates.
        self.assertEqual(ema_decay(0.999, 10000), 0.999)
        self.assertAlmostEqual(ema_decay(0.999, 5000), 5001 / 5010)
        self.assertAlmostEqual(ema_decay(0.999, 1), 2 / 11)


class StandardRepVGGTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_block_fusion(self):
        for stride, channels in ((1, 4), (2, 7)):
            block = StandardRepVGGBlock(4, channels, stride)
            for _ in range(3):
                block(torch.randn(3, 4, 33) + 2)
            block.eval()
            x = torch.randn(2, 4, 33)
            expected = block(x)
            block.switch_to_deploy().switch_to_deploy()
            torch.testing.assert_close(expected, block(x), atol=1e-5, rtol=1e-5)
            self.assertEqual(sum(isinstance(m, torch.nn.Conv1d) for m in block.modules()), 1)
            self.assertFalse(any(isinstance(m, torch.nn.BatchNorm1d) for m in block.modules()))

    def test_full_model_deploy_roundtrip(self):
        layout = dict(blocks=(1, 1, 2, 1), widths=(8, 16, 16, 32))
        model = StandardRepVGG1D(5, **layout)
        x = torch.randn(2, 256)
        model.train()
        model(x).sum().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        model.eval()
        expected = model(x)
        deployed = copy.deepcopy(model).switch_to_deploy()
        restored = StandardRepVGG1D(5, **layout, deploy=True).eval()
        restored.load_state_dict(deployed.state_dict())
        torch.testing.assert_close(expected, restored(x), atol=2e-5, rtol=2e-5)

    def test_a0_layout_and_downsampling(self):
        model = StandardRepVGG1D(26)
        blocks = [m for m in model.stages if isinstance(m, StandardRepVGGBlock)]
        self.assertEqual(len(blocks), 1 + sum(A0_BLOCKS))
        x = torch.randn(2, 1280)
        self.assertEqual(model(x).shape, (2, 26))
        self.assertEqual(model.stages(x.unsqueeze(1)).shape[-1], 1280 // 32)


class ScalogramTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_scalogram_ridge_follows_the_tone(self):
        fs, n = 6400.0, 1280
        scalogram = MorletScalogram(n, fs)
        t = np.arange(n) / fs
        for freq in (50.0, 300.0, 1000.0):
            tone = torch.from_numpy(np.sin(2 * np.pi * freq * t).astype(np.float32))[None]
            magnitude = scalogram(tone)
            ridge = scalogram.freqs[magnitude[0].mean(1).argmax()]
            self.assertAlmostEqual(ridge.item(), freq, delta=freq * 0.25)
        self.assertEqual(magnitude.shape, (1, 96, 320))

    def test_circular_shift_moves_scalogram(self):
        scalogram = MorletScalogram()
        x = torch.randn(1, 1280)
        # Eight samples are two frames; the periodic transform shifts instead of smearing.
        torch.testing.assert_close(scalogram(x).roll(2, dims=2), scalogram(x.roll(8, dims=1)),
                                   rtol=1e-3, atol=1e-2)

    def test_split_feeds_each_branch_its_rows(self):
        split = ScalogramSplit()
        self.assertEqual(split.channels, (int((split.scalogram.freqs < 400).sum()),
                                          int((split.scalogram.freqs >= 400).sum())))
        self.assertEqual(sum(split.channels), 96)
        x = torch.randn(16, 1280)
        split.fit_normalization(x)
        low, high = split(x)
        self.assertEqual(low.shape, (16, split.channels[0], 320))
        self.assertEqual(high.shape, (16, split.channels[1], 320))
        for part in (low, high):
            self.assertAlmostEqual(float(part.mean()), 0, delta=0.05)
            self.assertAlmostEqual(float(part.std()), 1, delta=0.05)
        with self.assertRaises(ValueError):
            ScalogramSplit(split_hz=10.0)
        whole = ScalogramSplit(split_hz=None)
        self.assertEqual(whole.channels, (96, 96))
        low, high = whole(x)
        self.assertIs(low, high)
        # With peak contrast every row is followed by its own contrast channel.
        contrast = ScalogramSplit(contrast=True)
        contrast.fit_normalization(x)  # same data, so the same row statistics as ``split``
        self.assertEqual(contrast.channels, (2 * split.channels[0], 2 * split.channels[1]))
        low, high = contrast(x)
        self.assertEqual((low.shape, high.shape), ((16, 2 * split.channels[0], 320), (16, 2 * split.channels[1], 320)))
        torch.testing.assert_close(low[:, ::2], split(x)[0])

    def test_tone_band_resolves_a_weak_tone_beside_a_harmonic(self):
        fs, n = 6400.0, 1280
        t = np.arange(n) / fs
        harmonic = 0.1 * np.sin(2 * np.pi * 150.0 * t).astype(np.float32)
        weak = 0.01 * np.sin(2 * np.pi * 175.0 * t + 0.7).astype(np.float32)
        row = int(np.abs(np.geomspace(20, 3000, 96) - 175.0).argmin())

        def contrast(scalogram):
            # Magnitude at the tone's row with the tone present, relative to the harmonic alone.
            alone = scalogram(torch.from_numpy(harmonic)[None])[0, row].mean()
            both = scalogram(torch.from_numpy(harmonic + weak)[None])[0, row].mean()
            return float(both / alone)

        # At the default width the harmonic's leakage buries the tone; in the band it stands out.
        self.assertLess(contrast(MorletScalogram(n, fs)), 1.3)
        band = MorletScalogram(n, fs, omega0=band_omega0(band_hz=(130.0, 400.0)))
        self.assertGreater(contrast(band), 3)

    def test_per_row_width_changes_only_the_band(self):
        freqs = np.geomspace(20, 3000, 96)
        inside = torch.from_numpy((freqs >= 130) & (freqs <= 400))
        x = torch.randn(2, 1280)
        band = ScalogramSplit(tone_band_hz=(130.0, 400.0), tone_band_omega0=32.0)
        wide, default = MorletScalogram(omega0=32.0), MorletScalogram()
        got = band.scalogram(x)
        torch.testing.assert_close(got[:, inside], wide(x)[:, inside])
        torch.testing.assert_close(got[:, ~inside], default(x)[:, ~inside])
        # A constant per-row width is the scalar width, and no band leaves the default alone.
        torch.testing.assert_close(MorletScalogram(omega0=np.full(96, 32.0))(x), wide(x))
        torch.testing.assert_close(ScalogramSplit(tone_band_hz=None).scalogram(x), default(x))
        with self.assertRaises(ValueError):
            band_omega0(band_hz=(1.0, 2.0))

    def test_tone_band_variants_read_the_band_with_the_wide_wavelet(self):
        model = build_model('dual_spectral_toneband', 5)
        omega0, freqs = model.frontend.scalogram.omega0, model.frontend.scalogram.freqs
        self.assertTrue(torch.all(omega0[(freqs >= 130) & (freqs <= 400)] == 32.0))
        self.assertTrue(torch.all(omega0[(freqs < 130) | (freqs > 400)] == 8.0))
        # The envelope band narrows the rows below the split and leaves the rest as above.
        model = build_model('dual_spectral_bands', 5)
        omega0, freqs = model.frontend.scalogram.omega0, model.frontend.scalogram.freqs
        self.assertTrue(torch.all(omega0[freqs < 130] == 3.0))
        self.assertTrue(torch.all(omega0[(freqs >= 130) & (freqs <= 400)] == 32.0))
        self.assertTrue(torch.all(omega0[freqs > 400] == 8.0))
        for name in ('dual_spectral_toneband', 'dual_spectral_bands', 'dscnn_toneband', 'dscnn_bands'):
            logits, _ = forward_model(build_model(name, 5), torch.randn(2, 1280))
            self.assertEqual(logits.shape, (2, 5), name)
        control = build_model('dscnn_bands', 5).scalogram.omega0
        torch.testing.assert_close(control, build_model('dual_spectral_bands', 5).frontend.scalogram.omega0)

    def test_envelope_band_keeps_the_modulation(self):
        t = np.arange(1280) / 6400.0
        flicker = ((1 + 0.1 * np.sin(2 * np.pi * 10.0 * t)) * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
        row = int(np.abs(np.geomspace(20, 3000, 96) - 50.0).argmin())

        def depth(omega0):
            # Relative spread over time of the carrier's row: the modulation that survives.
            w = MorletScalogram(omega0=omega0)(torch.from_numpy(flicker)[None])[0, row]
            return float(w.std() / w.mean())

        self.assertGreater(depth(3.0), 2 * depth(8.0))

    def test_dscnn_normalization_and_gradients(self):
        model = DSCNN2D(5, feat_dim=16)
        x = torch.randn(8, 1280)
        model.fit_normalization(x)
        z = (torch.log1p(model.scalogram(x)) - model.log_mean) / model.log_std
        self.assertAlmostEqual(float(z.mean()), 0, delta=0.05)
        self.assertAlmostEqual(float(z.std()), 1, delta=0.05)
        model(x).sum().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)


class RepVGGBlock2DTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)

    def test_fusion_matches_for_both_bands_and_strides(self):
        for band in ('high', 'low'):
            for stride, channels in ((1, 4), (1, 7), (2, 7), (2, 4), ((2, 4), 7)):
                block = RepVGGBlock2D(4, channels, band, stride)
                for _ in range(3):
                    block(torch.randn(3, 4, 6, 40) + 2)
                block.eval()
                x = torch.randn(2, 4, 6, 40)
                expected = block(x)
                block.switch_to_deploy().switch_to_deploy()
                torch.testing.assert_close(expected, block(x), atol=1e-5, rtol=1e-5)
                self.assertEqual(sum(isinstance(m, torch.nn.Conv2d) for m in block.modules()), 1)
                self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in block.modules()))
                # Both axes are strided; the fused kernel keeps the same shape.
                step = stride if isinstance(stride, tuple) else (1, stride)
                self.assertEqual(tuple(block(x).shape[-2:]), (6 // step[0], 40 // step[1]))

    def test_gradient_checkpointing_matches_plain_training(self):
        for band in ('low', 'high'):
            torch.manual_seed(3)
            plain = FrequencyBranch2D(band, feat_dim=8, n_classes=3, dropout=0.1)
            x = torch.randn(4, 1, 8, 64)
            torch.manual_seed(5)
            checkpointed = copy.deepcopy(plain)
            checkpointed.gradient_checkpointing = True

            def step(branch):
                # Same dropout masks for both runs.
                torch.manual_seed(9)
                branch.train()
                features, logits = branch(x)
                (features.pow(2).mean() + logits.pow(2).mean()).backward()
                return features.detach(), logits.detach()

            for plain_value, checkpointed_value in zip(step(plain), step(checkpointed)):
                torch.testing.assert_close(plain_value, checkpointed_value, atol=1e-6, rtol=1e-5)
            for (_, plain_parameter), (_, checkpointed_parameter) in zip(
                    plain.named_parameters(), checkpointed.named_parameters()):
                torch.testing.assert_close(plain_parameter.grad, checkpointed_parameter.grad,
                                           atol=1e-5, rtol=1e-4)
            for (name, plain_buffer), (_, checkpointed_buffer) in zip(
                    plain.named_buffers(), checkpointed.named_buffers()):
                if 'running_' in name:
                    torch.testing.assert_close(plain_buffer, checkpointed_buffer, atol=1e-6, rtol=1e-5)

    def test_dual_branch_2d_trains_and_deploys(self):
        model = DualBranchRepVGG2D(feat_dim=16, n_classes=5, dropout=0,
                                   frontend=ScalogramSplit(), pool_size=1)
        x = torch.randn(4, 1280)
        model.frontend.fit_normalization(x)
        model.train()
        out = model(x)
        self.assertEqual(out['logits'].shape, (4, 5))
        sum(torch.nn.functional.cross_entropy(out[key], torch.tensor([0, 1, 2, 3]))
            for key in ('logits', 'low_logits', 'high_logits')).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        model.eval()
        expected = model(x)
        deployed = copy.deepcopy(model).switch_to_deploy()
        self.assertFalse(any(isinstance(m, RepVGGBlock2D) and not hasattr(m, 'reparam')
                             for m in deployed.modules()))
        for key, value in expected.items():
            torch.testing.assert_close(value, deployed(x)[key], atol=2e-5, rtol=2e-5)


class DualBranchFrontendTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_single_raw_input_matches_the_pair(self):
        model = DualBranchRepVGG(feat_dim=16, n_classes=5, dropout=0).eval()
        x = torch.randn(2, 1280)
        torch.testing.assert_close(model(x)['logits'], model(x, x)['logits'])
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 1280), x)

    def test_frontend_split_trains_and_deploys(self):
        model = DualBranchRepVGG(feat_dim=16, n_classes=5, dropout=0, frontend=ScalogramSplit())
        x = torch.randn(4, 1280)
        model.frontend.fit_normalization(x)
        model.train()
        out = model(x)
        self.assertEqual(out['logits'].shape, (4, 5))
        self.assertEqual(model.low.blocks[0].in_channels, model.frontend.channels[0])
        self.assertEqual(model.high.blocks[0].in_channels, model.frontend.channels[1])
        sum(torch.nn.functional.cross_entropy(out[key], torch.tensor([0, 1, 2, 3]))
            for key in ('logits', 'low_logits', 'high_logits')).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        model.eval()
        expected = model(x)
        deployed = copy.deepcopy(model).switch_to_deploy()
        for key, value in expected.items():
            torch.testing.assert_close(value, deployed(x)[key], atol=2e-5, rtol=2e-5)

    def test_shared_spectral_stem_trains_and_deploys(self):
        model = DualBranchRepVGG(feat_dim=16, n_classes=5, dropout=0, frontend=ScalogramSplit(),
                                 pool_size=1, stem_channels=16)
        x = torch.randn(4, 1280)
        model.frontend.fit_normalization(x)
        self.assertEqual(model.low.blocks[0].in_channels, 16 * model.frontend.channels[0])
        self.assertEqual(model.high.blocks[0].in_channels, 16 * model.frontend.channels[1])
        model.train()
        out = model(x)
        self.assertEqual(out['logits'].shape, (4, 5))
        sum(torch.nn.functional.cross_entropy(out[key], torch.tensor([0, 1, 2, 3]))
            for key in ('logits', 'low_logits', 'high_logits')).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        model.eval()
        expected = model(x)
        deployed = copy.deepcopy(model).switch_to_deploy()
        for branch in (deployed.low, deployed.high):
            self.assertFalse(hasattr(branch.stem, 'bn'))
        for key, value in expected.items():
            torch.testing.assert_close(value, deployed(x)[key], atol=2e-5, rtol=2e-5)
        with self.assertRaises(ValueError):
            DualBranchRepVGG(feat_dim=16, n_classes=5, stem_channels=16)

    def test_spectral_dual_branch_trains_and_deploys(self):
        model = build_model('dual_spectral', 5)
        freqs = model.frontend.scalogram.freqs
        low_rows, high_rows = model.frontend.channels
        self.assertEqual(low_rows + high_rows, 96)
        self.assertLess(freqs[low_rows - 1].item(), 130.0)
        self.assertGreaterEqual(freqs[low_rows].item(), 130.0)
        self.assertIsInstance(model.low, FrequencyBranch)
        self.assertIsInstance(model.high, FrequencyBranch2D)
        self.assertEqual(model.high.features[1].in_features, 128 * 2)  # global pooling
        x = torch.randn(4, 1280)
        model.frontend.fit_normalization(x)
        model.train()
        out = model(x)
        self.assertEqual(out['logits'].shape, (4, 5))
        sum(torch.nn.functional.cross_entropy(out[key], torch.tensor([0, 1, 2, 3]))
            for key in ('logits', 'low_logits', 'high_logits')).backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        model.eval()
        expected = model(x)
        deployed = copy.deepcopy(model).switch_to_deploy()
        for key, value in expected.items():
            torch.testing.assert_close(value, deployed(x)[key], atol=2e-5, rtol=2e-5)

    def test_pool_size_changes_only_the_branch_head(self):
        default = DualBranchRepVGG(feat_dim=16, n_classes=5, dropout=0)
        self.assertEqual(default.low.features[1].in_features, 128 * 8)
        global_pool = DualBranchRepVGG(feat_dim=16, n_classes=5, dropout=0,
                                       frontend=ScalogramSplit(), pool_size=1)
        for branch in (global_pool.low, global_pool.high):
            self.assertEqual(branch.features[1].in_features, 128 * 2)
        x = torch.randn(2, 1280)
        self.assertEqual(global_pool(x)['logits'].shape, (2, 5))
        self.assertEqual(sum(p.numel() for p in default.parameters()),
                         sum(p.numel() for p in DualBranchRepVGG(feat_dim=16, n_classes=5, dropout=0).parameters()))


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_noise_matches_target_snr(self):
        rng = np.random.default_rng(0)
        clean = rng.normal(size=(64, 1280)).astype(np.float32) * 0.7
        for condition in data.CONDITIONS:
            snr = data.snr_db(condition)
            noisy = data.add_noise(clean, snr if snr is not None else 40, rng)
            measured = 10 * np.log10((clean.astype(np.float64) ** 2).mean() / ((noisy - clean) ** 2).mean())
            self.assertAlmostEqual(measured, snr if snr is not None else 40, delta=0.5)
            self.assertEqual(noisy.dtype, np.float32)
        with self.assertRaises(ValueError):
            data.snr_db('25')

    def test_noisy_split_is_seeded_per_condition(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            for split, count in (('train', 20), ('val', 8), ('test', 8)):
                np.save(Path(tmp) / f'X_{split}.npy', rng.normal(size=(count, 1280)).astype(np.float32))
                np.save(Path(tmp) / f'y_{split}.npy', np.arange(count) % 3)
            first = data.noisy_split(tmp, 'train', '20dB')[0]
            np.testing.assert_array_equal(first, data.noisy_split(tmp, 'train', '20dB')[0])
            self.assertFalse(np.array_equal(first, data.noisy_split(tmp, 'train', '20dB', seed=43)[0]))
            self.assertFalse(np.array_equal(first, data.noisy_split(tmp, 'train', '30dB')[0]))
            clean, y = data.noisy_split(tmp, 'val', 'clean')
            np.testing.assert_array_equal(clean, np.load(Path(tmp) / 'X_val.npy'))
            np.testing.assert_array_equal(y, np.load(Path(tmp) / 'y_val.npy'))

    def test_models_expose_the_shared_interface(self):
        for name in ('dual', 'dual_scalogram', 'dual_scalogram_global', 'dual_scalogram_stem',
                     'dual_scalogram2d', 'dual_scalogram_noaux', 'dual_scalogram_global_noaux',
                     'repvgg', 'dscnn'):
            model = build_model(name, 5)
            logits, aux = forward_model(model, torch.randn(2, 1280))
            self.assertEqual(logits.shape, (2, 5), name)
            self.assertEqual(len(aux), 2 if name.startswith('dual') and 'noaux' not in name
                             else (1 if 'noaux' in name else 0), name)
        with self.assertRaises(ValueError):
            build_model('unknown', 5)

    def test_train_and_evaluate_writes_metrics(self):
        # Two separable classes: a 50 Hz tone and a 400 Hz tone.
        t = np.arange(1280) / 6400.0
        y = np.array([0, 1] * 24)
        x = np.stack([np.sin(2 * np.pi * (50 if label == 0 else 400) * t) for label in y]).astype(np.float32)
        splits = {split: (x, y) for split in ('train', 'val', 'test')}
        recipe = Recipe(epochs=2, batch_size=16, input_time_shift=0, input_noise_std=0)
        info = dict(model='dual', label='DualBranchRepVGG', condition='clean', snr_db=None,
                    class_names=['a', 'b'], data_sha256={})
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('dual', 'dual_scalogram', 'dual_scalogram2d', 'repvgg', 'dscnn'):
                metrics = train_and_evaluate(build_model(name, 2), splits, recipe, tmp,
                                             dict(info, model=name), log=lambda *_: None, device='cpu')
                self.assertEqual(json.loads((Path(tmp) / 'metrics.json').read_text())['model'], name)
                self.assertEqual(metrics['epochs_run'], 2)
                self.assertIn(metrics['best_epoch'], (1, 2))
                self.assertEqual(len(metrics['test_confusion']), 2)
                self.assertEqual(np.load(Path(tmp) / 'predictions.npz')['y_pred'].shape, (48,))

    def test_summarize_checks_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(condition, model, accuracy):
                metrics = dict(model=model, condition=condition, snr_db=data.snr_db(condition),
                               best_epoch=1, epochs_run=2, best_val_accuracy=accuracy,
                               test_accuracy=accuracy, test_macro_f1=accuracy, n_parameters=1,
                               class_names=['a', 'b'], test_confusion=[[5, 0], [0, 5]])
                out = Path(tmp) / condition / model
                out.mkdir(parents=True, exist_ok=True)
                (out / 'metrics.json').write_text(json.dumps(metrics))
            for condition in ('clean', '20dB'):
                for model, accuracy in ((CHALLENGER, 0.995), ('repvgg', 0.98), ('dscnn', 0.97),
                                        ('dual', 0.982)):
                    write(condition, model, accuracy)
            self.assertTrue(summarize(tmp))
            self.assertTrue((Path(tmp) / 'accuracy_vs_snr.png').exists())
            # A control at 99.6% beats the dual-branch model at 99.5%: the target is not met.
            write('clean', 'repvgg', 0.996)
            self.assertFalse(summarize(tmp))
            # A missing control is not evidence of anything either.
            (Path(tmp) / 'clean' / 'repvgg' / 'metrics.json').unlink()
            self.assertFalse(summarize(tmp))
            # Exactly 99% with both controls below it counts as met.
            write('clean', 'repvgg', 0.98)
            write('clean', CHALLENGER, 0.99)
            write('20dB', CHALLENGER, 0.99)
            self.assertTrue(summarize(tmp))

    def test_summarize_chooses_the_configuration_on_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(condition, model, val, test):
                metrics = dict(model=model, condition=condition, snr_db=data.snr_db(condition),
                               best_epoch=1, epochs_run=2, best_val_accuracy=val,
                               test_accuracy=test, test_macro_f1=test, n_parameters=1,
                               class_names=['a', 'b'], test_confusion=[[5, 0], [0, 5]])
                out = Path(tmp) / condition / model
                out.mkdir(parents=True, exist_ok=True)
                (out / 'metrics.json').write_text(json.dumps(metrics))
            write('clean', 'repvgg', 0.97, 0.97)
            write('clean', 'dscnn', 0.98, 0.98)
            write('20dB', 'repvgg', 0.88, 0.88)
            write('20dB', 'dscnn', 0.895, 0.895)
            # The better validation accuracy decides, whatever the test accuracy looks like.
            write('clean', CHALLENGERS[0], 0.995, 0.995)
            write('clean', CHALLENGERS[1], 0.994, 0.999)
            write('20dB', CHALLENGERS[0], 0.900, 0.905)
            write('20dB', CHALLENGERS[1], 0.905, 0.900)
            self.assertTrue(summarize(tmp))
            with (Path(tmp) / 'target_check.csv').open(newline='', encoding='utf-8-sig') as handle:
                rows = {row['condition']: row for row in csv.DictReader(handle)}
            # 20 dB asks for 90%: the chosen run clears it and is above both controls.
            self.assertEqual(rows['clean']['dual_branch_accuracy'], '99.5')
            self.assertEqual(rows['20dB']['dual_branch_accuracy'], '90.0')
            self.assertEqual(rows['20dB']['target'], '90%')
            with (Path(tmp) / 'REPORT.md').open(encoding='utf-8') as handle:
                report = handle.read()
            self.assertIn('90.50', report)  # the like-for-like table keeps the run of the one configuration
            self.assertIn('90.00', report)  # next to the main table's chosen run


class SeedSummaryTests(unittest.TestCase):
    def test_selection_and_target_are_applied_per_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(root, model, val, test):
                out = Path(tmp) / root / '20dB' / model
                out.mkdir(parents=True, exist_ok=True)
                (out / 'metrics.json').write_text(json.dumps(
                    dict(model=model, condition='20dB', best_val_accuracy=val, test_accuracy=test)))
            for root in ('s43', 's44'):
                write(root, 'repvgg', 0.88, 0.88)
                write(root, 'dscnn', 0.895, 0.895)
            # Each seed validates a different candidate; the first clears 90%, the second misses it.
            write('s43', CHALLENGERS[0], 0.91, 0.905)
            write('s43', CHALLENGERS[1], 0.90, 0.92)
            write('s44', CHALLENGERS[0], 0.89, 0.89)
            write('s44', CHALLENGERS[1], 0.895, 0.899)
            series, selected = across_seeds([Path(tmp) / 's43', Path(tmp) / 's44'], '20dB')
            self.assertEqual([model for model, _, _ in selected], list(CHALLENGERS))
            self.assertEqual(selected[0][1], 90.5)  # the validated candidate, not the better test run
            self.assertEqual(series['dscnn'], [89.5, 89.5])
            self.assertFalse(met(selected[1][1], selected[1][2], 0.90))
            self.assertTrue(met(90.0, [88.0, 89.5], 0.90))


class ToneBoundTests(unittest.TestCase):
    def test_log_ratio_matches_the_direct_formula(self):
        grid = np.linspace(0.005, 0.019, 15)
        magnitude = np.random.default_rng(1).uniform(0.5, 14, (5, 4))
        direct = np.log(np.mean([np.exp(-(a * 640) ** 2 / 6.4) * np.i0((a * 640) * magnitude / 3.2)
                                 for a in grid], axis=0).mean(axis=1))
        np.testing.assert_allclose(tone_log_ratio(magnitude, 3.2, 1280, grid), direct, rtol=1e-10)

    def test_tone_pairs_are_unavoidably_confused_at_20_db_only(self):
        loud = tone_pair_errors(40.0, trials=40_000)
        weak = tone_pair_errors(20.0, trials=40_000)
        self.assertLess(pair_error_rate(loud), 0.01)
        self.assertGreater(pair_error_rate(weak), 0.1)
        # The weakest tone is missed most of the time, the strongest practically never.
        self.assertGreater(weak['miss'][0], 0.5)
        self.assertLess(weak['miss'][-1], 0.05)

    def test_line_statistic_reads_the_tone_bin(self):
        t = np.arange(1280) / 6400.0
        carrier = np.sin(2 * np.pi * 50 * t)
        tone = carrier + 0.01 * np.sin(2 * np.pi * 225 * t + 0.3)
        self.assertGreater(line_statistic(tone[None].astype(np.float32), TONE_FREQS)[0], 0.99 * 0.01 * 640)
        self.assertLess(line_statistic(carrier[None].astype(np.float32), TONE_FREQS)[0], 0.01)

    def test_expected_errors_follow_the_realized_amplitudes(self):
        bayes = dict(p_false=0.1, grid=np.array([0.005, 0.019]), miss=np.array([0.8, 0.0]))
        self.assertAlmostEqual(expected_errors(bayes, [0.005, 0.019], 300), 30 + 0.8)
        self.assertAlmostEqual(expected_errors(bayes, [], 300), 30)


if __name__ == '__main__':
    unittest.main()
