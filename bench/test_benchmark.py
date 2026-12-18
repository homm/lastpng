import io
import argparse
import json
from pathlib import Path
import re
import shlex
import sqlite3
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import benchmark
from zlib_ng import zlib_ng


class EncoderSelectionTests(unittest.TestCase):
    def test_missing_worktree_corpus_uses_main_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            main = Path(directory).resolve() / 'main checkout'
            local = main.parent / 'worktree' / 'corpus'
            local.mkdir(parents=True)
            (local.parent / '.git').touch()
            shared = main / 'corpus'
            shared.mkdir(parents=True)
            (shared / 'main.jsonl').touch()
            (shared / 'subset.jsonl').touch()
            with patch.object(benchmark, 'CORPUS', local), \
                    patch.object(benchmark.subprocess, 'check_output', return_value=f'worktree {main}\0HEAD abc\0'):
                self.assertEqual(benchmark.resolve_manifest(None, None), shared / 'main.jsonl')
                subset = local / 'subset.jsonl'
                self.assertEqual(benchmark.resolve_manifest(subset, None), shared / subset.name)
                self.assertEqual(benchmark.resolve_manifest(subset, local), subset)
                other = main / 'subset.jsonl'
                self.assertEqual(benchmark.resolve_manifest(other, None), other)
                (local / 'main.jsonl').touch()
                self.assertEqual(benchmark.resolve_manifest(None, None), local / 'main.jsonl')
                self.assertEqual(benchmark.resolve_manifest(subset, None), subset)

    def test_table_cli_sums_shared_files_sorts_by_size_and_is_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'table.sqlite'
            with sqlite3.connect(path) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY,corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                    INSERT INTO benchmark_series VALUES
                        (1,'corpus','darwin','arm64','CPU','lastpng','1'),
                        (2,'corpus','darwin','arm64','CPU','lastpng','2'),
                        (3,'corpus','darwin','arm64','CPU','qoi','default');
                    INSERT INTO measurements VALUES
                        ('a',1,'ok',2000000000,100),('b',1,'ok',3000000000,50),
                        ('unshared',1,'ok',40000000000,9000),('zero',1,'ok',1000000000,1000),
                        ('a',2,'ok',1000000000,150),('b',2,'ok',4000000000,25),
                        ('zero',2,'ok',0,1000),
                        ('a',3,'ok',3000000000,125),('b',3,'unsupported',0,0);
                ''')
            before = path.read_bytes()
            for selectors, expected in [
                ([], [['LastPNG', '2', '5.00', '0.0001750', '3'], ['LastPNG', '1', '5.00', '0.0001500', '4']]),
                *[(['--encoder', selector], [['LastPNG', '2', '1.00', '0.0001500', '3'],
                                             ['qoi', 'default', '3.00', '0.0001250', '1'],
                                             ['LastPNG', '1', '2.00', '0.0001000', '4']])
                  for selector in ('all', 'all:all', ':all')],
            ]:
                with self.subTest(selectors=selectors), \
                        patch('sys.argv', ['benchmark.py', str(path), '--table', *selectors]), \
                        patch('sys.stdout', new_callable=io.StringIO) as output, \
                        patch.object(benchmark, 'FFI') as ffi, \
                        patch.object(benchmark, 'CORPUS', Path(directory) / 'missing-corpus'):
                    benchmark.main()
                ffi.assert_not_called()
                cells = [[cell.strip() for cell in line.split('|')[1:-1]]
                         for line in output.getvalue().splitlines()]
                self.assertEqual(cells[0], ['Encoder', 'Preset', 'time, s', 'size, MB', 'ok'])
                self.assertEqual(cells[2:], expected)
                self.assertRegex(cells[1][0], r'^-{3,}$')
                self.assertRegex(cells[1][1], r'^-{3,}$')
                for separator in cells[1][2:]:
                    self.assertRegex(separator, r'^-{2,}:$')
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual([p.name for p in Path(directory).iterdir()], ['table.sqlite'])

    def test_table_omits_ok_column_when_full_success_counts_are_equal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'equal.sqlite'
            with sqlite3.connect(path) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY,corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                    INSERT INTO benchmark_series VALUES
                        (1,'corpus','darwin','arm64','CPU','lastpng','1'),
                        (2,'corpus','darwin','arm64','CPU','lastpng','2');
                    INSERT INTO measurements VALUES
                        ('a',1,'ok',2000000000,100),('b',1,'ok',1000000000,9000),
                        ('a',2,'ok',1000000000,150),('c',2,'ok',1000000000,9000);
                ''')
            with patch('sys.argv', ['benchmark.py', str(path), '--table']), \
                    patch('sys.stdout', new_callable=io.StringIO) as output:
                benchmark.main()
            cells = [[cell.strip() for cell in line.split('|')[1:-1]]
                     for line in output.getvalue().splitlines()]
            self.assertEqual(cells[0], ['Encoder', 'Preset', 'time, s', 'size, MB'])
            self.assertEqual(cells[2:], [['LastPNG', '2', '1.00', '0.0001500'], ['LastPNG', '1', '2.00', '0.0001000']])

    def test_table_omits_decode_columns_even_when_timings_are_available(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'decode.sqlite'
            with sqlite3.connect(path) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY,corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes,decode_ns);
                    CREATE TABLE images(corpus,path,width,height);
                    INSERT INTO images VALUES ('c','a',1000,1000),('c','b',2000,1000),('c','extra',1,1);
                    INSERT INTO benchmark_series VALUES
                        (1,'c','darwin','arm64','CPU','lastpng','1'),
                        (2,'c','darwin','arm64','CPU','lastpng','2');
                    INSERT INTO measurements VALUES
                        ('a',1,'ok',1,100,5000000),('b',1,'ok',1,100,25000000),('extra',1,'ok',1,1,NULL),
                        ('a',2,'ok',1,50,5000000),('b',2,'ok',1,50,NULL);
                ''')
            with patch('sys.stdout', new_callable=io.StringIO) as output:
                benchmark.print_table(path, [])
            cells = [[cell.strip() for cell in line.split('|')[1:-1]]
                     for line in output.getvalue().splitlines()]
            self.assertEqual(cells[0], ['Encoder', 'Preset', 'time, s', 'size, MB', 'ok'])
            self.assertEqual([row[4:] for row in cells[2:]], [['3'], ['2']])

    def test_table_formats_three_significant_time_digits_and_four_size_digits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'precision.sqlite'
            with sqlite3.connect(path) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY,corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                    INSERT INTO benchmark_series VALUES
                        (1,'corpus','darwin','arm64','CPU','lastpng','1');
                    INSERT INTO measurements VALUES ('a',1,'ok',1,1);
                ''')
                for ns, size, expected in [
                    (6_500_000, 6500, ['0.00650', '0.006500']),
                    (76_634_300_000, 76_634_300, ['76.6', '76.63']),
                    (1_271_005_000_000, 1_271_005_000, ['1271', '1271']),
                ]:
                    db.execute('UPDATE measurements SET encode_ns=?,png_bytes=?', (ns, size))
                    db.commit()
                    with self.subTest(ns=ns, size=size), patch('sys.stdout', new_callable=io.StringIO) as output:
                        benchmark.print_table(path, [])
                    cells = [cell.strip() for cell in output.getvalue().splitlines()[-1].split('|')[1:-1]]
                    self.assertEqual(cells, ['LastPNG', '1', *expected])

    def test_table_missing_database_reports_an_error_without_creating_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'missing.sqlite'
            with patch('sys.argv', ['benchmark.py', str(path), '--table']), \
                    patch('sys.stderr', new_callable=io.StringIO), \
                    patch.object(benchmark, 'FFI') as ffi, self.assertRaises(SystemExit) as caught:
                benchmark.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(path.exists())
            ffi.assert_not_called()

    def test_table_reports_no_shared_successful_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'disjoint.sqlite'
            with sqlite3.connect(path) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY,corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                    INSERT INTO benchmark_series VALUES
                        (1,'corpus','darwin','arm64','CPU','lastpng','1'),
                        (2,'corpus','darwin','arm64','CPU','lastpng','2');
                    INSERT INTO measurements VALUES ('a',1,'ok',100,100),('b',2,'ok',100,100);
                ''')
            before = path.read_bytes()
            with patch('sys.argv', ['benchmark.py', str(path), '--table']), \
                    patch('sys.stderr', new_callable=io.StringIO) as error, \
                    patch('sys.stdout', new_callable=io.StringIO) as output, \
                    self.assertRaises(SystemExit) as caught:
                benchmark.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('no shared successful samples', error.getvalue())
            self.assertEqual(output.getvalue(), '')
            self.assertEqual(path.read_bytes(), before)

    def test_cpu_samples_keep_each_worker_phase_and_run(self):
        db = sqlite3.connect(':memory:')
        db.execute(benchmark.SERIES_SCHEMA)
        durations = []
        def measure(seconds):
            durations.append(seconds)
            return SimpleNamespace(iterations=30, elapsed_ns=int(seconds * 1e9))
        native = SimpleNamespace(measure_cpu=measure)
        with benchmark.ThreadPoolExecutor(2) as pool:
            for run, phase in [(1, 'start'), (1, 'end'), (2, 'start')]:
                durations.clear()
                samples = benchmark.queue_cpu(pool, native, 2, startup=phase == 'start')
                rate = benchmark.record_cpu(db, [f.result() for f in samples], [1, 2], run, phase)
                self.assertEqual(durations, [0.5, 0.5, 1, 1] if phase == 'start' else [1, 1])
                self.assertEqual(rate, 30)
        rows = db.execute("""SELECT series_id, run_ns, phase, count(*),
                             sum(iterations), sum(elapsed_ns) FROM cpu_samples
                             GROUP BY series_id, run_ns, phase""").fetchall()
        self.assertCountEqual(rows, [(sid, run, phase, 2, 60, 2_000_000_000)
                                     for sid in (1, 2)
                                     for run, phase in [(1, 'start'), (1, 'end'), (2, 'start')]])
        db.close()

    def test_tail_samples_can_finish_on_one_thread_while_another_is_busy(self):
        db = sqlite3.connect(':memory:')
        db.execute(benchmark.SERIES_SCHEMA)
        release = threading.Event()
        counts = iter([10, 30])
        native = SimpleNamespace(measure_cpu=lambda seconds: SimpleNamespace(
            iterations=next(counts), elapsed_ns=1_000_000_000))
        with benchmark.ThreadPoolExecutor(2) as pool:
            busy = pool.submit(release.wait)
            try:
                samples = benchmark.queue_cpu(pool, native, 2, startup=False)
                for future in samples:
                    future.result(timeout=5)
                self.assertFalse(busy.done())
                self.assertEqual(benchmark.record_cpu(db, [f.result() for f in samples], [1], 1, 'end'), 20)
            finally:
                release.set()
        self.assertEqual(db.execute('SELECT count(*), count(DISTINCT worker) FROM cpu_samples').fetchone(),
                         (2, 1))
        db.close()

    def test_negative_pixel_limits_fail_before_loading_native_libraries(self):
        for option in ('--min-pixels', '--max-pixels'):
            with self.subTest(option=option), \
                    patch('sys.argv', ['benchmark.py', '/tmp/unused.sqlite', option, '-1']), \
                    patch('sys.stderr', new_callable=io.StringIO) as stderr, \
                    patch.object(benchmark, 'FFI') as ffi:
                with self.assertRaises(SystemExit) as caught:
                    benchmark.main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn('pixel limits must be nonnegative', stderr.getvalue())
                ffi.assert_not_called()

    def test_pixel_limits_select_images_inclusively_and_default_to_no_upper_limit(self):
        class SelectionChecked(Exception):
            pass

        cases = [([], {1, 2, 3, 4}), (['--min-pixels', '4'], {2, 3, 4}),
                 (['--max-pixels', '6'], {1, 2, 3}),
                 (['--min-pixels', '4', '--max-pixels', '6'], {2, 3}),
                 (['--max-pixels', '0'], set())]
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'images.jsonl'
            manifest.write_text('\n'.join(json.dumps(dict(path=f'{width}.png', width=width, height=2,
                group='test', size=1, color_type=2, depth=8, adam7=0)) for width in range(1, 5)))
            for options, widths in cases:
                def check_selection(db, saved, selected, paths):
                    self.assertEqual(paths, {f'{width}.png' for width in widths})
                    raise SelectionChecked
                with self.subTest(options=options), \
                        patch('sys.argv', ['benchmark.py', str(Path(directory) / 'results.sqlite'),
                              '--manifest', str(manifest), '--encoder', 'lastpng:1', *options]), \
                        patch.object(benchmark, 'FFI') as ffi, \
                        patch.object(benchmark, 'load_rust'), \
                        patch.object(benchmark, 'LINUX', False), \
                        patch.object(benchmark.subprocess, 'check_output', return_value='test'), \
                        patch.object(benchmark, 'pending_series', side_effect=check_selection):
                    ffi.return_value.string.return_value = b'test'
                    with self.assertRaises(SelectionChecked):
                        benchmark.main()

    def test_nonpositive_workers_fail_before_loading_native_libraries(self):
        for value in ('0', '-1'):
            with self.subTest(value=value), \
                    patch('sys.argv', ['benchmark.py', '/tmp/unused.sqlite', '--workers', value]), \
                    patch('sys.stderr', new_callable=io.StringIO) as stderr, \
                    patch.object(benchmark, 'FFI') as ffi:
                with self.assertRaises(SystemExit) as caught:
                    benchmark.main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn('use a positive worker count', stderr.getvalue())
                ffi.assert_not_called()

    @unittest.skipUnless(hasattr(argparse.HelpFormatter, '_set_color'), 'requires argparse color support')
    def test_short_encoder_help_retains_native_argparse_colors(self):
        parser = argparse.ArgumentParser(formatter_class=benchmark.EncoderHelpFormatter, color=True)
        database = parser.add_argument('database')
        action = parser.add_argument('--encoder', nargs='+', metavar=benchmark.ENCODER_METAVAR)
        with patch('_colorize.can_colorize', return_value=True):
            help_text = parser.format_help()
            formatter = parser._get_formatter()
            database_usage = formatter._format_actions_usage([database], [])
            self.assertIn(database_usage, help_text.split('\n\n', 1)[0])
        options = help_text.split('options:', 1)[1]
        self.assertRegex(options, r'\x1b\[[0-9;]+m--encoder\x1b\[0m')
        self.assertIn('NAME[:PRESET,...]', options)
        self.assertNotIn('{' + ','.join(benchmark.PRESETS) + '}', options)
        self.assertEqual(action.metavar, benchmark.ENCODER_METAVAR)

    def test_usage_lists_encoders_and_help_lists_presets_one_encoder_per_line(self):
        with patch('sys.argv', ['benchmark.py', '--help']), patch('sys.stdout', new_callable=io.StringIO) as stdout:
            with self.assertRaises(SystemExit) as caught:
                benchmark.main()
            self.assertEqual(caught.exception.code, 0)
        help_text = stdout.getvalue()
        self.assertRegex(help_text, r'^usage: .* \[database\](?: \[|\n)')
        options = help_text.split('options:', 1)[1]
        self.assertNotIn('{' + ','.join(benchmark.PRESETS) + '}', options)
        self.assertIn('--encoder NAME[:PRESET,...]', options)
        for encoder, presets in benchmark.PRESETS.items():
            self.assertIn(f"{encoder}:{','.join(presets)}", [line.strip() for line in help_text.splitlines()])
        with patch('sys.argv', ['benchmark.py', '--unknown']), patch('sys.stderr', new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit):
                benchmark.main()
        self.assertIn('{' + ','.join(benchmark.PRESETS) + '}[:PRESET,...]', stderr.getvalue())

    def test_defaults_exclude_slow_and_explicit_presets(self):
        self.assertEqual(benchmark.select_encoders(['fpng']), {'fpng': ('default', 'slower')})
        self.assertEqual(benchmark.select_encoders(['fpnge']), {'fpnge': ('1', '2', '3', '4', '5')})
        self.assertEqual(benchmark.select_encoders(None),
                         {e: p for e, p in benchmark.DEFAULT_PRESETS.items() if e not in (*benchmark.NON_PNG, 'fpng', 'fpnge') and p})
        self.assertEqual(benchmark.select_encoders(['avif-aom', 'jxl']),
                         {'avif-aom': ('7', '8', '9'), 'jxl': tuple(map(str, range(1, 8)))})
        self.assertEqual(benchmark.select_encoders(['oxipng', 'oxipng-zopfli', 'webp']),
                         {'oxipng': ('0', '1', '2', '3'), 'webp': tuple(map(str, range(9)))})
        self.assertEqual(benchmark.select_encoders(['avif-aom:9', 'jxl:11']),
                         {'avif-aom': ('9',), 'jxl': ('11',)})
        for selection in ('heic-x265', 'heic-x265:all', 'heic-x265:0,1,9'):
            self.assertEqual(benchmark.select_encoders([selection]), {'heic-x265': ('0', '1', '9')})
        self.assertEqual(benchmark.select_encoders(['fnbli']), {'fnbli': ('default',)})
        self.assertEqual(benchmark.select_encoders(['jixel']),
                         {'jixel': ('fast', 'medium')})
        self.assertEqual(benchmark.select_encoders(['zopflipng', 'oxipng-zopfli']), {})
        self.assertEqual(benchmark.select_encoders(['zopflipng:default']), {'zopflipng': ('default',)})
        self.assertEqual(benchmark.select_encoders(['zopflipng:5']), {'zopflipng': ('5',)})
        self.assertEqual(benchmark.select_encoders(['ect']), {'ect': ('1', '2', '3')})
        self.assertEqual(benchmark.select_encoders(['ect:all']), {'ect': tuple(map(str, range(1, 10)))})
        self.assertEqual(benchmark.select_encoders(['oxipng-zopfli:3,4,5,6']),
                         {'oxipng-zopfli': ('3', '4', '5', '6')})
        self.assertEqual(benchmark.select_encoders(['oxipng:3,4,5,6', 'webp:9', 'avif-aom:0,6', 'jxl:8,9,10']),
                         {'oxipng': ('3', '4', '5', '6'), 'webp': ('9',), 'avif-aom': ('0', '6'), 'jxl': ('8', '9', '10')})
        for encoder in ('spng-miniz', 'spng-ng'):
            self.assertEqual(benchmark.select_encoders(None)[encoder], tuple(map(str, range(1, 10))))
            self.assertEqual(benchmark.select_encoders([encoder]), {encoder: tuple(map(str, range(1, 10)))})
            self.assertEqual(benchmark.select_encoders([encoder + ':0']), {encoder: ('0',)})

    def test_all_selects_every_registered_preset_including_explicit_levels(self):
        for selectors in (['all:all'], [':all'], ['all', ':all'], [':all', 'all']):
            with self.subTest(selectors=selectors):
                self.assertEqual(benchmark.select_encoders(selectors), benchmark.PRESETS)
        self.assertEqual(benchmark.select_encoders(['jxl:1', ':all', 'jxl:2']),
                         {'jxl': benchmark.PRESETS['jxl']})
        for selectors in (['jxl', 'jixel', ':all'], [':all', 'jxl', 'jixel']):
            self.assertEqual(benchmark.select_encoders(selectors),
                             {encoder: benchmark.PRESETS[encoder] for encoder in ('jxl', 'jixel')})
        for encoder, presets in benchmark.PRESETS.items():
            with self.subTest(encoder=encoder):
                self.assertEqual(benchmark.select_encoders([f'{encoder}:all']), {encoder: presets})
        self.assertEqual(benchmark.select_encoders(['jxl:1', 'jxl:all', 'jxl:2']),
                         {'jxl': benchmark.PRESETS['jxl']})
        self.assertEqual(benchmark.select_encoders(['jxl:all,1']),
                         {'jxl': benchmark.PRESETS['jxl']})
        with self.assertRaises(ValueError):
            benchmark.select_encoders(['jxl:all,invalid'])

    def test_all_encoders_uses_default_presets_including_non_png(self):
        expected = {encoder: presets for encoder, presets in benchmark.DEFAULT_PRESETS.items() if presets}
        self.assertEqual(benchmark.select_encoders(['all']), expected)
        self.assertEqual(benchmark.select_encoders(['all', 'qoi']), expected)
        self.assertEqual(benchmark.select_encoders(['qoi', 'all']), expected)

    def test_presets_belong_to_each_encoder_and_repeated_selections_merge(self):
        self.assertEqual(benchmark.select_encoders(['lastpng:3,1', 'webp:5,6', 'lastpng:2']),
                         {'lastpng': ('1', '2', '3'), 'webp': ('5', '6')})
        self.assertEqual(benchmark.select_encoders(['lastpng:1', 'lastpng', 'lastpng:2']),
                         {'lastpng': benchmark.PRESETS['lastpng']})
        self.assertEqual(benchmark.select_encoders(['lastpng', 'lastpng:1']),
                         {'lastpng': benchmark.PRESETS['lastpng']})

    def test_optipng_presets_and_worker_limit(self):
        self.assertEqual(benchmark.select_encoders(['optipng']), {'optipng': ('1', '2')})
        self.assertEqual(benchmark.select_encoders(['optipng:all']), {'optipng': tuple(map(str, range(1, 8)))})
        with self.assertRaisesRegex(ValueError, 'unknown presets for optipng: 0'):
            benchmark.select_encoders(['optipng:0'])
        self.assertEqual(benchmark.select_encoders(['optipng:2']), {'optipng': ('2',)})
        with patch('sys.argv', ['benchmark.py', 'test.sqlite', '--encoder', 'optipng', '--workers', '9']), \
                patch('sys.stderr', new_callable=io.StringIO) as stderr, patch.object(benchmark, 'load_rust') as load:
            with self.assertRaises(SystemExit) as caught:
                benchmark.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('at most eight workers', stderr.getvalue())
            load.assert_not_called()

    def test_invalid_selections_fail_before_loading_native_libraries(self):
        for selection in ('unknown', 'lastpng:fastest', 'lastpng:', ':1', ':', ':all,1', ':all,',
                          'lastpng:1,,2', 'avif-aom:10', 'heic-x265:2', 'heic-x265:8'):
            with self.subTest(selection=selection), patch('sys.argv', ['benchmark.py', 'test.sqlite', '--encoder', selection]), \
                    patch('sys.stderr', new_callable=io.StringIO), patch.object(benchmark, 'load_rust') as load:
                with self.assertRaises(SystemExit) as caught:
                    benchmark.main()
                self.assertEqual(caught.exception.code, 2)
                load.assert_not_called()

    def test_separate_preset_option_is_rejected(self):
        with patch('sys.argv', ['benchmark.py', 'test.sqlite', '--preset', '1']), \
                patch('sys.stderr', new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit) as caught:
                benchmark.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn('unrecognized arguments: --preset 1', stderr.getvalue())


class MeasurementTests(unittest.TestCase):
    def test_images_are_shuffled_but_every_series_uses_the_same_image_order(self):
        paths = [f'{i}.png' for i in range(10)]
        series = [('lastpng', '1'), ('lastpng', '2'), ('lastpng', '3'), ('jxl', '1'), ('jxl', '9')]
        jobs = [(path, encoder, preset) for path in paths for encoder, preset in series]
        batches = benchmark.measurement_batches(jobs)
        ordered = [job for batch in batches for job in batch]
        image_order = list(dict.fromkeys(job[0] for job in ordered))
        self.assertNotEqual(image_order, paths)
        self.assertCountEqual(ordered, jobs)
        self.assertEqual(batches, benchmark.measurement_batches(jobs))
        for encoder, preset in series:
            self.assertEqual([path for path, e, p in ordered if (e, p) == (encoder, preset)], image_order)
        for path in image_order:
            indices = [i for i, job in enumerate(ordered) if job[0] == path]
            self.assertEqual(indices, list(range(indices[0], indices[-1] + 1)))

    def test_batches_preserve_pending_jobs_and_only_share_fast_encodes_of_one_image(self):
        jobs = [('a.png', 'lastpng', '1'), ('a.png', 'lastpng', '2'),
                ('a.png', 'rust-png', 'fast'), ('b.png', 'jxl', '9'),
                ('b.png', 'lastpng', '3')]
        batches = benchmark.measurement_batches(jobs)
        self.assertCountEqual([job for batch in batches for job in batch], jobs)
        self.assertIn(jobs[:3], batches)
        self.assertIn([jobs[3]], batches)
        self.assertIn([jobs[4]], batches)
        self.assertEqual(benchmark.measurement_batches([]), [])

    def test_startup_table_counts_only_selected_inputs_and_presets(self):
        encoders = {'lastpng': ('1', '2'), 'webp': ('6', '9')}
        complete = {('one.png', 'lastpng', '1'), ('two.png', 'lastpng', '1'),
                    ('outside.png', 'lastpng', '2'), ('one.png', 'webp', '6'),
                    ('one.png', 'webp', '7')}
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript('''
            CREATE TABLE benchmark_series(id,corpus,encoder,preset);
            CREATE TABLE measurements(series_id,path,status);
            INSERT INTO benchmark_series VALUES (1,'corpus','lastpng','1'),(2,'corpus','webp','6');
            INSERT INTO measurements VALUES (1,'one.png','ok'),(1,'two.png','unsupported'),
                (1,'outside.png','ok'),(2,'one.png','ok');
        ''')
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            benchmark.print_startup_series(encoders, {'one.png', 'two.png'}, complete, db, 'corpus')
        self.assertEqual([line.split() for line in output.getvalue().splitlines()],
                         [['Encoder:preset', 'OK', 'Done', 'total', 'Default'], ['lastpng:1', '1', '2', '2', '+'],
                          ['lastpng:2', '0', '0', '2', '+'], ['webp:6', '1', '1', '2', '+'], ['webp:9', '0', '0', '2']])
        lines = output.getvalue().splitlines()
        column_start = lines[0].index('OK Done total')
        column_end = lines[0].index('Default') - 2
        for line in lines[1:]:
            self.assertEqual(line[column_end - 1], '2')
            self.assertEqual(line[column_start:column_end],
                             line[column_start:column_end].lstrip().rjust(column_end - column_start))

    def test_startup_table_shows_zero_for_new_or_overwritten_series(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript('''CREATE TABLE benchmark_series(id,corpus,encoder,preset);
            CREATE TABLE measurements(series_id,path,status);''')
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            benchmark.print_startup_series({'lastpng': ('1',)}, {'one.png'}, set(), db, 'corpus')
        self.assertEqual([line.split() for line in output.getvalue().splitlines()],
                         [['Encoder:preset', 'OK', 'Done', 'total', 'Default'], ['lastpng:1', '0', '0', '1', '+']])

    def test_single_measurement_preserves_wall_cpu_decode_and_output(self):
        for elapsed in (1, 99_999_999, 100_000_000, 100_000_001):
            with self.subTest(elapsed=elapsed):
                calls = []
                def encode(*args):
                    calls.append(args)
                    return elapsed, 42, b'png'
                result = benchmark.run_one(('file.png', 'lastpng', '1'), lambda *args: 7, encode)
                self.assertEqual(len(calls), 1)
                self.assertEqual(result, ('file.png', 'lastpng', '1', 1, 'ok', None,
                                          elapsed, 7, 42, b'png'))

    def test_encoding_failure_without_a_timing_is_not_repeated(self):
        calls = []
        def encode(*args):
            calls.append(args)
            raise ValueError("one")
        result = benchmark.run_one(("file.png", "lastpng", "1"), lambda *args: 0, encode)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result[3:6], (1, "error", "one"))
        self.assertEqual(result[6:], (None,) * 9)

    def test_interruption_stops_submission_of_pending_batches(self):
        with patch.object(benchmark, 'queue_cpu', return_value=[]):
            results = benchmark.adapter_measurements(None, [[('file.png', 'lastpng', '1')]], 1,
                                                      lambda: True, lambda *args: None,
                                                      lambda batch: self.fail('unexpected encode'))
            self.assertEqual(list(results), [])

    def test_failure_of_verification_is_counted(self):
        result = benchmark.run_one(("file.png", "lastpng", "1"),
                                   lambda encoder, source, data: -1,
                                   lambda *args: (10, None, b"png"))
        self.assertEqual(result[3:6], (1, "error", "image decode or pixel verification failed"))

    def test_unsupported_input_is_not_retried_or_counted_as_an_encode(self):
        calls = []
        def encode(*args):
            calls.append(args)
            raise benchmark.UnsupportedInput('requires opaque RGB8')
        result = benchmark.run_one(('file.png', 'imagezero', 'default'),
                                   lambda *args: self.fail('unsupported input must not be verified'),
                                   encode)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result[:6], ('file.png', 'imagezero', 'default', 0, 'unsupported', 'requires opaque RGB8'))
        self.assertEqual(result[6:], (None,) * 9)


class MigrationTests(unittest.TestCase):
    def database(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE run(workers INTEGER);
            INSERT INTO run VALUES (4);
            CREATE TABLE measurements(path TEXT, encoder TEXT, preset TEXT,
                repeat INTEGER, filters BLOB, workers INTEGER);
            CREATE TABLE attempts(path TEXT, encoder TEXT, preset TEXT,
                repeat INTEGER, error TEXT, PRIMARY KEY(path,encoder,preset,repeat));
            INSERT INTO measurements VALUES ('file.png','lastpng','1',1,x'000104',4);
            INSERT INTO measurements VALUES ('unknown.png','lastpng','1',1,NULL,4);
            INSERT INTO attempts VALUES ('file.png','lastpng','1',1,NULL);
            INSERT INTO attempts VALUES ('file.png','lastpng','1',2,'failed');
        """)
        return db

    def test_migrate_counts_attempts_compresses_filters_and_is_idempotent(self):
        db = self.database()
        benchmark.migrate_filters(db)
        benchmark.migrate_attempts(db)
        rows = db.execute("SELECT path,attempts,filters_zcompressed FROM measurements ORDER BY path").fetchall()
        self.assertEqual(rows[0][:2], ("file.png", 2))
        self.assertEqual(zlib_ng.decompress(rows[0][2]), bytes([0, 1, 4]))
        self.assertEqual(rows[1], ("unknown.png", None, None))
        self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='attempts'").fetchone())
        benchmark.migrate_filters(db)
        benchmark.migrate_attempts(db)
        self.assertEqual(rows, db.execute("SELECT path,attempts,filters_zcompressed FROM measurements ORDER BY path").fetchall())

    def test_failed_attempt_migration_rolls_back(self):
        db = self.database()
        db.execute("ALTER TABLE measurements ADD COLUMN attempts INTEGER")
        with self.assertRaises(sqlite3.OperationalError):
            benchmark.migrate_attempts(db)
        columns = {r[1] for r in db.execute("PRAGMA table_info(measurements)")}
        self.assertIn("filters", columns)
        self.assertNotIn("filters_zcompressed", columns)
        self.assertEqual(db.execute("SELECT repeat,filters FROM measurements WHERE path='file.png'").fetchone(),
                         (1, bytes([0, 1, 4])))
        self.assertEqual(db.execute("SELECT count(*) FROM attempts").fetchone(), (2,))

    def test_legacy_without_history_does_not_invent_count(self):
        db = self.database()
        db.execute("DROP TABLE attempts")
        benchmark.migrate_attempts(db)
        self.assertEqual(db.execute("SELECT attempts FROM measurements").fetchall(), [(None,), (None,)])

    def series_database(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE run(corpus,os,arch,cpu,workers,repeats,decoder,rustc,repeat_max_mb);
            INSERT INTO run VALUES ('corpus','27.2.1','arch','cpu',4,2,'decoder','rustc',2);
            CREATE TABLE profiles(encoder PRIMARY KEY,version,boundary);
            INSERT INTO profiles VALUES ('lastpng','version','pixels-to-png');
            CREATE TABLE images(path PRIMARY KEY,category,bytes,width,height,color,depth,adam7);
            INSERT INTO images VALUES ('file.png','art',100,2,2,2,8,0);
            INSERT INTO images VALUES ('other.png','art',100,2,2,2,8,0);
            CREATE TABLE measurements(path,encoder,preset,repeat,status,error,encode_ns,decode_ns,
                png_bytes,idat_bytes,color,depth,adam7,filters,workers,
                PRIMARY KEY(path,encoder,preset));
            INSERT INTO measurements VALUES ('file.png','lastpng','1',1,'ok',NULL,10,7,100,40,2,8,0,x'0001',4);
            INSERT INTO measurements SELECT 'other.png',encoder,preset,repeat,status,error,encode_ns,
                decode_ns,png_bytes,idat_bytes,color,depth,adam7,filters,workers FROM measurements;
            CREATE TABLE repeat_overrides(path,encoder,preset,repeats,
                PRIMARY KEY(path,encoder,preset)) WITHOUT ROWID;
        """)
        return db

    def test_existing_series_without_decode_times_keep_measurements(self):
        db = sqlite3.connect(':memory:')
        db.executescript('''
            CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY);
            CREATE TABLE measurements(series_id,encode_ns);
            INSERT INTO measurements VALUES (1,10);
        ''')
        benchmark.migrate_series(db)
        benchmark.migrate_series(db)
        self.assertEqual(db.execute('SELECT encode_ns,decode_ns,encode_cpu_ns FROM measurements').fetchall(),
                         [(10, None, None)])

    def test_series_migration_preserves_results_and_has_no_file_selection(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        rows = db.execute("""SELECT m.path,s.encoder,s.preset,s.workers,s.repeats,s.repeat_max_mb,
            m.attempts,m.encode_ns,m.filters_zcompressed
            FROM measurements m JOIN benchmark_series s ON s.id=m.series_id ORDER BY m.path""").fetchall()
        self.assertEqual([r[:-1] for r in rows], [
            ('file.png','lastpng','1',4,2,2,None,10),
            ('other.png','lastpng','1',4,2,2,None,10)])
        self.assertTrue(all(zlib_ng.decompress(r[-1]) == b'\x00\x01' for r in rows))
        self.assertEqual(db.execute("SELECT corpus,path FROM images ORDER BY path").fetchall(),
                         [('corpus','file.png'),('corpus','other.png')])
        self.assertEqual(set(benchmark.SERIES_COLUMNS) | {'id'},
                         {r[1] for r in db.execute('PRAGMA table_info(benchmark_series)')})
        self.assertNotIn('decoder', {r[1] for r in db.execute('PRAGMA table_info(benchmark_series)')})
        self.assertEqual(db.execute('SELECT decode_ns FROM measurements').fetchall(), [(7,), (7,)])
        self.assertFalse(db.execute('PRAGMA foreign_key_check').fetchall())
        before = list(db.iterdump())
        benchmark.migrate_series(db)
        self.assertEqual(before, list(db.iterdump()))

    def test_list_counts_completed_failed_and_missing_measurements_and_prints_resume_settings(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        original = next(iter(benchmark.read_series(db).values()))
        ids = benchmark.prepare_series(db, [dict(original, preset='2', workers=8, repeats=1),
                                            dict(original, preset='3')], False)
        db.executescript("""
            INSERT INTO images SELECT corpus,'third.png',category,bytes,width,height,color,depth,adam7
                FROM images LIMIT 1;
            INSERT INTO images SELECT corpus,'fourth.png',category,bytes,width,height,color,depth,adam7
                FROM images LIMIT 1;
            INSERT INTO measurements(path,series_id,status) VALUES ('third.png',1,'ok'),('fourth.png',1,'ok');
            UPDATE measurements SET status='unsupported' WHERE path='other.png';
        """)
        db.executemany('INSERT INTO measurements(path,series_id,status) VALUES (?,?,?)',
                       [('file.png', ids['lastpng', '2'], 'ok'),
                        ('other.png', ids['lastpng', '2'], 'unsupported'),
                        ('third.png', ids['lastpng', '2'], 'error')])
        before = list(db.iterdump())
        with patch('sys.argv', ['benchmark.py']), patch('sys.stdout', new_callable=io.StringIO) as output:
            benchmark.list_series(db, Path('some database.sqlite'))
        text = output.getvalue()
        lines = text.splitlines()
        self.assertEqual(re.split(r' {2,}', next(line for line in lines if line.startswith('Encoder:preset'))),
                         ['Encoder:preset', 'OK Done total', 'Default', 'Workers', 'Version'])
        self.assertEqual([re.split(r' {2,}', line) for line in lines if line.startswith('lastpng:')],
                         [['lastpng:1', '3 4 4', '+', '4', 'version'],
                          ['lastpng:2', '1 2 4', '+', '8', 'version'],
                          ['lastpng:3', '0 0 4', '+', '4', 'version']])
        commands = [shlex.split(line) for line in lines if line.startswith('python ')]
        self.assertEqual(commands, [
            ['python', 'benchmark.py', 'some database.sqlite', '--encoder', 'lastpng:2',
             '--workers', '8'],
            ['python', 'benchmark.py', 'some database.sqlite', '--encoder', 'lastpng:3',
             '--workers', '4'],
        ])
        self.assertIn('corpus | darwin/arch | cpu', text)
        self.assertEqual(before, list(db.iterdump()))

    def test_list_keeps_corpora_separate_and_unsupported_inputs_are_complete(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        original = next(iter(benchmark.read_series(db).values()))
        ids = benchmark.prepare_series(db, [dict(original, corpus='another')], False)
        db.execute("INSERT INTO images SELECT 'another',path,category,bytes,width,height,color,depth,adam7 FROM images WHERE path='file.png'")
        db.execute("INSERT INTO measurements(path,series_id,status) VALUES ('file.png',?,'unsupported')",
                   (ids['lastpng', '1'],))
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            benchmark.list_series(db, Path('test.sqlite'))
        text = output.getvalue()
        self.assertIn('another | darwin/arch | cpu', text)
        self.assertEqual([line.split() for line in text.splitlines() if line.startswith('lastpng:1')],
                         [['lastpng:1', '0', '1', '1', '+', '4', 'version'],
                          ['lastpng:1', '2', '2', '2', '+', '4', 'version']])
        self.assertIn('All series are complete.', text)
        self.assertNotIn('python ', text)

    def test_list_reads_legacy_database_without_migrating(self):
        db = self.series_database()
        db.execute("UPDATE measurements SET status='error' WHERE path='other.png'")
        before = list(db.iterdump())
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            benchmark.list_series(db, Path('test.sqlite'))
        self.assertEqual(next(line.split() for line in output.getvalue().splitlines()
                              if line.startswith('lastpng:1')), ['lastpng:1', '1', '1', '2', '+', '4', 'version'])
        self.assertIn('--encoder lastpng:1 --workers 4', output.getvalue())
        self.assertNotIn('--repeats', output.getvalue())
        self.assertNotIn('--repeat-max-mb', output.getvalue())
        self.assertEqual(before, list(db.iterdump()))

    def test_list_cli_is_read_only_and_does_not_load_codecs_or_corpus(self):
        source = self.series_database()
        source.execute("UPDATE measurements SET status='error' WHERE path='other.png'")
        benchmark.migrate_series(source)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.sqlite'
            with sqlite3.connect(path) as db:
                source.backup(db)
            before = path.read_bytes()
            with patch('sys.argv', ['benchmark.py', str(path), '--list']), \
                    patch('sys.stdout', new_callable=io.StringIO) as output, \
                    patch.object(benchmark, 'FFI') as ffi, \
                    patch.object(benchmark, 'CORPUS', Path(directory) / 'missing-corpus'):
                benchmark.main()
            ffi.assert_not_called()
            self.assertIn('lastpng:1', output.getvalue())
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ['test.sqlite'])
            for machine, arch in [('arm64','arm64'), ('aarch64','arm64'), ('x86_64','amd64')]:
                default_path = Path(directory) / f'iteration-{arch}.sqlite'
                with sqlite3.connect(default_path) as db:
                    source.backup(db)
                default_before = default_path.read_bytes()
                with self.subTest(machine=machine), \
                        patch('sys.argv', ['benchmark.py', '--list']), \
                        patch.object(benchmark, 'HERE', Path(directory)), \
                        patch.object(benchmark.platform, 'machine', return_value=machine), \
                        patch('sys.stdout', new_callable=io.StringIO) as output, \
                        patch.object(benchmark, 'FFI') as ffi:
                    benchmark.main()
                ffi.assert_not_called()
                self.assertIn('lastpng:1', output.getvalue())
                self.assertEqual(default_path.read_bytes(), default_before)
            manifest = Path(directory) / 'subset.jsonl'
            with patch('sys.argv', ['benchmark.py', str(path), '--list', '--manifest', str(manifest)]), \
                    patch('sys.stdout', new_callable=io.StringIO) as output, \
                    patch.object(benchmark, 'FFI') as ffi:
                benchmark.main()
            ffi.assert_not_called()
            self.assertIn(f'--manifest {manifest}', output.getvalue())
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(manifest.exists())
            missing = Path(directory) / 'missing.sqlite'
            with patch('sys.argv', ['benchmark.py', str(missing), '--list']), \
                    patch('sys.stderr', new_callable=io.StringIO), self.assertRaises(SystemExit) as caught:
                benchmark.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(missing.exists())

    def test_list_empty_database_and_unavailable_presets(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            benchmark.list_series(db, Path('test.sqlite'))
        self.assertEqual(output.getvalue(), 'No benchmark series.\n')
        db = self.series_database()
        benchmark.migrate_series(db)
        db.execute("UPDATE benchmark_series SET preset='retired-1'")
        db.execute("DELETE FROM measurements WHERE path='other.png'")
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            benchmark.list_series(db, Path('test.sqlite'))
        self.assertIn('lastpng:retired-1', output.getvalue())
        self.assertIn('unavailable in the current benchmark', output.getvalue())
        self.assertNotIn('python ', output.getvalue())

    def test_migration_reports_all_conflicts_without_changing_database(self):
        db = self.series_database()
        db.executescript("""
            UPDATE measurements SET workers=8 WHERE path='file.png';
            INSERT INTO repeat_overrides VALUES ('file.png','lastpng','1',1);
            INSERT INTO measurements SELECT path,encoder,'2',repeat,status,error,encode_ns,
                decode_ns,png_bytes,idat_bytes,color,depth,adam7,filters,workers FROM measurements;
        """)
        before = list(db.iterdump())
        with self.assertRaises(ValueError) as caught:
            benchmark.migrate_series(db)
        message = str(caught.exception)
        for text in ("'lastpng', '1'", "'lastpng', '2'", "workers="):
            self.assertIn(text, message)
        self.assertEqual(before, list(db.iterdump()))

    def test_series_migration_preserves_different_settings_between_presets(self):
        db = self.series_database()
        db.executescript("""
            UPDATE measurements SET preset='2',workers=8 WHERE path='other.png';
            INSERT INTO repeat_overrides VALUES ('other.png','lastpng','2',1);
        """)
        benchmark.migrate_series(db)
        self.assertEqual(db.execute('SELECT preset,workers,repeats FROM benchmark_series ORDER BY preset').fetchall(),
                         [('1',4,2),('2',8,1)])

    def test_resume_checks_all_settings_before_writing_any_selected_series(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        original = next(iter(benchmark.read_series(db).values()))
        before = list(db.iterdump())
        for field in benchmark.SERIES_SETTINGS:
            if field == 'version':
                continue
            with self.subTest(field=field):
                changed = dict(original, **{field: 'changed'})
                with self.assertRaisesRegex(ValueError, field):
                    benchmark.prepare_series(db, [dict(original, preset='2'), changed], False)
                self.assertEqual(before, list(db.iterdump()))

    def test_completed_series_skip_settings_checks_and_preserve_results(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                db = self.series_database()
                db.execute("UPDATE measurements SET status='unsupported' WHERE path='other.png'")
                db.commit()
                if not legacy:
                    benchmark.migrate_series(db)
                saved = benchmark.read_series(db)
                original = next(iter(saved.values()))
                changed = dict(original, workers=8, repeats=1)
                before = list(db.iterdump())
                pending, complete = benchmark.pending_series(db, saved, [changed], {'file.png', 'other.png'})
                self.assertEqual(pending, [])
                self.assertEqual(complete, {('file.png', 'lastpng', '1'), ('other.png', 'lastpng', '1')})
                self.assertEqual(benchmark.check_series(saved, pending), [])
                self.assertEqual(before, list(db.iterdump()))

    def test_pending_series_still_check_settings_and_respect_file_selection(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        original = next(iter(benchmark.read_series(db).values()))
        benchmark.prepare_series(db, [dict(original, preset='2')], False)
        db.execute("UPDATE measurements SET status='error' WHERE path='other.png'")
        db.commit()
        saved = benchmark.read_series(db)
        changed = dict(original, workers=8, repeats=1)
        selected = [changed, dict(changed, preset='2')]
        before = list(db.iterdump())
        for paths in ({'file.png', 'other.png'}, {'file.png', 'missing.png'}):
            with self.subTest(paths=paths):
                pending, _ = benchmark.pending_series(db, saved, selected, paths)
                self.assertEqual(pending, selected)
                with self.assertRaisesRegex(ValueError, 'workers: saved 4, requested 8'):
                    benchmark.prepare_series(db, pending, False)
                self.assertEqual(before, list(db.iterdump()))
        pending, _ = benchmark.pending_series(db, saved, selected, {'file.png'})
        self.assertEqual(pending, [selected[1]])

    def test_version_change_warns_and_resumes_without_replacing_saved_results(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        original = next(iter(benchmark.read_series(db).values()))
        before = db.execute('SELECT * FROM measurements ORDER BY path').fetchall()
        with patch('sys.stderr', new_callable=io.StringIO) as stderr:
            ids = benchmark.prepare_series(db, [dict(original, version='1.0.3 git ec2eabda'),
                                                dict(original, preset='2', version='1.0.3 git ec2eabda')], False)
        self.assertEqual(len(ids), 2)
        self.assertEqual(stderr.getvalue(),
                         "warning: Series: ('corpus', 'darwin', 'arch', 'lastpng', '1'):\n"
                         "    version: saved 'version', loaded '1.0.3 git ec2eabda'\n")
        self.assertEqual(db.execute('SELECT * FROM measurements ORDER BY path').fetchall(), before)
        self.assertEqual(db.execute("SELECT version FROM benchmark_series WHERE preset='1'").fetchone(), ('version',))
        self.assertEqual(db.execute("SELECT version FROM benchmark_series WHERE preset='2'").fetchone(),
                         ('1.0.3 git ec2eabda',))

    def test_overwrite_deletes_whole_selected_series_and_preserves_other_series(self):
        db = self.series_database()
        db.execute("INSERT INTO measurements SELECT path,encoder,'2',repeat,status,error,encode_ns,decode_ns,"
                   "png_bytes,idat_bytes,color,depth,adam7,filters,workers FROM measurements WHERE path='file.png'")
        db.commit()
        benchmark.migrate_series(db)
        original = next(r for r in benchmark.read_series(db).values() if r['preset'] == '1')
        ids = benchmark.prepare_series(db, [dict(original, workers=8, repeats=1)], True)
        self.assertEqual(db.execute('SELECT count(*) FROM measurements WHERE series_id=?',
                                    (ids['lastpng','1'],)).fetchone(), (0,))
        self.assertEqual(db.execute('SELECT count(*) FROM measurements').fetchone(), (1,))
        self.assertEqual(db.execute("SELECT workers,repeats FROM benchmark_series WHERE preset='1'").fetchone(), (8,1))

    def test_resume_reports_each_conflicting_preset_and_recommended_flags(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        original = next(iter(benchmark.read_series(db).values()))
        benchmark.prepare_series(db, [dict(original, preset='2')], False)
        with self.assertRaises(ValueError) as caught:
            benchmark.prepare_series(db, [dict(original, workers=8), dict(original, preset='2', workers=8)], False)
        for text in ("'lastpng', '1'", "'lastpng', '2'", '--workers 4', '--overwrite'):
            self.assertIn(text, str(caught.exception))
        self.assertEqual(str(caught.exception),
                         "incompatible benchmark series:\n"
                         "Series: ('corpus', 'darwin', 'arch', 'lastpng', '1'):\n"
                         "    workers: saved 4, requested 8\n"
                         "    resume with --workers 4 if the other conditions match or use --overwrite\n\n"
                         "Series: ('corpus', 'darwin', 'arch', 'lastpng', '2'):\n"
                         "    workers: saved 4, requested 8\n"
                         "    resume with --workers 4 if the other conditions match or use --overwrite")

    def test_resume_ignores_saved_repeat_settings(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        saved = benchmark.read_series(db)
        original = next(iter(saved.values()))
        self.assertEqual(benchmark.check_series(saved, [dict(original, repeats=1, repeat_max_mb=None)]), [])

    def test_series_migration_stores_platform_without_os_version(self):
        for old, expected in [('27.2.1', 'darwin'), ('Linux 7.0.14-linuxkit', 'linux')]:
            with self.subTest(platform=expected):
                db = self.series_database()
                db.execute('UPDATE run SET os=?', (old,))
                db.commit()
                benchmark.migrate_series(db)
                self.assertEqual(db.execute('SELECT os FROM benchmark_series').fetchall(), [(expected,)])

    def test_unused_decoder_column_does_not_block_resume_or_new_series(self):
        db = self.series_database()
        benchmark.migrate_series(db)
        db.execute("ALTER TABLE benchmark_series ADD COLUMN decoder TEXT")
        db.execute("UPDATE benchmark_series SET decoder='previous verifier'")
        db.commit()
        original = next(iter(benchmark.read_series(db).values()))
        self.assertNotIn('decoder', original)
        ids = benchmark.prepare_series(db, [original, dict(original, preset='2')], False)
        self.assertEqual(len(ids), 2)
        self.assertEqual(db.execute("SELECT decoder FROM benchmark_series WHERE preset='1'").fetchone(),
                         ('previous verifier',))
        self.assertEqual(db.execute("SELECT decoder FROM benchmark_series WHERE preset='2'").fetchone(), (None,))


if __name__ == "__main__":
    unittest.main()
