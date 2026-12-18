from pathlib import Path
import io
import sqlite3
import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import plot


class PlotTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_size_axis_label_stays_fixed_when_tick_digit_count_changes(self):
        import matplotlib
        matplotlib.use('Agg')

        for speed in (False, True):
            for size in (1, 100, 20_000, 200_000):
                comparison = plot.Comparison([
                    plot.Point('lastpng', '1', 1, size, 50, size),
                    plot.Point('lastpng', '2', 2, size * .8, 25, size * .8),
                ], 2, 'CPU', 'linux/amd64')
                def check_figure(fig, *args, **kwargs):
                    fig.set_dpi(kwargs['dpi'])
                    fig.canvas.draw()
                    renderer = fig.canvas.get_renderer()
                    ax, = fig.axes
                    box = ax.yaxis.label.get_window_extent(renderer)
                    self.assertAlmostEqual((box.x0 + box.x1) / 2 / fig.bbox.width, 12.7 / 1280)
                    self.assertGreaterEqual(box.x0, 0)
                    self.assertAlmostEqual((box.y0 + box.y1) / 2, (ax.bbox.y0 + ax.bbox.y1) / 2)
                    self.assertAlmostEqual(ax.get_position().x0, .06)
                with self.subTest(speed=speed, size=size), \
                        patch('matplotlib.figure.Figure.savefig', check_figure), \
                        patch.object(plot, 'place_labels'):
                    plot.render(comparison, Path(tempfile.gettempdir()) / 'label-check.png', speed=speed)

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_lines_follow_preset_order_when_times_and_speeds_are_nonmonotonic(self):
        import matplotlib
        matplotlib.use('Agg')

        points = [plot.Point('jxl', preset, seconds, size, speed, percent)
                  for preset, seconds, size, speed, percent in (
                      ('10', 7, 80, 3, 80), ('5', 3, 100, 6, 100),
                      ('4', 4, 110, 5, 110), ('6', 6, 90, 4, 90))]
        comparison = plot.Comparison(points, 4, 'CPU', 'linux/amd64')
        with tempfile.TemporaryDirectory() as directory:
            for speed in (False, True):
                with self.subTest(speed=speed):
                    def check_figure(fig, *args, **kwargs):
                        ax, = fig.axes
                        line, = ax.lines
                        self.assertEqual(list(line.get_xdata()), [5, 6, 4, 3] if speed else [4, 3, 6, 7])
                        self.assertEqual(list(line.get_ydata()), [110, 100, 90, 80])
                    with patch('matplotlib.figure.Figure.savefig', check_figure), patch.object(plot, 'place_labels'):
                        plot.render(comparison, Path(directory) / 'order.png', speed=speed)

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_encoder_colors_preserve_lastpng_webp_and_registered_colors_across_selections(self):
        colors = plot.encoder_colors(plot.PRESETS)
        self.assertEqual(colors['lastpng'], '#005EA7')
        self.assertEqual(colors['webp'], '#C52B36')
        self.assertEqual(len(set(colors.values())), len(colors))
        for encoder in plot.PRESETS:
            self.assertEqual(plot.encoder_colors([encoder]), {encoder: colors[encoder]})
        selected = ['spng-ng', 'lastpng', 'spng-miniz', 'fnbli']
        self.assertEqual(plot.encoder_colors(selected), {name: colors[name] for name in selected})

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_new_encoder_colors_do_not_repeat_or_exhaust_the_old_twenty_color_palette(self):
        from matplotlib.colors import to_rgb

        names = [*plot.PRESETS, *(f'new-encoder-{i}' for i in range(40))]
        colors = plot.encoder_colors(names)
        self.assertEqual(colors, plot.encoder_colors(list(reversed(names))))
        self.assertEqual(len(set(colors.values())), len(names))
        self.assertEqual({name: colors[name] for name in plot.PRESETS}, plot.encoder_colors(plot.PRESETS))
        for name in ('spng-miniz', 'spng-ng', 'fnbli', *(f'new-encoder-{i}' for i in range(40))):
            channels = to_rgb(colors[name])
            linear = [channel / 12.92 if channel <= .04045 else ((channel + .055) / 1.055) ** 2.4
                      for channel in channels]
            luminance = sum(channel * weight for channel, weight in zip(linear, (.2126, .7152, .0722)))
            self.assertGreaterEqual(1.05 / (luminance + .05), 4.5)

    def test_help_lists_all_shared_encoders_and_presets(self):
        import io
        with patch('sys.argv', ['plot.py', '--help']), patch('sys.stdout', new_callable=io.StringIO) as stdout:
            with self.assertRaises(SystemExit) as caught:
                plot.main()
            self.assertEqual(caught.exception.code, 0)
        help_text = stdout.getvalue()
        self.assertRegex(help_text, r'^usage: .* database(?: \[|\n)')
        options = help_text.split('options:', 1)[1]
        self.assertNotIn('{' + ','.join(plot.PRESETS) + '}', options)
        self.assertIn('--encoder NAME[:PRESET,...]', options)
        self.assertIn('{' + ','.join(plot.PRESETS) + '}[:PRESET,...]', help_text)
        for encoder, presets in plot.PRESETS.items():
            self.assertIn(f"{encoder}:{','.join(presets)}", [line.strip() for line in help_text.splitlines()])

    def test_tradeoff_table_compares_against_last_retained_pareto_point(self):
        comparison = plot.Comparison([
            plot.Point('a', '1', 1, 100),
            plot.Point('a', 'same-time-worse', 1, 110),
            plot.Point('b', '2', 2, 99.5),
            plot.Point('c', '3', 4, 98),
            plot.Point('d', 'dominated', 5, 99),
            plot.Point('e', '4', 8, 97.51),
        ], 10, 'CPU', 'linux/amd64')
        table = plot.tradeoff_table(comparison)
        lines = [line for line in table.splitlines() if line.startswith('|')]
        cells = [[cell.strip() for cell in line.split('|')[1:-1]] for line in lines]
        self.assertEqual(cells[0], ['Encoder', 'Preset', 'time, s', 'size, MB'])
        self.assertEqual(cells[2:], [['a', '1', '1.00', '100.0'], ['c', '3', '4.00', '98.00']])
        separators = [[i for i, character in enumerate(line) if character == '|'] for line in lines]
        self.assertTrue(all(positions == separators[0] for positions in separators))
        self.assertNotIn('Compared with', table)
        self.assertNotIn('Skip', table)
        self.assertNotIn('same-time-worse', table)
        self.assertNotIn('dominated', table)

    def test_tradeoff_table_uses_display_names_and_preserves_unknown_names(self):
        comparison = plot.Comparison([plot.Point('lastpng', '1', 1, 100),
                                      plot.Point('spng-ng', '2', 2, 90),
                                      plot.Point('spng-miniz', '2', 3, 85),
                                      plot.Point('custom', '3', 4, 80)], 10, 'CPU', 'linux/amd64')
        rows = [line for line in plot.tradeoff_table(comparison).splitlines() if line.startswith('|')][2:]
        self.assertEqual([line.split('|')[1].strip() for line in rows],
                         ['LastPNG', 'spng+zlib-ng', 'spng+miniz', 'custom'])

    def test_tradeoff_table_keeps_exactly_one_percent_per_doubling(self):
        comparison = plot.Comparison([plot.Point('a', '1', 1, 100), plot.Point('b', '2', 2, 99)],
                                     10, 'CPU', 'linux/amd64')
        last_row = plot.tradeoff_table(comparison).splitlines()[-1]
        self.assertEqual([cell.strip() for cell in last_row.split('|')[1:-1]], ['b', '2', '2.00', '99.00'])

    def test_tradeoff_table_formats_four_significant_size_digits_and_three_time_digits(self):
        points = [plot.Point('encoder', str(i), seconds, size)
                  for i, (seconds, size) in enumerate(zip((.01234, 1.234, 12.34, 123.4, 1234, 12345),
                                                         (1000.4, 800.4, 600.4, 400.4, 200.4, .0065432)))]
        table = plot.tradeoff_table(plot.Comparison(points, 10, 'CPU', 'linux/amd64'))
        rows = [line for line in table.splitlines() if line.startswith('|')][2:]
        self.assertEqual([[cell.strip() for cell in line.split('|')[1:-1]][2:] for line in rows],
                         [['0.0123', '1000'], ['1.23', '800.4'], ['12.3', '600.4'],
                          ['123', '400.4'], ['1234', '200.4'], ['12345', '0.006543']])

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_size_axis_marks_its_lower_bound_in_bold(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt

        for minimum, maximum in ((20, 100), (80, 100), (75, 165), (111, 317)):
            comparison = plot.Comparison([plot.Point('lastpng', '1', 1, minimum),
                                          plot.Point('lastpng', '2', 2, maximum)], 2, 'CPU', 'linux/amd64')
            def check_figure(fig, *args, **kwargs):
                ax, = fig.axes
                raw_lower, raw_upper = plot.size_limits([minimum, maximum])
                lower, upper = ax.get_ylim()
                self.assertLessEqual(lower, raw_lower)
                self.assertEqual(upper, raw_upper)
                self.assertEqual(lower % 5, 0)
                if (minimum, maximum) == (75, 165):
                    self.assertEqual(lower, 60)
                if (minimum, maximum) == (111, 317):
                    self.assertEqual(lower, 100)
                self.assertEqual(ax.get_yticks()[0], ax.get_ylim()[0])
                self.assertEqual(ax.get_yticklabels()[0].get_fontweight(), 'bold')
                self.assertTrue(all(label.get_fontweight() == 'normal' for label in ax.get_yticklabels()[1:]))
                self.assertTrue(all(label.get_fontweight() == 'normal' for label in ax.get_xticklabels()))
            with self.subTest(minimum=minimum), patch.object(plt.Figure, 'savefig', check_figure):
                plot.render(comparison, Path(tempfile.gettempdir()) / 'boundary-check.svg')

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_ymax_extends_curve_and_labels_preset_above_plot(self):
        import matplotlib
        matplotlib.use('Agg')

        comparison = plot.Comparison([plot.Point('webp', '1', 1, 180),
                                      plot.Point('webp', '2', 10, 80)], 2, 'CPU', 'linux/amd64')

        def check_figure(fig, *args, **kwargs):
            fig.canvas.draw()
            ax, = fig.axes
            self.assertEqual(ax.get_ylim()[1], 130)
            line, = ax.lines
            self.assertGreaterEqual(line.get_tightbbox(fig.canvas.get_renderer()).y1, fig.bbox.y1)
            label, = [text for text in ax.texts if text.get_text().strip() == '1']
            triangle, = [text for text in ax.texts if text.get_text() == '▴']
            badge = label.get_bbox_patch().get_window_extent()
            self.assertTrue(badge.contains(*triangle.get_window_extent().get_points().mean(axis=0)))
            self.assertGreater(badge.y0, ax.bbox.y1)
            self.assertGreaterEqual(fig.bbox.y1 - badge.y1, 0)
            self.assertLess(fig.bbox.y1 - badge.y1, fig.dpi * .1)
            curve = line.get_path().transformed(line.get_transform())
            self.assertFalse(curve.intersects_bbox(badge, filled=False))
            self.assertTrue(curve.intersects_bbox(badge.padded(fig.dpi * .1), filled=False))

        with patch('matplotlib.figure.Figure.savefig', check_figure):
            plot.render(comparison, Path(tempfile.gettempdir()) / 'limit.png', ymax=130)

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_coincident_presets_skip_labels_that_do_not_fit_near_the_point(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 3))
        self.addCleanup(plt.close, fig)
        points = [plot.Point('webp', str(i), 1, 1) for i in range(20)]
        ax.set(xlim=(0, 2), ylim=(0, 2))
        plot.place_labels(fig, ax, {'webp': points}, {'webp': '#C52B36'})
        labels = [text for text in ax.texts if text.get_text() != 'webp']
        self.assertIn('webp', {text.get_text() for text in ax.texts})
        self.assertGreater(len(labels), 0)
        self.assertLess(len(labels), len(points))
        self.assertTrue({text.get_text() for text in labels}.issubset(map(str, range(20))))
        renderer = fig.canvas.get_renderer()
        for i, label in enumerate(labels):
            self.assertLessEqual(sum(value ** 2 for value in label.get_position()), 23 ** 2 + 1e-6)
            box = label.get_window_extent(renderer).padded(2)
            for other in labels[i + 1:]:
                self.assertFalse(box.overlaps(other.get_window_extent(renderer).padded(2)))

    def test_speed_uses_per_image_medians_and_original_packed_raster_size(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'speed.sqlite'
            with sqlite3.connect(database) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id,corpus,os,arch,cpu,encoder,preset);
                    INSERT INTO benchmark_series VALUES (1,'corpus','linux','amd64','CPU','lastpng','1');
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                    INSERT INTO measurements VALUES ('small',1,'ok',1000000000,100);
                    INSERT INTO measurements VALUES ('large',1,'ok',3000000000,200);
                    INSERT INTO measurements VALUES ('failed',1,'error',1,1);
                    CREATE TABLE images(corpus,path,width,height,color,depth);
                    INSERT INTO images VALUES ('corpus','small',1000,1000,2,8);
                    INSERT INTO images VALUES ('corpus','large',3000,3000,2,8);
                ''')
            comparison = plot.load_comparison(database, [], speed=True)
            point, = comparison.points
            self.assertEqual(comparison.images, 2)
            self.assertEqual(point.mpx_per_second, 2)
            self.assertAlmostEqual(point.percent, (100 / 3000000 + 200 / 27000000) * 50)
            with sqlite3.connect(database) as db:
                db.execute("DELETE FROM measurements WHERE path='large'")
            point, = plot.load_comparison(database, [], speed=True).points
            self.assertEqual(point.mpx_per_second, 1)
            with sqlite3.connect(database) as db:
                db.execute("UPDATE images SET width=9,height=2,color=0,depth=1 WHERE path='small'")
            point, = plot.load_comparison(database, [], speed=True).points
            self.assertEqual(point.percent, 2500)
            with sqlite3.connect(database) as db:
                db.execute("UPDATE images SET width=1000,height=1000,color=2,depth=8 WHERE path='small'")
            with sqlite3.connect(database) as db:
                db.executemany('INSERT INTO measurements VALUES (?,1,\'ok\',1000000000,100)',
                               [(str(i),) for i in range(9)])
                db.executemany('INSERT INTO images VALUES (\'corpus\',?,1000,1000,2,8)',
                               [(str(i),) for i in range(9)])
                db.execute("INSERT INTO measurements VALUES ('huge',1,'ok',10000000000,100)")
                db.execute("INSERT INTO images VALUES ('corpus','huge',10000,100000,2,8)")
            point, = plot.load_comparison(database, [], speed=True).points
            self.assertEqual(point.mpx_per_second, 1)
            self.assertAlmostEqual(point.percent, 100 / 3000000 * 100)
            with sqlite3.connect(database) as db:
                db.execute("DELETE FROM images WHERE path='small'")
            with self.assertRaisesRegex(ValueError, 'requires image dimensions'):
                plot.load_comparison(database, [], speed=True)

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_speed_connects_median_points_without_intervals(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt

        comparison = plot.Comparison([plot.Point('lastpng', '1', 1, 2, 50, 12.5),
                                      plot.Point('lastpng', '2', 2, 1, 25, 6.25)],
                                     10, 'CPU', 'linux/amd64')
        def check_figure(fig, *args, **kwargs):
            ax, = fig.axes
            self.assertEqual(len(ax.patches), 0)
            point, = ax.lines
            self.assertEqual(point.get_color(), '#005EA7')
            self.assertEqual(list(point.get_xdata()), [50, 25])
            self.assertEqual(list(point.get_ydata()), [12.5, 6.25])
            self.assertEqual(point.get_linestyle(), '-')
            self.assertEqual(point.get_marker(), 'o')
        with patch.object(plt.Figure, 'savefig', check_figure):
            plot.render(comparison, Path(tempfile.gettempdir()) / 'interval-check.svg', speed=True)

    @unittest.skipUnless(find_spec('matplotlib'), 'requires the plot extra')
    def test_visible_clustered_preset_labels_stay_near_and_nearest_their_own_points(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        self.addCleanup(plt.close, fig)
        points = [plot.Point('webp', str(i), x, 1 - (x - 1) * .08)
                  for i, x in enumerate((1, 1.025, 1.05), 3)]
        ax.set(xlim=(.5, 2), ylim=(.5, 1.5))
        ax.plot([p.seconds for p in points], [p.megabytes for p in points], marker='o')
        plot.place_labels(fig, ax, {'webp': points}, {'webp': '#C52B36'})
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        positions = ax.transData.transform([(p.seconds, p.megabytes) for p in points])
        labels = {text.get_text(): text for text in ax.texts if text.get_text() != 'webp'}
        self.assertGreater(len(labels), 0)
        for point, position in zip(points, positions):
            label = labels.get(point.preset)
            if label is None:
                continue
            self.assertLessEqual(sum(value ** 2 for value in label.get_position()), 23 ** 2 + 1e-6)
            box = label.get_window_extent(renderer)
            center = ((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)
            own_distance = sum((a - b) ** 2 for a, b in zip(center, position))
            for other in positions:
                self.assertLessEqual(own_distance, sum((a - b) ** 2 for a, b in zip(center, other)) + 1e-6)

    def test_selectors_default_to_all_and_merge_explicit_presets(self):
        self.assertEqual(plot.parse_selectors(['all']), dict.fromkeys(plot.PRESETS))
        for selector in ('all:all', ':all'):
            with self.subTest(selector=selector):
                self.assertEqual(plot.parse_selectors([selector]),
                                 {encoder: set(presets) for encoder, presets in plot.PRESETS.items()})
        self.assertEqual(plot.parse_selectors(['lastpng:1,2', 'lastpng:3', 'rust-png']),
                         {'lastpng': {'1', '2', '3'}, 'rust-png': None})
        self.assertEqual(plot.parse_selectors(['lastpng:1', 'lastpng', 'lastpng:2']),
                         {'lastpng': None})
        for selector in ('lastpng:', ':1', ':', ':all,1', ':all,', 'lastpng:1,,2'):
            with self.subTest(selector=selector), self.assertRaises(ValueError):
                plot.parse_selectors([selector])

    def test_default_presets_exclude_explicit_levels_from_the_shared_sample_set(self):
        defaults = {'spng-miniz': tuple(map(str, range(1, 10))),
                    'spng-ng': tuple(map(str, range(1, 10))),
                    'avif-aom': ('7', '8', '9'),
                    'jxl': tuple(map(str, range(1, 8))),
                    'oxipng': ('0', '1', '2', '3'),
                    'optipng': ('1', '2'),
                    'ect': ('1', '2', '3'),
                    'oxipng-zopfli': (),
                    'webp': tuple(map(str, range(9))),
                    'zopflipng': (),
                    'fpng': ('default', 'slower')}
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'defaults.sqlite'
            with sqlite3.connect(database) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY, corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                ''')
                for encoder in defaults:
                    for preset in plot.PRESETS[encoder]:
                        series_id = db.execute('INSERT INTO benchmark_series VALUES (NULL,?,?,?,?,?,?)',
                                               ('corpus', 'linux', 'amd64', 'CPU', encoder, preset)).lastrowid
                        db.execute("INSERT INTO measurements VALUES ('shared',?,'ok',100,100)", (series_id,))
                        if preset in defaults[encoder]:
                            db.execute("INSERT INTO measurements VALUES ('defaults-only',?,'ok',100,100)", (series_id,))
            expected = {(encoder, preset) for encoder, presets in defaults.items() for preset in presets}
            for selectors in ([], list(defaults)):
                comparison = plot.load_comparison(database, selectors)
                selected = expected if selectors else {p for p in expected if p[0] not in (*plot.NON_PNG, 'fpng')}
                self.assertEqual({(p.encoder, p.preset) for p in comparison.points}, selected)
                self.assertEqual(comparison.images, 2)
            for encoder, presets in defaults.items():
                if presets:
                    comparison = plot.load_comparison(database, [encoder])
                    self.assertEqual({p.preset for p in comparison.points}, set(presets))
                else:
                    with self.assertRaisesRegex(ValueError, 'no active presets selected'):
                        plot.load_comparison(database, [encoder])
                comparison = plot.load_comparison(database, [f'{encoder}:all'])
                self.assertEqual({p.preset for p in comparison.points}, set(plot.PRESETS[encoder]))
                self.assertEqual(comparison.images, 2 if encoder == 'fpng' else 1)
            comparison = plot.load_comparison(database, ['spng-miniz:0', 'spng-ng:0', 'avif-aom:0,6,9',
                                                         'jxl:8,9,10,11', 'oxipng:3,4,5,6', 'webp:9', 'zopflipng:5'])
            self.assertEqual({(p.encoder, p.preset) for p in comparison.points},
                             {('spng-miniz', '0'), ('spng-ng', '0'), ('avif-aom', '0'), ('avif-aom', '6'),
                              ('avif-aom', '9'), ('jxl', '8'), ('jxl', '9'), ('jxl', '10'), ('jxl', '11'),
                              ('oxipng', '3'), ('oxipng', '4'), ('oxipng', '5'), ('oxipng', '6'),
                              ('webp', '9'), ('zopflipng', '5')})
            self.assertEqual(comparison.images, 1)

    def test_all_uses_saved_presets_and_only_named_encoders_when_provided(self):
        saved = [('jxl', '1'), ('jxl', '9'), ('jxl', 'retired-1'),
                 ('jixel', 'fast'), ('avif-aom', '10'), ('lastpng-0.1.0', '1')]
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'all.sqlite'
            with sqlite3.connect(database) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY, corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                ''')
                for encoder, preset in saved:
                    series_id = db.execute('INSERT INTO benchmark_series VALUES (NULL,?,?,?,?,?,?)',
                                           ('corpus', 'linux', 'amd64', 'CPU', encoder, preset)).lastrowid
                    db.execute("INSERT INTO measurements VALUES ('shared',?,'ok',100,100)", (series_id,))
            for selectors in (['jxl:all'], ['jxl', ':all'], [':all', 'jxl']):
                comparison = plot.load_comparison(database, selectors)
                self.assertEqual({(p.encoder, p.preset) for p in comparison.points},
                                 {('jxl', '1'), ('jxl', '9'), ('jxl', 'retired-1')})
            comparison = plot.load_comparison(database, ['jxl', 'jixel', ':all'])
            self.assertEqual({(p.encoder, p.preset) for p in comparison.points},
                             {('jxl', '1'), ('jxl', '9'), ('jxl', 'retired-1'), ('jixel', 'fast')})
            for selectors in (['all:all'], [':all'], ['all', ':all'], [':all', 'all']):
                with self.subTest(selectors=selectors):
                    comparison = plot.load_comparison(database, selectors)
                    self.assertEqual({(p.encoder, p.preset) for p in comparison.points}, set(saved))
            comparison = plot.load_comparison(database, ['all'])
            self.assertEqual({(p.encoder, p.preset) for p in comparison.points},
                             {('jxl', '1'), ('jixel', 'fast'), ('lastpng-0.1.0', '1')})
            for selectors in (['lastpng-0.1.0'], ['lastpng-0.1.0:1'], ['lastpng-0.1.0:all']):
                comparison = plot.load_comparison(database, selectors)
                self.assertEqual({(p.encoder, p.preset) for p in comparison.points}, {('lastpng-0.1.0', '1')})
            with self.assertRaisesRegex(ValueError, 'no active presets selected'):
                plot.load_comparison(database, [])
            with self.assertRaisesRegex(ValueError, 'unknown presets for jxl: 11'):
                plot.load_comparison(database, ['jxl:11'])

    def test_ymax_caps_the_automatic_upper_limit(self):
        sizes = [800, 1000]
        self.assertEqual(plot.size_limits(sizes, 1300), plot.size_limits(sizes))
        self.assertEqual(plot.size_limits(sizes, 1010), (800, 1010))
        self.assertEqual(plot.size_limits(sizes, 900), (800, 900))

    def test_size_axis_starts_at_zero_only_within_33_percent_of_its_height(self):
        self.assertEqual(plot.size_limits([30, 100]), (0, 105.6))
        self.assertGreater(plot.size_limits([40, 100])[0], 0)
        lower, upper = plot.size_limits([80, 100])
        self.assertGreater(lower, 0)
        self.assertEqual(lower, 80)
        self.assertGreater(upper, 100)
        self.assertGreater(plot.size_limits([100])[0], 0)

    def test_intersection_uses_every_selected_default_preset(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'results.sqlite'
            with sqlite3.connect(database) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER, corpus TEXT, os TEXT, arch TEXT,
                        cpu TEXT, encoder TEXT, preset TEXT);
                    CREATE TABLE measurements(path TEXT, series_id INTEGER, status TEXT,
                        encode_ns INTEGER, png_bytes INTEGER);
                ''')
                db.executemany('INSERT INTO benchmark_series VALUES (?,?,?,?,?,?,?)',
                               [(i, 'corpus', 'linux', 'amd64', 'CPU', encoder, preset)
                                for i, encoder, preset in [(1, 'lastpng', '1'), (2, 'lastpng', '2'),
                                                           (3, 'other', 'default'), (4, 'lastpng', 'retired-1')]])
                db.executemany('INSERT INTO measurements VALUES (?,?,?,?,?)',
                               [(path, series, status, ns, size)
                                for series in (1, 2, 3)
                                for path, status, ns, size in [
                                    ('shared', 'ok', series * 1000000000, series * 1000000),
                                    ('failed', 'error' if series == 2 else 'ok', 100, 100),
                                    ('zero', 'ok', 0 if series == 3 else 100, 100),
                                    ('null', 'ok', 100, None if series == 1 else 100)]])
                db.execute("INSERT INTO measurements VALUES ('extra',1,'ok',100,100)")
            comparison = plot.load_comparison(database, ['lastpng', 'other'])
            self.assertEqual(plot.load_comparison(database, []), plot.load_comparison(database, ['lastpng']))
            self.assertEqual(comparison.images, 1)
            self.assertEqual([(p.encoder, p.preset, p.seconds, p.megabytes) for p in comparison.points],
                             [('lastpng', '1', 1, 1), ('lastpng', '2', 2, 2), ('other', 'default', 3, 3)])
            self.assertEqual(plot.load_comparison(database, ['lastpng:1']).images, 4)
            for selectors in (['missing'], ['lastpng:9'], ['lastpng:retired-1']):
                with self.subTest(selectors=selectors), self.assertRaises(ValueError):
                    plot.load_comparison(database, selectors)
            with sqlite3.connect(database) as db:
                db.execute("UPDATE benchmark_series SET cpu='different CPU' WHERE id=3")
            with self.assertRaisesRegex(ValueError, 'cpu=CPU: lastpng:1, lastpng:2') as error:
                plot.load_comparison(database, ['lastpng', 'other'])
            self.assertIn('cpu=different CPU: other:default', str(error.exception))
            self.assertNotIn('corpus=', str(error.exception))

    def test_mixed_corpora_report_series_in_each_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'results.sqlite'
            with sqlite3.connect(database) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER, corpus, os, arch, cpu, encoder, preset);
                    INSERT INTO benchmark_series VALUES
                        (1,'qoi','darwin','arm64','CPU','lastpng','6'),
                        (2,'corpus-v1','darwin','arm64','CPU','lastpng','6'),
                        (3,'corpus-v1','darwin','arm64','CPU','oxipng','6');
                ''')
            with self.assertRaises(ValueError) as error:
                plot.load_comparison(database, ['lastpng:6', 'oxipng:6'])
            self.assertIn('corpus=qoi: lastpng:6', str(error.exception))
            self.assertIn('corpus=corpus-v1: lastpng:6, oxipng:6', str(error.exception))
            self.assertNotIn('cpu=', str(error.exception))

    def test_cli_reports_completion_for_selected_series_against_the_saved_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'results.sqlite'
            output_path = Path(directory) / 'plot.png'
            with sqlite3.connect(database) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER, corpus,os,arch,cpu,encoder,preset);
                    CREATE TABLE measurements(path,series_id,status,encode_ns,png_bytes);
                    CREATE TABLE images(corpus,path);
                    INSERT INTO benchmark_series VALUES
                        (1,'corpus','linux','amd64','CPU','jxl','1'),
                        (2,'corpus','linux','amd64','CPU','jxl','9'),
                        (3,'corpus','linux','amd64','CPU','webp','0');
                    INSERT INTO images VALUES ('corpus','a'),('corpus','b'),('corpus','c'),
                        ('corpus','d'),('other-corpus','extra');
                    INSERT INTO measurements VALUES
                        ('a',1,'ok',100,100),('b',1,'unsupported',NULL,NULL),('c',1,'error',NULL,NULL),
                        ('a',2,'ok',100,100),('b',2,'ok',100,100),('c',2,'unsupported',NULL,NULL),
                        ('d',2,'ok',100,100);
                ''')
            before = database.read_bytes()
            with patch('sys.argv', ['plot.py', str(database), '--encoder', 'jxl', ':all',
                                    '-o', str(output_path)]), \
                    patch('sys.stdout', new_callable=io.StringIO) as output, patch.object(plot, 'render'):
                plot.main()
            lines = output.getvalue().splitlines()
            self.assertEqual([line.split() for line in lines[:3]],
                             [['Encoder:preset', 'OK', 'Done', 'total', 'Default'],
                              ['jxl:1', '1', '2', '4', '+'], ['jxl:9', '3', '4', '4']])
            column_start = lines[0].index('OK Done total')
            column_end = lines[0].index('Default') - 2
            for line in lines[1:3]:
                self.assertEqual(line[column_end - 1], '4')
                self.assertEqual(line[column_start:column_end],
                                 line[column_start:column_end].lstrip().rjust(column_end - column_start))
            self.assertNotIn('webp:0', output.getvalue())
            self.assertIn('1 shared images, 2 presets', output.getvalue())
            self.assertEqual(database.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
