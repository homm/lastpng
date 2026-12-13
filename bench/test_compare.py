import contextlib
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import compare


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.iteration = Path(self.directory.name) / 'iteration.sqlite'
        self.baseline = Path(self.directory.name) / 'base.sqlite'
        for path in [self.iteration, self.baseline]:
            with sqlite3.connect(path) as db:
                db.executescript('''
                    CREATE TABLE benchmark_series(id INTEGER PRIMARY KEY,preset TEXT,corpus TEXT,
                        os TEXT,arch TEXT,cpu TEXT,boundary TEXT,workers INTEGER,encoder TEXT);
                    CREATE TABLE measurements(path TEXT,series_id INTEGER,status TEXT,
                        encode_ns INTEGER,png_bytes INTEGER,PRIMARY KEY(path,series_id));
                    INSERT INTO benchmark_series VALUES
                        (1,'1','corpus','darwin','arm64','CPU','pixels-to-png',4,'lastpng'),
                        (2,'2','corpus','darwin','arm64','CPU','pixels-to-png',4,'lastpng');
                ''')
        self.insert(self.iteration, [('a',1,'ok',2_000_000_000,900), ('b',1,'ok',3_000_000_000,700),
            ('iteration-only',1,'ok',9_000_000_000,999), ('failed',1,'error',100,100),
            ('zero',1,'ok',0,100), ('null',1,'ok',100,None), ('a',2,'ok',1_000_000_000,500),
            ('c',2,'ok',9_000_000_000,900)])
        self.insert(self.baseline, [('a',1,'ok',1_000_000_000,1000), ('b',1,'ok',1_000_000_000,1000),
            ('baseline-only',1,'ok',4_000_000_000,1000), ('failed',1,'ok',100,100),
            ('zero',1,'ok',100,100), ('null',1,'ok',100,100), ('a',2,'ok',2_000_000_000,400),
            ('c',2,'ok',8_000_000_000,800)])

    def insert(self, path, rows):
        with sqlite3.connect(path) as db:
            db.executemany('INSERT INTO measurements VALUES (?,?,?,?,?)', rows)

    def test_table_intersects_successful_measurements_per_level(self):
        rows, missing = compare.load_comparison(self.iteration, self.baseline)
        self.assertEqual(missing, [])
        self.assertEqual([row.files for row in rows], [2, 2])
        cells = [[cell.strip() for cell in line.split('|')[1:-1]]
                 for line in compare.markdown_table(rows).splitlines()]
        self.assertEqual(cells[0], ['Level', 'bytes', 'bytes Δ', 'bytes Δ%', 'Iteration, s', 'time Δ', 'time Δ%'])
        self.assertEqual(cells[2:], [
            ['Ultrafast', '1,600', '-400', '-20.000%', '5.000', '+3.000', '+150.00%'],
            ['Fast', '1,400', '+200', '+16.667%', '10.000', '0', '0']])

    def test_cli_defaults_to_iteration_and_selects_encoder_suffix_without_writing_databases(self):
        with sqlite3.connect(self.baseline) as db:
            db.execute("INSERT INTO benchmark_series VALUES (3,'1','corpus','darwin','arm64','CPU','pixels-to-png',4,'lastpng-0.1.0')")
            db.execute("INSERT INTO measurements VALUES ('a',3,'ok',4000000000,1200)")
        original = [path.read_bytes() for path in [self.iteration, self.baseline]]
        out, err = io.StringIO(), io.StringIO()
        with patch.object(compare, 'DEFAULT_ITERATION', self.iteration), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            compare.main([str(self.baseline) + ':lastpng-0.1.0'])
        self.assertTrue(out.getvalue().startswith('| Level'))
        cells = [cell.strip() for cell in out.getvalue().splitlines()[-1].split('|')[1:-1]]
        self.assertEqual(cells, ['Ultrafast', '900', '-300', '-25.000%', '2.000', '-2.000', '-50.00%'])
        self.assertIn('Skipped levels without baseline series: L2', err.getvalue())
        self.assertEqual([path.read_bytes() for path in [self.iteration, self.baseline]], original)

    def test_exact_and_rounded_zero_deltas_are_plain_zero(self):
        for difference in [0, -1, 1]:
            with self.subTest(difference=difference):
                row = compare.Comparison('1', 1, 1_000_000 + difference, 1_000_000,
                                         1_000_000_000 + difference, 1_000_000_000)
                cells = [cell.strip() for cell in compare.markdown_table([row]).splitlines()[-1].split('|')[1:-1]]
                self.assertEqual(cells, ['Ultrafast', f'{1_000_000 + difference:,}', f'{difference:+}' if difference else '0',
                                         '0', '1.000', '0', '0'])

    def test_warns_and_compares_incompatible_measurement_conditions(self):
        for field, value in [('corpus','other'), ('os','linux'), ('arch','amd64'), ('cpu','other'),
                             ('boundary','file-to-file'), ('workers',8)]:
            with self.subTest(field=field), sqlite3.connect(self.baseline) as db:
                previous = db.execute(f'SELECT {field} FROM benchmark_series WHERE id=1').fetchone()[0]
                db.execute(f'UPDATE benchmark_series SET {field}=?', (value,))
                db.commit()
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rows, missing = compare.load_comparison(self.iteration, self.baseline)
                self.assertIn('Warning:', err.getvalue())
                self.assertEqual([row.level for row in rows], ['1', '2'])
                self.assertEqual([row.files for row in rows], [2, 2])
                self.assertEqual(missing, [])
                db.execute(f'UPDATE benchmark_series SET {field}=?', (previous,))

    def test_cli_compares_across_platforms_and_worker_counts_with_warnings(self):
        with sqlite3.connect(self.baseline) as db:
            db.execute("UPDATE benchmark_series SET os='linux',arch='amd64',cpu='other',workers=8")
        original = [path.read_bytes() for path in [self.iteration, self.baseline]]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            compare.main([str(self.baseline), '--iteration', str(self.iteration)])
        self.assertNotIn('Samples', out.getvalue())
        self.assertIn('Ultrafast', out.getvalue())
        self.assertIn('Fast', out.getvalue())
        self.assertIn('Warning: baseline has no matching', err.getvalue())
        self.assertIn('Warning: L1: different worker counts (4 vs 8)', err.getvalue())
        self.assertEqual([path.read_bytes() for path in [self.iteration, self.baseline]], original)

    def test_prefers_matching_environment_and_rejects_ambiguous_fallback(self):
        with sqlite3.connect(self.baseline) as db:
            db.execute("INSERT INTO benchmark_series VALUES (3,'1','corpus','linux','amd64','other','pixels-to-png',4,'lastpng')")
        rows, _ = compare.load_comparison(self.iteration, self.baseline)
        self.assertEqual([row.baseline_ns for row in rows], [2_000_000_000, 10_000_000_000])
        with sqlite3.connect(self.iteration) as db:
            db.execute("UPDATE benchmark_series SET cpu='third'")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, 'multiple series for the same level'):
            compare.load_comparison(self.iteration, self.baseline)

    def test_rejects_missing_series_levels_and_shared_measurements(self):
        with self.assertRaisesRegex(ValueError, 'no series for encoder'):
            compare.load_comparison(self.iteration, self.baseline, 'missing')
        with sqlite3.connect(self.baseline) as db:
            db.execute("UPDATE benchmark_series SET preset='9'")
        with self.assertRaisesRegex(ValueError, 'no matching levels'):
            compare.load_comparison(self.iteration, self.baseline)
        with sqlite3.connect(self.baseline) as db:
            db.execute("UPDATE benchmark_series SET preset=cast(id as text)")
            db.execute("UPDATE measurements SET status='error'")
        with self.assertRaisesRegex(ValueError, 'no shared successful measurements'):
            compare.load_comparison(self.iteration, self.baseline)

    def test_missing_database_is_not_created(self):
        missing = Path(self.directory.name) / 'missing.sqlite'
        with self.assertRaises(sqlite3.OperationalError):
            compare.load_comparison(self.iteration, missing)
        self.assertFalse(missing.exists())

    def test_disjoint_per_level_intersections_have_independent_counts(self):
        for path in [self.iteration, self.baseline]:
            with sqlite3.connect(path) as db:
                db.execute("DELETE FROM measurements WHERE series_id=2 AND path='a'")
        rows, _ = compare.load_comparison(self.iteration, self.baseline)
        self.assertEqual([(row.files, row.iteration_bytes) for row in rows], [(2, 1600), (1, 900)])
        cells = [[cell.strip() for cell in line.split('|')[1:-1]]
                 for line in compare.markdown_table(rows).splitlines()]
        self.assertEqual(cells[0], ['Level', 'bytes', 'bytes Δ', 'bytes Δ%', 'Iteration, s', 'time Δ', 'time Δ%', 'Samples'])
        self.assertEqual([row[-1] for row in cells[2:]], ['2', '1'])

    def test_empty_level_does_not_exclude_other_levels(self):
        with sqlite3.connect(self.baseline) as db:
            db.execute("UPDATE measurements SET status='error' WHERE series_id=2")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rows, _ = compare.load_comparison(self.iteration, self.baseline)
        self.assertEqual([(row.level, row.files) for row in rows], [('1', 2)])
        self.assertIn('L2', err.getvalue())

    def test_levels_are_sorted_numerically(self):
        for path in [self.iteration, self.baseline]:
            with sqlite3.connect(path) as db:
                db.execute("INSERT INTO benchmark_series VALUES (3,'10','corpus','darwin','arm64','CPU','pixels-to-png',4,'lastpng')")
                db.execute("INSERT INTO measurements VALUES ('a',3,'ok',100,100)")
        rows, _ = compare.load_comparison(self.iteration, self.baseline)
        self.assertEqual([row.level for row in rows], ['1','2','10'])


if __name__ == '__main__':
    unittest.main()
