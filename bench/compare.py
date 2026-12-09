"""Compare LastPNG iteration levels with a baseline database as GitHub Markdown."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import platform
import sqlite3
import sys


ARCH = {'aarch64': 'arm64', 'x86_64': 'amd64'}.get(platform.machine(), platform.machine())
DEFAULT_ITERATION = Path(__file__).resolve().parent / f'iteration-{ARCH}.sqlite'
LEVEL_NAMES = dict(zip('123456', ['Ultrafast', 'Fast', 'Balance', 'High', 'Extra', 'MaxEffort']))


@dataclass(frozen=True)
class Comparison:
    level: str
    files: int
    iteration_bytes: int
    baseline_bytes: int
    iteration_ns: int
    baseline_ns: int


def baseline_spec(value):
    database, separator, encoder = value.rpartition(':')
    if not separator:
        return Path(value), 'lastpng'
    if not database or not encoder:
        raise argparse.ArgumentTypeError('expected DATABASE or DATABASE:ENCODER')
    return Path(database), encoder


def load_comparison(iteration, baseline, encoder='lastpng'):
    with sqlite3.connect(iteration.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.execute('ATTACH DATABASE ? AS baseline', (baseline.resolve().as_uri() + '?mode=ro',))
        db.execute('BEGIN')
        columns = 'id,preset,corpus,os,arch,cpu,boundary,workers'
        current = db.execute(f"SELECT {columns} FROM benchmark_series WHERE encoder='lastpng'").fetchall()
        previous = db.execute(f'SELECT {columns} FROM baseline.benchmark_series WHERE encoder=?', (encoder,)).fetchall()
        if not current:
            raise ValueError(f'no lastpng series in {iteration}')
        if not previous:
            raise ValueError(f'no series for encoder {encoder!r} in {baseline}')
        environments = {row[2:7] for row in current}
        if len(environments) != 1:
            raise ValueError('iteration series span different corpora, platforms, CPUs or timing boundaries')
        environment = environments.pop()
        matching = [row for row in previous if row[2:7] == environment]
        if not matching:
            print('Warning: baseline has no matching corpus, platform, CPU and timing boundary; '
                  'comparing levels across environments', file=sys.stderr)
            matching = previous
        levels = {row[1] for row in current}
        matching = [row for row in matching if row[1] in levels]
        if len({row[1] for row in matching}) != len(matching):
            raise ValueError('baseline has multiple series for the same level across environments')
        previous = {row[1]: row for row in matching}
        pairs = []
        for series in sorted(current, key=lambda row: (not row[1].isdigit(), int(row[1]) if row[1].isdigit() else row[1])):
            level = series[1]
            if level not in previous:
                continue
            base = previous[level]
            if series[7] != base[7]:
                print(f'Warning: L{level}: different worker counts ({series[7]} vs {base[7]})', file=sys.stderr)
            pairs.append((series, base))
        if not pairs:
            raise ValueError('no matching levels')
        placeholders = ','.join('?' for _ in pairs)
        shared_sql = f'''WITH shared AS (
                SELECT path FROM (
                    SELECT path FROM measurements WHERE series_id IN ({placeholders})
                        AND status='ok' AND encode_ns>0 AND png_bytes>0
                    UNION ALL
                    SELECT path FROM baseline.measurements WHERE series_id IN ({placeholders})
                        AND status='ok' AND encode_ns>0 AND png_bytes>0
                ) GROUP BY path HAVING count(*)=?
            ) '''
        parameters = (*[series[0] for series, _ in pairs], *[base[0] for _, base in pairs], len(pairs) * 2)
        files = db.execute(shared_sql + 'SELECT count(*) FROM shared', parameters).fetchone()[0]
        if not files:
            raise ValueError('no shared successful measurements across all selected levels')
        rows = []
        for series, base in pairs:
            totals = db.execute(shared_sql + '''SELECT sum(i.png_bytes),sum(b.png_bytes),
                    sum(i.encode_ns),sum(b.encode_ns)
                FROM measurements i JOIN baseline.measurements b ON b.path=i.path
                JOIN shared ON shared.path=i.path
                WHERE i.series_id=? AND b.series_id=?''',
                (*parameters, series[0], base[0])).fetchone()
            rows.append(Comparison(series[1], files, *totals))
    return rows, sorted({row[1] for row in current} - set(previous))


def markdown_table(rows):
    table = [['Level', 'bytes Δ', 'bytes Δ%', 'Iteration, s', 'time Δ', 'time Δ%']]
    for row in rows:
        size_delta = row.iteration_bytes - row.baseline_bytes
        time_delta = row.iteration_ns - row.baseline_ns
        values = [LEVEL_NAMES.get(row.level, row.level), f'{size_delta:+,}', f'{size_delta / row.baseline_bytes * 100:+.3f}%',
                  f'{row.iteration_ns / 1e9:.3f}', f'{time_delta / 1e9:+.3f}',
                  f'{time_delta / row.baseline_ns * 100:+.2f}%']
        for column in [1, 2, 4, 5]:
            if float(values[column].replace(',', '').rstrip('%')) == 0:
                values[column] = '0'
        table.append(values)
    widths = [max(map(len, column)) for column in zip(*table)]
    lines = ['| ' + ' | '.join(value.ljust(width) if i == 0 else value.rjust(width)
                             for i, (value, width) in enumerate(zip(row, widths))) + ' |' for row in table]
    lines.insert(1, '| ' + ' | '.join('-' * (width if i == 0 else width - 1) + ('' if i == 0 else ':')
                                    for i, width in enumerate(widths)) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog='Deltas are iteration minus baseline; time deltas are seconds. All rows use one shared successful sample set.')
    parser.add_argument('baseline', type=baseline_spec, metavar='DATABASE[:ENCODER]',
                        help='baseline database and encoder (default: lastpng)')
    parser.add_argument('--iteration', type=Path, default=DEFAULT_ITERATION,
                        help=f'LastPNG iteration database (default: {DEFAULT_ITERATION.name})')
    args = parser.parse_args(argv)
    database, encoder = args.baseline
    try:
        rows, missing = load_comparison(args.iteration, database, encoder)
    except (ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    if missing:
        print('Skipped levels without baseline series: ' + ', '.join(f'L{level}' for level in missing), file=sys.stderr)
    print(f'Shared samples: **{rows[0].files:,}**.\n')
    print(markdown_table(rows))


if __name__ == '__main__':
    main()
