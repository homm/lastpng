"""Plot encoder size/time comparisons on one shared set of successful samples."""
import argparse
import colorsys
from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
from statistics import median
from encoder_selection import DEFAULT_ENCODERS, DEFAULT_PRESETS, ENCODER_METAVAR, ENCODER_NAMES, NON_PNG, PRESET_HELP, PRESETS, EncoderHelpFormatter, parse_selectors


@dataclass(frozen=True)
class Point:
    encoder: str
    preset: str
    seconds: float
    megabytes: float
    mpx_per_second: float | None = None
    percent: float | None = None


@dataclass(frozen=True)
class Comparison:
    points: list[Point]
    images: int
    cpu: str
    platform: str


def load_comparison(database, selectors, speed=False, report=False):
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        rows = db.execute('''SELECT id,corpus,os,arch,cpu,encoder,preset FROM benchmark_series
            ORDER BY encoder,preset''').fetchall()
        available_presets = {}
        for row in rows:
            available_presets.setdefault(row[5], []).append(row[6])
        selected = parse_selectors(selectors, available_presets)
        if not selected:
            selected = dict.fromkeys(encoder for encoder in available_presets if encoder in DEFAULT_ENCODERS)
        series = []
        for encoder, presets in selected.items():
            available = [row for row in rows if row[5] == encoder]
            if not available:
                raise ValueError(f'no series for encoder {encoder!r} in {database}')
            if presets is not None:
                missing = presets - {row[6] for row in available}
                if missing:
                    raise ValueError(f'unknown presets for {encoder}: {", ".join(sorted(missing))}')
            if presets is None:
                defaults = DEFAULT_PRESETS.get(encoder)
                series.extend(row for row in available if defaults is None or row[6] in defaults)
            else:
                series.extend(row for row in available if row[6] in presets)
        if not series:
            raise ValueError('no active presets selected')
        environments = {}
        for row in series:
            environments.setdefault(row[1:5], []).append(f'{row[5]}:{row[6]}')
        if len(environments) != 1:
            fields = ('corpus', 'os', 'arch', 'cpu')
            different = [i for i, values in enumerate(zip(*environments)) if len(set(values)) > 1]
            lines = ['cannot compare series from different environments:']
            for environment, names in environments.items():
                label = ', '.join(f'{fields[i]}={environment[i]}' for i in different)
                lines.append(f'  {label}: {", ".join(names)}')
            raise ValueError('\n'.join(lines))
        _, operating_system, architecture, cpu = series[0][1:5]
        ids = [row[0] for row in series]
        placeholders = ','.join('?' for _ in ids)
        if report:
            total = db.execute('SELECT count(*) FROM images WHERE corpus=?', (series[0][1],)).fetchone()[0]
            counts = {series_id: (ok, done) for series_id, ok, done in db.execute(f'''SELECT m.series_id,
                sum(m.status='ok'),count(*) FROM measurements m
                JOIN images i ON i.path=m.path AND i.corpus=?
                WHERE m.series_id IN ({placeholders}) AND m.status IN ('ok','unsupported')
                GROUP BY m.series_id''', (series[0][1], *ids))}
            table = [['Encoder:preset', 'OK Done total', 'Default'],
                     *[[f'{row[5]}:{row[6]}', f'{counts.get(row[0], (0, 0))[0]} {counts.get(row[0], (0, 0))[1]} {total}',
                        '+' if row[6] in DEFAULT_PRESETS.get(row[5], ()) else ''] for row in series]]
            widths = [max(map(len, column)) for column in zip(*table)]
            for row in table:
                print('  '.join(value.rjust(width) if i == 1 else value.ljust(width)
                                for i, (value, width) in enumerate(zip(row, widths))).rstrip(), flush=True)
        shared_sql = f'''WITH shared AS (
                SELECT path FROM measurements
                WHERE series_id IN ({placeholders}) AND status='ok' AND encode_ns>0 AND png_bytes>0
                GROUP BY path HAVING count(*)=?
            )'''
        parameters = (*ids, len(ids), *ids)
        totals = db.execute(shared_sql + f'''
            SELECT series_id,count(*),sum(encode_ns),sum(png_bytes)
            FROM measurements JOIN shared USING(path)
            WHERE series_id IN ({placeholders}) GROUP BY series_id''', parameters).fetchall()
        speeds = {}
        if speed and totals:
            samples = {series_id: [] for series_id in ids}
            for series_id, pixels, ns, encoded, raw in db.execute(shared_sql + f'''
                    SELECT m.series_id,i.width*i.height,m.encode_ns,m.png_bytes,
                        ((i.width * CASE i.color WHEN 0 THEN 1 WHEN 2 THEN 3 WHEN 3 THEN 1
                            WHEN 4 THEN 2 WHEN 6 THEN 4 END * i.depth + 7) / 8) * i.height
                    FROM measurements m JOIN shared ON shared.path=m.path
                    JOIN benchmark_series s ON s.id=m.series_id
                    JOIN images i ON i.corpus=s.corpus AND i.path=m.path
                    WHERE m.series_id IN ({placeholders})''', parameters):
                samples[series_id].append((pixels, ns, encoded, raw))
            for series_id, count, _, _ in totals:
                values = samples[series_id]
                if len(values) != count or any(pixels is None or pixels <= 0 or raw is None or raw <= 0
                                               for pixels, _, _, raw in values):
                    raise ValueError('speed mode requires image dimensions and pixel formats for every shared sample')
                speeds[series_id] = (median(pixels * 1000 / ns for pixels, ns, _, _ in values),
                                    median(encoded / raw * 100 for _, _, encoded, raw in values))
    if not totals:
        raise ValueError('selected presets have no shared successful samples')
    counts = {row[1] for row in totals}
    if len(totals) != len(series) or len(counts) != 1:
        raise ValueError('selected presets do not have one common sample set')
    aggregate = {row[0]: row[2:] for row in totals}
    points = [Point(row[5], row[6], aggregate[row[0]][0] / 1e9, aggregate[row[0]][1] / 1e6,
                    *speeds.get(row[0], (None, None)))
              for row in series]
    return Comparison(points, counts.pop(), cpu, f'{operating_system}/{architecture}')


def size_limits(sizes, ymax=None):
    low, high = min(sizes), max(sizes)
    if ymax is not None and (not math.isfinite(ymax) or ymax <= low):
        raise ValueError('--ymax must be finite and greater than the smallest plotted size')
    padding = (high - low if high > low else high) * .08
    upper = high + padding
    if ymax is not None:
        upper = min(upper, ymax)
    lower = 0 if low <= upper * .33 else low
    return lower, upper


def place_labels(fig, ax, groups, colors, speed=False):
    from matplotlib.patches import BoxStyle
    from matplotlib.path import Path as PlotPath
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.bbox
    xvalue = lambda point: point.mpx_per_second if speed else point.seconds
    yvalue = lambda point: point.percent if speed else point.megabytes
    vertices = {encoder: ax.transData.transform([(xvalue(p), yvalue(p)) for p in points])
                for encoder, points in groups.items()}
    curves = [PlotPath(points) for points in vertices.values() if len(points) > 1]
    occupied = [Bbox.from_bounds(x - 6, y - 6, 12, 12) for points in vertices.values() for x, y in points]

    def available(box):
        return (bounds.contains(*box.min) and bounds.contains(*box.max)
                and not any(box.overlaps(other) for other in occupied)
                and not any(curve.intersects_bbox(box, filled=False) for curve in curves))

    def curve_distance(box, points):
        if len(points) > 1 and PlotPath(points).intersects_bbox(box, filled=False):
            return 0
        distance = min(math.hypot(max(box.x0 - x, 0, x - box.x1),
                                  max(box.y0 - y, 0, y - box.y1)) for x, y in points)
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            dx, dy = bx - ax, by - ay
            length = dx * dx + dy * dy
            if length:
                for x, y in ((box.x0, box.y0), (box.x0, box.y1),
                             (box.x1, box.y0), (box.x1, box.y1)):
                    fraction = min(1, max(0, ((x - ax) * dx + (y - ay) * dy) / length))
                    distance = min(distance, math.hypot(x - ax - fraction * dx, y - ay - fraction * dy))
        return distance

    for encoder in sorted(groups, key=lambda name: len(groups[name])):
        artist = ax.text(0, 0, ENCODER_NAMES.get(encoder, encoder), fontsize=16, weight='bold',
                         color=colors[encoder], ha='center', va='center')
        extent = artist.get_window_extent(renderer)
        points = vertices[encoder]
        center = (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
        anchors = [(0, points[0]), (0, points[-1])]
        anchors.extend((1, point) for point in points[1:-1])
        anchors.extend((1, (a + b) / 2) for a, b in zip(points, points[1:]))
        candidates = []
        for priority, (x, y) in anchors:
            anchor = Bbox.from_bounds(x, y, 0, 0)
            anchor_crowding = sum(max(0, 100 - curve_distance(anchor, line)) ** 2
                                  for name, line in vertices.items() if name != encoder)
            for gap in (12, 22, 36, 54, 76):
                for angle in (90, -90, 0, 180, 45, -45, 135, -135):
                    radians = math.radians(angle)
                    cx = x + (extent.width / 2 + gap) * math.cos(radians)
                    cy = y + (extent.height / 2 + gap) * math.sin(radians)
                    cx = min(bounds.x1 - extent.width / 2 - 4,
                             max(bounds.x0 + extent.width / 2 + 4, cx))
                    cy = min(bounds.y1 - extent.height / 2 - 4,
                             max(bounds.y0 + extent.height / 2 + 4, cy))
                    box = Bbox.from_bounds(cx - extent.width / 2, cy - extent.height / 2,
                                           extent.width, extent.height)
                    own_distance = curve_distance(box, points)
                    foreign_distance = min((curve_distance(box, line) for name, line in vertices.items()
                                            if name != encoder), default=math.inf)
                    score = (4 * anchor_crowding + own_distance ** 2
                             + 4 * max(0, 45 - foreign_distance) ** 2
                             + 8 * max(0, own_distance + 15 - foreign_distance) ** 2)
                    candidates.append((priority, score, cx, cy))
        # A dense group can leave more readable space away from its curve.
        candidates.extend((2, (x - center[0]) ** 2 + (y - center[1]) ** 2, x, y)
                          for x in [bounds.x0 + bounds.width * i / 30 for i in range(1, 30)]
                          for y in [bounds.y0 + bounds.height * i / 20 for i in range(1, 20)])
        for _, _, x, y in sorted(candidates):
            artist.set_position(ax.transData.inverted().transform((x, y)))
            box = artist.get_window_extent(renderer).padded(3)
            if available(box):
                occupied.append(box)
                break
        else:
            raise ValueError(f'cannot place the {encoder} title without overlap; select fewer presets')

    def badge_box(x, y, width, height, em):
        # Center the frame on the triangle and digits, excluding the font's descender space.
        return BoxStyle.Round(pad=.10, rounding_size=.22)(x, y + .12 * em, width, height, em)

    for encoder, points in groups.items():
        for index, point in enumerate(points):
            if yvalue(point) > ax.get_ylim()[1]:
                # Intersect in display space so the extension follows the line even on a log axis.
                x, y = vertices[encoder][index]
                slope = 0
                for neighbor in (index - 1, index + 1):
                    if 0 <= neighbor < len(points) and yvalue(points[neighbor]) <= ax.get_ylim()[1]:
                        nx, ny = vertices[encoder][neighbor]
                        slope = (x - nx) / (y - ny)
                        break
                top = fig.bbox.y1 - renderer.points_to_pixels(13)
                left = x + (top - y) * slope + renderer.points_to_pixels(8 + 8 * abs(slope))
                position = fig.transFigure.inverted().transform((left, top))
                ax.text(*position, f'\u2003\u2009{point.preset}\u2009', transform=fig.transFigure, zorder=4,
                        va='center', fontsize=11, weight='bold', color='white',
                        bbox=dict(boxstyle=badge_box, fc=colors[encoder], ec='none'))
                # Center the smaller triangle vertically against the digits.
                ax.annotate('▴', position, xycoords=fig.transFigure, xytext=(3, 1.3), textcoords='offset points',
                            va='center', fontsize=13, weight='bold', color='white', zorder=5)
                continue
            label = ax.annotate(point.preset, (xvalue(point), yvalue(point)), xytext=(0, 0),
                                textcoords='offset points', ha='center', va='center',
                                fontsize=12, color=colors[encoder],
                                bbox=dict(boxstyle='round,pad=.04', fc='white', ec='none', alpha=.94))
            for radius in (12, 17, 23):
                for angle in (90, -90, 45, -45, 135, -135, 0, 180, *range(-180, 180, 15)):
                    radians = math.radians(angle)
                    offset = (radius * math.cos(radians), radius * math.sin(radians))
                    label.set_position(offset)
                    box = label.get_window_extent(renderer).padded(2)
                    center = ((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)
                    distances = [sum((a - b) ** 2 for a, b in zip(center, position))
                                 for position in vertices[encoder]]
                    if distances[index] <= min(distances) + 1e-6 and available(box):
                        occupied.append(box)
                        break
                else:
                    continue
                break
            else:
                label.remove()


def luminance(color):
    r, g, b = (channel / 12.92 if channel <= .04045 else ((channel + .055) / 1.055) ** 2.4
               for channel in color)
    return .2126 * r + .7152 * g + .0722 * b


def encoder_colors(encoders):
    from matplotlib.colors import to_hex, to_rgb

    colors = {'lastpng': '#005EA7', 'webp': '#C52B36', 'jixel': '#A61E64'}
    # Put libpng+zlib, spng-miniz and spng-ng in the purple, ochre and teal
    # palette slots so their nearby curves remain distinguishable. AVIF takes
    # libpng+zlib's former teal slot, QOI takes spng-miniz's former green slot,
    # and JPEG XL keeps its green slot. Keep this order independent of selection.
    palette_order = ('avif-aom', 'png-ng', 'png-zlib', 'oxipng', 'rust-png',
                     'spng-miniz', 'jxl', 'qoi', 'spng-ng')
    for index, name in enumerate(dict.fromkeys((*palette_order, *PRESETS, *sorted(encoders)))):
        if name in colors:
            continue
        hue = ((170 + index * 47) % 360) / 360
        # Start with the hype-lab badge color and darken it for text on white.
        for lightness in range(60, 0, -1):
            color = to_hex(colorsys.hls_to_rgb(hue, lightness / 100, .90))
            if luminance(to_rgb(color)) <= 1.05 / 4.5 - .05 and color not in colors.values():
                colors[name] = color
                break
    return {name: colors[name] for name in encoders}


def render(comparison, output, speed=False, linear=False, title_prefix=None, ymax=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator

    plt.rcParams.update({
        'svg.fonttype': 'none', 'svg.hashsalt': 'encoder-comparison', 'font.size': 11,
        'axes.edgecolor': '#a6b2bd', 'xtick.color': '#445260', 'ytick.color': '#445260',
        'axes.labelcolor': '#000000', 'axes.labelsize': 14, 'axes.labelpad': 7,
    })
    export_dpi = 87.5
    fig, ax = plt.subplots(figsize=(1280 / export_dpi, 768 / export_dpi))
    fig.subplots_adjust(left=.06, right=.977, bottom=.065, top=.865)
    png_encoders = set(PRESETS).difference(NON_PNG)
    prefix = title_prefix if title_prefix is not None else (
        'PNG' if all(p.encoder in png_encoders for p in comparison.points) else 'Shared samples:')
    title = f'{prefix} size and encoding {"speed" if speed else "time"}'
    header_left = 16 / 1280
    fig.text(header_left, .94, title, fontsize=24,
             weight='bold', color='#000000')
    fig.text(header_left, .897, f'{comparison.cpu}   ·   {comparison.platform}   ·   '
             f'{comparison.images:,} images   ·   {len(comparison.points)} presets',
             fontsize=12, color='#4d5c66')
    xvalue = lambda point: point.mpx_per_second if speed else point.seconds
    yvalue = lambda point: point.percent if speed else point.megabytes
    times = [xvalue(p) for p in comparison.points]
    logarithmic = speed or not linear
    xlimits = (min(times) / 1.45, max(times) * 1.5) if logarithmic else (0, max(times) * 1.08)
    sizes = [yvalue(p) for p in comparison.points]
    limits = size_limits(sizes, ymax)
    ax.set(xscale='log' if logarithmic else 'linear', xlim=xlimits,
           ylim=limits,
           xlabel=('Median encoding speed (MPx/s, log scale)' if speed else
                   'Total encoding time (seconds)' if linear else 'Total encoding time (seconds, log scale)'),
           ylabel='Median encoded size (% of source raster)' if speed else 'Total encoded size (MB)')
    ax.yaxis.set_label_coords(12.7 / 1280, (ax.get_position().y0 + ax.get_position().y1) / 2,
                             transform=fig.transFigure)
    ax.yaxis.label.set_verticalalignment('center')
    if logarithmic:
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.6g}'))
    if logarithmic:
        minor_labels = (2, 3, 5) if math.log10(xlimits[1] / xlimits[0]) < 1 else (3,)
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda value, _: f'{value:,.6g}' if
            any(math.isclose(value / 10 ** math.floor(math.log10(value)), digit) for digit in minor_labels) else ''))
    if not speed:
        labels = [(value, label) for minor in (False, True)
                  for value, label in zip(ax.get_xticks(minor=minor), ax.get_xticklabels(minor=minor))
                  if xlimits[0] <= value <= xlimits[1] and label.get_text()]
        if labels:
            min(labels, key=lambda item: item[0])[1].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.6g}'))
    lower, upper = ax.get_ylim()
    automatic_ticks = ax.get_yticks()
    step = automatic_ticks[1] - automatic_ticks[0]
    lower = math.floor(lower / step) * step
    ax.set_ylim(lower, upper)
    ticks = [lower] + [value for value in ax.get_yticks()
                       if lower + (upper - lower) * .035 < value <= upper]
    ax.set_yticks(ticks)
    ax.get_yticklabels()[0].set_fontweight('bold')
    ax.grid(axis='y', color='#dae1e7', linewidth=.55)
    ax.grid(axis='x', which='major', color='#bdc8d1', linewidth=.45)
    ax.grid(axis='x', which='minor', color='#dae1e7', linewidth=.25)
    ax.set_axisbelow(True)
    ax.tick_params(which='both', length=0, pad=5)
    ax.spines[['top', 'right']].set_visible(False)
    preset_order = {(encoder, preset): index for encoder, presets in PRESETS.items()
                    for index, preset in enumerate(presets)}
    groups = {name: sorted((p for p in comparison.points if p.encoder == name),
                          key=lambda p: (preset_order.get((p.encoder, p.preset), math.inf), xvalue(p)))
              for name in dict.fromkeys(p.encoder for p in comparison.points)}
    colors = encoder_colors(groups)
    for name in groups:
        points = groups[name]
        ax.plot([xvalue(p) for p in points], [yvalue(p) for p in points],
                color=colors[name], linewidth=.25, linestyle='-',
                marker='o', markersize=5.7, markeredgewidth=0, zorder=3, clip_on=upper != ymax)
    place_labels(fig, ax, groups, colors, speed)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=export_dpi, facecolor='white', metadata={'Date': None} if output.suffix == '.svg' else None)
    plt.close(fig)


def tradeoff_table(comparison):
    lines = [
        '### Time/size tradeoffs', '',
        'Pareto frontier on the shared samples; minimum saving: 1% per doubling of total encode time.',
        'All values use total time and encoded size, including with `--speed`.', '',
    ]
    rows = [('Encoder', 'Preset', 'time, s', 'size, MB')]
    best_size = math.inf
    retained = None
    for point in sorted(comparison.points, key=lambda p: (p.seconds, p.megabytes)):
        if point.megabytes >= best_size:
            continue
        best_size = point.megabytes
        decimals = max(0, 2 - math.floor(math.log10(point.seconds)))
        size_decimals = max(0, 3 - math.floor(math.log10(point.megabytes)))
        row = (ENCODER_NAMES.get(point.encoder, point.encoder), point.preset, f'{point.seconds:.{decimals}f}', f'{point.megabytes:.{size_decimals}f}')
        if retained is None:
            rows.append(row)
            retained = point
            continue
        time_ratio = point.seconds / retained.seconds
        gain = -math.expm1(math.log(point.megabytes / retained.megabytes) / math.log2(time_ratio)) * 100
        keep = gain >= 1 or math.isclose(gain, 1)
        if not keep:
            continue
        rows.append(row)
        retained = point
    widths = [max(3, *(len(row[i]) for row in rows)) for i in range(4)]
    for index, row in enumerate(rows):
        lines.append('| ' + ' | '.join(value.rjust(width) if i >= 2 else value.ljust(width)
                                      for i, (value, width) in enumerate(zip(row, widths))) + ' |')
        if index == 0:
            lines.append('| ' + ' | '.join('-' * (width - 1) + ':' if i >= 2 else '-' * width
                                          for i, width in enumerate(widths)) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=EncoderHelpFormatter)
    parser.add_argument('database', type=Path)
    parser.add_argument('--speed', action='store_true', help='plot per-image median MPx/s and encoded size as a percentage of source raster')
    parser.add_argument('--linear', action='store_true', help='use a linear time axis (does not affect --speed)')
    parser.add_argument('--ymax', type=float, help='cap the automatic Y-axis range and mark larger values with triangles (MB or percent with --speed)')
    parser.add_argument('--title-prefix', help='replace the title text before "size and encoding time/speed"')
    parser.add_argument('--encoder', nargs='+', action='extend', default=[], metavar=ENCODER_METAVAR,
                        help='encoders and optional presets; default: PNG libraries with their default presets\n' + PRESET_HELP)
    parser.add_argument('-o', '--output', type=Path, required=True, metavar='FILE.svg|FILE.png',
                        help='SVG or PNG output path')
    args = parser.parse_args()
    if args.output.suffix not in ('.svg', '.png'):
        parser.error('--output must end in .svg or .png')
    try:
        comparison = load_comparison(args.database, args.encoder, args.speed, report=True)
        render(comparison, args.output, args.speed, args.linear, args.title_prefix, args.ymax)
    except (ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    print(f'{comparison.images:,} shared images, {len(comparison.points)} presets -> {args.output}')
    print('\n' + tradeoff_table(comparison))


if __name__ == '__main__':
    main()
