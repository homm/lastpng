"""Shared encoder presets and selection syntax for benchmarks and plots."""
import argparse
from copy import copy

ENCODER_NAMES = {'lastpng': 'LastPNG', 'imagezero': 'ImageZero', 'fnbli': 'fNBLI', 'png-zlib': 'libpng+zlib', 'png-ng': 'libpng+zlib-ng', 'spng-ng': 'spng+zlib-ng', 'spng-miniz': 'spng+miniz', 'oxipng': 'OxiPNG', 'oxipng-zopfli': 'OxiPNG+Zopfli', 'ect': 'ECT', 'optipng': 'OptiPNG', 'zopflipng': 'ZopfliPNG', 'wll': 'webp:wll'}

PRESETS = {
    "png-zlib": tuple(map(str, range(1, 10))),
    "png-ng": tuple(map(str, range(1, 10))),
    "spng-miniz": tuple(map(str, range(10))),
    "spng-ng": tuple(map(str, range(10))),
    "rust-png": ("fastest", "fast", "1", "2", "3", "4", "5", "balanced", "7", "8", "high"),
    "oxipng": tuple(map(str, range(7))),
    "oxipng-zopfli": tuple(map(str, range(7))),
    "zopflipng": ("default", "5"),
    "lastpng": ("1", "2", "3", "4", "5", "6"),
    "imagezero": ("default",),
    "fnbli": ("default",),
    "webp": tuple(map(str, range(10))),
    "avif-aom": tuple(map(str, range(10))),
    "jxl": tuple(map(str, range(1, 12))),
    "jixel": ("fast", "medium", "medium-slow", "slow", "extra-slow"),
    "qoi": ("default",),
    "optipng": tuple(map(str, range(1, 8))),
    "fpng": ("default", "slower"),
    "fpnge": ("1", "2", "3", "4", "5"),
    "wll": ("fast", "default"),
    "ect": tuple(map(str, range(1, 10))),
    "heic-x265": ("0", "1", "9"),
}
NON_PNG = ("imagezero", "fnbli", "webp", "avif-aom", "heic-x265", "jxl", "jixel", "qoi", "wll")
DEFAULT_ENCODERS = tuple(encoder for encoder in PRESETS if encoder not in (*NON_PNG, "fpng", "fpnge"))
DEFAULT_PRESETS = {
    **PRESETS,
    "zopflipng": (),
    "ect": PRESETS["ect"][:3],
    "spng-miniz": PRESETS["spng-miniz"][1:],
    "spng-ng": PRESETS["spng-ng"][1:],
    "oxipng": PRESETS["oxipng"][:4],
    "optipng": PRESETS["optipng"][:2],
    "oxipng-zopfli": (),
    "webp": PRESETS["webp"][:9],
    "avif-aom": ("7", "8", "9"),
    "jxl": PRESETS["jxl"][:7],
    "jixel": ("fast", "medium"),
}
ENCODER_METAVAR = ("{" + ",".join(PRESETS) + "}[:PRESET,...]", "NAME[:PRESET,...]")
PRESET_HELP = ("Use all for all encoders with default presets; all:all or :all for all encoders and presets.\n"
               "Use NAME:all for every listed preset of one encoder.\n") + "\n".join(
    f"{encoder}:{','.join(presets)}" for encoder, presets in PRESETS.items())


class EncoderHelpFormatter(argparse.RawTextHelpFormatter):
    def _format_usage(self, usage, actions, groups, prefix):
        database = next((action for action in actions if action.dest == "database"), None)
        if usage is None and database is not None:
            formatter = copy(self)
            formatter._prog = ""
            database_usage = argparse.RawTextHelpFormatter._format_usage(
                formatter, None, [database], groups, "").strip()
            formatter._prog = f"{self._prog} {database_usage}"
            return argparse.RawTextHelpFormatter._format_usage(
                formatter, usage, [action for action in actions if action is not database], groups, prefix)
        return super()._format_usage(usage, actions, groups, prefix)

    def _format_action_invocation(self, action):
        if action.dest == "encoder":
            action = copy(action)
            action.metavar = "NAME[:PRESET,...]"
        return super()._format_action_invocation(action)


def parse_selectors(values, available_presets=PRESETS):
    selected = {}
    expanded = []
    for value in values:
        if value in ('all', 'all:all'):
            expanded.extend(f'{encoder}:all' if value == 'all:all' else encoder
                            for encoder in available_presets)
        else:
            expanded.append(value)
    values = expanded
    all_presets = ':all' in values
    values = [value for value in values if value != ':all']
    if all_presets and not values:
        values = list(available_presets)
    for value in values:
        encoder, separator, presets = value.partition(':')
        names = presets.split(',') if separator else None
        if not encoder or (names is not None and any(not name for name in names)):
            raise ValueError(f'invalid encoder selector: {value!r}; use encoder or encoder:preset,preset')
        if (all_presets or names is not None and 'all' in names) and encoder in available_presets:
            names = [name for name in names or [] if name != 'all'] + list(available_presets[encoder])
        if encoder not in selected:
            selected[encoder] = set(names) if names is not None else None
        elif names is None:
            selected[encoder] = None
        elif selected[encoder] is not None:
            selected[encoder].update(names)
    return selected
