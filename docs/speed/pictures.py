#!/usr/bin/env python3
"""Draws chart.png and side-by-side.png from results.jsonl and the screenshots in this folder. Needs Pillow."""
import json
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
FONT = HERE.parent.parent / 'app/src/main/res/font/commissioner.ttf'
PAGE, INK, SOFT, LINE = '#17181B', '#F1F2F4', '#A9AEB6', '#34373D'
APPS = [('PocketTitan', 'PocketTitan', '#8AB4FF'), ('Google fast', 'Google AI Edge Gallery, fast mode', '#8A8F98'),
        ('Google default', 'Google AI Edge Gallery, as installed', '#6B7179')]
QUESTIONS = [('python', 'Write a Python function that checks a password'), ('table', 'Compare TCP and UDP in a short table'),
             ('titanium', 'Why does titanium change color when it gets hot?')]


def font(size, weight=400):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_axes([weight if a['name'] in (b'Weight', 'Weight') else a['default'] for a in f.get_variation_axes()])
    return f


def speeds():
    runs = defaultdict(list)
    for d in map(json.loads, (HERE / 'results.jsonl').read_text().splitlines()):
        runs[d['app'], d['q']].append(d['tps'])
    return {k: sum(v) / len(v) for k, v in runs.items()}


def chart(tps):
    w, left, top, scale = 1600, 620, 190, 17.5
    h = top + 230 * len(QUESTIONS) + 30
    im = Image.new('RGB', (w, h), PAGE)
    d = ImageDraw.Draw(im)
    d.text((60, 48), 'Tokens per second, same phone and same model file', INK, font(44, 700))
    d.text((60, 112), 'Galaxy S22 Ultra, Gemma 4 E4B, average of two runs. Longer is faster.', SOFT, font(30))
    for i, (q, text) in enumerate(QUESTIONS):
        y = top + 230 * i
        d.text((60, y), text, INK, font(32, 600))
        for k, (app, name, color) in enumerate(APPS):
            t = y + 58 + 48 * k
            d.text((60, t + 13), name, SOFT, font(27), anchor='lm')
            if (app, q) not in tps:
                d.text((left + 14, t + 13), 'not measured yet', SOFT, font(27), anchor='lm')
                continue
            end = left + tps[app, q] * scale
            d.rounded_rectangle((left, t, end, t + 26), 6, color, corners=(False, True, True, False))
            d.text((end + 14, t + 13), f'{tps[app, q]:.1f}', INK, font(30, 700), anchor='lm')
        d.line((left - 1, y + 50, left - 1, y + 58 + 48 * 3 - 14), LINE, 2)
    im.save(HERE / 'chart.png', optimize=True)


def side_by_side():
    w, pad = 760, 60
    shots = [Image.open(HERE / f'{n}.png') for n in ('pockettitan', 'google-fast')]
    high = round(shots[0].height * w / shots[0].width)
    im = Image.new('RGB', (2 * w + 3 * pad, high + 250), PAGE)
    d = ImageDraw.Draw(im)
    for i, (shot, name, speed, note) in enumerate(zip(shots, ('PocketTitan', 'Google AI Edge Gallery'), SHOWN, ('as installed', 'fast mode switched on'))):
        x = pad + i * (w + pad)
        d.text((x, 44), name, INK, font(46, 700))
        d.text((x, 106), f'{speed} tokens per second, {note}', SOFT, font(32))
        mask = Image.new('L', (w, high), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, high - 1), 36, 255)
        im.paste(shot.resize((w, high), Image.LANCZOS), (x, 180), mask)
        d.rounded_rectangle((x, 180, x + w - 1, 180 + high - 1), 36, outline=LINE, width=2)
    im.save(HERE / 'side-by-side.png', optimize=True)


SHOWN = ('40', '13.9')   # what the two screenshots say
chart(speeds())
side_by_side()

# The table in the README
tps = speeds()
cell = lambda app, q: f'{tps[app, q]:.1f}' if (app, q) in tps else 'not measured yet'
rows = ['| Question | PocketTitan | Google, fast mode | Google, as installed |', '|---|---|---|---|']
rows += [f'| {text} | **{cell(APPS[0][0], q)}** | {cell(APPS[1][0], q)} | {cell(APPS[2][0], q)} |' for q, text in QUESTIONS]
readme = HERE.parent.parent / 'README.md'
before, rest = readme.read_text().split('<!-- results -->\n', 1)
readme.write_text(before + '<!-- results -->\n' + '\n'.join(rows) + '\n\n' + rest[rest.index('"Fast mode"'):])
