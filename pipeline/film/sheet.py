"""Composite renders over the page colour into one sheet: python film/sheet.py dir out.png id id ..."""
import sys
from PIL import Image
d, out, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
tiles = []
for i in ids:
    im = Image.open(f'{d}/{i}.png').convert('RGBA')
    bg = Image.new('RGBA', im.size, (238, 233, 225, 255))
    tiles.append(Image.alpha_composite(bg, im).convert('RGB').resize((600, 600)))
cols = min(3, len(tiles)); rows = (len(tiles) + cols - 1) // cols
sh = Image.new('RGB', (cols * 600, rows * 600), (238, 233, 225))
for k, t in enumerate(tiles):
    sh.paste(t, ((k % cols) * 600, (k // cols) * 600))
sh.save(out)
