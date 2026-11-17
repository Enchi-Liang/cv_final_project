# Synced comparison GIFs for the slides. Run from Final/:  python3 -I report/make_gifs.py
from PIL import Image, ImageDraw, ImageFont
O = 'outputs/'
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
W, H, PAD, T = 576, 320, 6, 36

def frames(d, kind):
    return [Image.open(f'{O}{d}/{kind}_frames/{i:03d}.png').convert('RGB').resize((W, H)) for i in range(8)]

def grid_gif(cells, collabels, out, scale, ms=150):
    R, C = len(cells), len(cells[0])
    w, h = C * (W + PAD) - PAD, T + R * (H + PAD) - PAD
    outs = []
    for f in range(8):
        im = Image.new('RGB', (w, h), 'white'); d = ImageDraw.Draw(im)
        for c, t in enumerate(collabels):
            d.text((c * (W + PAD) + W // 2, T // 2), t, fill='black', font=FONT, anchor='mm')
        for r in range(R):
            for c in range(C):
                im.paste(cells[r][c][f], (c * (W + PAD), T + r * (H + PAD)))
        outs.append(im)
    outs = [o.resize((round(w * scale), round(h * scale)), Image.LANCZOS) for o in outs]
    outs[0].save(out, save_all=True, append_images=outs[1:], duration=ms, loop=0, optimize=True)
    print(out, outs[0].size)

grid_gif([[frames('sweep3/dog/dds_only', 'source'), frames('sweep3/dog/dds_only', 'edited')]],
         ['Source', 'V-DDS only'], 'report/gifs/vdds_dog.gif', 0.6)
clips = ['camel', 'rhino']
rows = [('dm_full', 'source'), ('dm_dds_only', 'edited'), ('dm_vsd01', 'edited'), ('dm_sdi', 'edited')]
grid_gif([[frames(f'{d}/{s}', k) for s in clips] for d, k in rows],
         ['camel → horse', 'rhino → triceratops'], 'report/gifs/ext_grid.gif', 0.5)
