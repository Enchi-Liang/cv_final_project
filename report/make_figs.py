# Builds report/figs/*. Run from Final/:  .venv/bin/python -I report/make_figs.py
import csv, numpy as np, imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O='outputs/'; F='report/figs/'
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
def frame(path_dir, kind, i):
    import os
    p=f'{path_dir}/{kind}_frames/{i:03d}.png'
    if os.path.exists(p): return Image.open(p).convert('RGB')
    v=iio.imread(f'{path_dir}/{kind}.mp4'); return Image.fromarray(v[i])
def grid(cells, rowlabels, collabels, out, w=576, h=320, pad=6, lab=0):
    R,C=len(cells),len(cells[0]); L=170 if rowlabels else 0; T=36 if collabels else 0
    W=L+C*(w+pad)-pad; H=T+R*(h+pad)-pad
    im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    for r in range(R):
        for c in range(C):
            im.paste(cells[r][c].resize((w,h)),(L+c*(w+pad),T+r*(h+pad)))
    if rowlabels:
        for r,t in enumerate(rowlabels):
            tmp=Image.new('RGB',(h,L),'white'); ImageDraw.Draw(tmp).text((h//2,L//2),t,fill='black',font=FONT,anchor='mm')
            im.paste(tmp.rotate(90,expand=True),(0,T+r*(h+pad)))
    if collabels:
        for c,t in enumerate(collabels): d.text((L+c*(w+pad)+w//2,T//2),t,fill='black',font=FONT,anchor='mm')
    im.save(out, optimize=True); print(out, im.size)
# Fig 1 teaser
clips=['horsejump-high','goat','bear','camel','boat','kite-surf']; i=4
rows=[('Source',lambda s:frame(O+'dm_full/'+s,'source',i)),('DDIM swap',lambda s:frame(O+'ddim_swap/'+s,'edited',i)),
      ('TokenFlow',lambda s:frame(O+'tokenflow/'+s,'edited',i)),('Ours',lambda s:frame(O+'dm_full/'+s,'edited',i))]
tg={'horsejump-high':'horse→zebra','goat':'goat→tiger','bear':'bear→polar bear','camel':'camel→horse','boat':'boat→viking ship','kite-surf':'man→astronaut'}
grid([[f(s) for s in clips] for _,f in rows],[n for n,_ in rows],[tg[s] for s in clips],F+'teaser.jpg')
# Fig 2 extension
clips=['camel','rhino','elephant','dog']; tg={'camel':'camel→horse','rhino':'rhino→triceratops','elephant':'elephant→rhino','dog':'dog→wolf'}
rows=[('Source','dm_full','source'),('DDS','dm_dds_only','edited'),('VSD lr 0.1','dm_vsd01','edited'),('SDI noise','dm_sdi','edited')]
grid([[frame(O+d+'/'+s,k,i) for s in clips] for _,d,k in rows],[n for n,_,_ in rows],[tg[s] for s in clips],F+'ext.jpg')
# Fig 3 SSM ablation (dog), temporal strip frames 0 and 7
import os
raw='sweep_dog/ls1e4_lt1e5' if os.path.exists(O+'sweep_dog/ls1e4_lt1e5/edited.mp4') else 'sweep2_dog/ls1e4_lt1e5_L05'
rows=[('Source','sweep3/dog/dds_only','source'),('V-DDS only','sweep3/dog/dds_only','edited'),('+ raw SSM','sweep_dog/ls1e4_lt1e5','edited'),('+ stabilised SSM','sweep3/dog/t05_mask_clip02','edited')]
cells=[[frame(O+d,k,j) for j in (0,7)] for _,d,k in rows]
# transpose: columns = methods, rows = t
grid([[cells[m][t] for m in range(4)] for t in range(2)],['frame 1','frame 8'],[n for n,_,_ in rows],F+'ssm.jpg')
# Fig 4 dumbbell DDS->VSD per clip
def load(p): return {r['seq']:r for r in csv.DictReader(open(p))}
a,b=load('results/dm_dds_only.csv'),load('results/dm_vsd01.csv')
seqs=sorted(a,key=lambda s:float(a[s]['lpips_to_src']))
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(3.4,2.15),sharey=True)
for ax,key,title in zip(axes,['lpips_to_src','clip_t'],['LPIPS to source ↓','CLIP-T ↑']):
    y=np.arange(len(seqs))
    x0=[float(a[s][key]) for s in seqs]; x1=[float(b[s][key]) for s in seqs]
    for yy,p,q in zip(y,x0,x1): ax.plot([p,q],[yy,yy],color='#9ec5f4',lw=1.5,zorder=1)
    ax.scatter(x0,y,s=18,color='#86b6ef',zorder=2,label='DDS'); ax.scatter(x1,y,s=18,color='#1c5cab',zorder=3,label='VSD lr 0.1')
    ax.set_title(title,fontsize=8); ax.grid(axis='x',color='#eeeeee',lw=.6); ax.tick_params(length=0)
axes[0].set_yticks(np.arange(len(seqs))); axes[0].set_yticklabels([s.replace('horsejump-high','horsejump').replace('mallard-fly','mallard') for s in seqs])
axes[0].legend(loc='lower right',frameon=False,fontsize=7)
fig.tight_layout(pad=.3); fig.savefig(F+'perclip.pdf'); print('perclip.pdf')
