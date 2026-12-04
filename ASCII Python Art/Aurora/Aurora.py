#!/usr/bin/env python3
"""Looping ASCII aurora GIF (800x640, 25 fps).
Setup:  pip install numpy pillow
Run:    python Aurora.py      -> aurora_25fps.gif, then plays it in a window
"""
import numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

CW,CH=5,8
COLS,ROWS=200,100            # character grid
HOR=76                       # horizon row
rng=np.random.default_rng(7)
def load_font(size=8):
    # first monospace font found: Linux, Windows, macOS
    for name in ("DejaVuSansMono-Bold.ttf","consolab.ttf","courbd.ttf",
                 "/System/Library/Fonts/Menlo.ttc"):
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default()
font=load_font()
RAMP=" .'`,:;-~+=*|xoahkbd#%&8@"

@lru_cache(maxsize=None)
def grid(seed):
    return np.random.default_rng(seed).random((256,256))

def vnoise(x,y,seed):
    g=grid(seed)
    xi=np.floor(x).astype(int); yi=np.floor(y).astype(int)
    fx=x-xi; fy=y-yi
    fx=fx*fx*(3-2*fx); fy=fy*fy*(3-2*fy)
    a=g[yi%256,xi%256]; b=g[yi%256,(xi+1)%256]
    c=g[(yi+1)%256,xi%256]; d=g[(yi+1)%256,(xi+1)%256]
    return (a*(1-fx)+b*fx)*(1-fy)+(c*(1-fx)+d*fx)*fy

X,Y=np.meshgrid(np.arange(COLS)/COLS, np.arange(HOR)/HOR)

def aurora(t):
    a=2*np.pi*t
    cx,cy=np.cos(a),np.sin(a)          # circular time = seamless loop
    out=np.zeros((HOR,COLS,3))
    # base, amp, height, strength, seed
    for base,amp,h,s,sd in [(.68,.12,.52,1.0,1),(.47,.11,.40,.70,20),(.80,.05,.24,.45,40)]:
        warp=(vnoise(X*4+cx*.7+3,Y*0+cy*.7+3,sd)-.5)
        xw=X+warp*.10
        edge=(base+amp*np.sin(xw*7+sd+.5*np.sin(a))
              +.5*amp*np.sin(xw*17-sd+a)
              +(vnoise(xw*9+cx,Y*0+cy+5,sd+1)-.5)*.09)
        d=edge-Y                       # height above lower border
        rays=(.55*vnoise(xw*55+cx*1.6+9,cy*1.6+Y*1.2+9,sd+2)
              +.45*vnoise(xw*130+cy*2.2+9,cx*2.2+Y*2+9,sd+3))
        rays=np.clip((rays-.25)*1.9,0,1)**1.7
        patch=np.clip((vnoise(xw*5+cx*.9+11,cy*.9+11,sd+4)-.10)*1.8,0,1)
        tall=h*(.45+1.1*vnoise(xw*24+cx+2,cy+2,sd+5))
        up=np.clip(d/tall,0,None)
        body=np.where(d>0,np.exp(-up*1.9)*np.clip(d/.018,0,1),np.exp(-(d/.012)**2)*.25)
        I=s*patch*body*(.28+1.25*rays)+s*patch*.55*np.exp(-((d-.018)/.016)**2)
        # altitude colour: pink fringe, green, teal, red/violet
        stops=[-.02,.012,.05,.35,.70,1.1,1.8]
        cols=np.array([[200,60,170],[170,255,150],[50,255,125],[20,215,140],
                       [150,70,220],[255,35,115],[150,20,100]],float)
        u=np.where(d<.012,d,np.maximum(up,.012+(d-.012)))
        col=np.stack([np.interp(u,stops,cols[:,k]) for k in range(3)],-1)
        out+=col*I[...,None]*1.3
    return out*np.clip(.12+Y/.34,0,1)[...,None]

# static scene
sky=np.stack([np.interp(Y,[0,.6,1],[a,b,c]) for a,b,c in [(2,6,14),(5,12,26),(14,22,38)]],-1)
ns=520
stars=[(rng.integers(0,HOR),rng.integers(0,COLS),rng.random()**3,rng.random()*6.28,int(rng.integers(1,4)),rng.integers(0,3)) for _ in range(ns)]
xs=np.arange(COLS)/COLS
def ridge(base,amp,seed):
    r=sum(vnoise(xs*f+1.3,xs*0+seed,seed)*w for f,w in [(5,1),(13,.45),(37,.18),(90,.08)])
    r=(r-r.min())/(r.max()-r.min())
    return (HOR-base-amp*r).astype(int)
far=ridge(4,15,3); near=ridge(0,4,8)
trees=np.full(COLS,HOR)
for c in list(range(0,46,5))+list(range(158,200,5)):
    hh=int(rng.integers(7,17))*(1 if c<30 or c>172 else .6)
    for k in range(-2,3):
        if 0<=c+k<COLS: trees[c+k]=min(trees[c+k],int(HOR-hh*(1-abs(k)/2.6)))

def frame(t):
    au=aurora(t)
    au=255*(1-np.exp(-au/165))         # soft tone map
    glow=au.mean(axis=(0))             # per-column light cast on land
    lum=np.clip(au.max(-1)/235,0,1)
    ch=np.array(list(RAMP))[(lum**.7*(len(RAMP)-1)).astype(int)]
    fg=np.clip(au*1.35+18,0,255)
    bg=sky+au*.55
    for r,c,m,ph,k,tint in stars:
        tw=.7+.3*np.sin(2*np.pi*k*t+ph)
        v=(60+195*m)*tw*(1-.7*lum[r,c])
        if v>lum[r,c]*200:
            ch[r,c]='*' if m>.7 else ('+' if m>.4 else '.')
            fg[r,c]=np.array([[1,1,1],[.78,.87,1],[1,.9,.76]][tint])*v
    for c in range(COLS):
        for r in range(far[c],HOR):
            snow=vnoise(np.array(c*.45+(r-far[c])*.3),np.array(r*.22),5)
            depth=r-far[c]
            lit=glow[c]*.75+np.array([26,38,58])
            bg[r,c]=np.array([7,12,21])+glow[c]*.14
            if depth==0: ch[r,c]='^'; fg[r,c]=lit*1.5
            elif snow>.55 and depth<8: ch[r,c]='/' if far[min(c+1,COLS-1)]<far[c] else '\\'; fg[r,c]=lit*(1.35-depth*.1)
            else: ch[r,c]=':' if snow>.4 else ' '; fg[r,c]=lit*.6
        for r in range(min(near[c],trees[c]),HOR):
            bg[r,c]=(1,3,5)
            tree=r>=trees[c]
            ch[r,c]=('A' if r==trees[c] else '#') if tree else '%'
            fg[r,c]=np.array([4,12,12])+glow[c]*.07
    # lake: mirrored, rippled, dimmed
    W=ROWS-HOR
    wch=np.full((W,COLS),' '); wfg=np.zeros((W,COLS,3)); wbg=np.zeros((W,COLS,3))
    cols=np.arange(COLS)
    for i in range(W):
        depth=i/W
        src=int(np.clip(HOR-1-i*1.9,0,HOR-1))
        ph=2*np.pi*t
        shift=np.rint((np.sin(i*1.7-2*ph+cols*.09)+np.sin(i*.8+ph+cols*.23))*(.4+2*depth)).astype(int)
        sc=np.clip(cols+shift,0,COLS-1)
        k=.68-.32*depth
        wbg[i]=bg[src,sc]*k*.85+np.array([0,3,7])
        wfg[i]=fg[src,sc]*k
        rip=vnoise(cols*.16+np.cos(ph)*1.5+4,i*1.3+np.sin(ph)*1.5+4,77)
        wch[i]=np.where(ch[src,sc]==' ',' ',np.where(rip>.62,'=',np.where(rip>.42,'~','-')))
        wfg[i]*=(.65+.8*rip)[:,None]
    return (np.vstack([ch,wch]),np.clip(np.vstack([fg,wfg]),0,255),np.clip(np.vstack([bg,wbg]),0,255))

masks={}
def mask(c):
    if c not in masks:
        im=Image.new("L",(CW,CH),0); ImageDraw.Draw(im).text((0,-1),c,font=font,fill=255)
        masks[c]=np.asarray(im,float)/255
    return masks[c]

def render(t):
    ch,fg,bg=frame(t)
    M=np.stack([mask(c) for c in ch.ravel()]).reshape(ROWS,COLS,CH,CW).transpose(0,2,1,3).reshape(ROWS*CH,COLS*CW)[...,None]
    up=lambda a:np.repeat(np.repeat(a,CH,0),CW,1)
    # smooth the cell backgrounds so the glow isn't blocky
    bg=(bg//3)*3
    b=np.asarray(Image.fromarray(bg.astype(np.uint8)).resize((COLS*CW,ROWS*CH),Image.BILINEAR),float)
    return Image.fromarray(np.clip(b*(1-M)+up(fg)*M,0,255).astype(np.uint8))

# --- render and save ---
N=120
def small(i): return render(i/N).resize((800,640),Image.LANCZOS)
sheet=Image.new('RGB',(800,640*6))
for j in range(6): sheet.paste(small(j*20),(0,j*640))
pal=sheet.quantize(96)
q=[]
for i in range(N):
    q.append(small(i).quantize(palette=pal,dither=Image.NONE))
    print(f"frame {i+1}/{N}",flush=True)
print("saving...",flush=True)
q[0].save('aurora_25fps.gif',save_all=True,append_images=q[1:],duration=40,loop=0,optimize=True)
print("done: aurora_25fps.gif")

# --- play the GIF in a Python window ---
import tkinter as tk
from PIL import ImageTk

root = tk.Tk()
root.title("ASCII Aurora")
gif = Image.open("aurora_25fps.gif")
frames = []
for i in range(gif.n_frames):
    gif.seek(i)
    frames.append(ImageTk.PhotoImage(gif.convert("RGB")))

label = tk.Label(root, bd=0, bg="black")
label.pack()

def play(i=0):
    label.config(image=frames[i])
    root.after(40, play, (i + 1) % len(frames))

play()
root.mainloop()