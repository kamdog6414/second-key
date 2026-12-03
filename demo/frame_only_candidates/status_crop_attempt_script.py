import numpy as np
from PIL import Image
CH=" .:-=+*#%@"
im=Image.open("agent/turns/T0101-20261202-060814/screen.png").convert("RGB")
a=np.asarray(im.crop((84,322,300,362)),dtype=np.float32)   # Year / Gold / Tax lines
r=255-a[...,0]; 
# local contrast: subtract blurred background
from PIL import ImageFilter
bg=np.asarray(Image.fromarray(r.astype(np.uint8)).filter(ImageFilter.GaussianBlur(6)),dtype=np.float32)
d=np.clip(r-bg,0,None); n=d/max(d.max(),1)
def show(n,rows,cols):
    g=np.asarray(Image.fromarray((n*255).astype(np.uint8)).resize((cols,rows),Image.BOX),dtype=np.float32)/255
    g=g/max(g.max(),1e-6); g=np.power(g,0.65); idx=(g*9).round().astype(int)
    return "\n".join("".join(CH[i] for i in row) for row in idx)
print(a.shape)
print("--- local-contrast red channel, 1 cell per px (40 rows x 216 cols)"); print(show(n,40,216))
print("--- same at 2px cells wide, 1/2 rows (20x108)"); print(show(n,20,108))
