import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
from pathlib import Path
LUMA = np.array([0.2126,0.7152,0.0722])
root = Path('/tmp/materials/r51')
for direction in ('rising','falling'):
    src = (np.asarray(Image.open(root/f'{direction}-source.png').convert('RGB'),dtype=np.float64)/255)@LUMA
    f = src[16:80,24:88]
    fx, fy = (0.125,0.125) if direction=='rising' else (0.125,-0.125)
    yy,xx = np.mgrid[0:64,0:64]
    c = np.exp(-2j*np.pi*(fx*xx+fy*yy))
    amp = np.mean(f*c)
    # bright-line phase: arg(amp*exp(+j2pi(fx x+fy y))) constant on bright centers -> fy dy + fx dx=0 -> dx/dy=-fy/fx
    print(direction, 'carrier amp=', round(abs(amp),4), 'phase(deg)=', round(np.degrees(np.angle(amp)),2),
          ' bright-line slope dx/dy =', -fy/fx)
# Print a tiny ASCII crop of each source so the slope is visible
for direction in ('rising','falling'):
    src = (np.asarray(Image.open(root/f'{direction}-source.png').convert('L')))
    f = src[16:32,24:40]
    print('\n',direction,' crop (16x16), # = bright:')
    for row in f:
        print(''.join('#' if v>120 else '.' for v in row))
