import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
from pathlib import Path

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
field = dict(x=24, y=16, w=64, h=64)

for ret in ('r51','r52','r53','r54'):
    root = Path(f'/tmp/materials/{ret}')
    print('='*22, ret)
    for direction in ('rising','falling'):
        src = np.asarray(Image.open(root/f'{direction}-source.png').convert('RGB'), dtype=np.float64)/255 @ LUMA
        test_im = Image.open(root/f'{direction}-test.png')
        blank_im = Image.open(root/f'{direction}-blank.png')
        test = np.asarray(test_im.convert('RGB'), dtype=np.float64)/255 @ LUMA
        blank = np.asarray(blank_im.convert('RGB'), dtype=np.float64)/255 @ LUMA
        ta = np.asarray(test_im)[...,3] == 255
        ba = np.asarray(blank_im)[...,3] == 255
        sl = (slice(field['y'], field['y']+field['h']), slice(field['x'], field['x']+field['w']))
        joint = ta[sl] & ba[sl]   # source is RGB, always fully supported
        print(f' {direction}: field joint support={joint.mean():.4f} ({joint.sum()}/{joint.size}) '
              f'alpha maps identical={np.array_equal(ta,ba)}')
        s = src[sl]
        # carrier check: source amplitude via DFT at the 1/8 frequency
        fx, fy = (0.125, 0.125) if direction == 'rising' else (0.125, -0.125)
        yy, xx = np.mgrid[0:64, 0:64]
        ph = np.exp(-2j*np.pi*(fx*xx + fy*yy))
        S = np.mean(s * ph)
        print(f'   source carrier complex amplitude = {S:.5f} (abs {abs(S):.5f}); source mean {s.mean():.4f}, std {s.std():.4f}')
        net = test[sl] - blank[sl]
        N = np.mean(net * ph)
        print(f'   net   carrier complex amplitude = {N:.5f} (abs {abs(N):.5f}); net mean {net.mean():.5f}')
