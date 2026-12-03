import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
from PIL import Image
import numpy as np
from pathlib import Path

roots = {
 'intake': Path('/tmp/materials/intake'),
 'r51': Path('/tmp/materials/r51'),
 'r52': Path('/tmp/materials/r52'),
 'r53': Path('/tmp/materials/r53'),
 'r54': Path('/tmp/materials/r54'),
}
for name, root in roots.items():
    print('='*20, name)
    for p in sorted(root.glob('*.png')):
        im = Image.open(p)
        a = np.array(im)
        line = f'{p.name:28s} mode={im.mode} size={im.size} shape={a.shape} min={a.min()} max={a.max()}'
        if a.ndim == 3 and a.shape[2] == 4:
            alpha = a[..., 3]
            vals, counts = np.unique(alpha, return_counts=True)
            line += f' alpha_vals={list(zip(vals.tolist()[:6], counts.tolist()[:6]))} opaque_frac={(alpha==255).mean():.4f}'
        print(line)
