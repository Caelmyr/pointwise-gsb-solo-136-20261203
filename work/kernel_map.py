# Map each return's measured (rising, falling) transfer onto the Stage-A polytope's realized kernel.
# e-vertex (a=.2,e=.4): T_rise=1.00, T_fall=.20
# d-vertex (a=.2,d=.4): T_rise=.20, T_fall=1.00
# edge vertex (b=c=.1,e=.3): T_rise=.8828, T_fall=.2828 ; (b=c=.1,d=.3): T_rise=.2828,T_fall=.8828
data = {
 'R51': (1.0000, 0.0000),
 'R52': (0.0000, 1.0000),
 'R53': (1.0000, 1.0000),   # support .75 -> held regardless
 'R54': (0.0051, 1.0000),
}
for r,(tr,tf) in data.items():
    print(r, f'T_rise={tr:.4f} T_fall={tf:.4f}')
