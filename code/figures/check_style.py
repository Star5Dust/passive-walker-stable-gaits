from pathlib import Path
import pymupdf as pdf
palette=set('000000 E69F00 56B4E9 009E73 F0E442 0072B2 D55E00 CC79A7'.split())
for i in (1,2,3,4,5,6):
 p=Path(__file__).resolve().parent/'output'/f'fig{i}.pdf'
 with pdf.open(p) as doc:
  page=doc[0]
  assert len(doc)==1 and abs(page.rect.width-(453.6 if i in (1,3) else 360))<.01 and p.stat().st_size<3000000
  fonts=page.get_fonts()
  assert fonts and all(doc.extract_font(f[0])[3] for f in fonts)
  colors=set()
  for d in page.get_drawings():
   for key in ('color','fill'):
    if d[key]:colors.add(''.join(f'{round(x*255):02X}' for x in d[key]))
  for b in page.get_text('dict',flags=0)['blocks']:
   for l in b['lines']:
    for s in l['spans']:colors.add(f"{s['color']:06X}")
  for img in page.get_images():
   pix=pdf.Pixmap(doc,img[0])
   assert pix.n in (1,3)
   colors.update((k*3 if len(k)==1 else k).hex().upper() for k in pix.color_count(colors=True))
  valid=all(c in palette or c[:2]==c[2:4]==c[4:] for c in colors)
  print(p.name,page.rect.width/72,'in',p.stat().st_size,'bytes',len(fonts),'embedded fonts',sorted(colors),'palette',valid)
  assert valid