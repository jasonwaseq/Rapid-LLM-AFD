"""Make a pptxgenjs .pptx import cleanly into Google Slides.

* drop ZIP directory entries (cloud import rejects them)
* rewrite single-level chart categories from multiLvlStrRef to strRef
  (Google Slides ignores multi-level category caches and shows 1, 2, 3...)
"""
import re, shutil, sys, zipfile

src = sys.argv[1]
tmp = src + ".tmp"


def fix_chart(xml: str) -> str:
    def one(m):
        body = m.group(0)
        if body.count("<c:lvl>") != 1:
            return body  # genuinely multi-level: leave it
        body = body.replace("c:multiLvlStrRef", "c:strRef").replace("c:multiLvlStrCache", "c:strCache")
        return body.replace("<c:lvl>", "").replace("</c:lvl>", "")
    return re.sub(r"<c:multiLvlStrRef>.*?</c:multiLvlStrRef>", one, xml, flags=re.S)


with zipfile.ZipFile(src) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    infos = [i for i in zi.infolist() if not i.filename.endswith("/")]
    infos.sort(key=lambda i: i.filename != "[Content_Types].xml")
    for info in infos:
        data = zi.read(info.filename)
        if re.match(r"ppt/charts/chart\d+\.xml$", info.filename):
            data = fix_chart(data.decode("utf-8")).encode("utf-8")
        zo.writestr(info.filename, data)
shutil.move(tmp, src)
