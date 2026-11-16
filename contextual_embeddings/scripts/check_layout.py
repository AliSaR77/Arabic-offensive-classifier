from zipfile import ZipFile
from lxml import etree

p = "outputs/SDP2_Progress_Report_Editable_Final_v2.docx"
x = etree.fromstring(ZipFile(p).read("word/document.xml"))
w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
print("pgSz", [(e.get(w+"w"), e.get(w+"h"), e.get(w+"orient")) for e in x.xpath("//*[local-name()='pgSz']")])
print("pgMar", [(e.get(w+"top"), e.get(w+"bottom"), e.get(w+"left"), e.get(w+"right")) for e in x.xpath("//*[local-name()='pgMar']")])
print("page breaks", sum(1 for e in x.xpath("//*[local-name()='br']") if e.get(w+"type") == "page"))
print("image extents inches", [(round(int(e.get("cx"))/914400,2), round(int(e.get("cy"))/914400,2)) for e in x.xpath("//*[local-name()='inline']/*[local-name()='extent']")])
