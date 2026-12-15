"""Fill a supplied Michael-style Word template; preserve all other package parts."""

import argparse, json, hashlib
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
W = "{" + NS["w"] + "}"


def fill(pattern, text):
    p = deepcopy(pattern)
    texts = p.findall(".//w:t", NS)
    if not texts:
        raise ValueError("Template text slot missing")
    for t in texts:
        t.text = ""
    texts[0].text = text
    texts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--content", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    content = json.loads(a.content.read_text(encoding="utf-8"))
    with ZipFile(a.template) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    root = E.fromstring(parts["word/document.xml"])
    body = root.find("w:body", NS)
    paras = body.findall("w:p", NS)
    section = deepcopy(body.find("w:sectPr", NS))
    relpath = "word/_rels/document.xml.rels"
    rels = E.fromstring(parts[relpath])
    rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    rns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    for i, source in enumerate(content.get("sources", [])):
        E.SubElement(
            rels,
            "{" + rel_ns + "}Relationship",
            Id=f"gameSource{i}",
            Type=rns + "/hyperlink",
            Target=source["url"],
            TargetMode="External",
        )
    if len(paras) < 14:
        raise ValueError(
            "Unsupported template: expected retained Michael report pattern"
        )
    for child in list(body):
        body.remove(child)
    for i, report in enumerate(content["reports"]):
        title = deepcopy(paras[0])
        if i:
            pp = title.find("w:pPr", NS)
            if pp is None:
                pp = E.SubElement(title, W + "pPr")
            E.SubElement(pp, W + "pageBreakBefore")
        body.extend([title, deepcopy(paras[1])])
        for pattern, text in zip(paras[2:8], report["metadata"]):
            body.append(fill(pattern, text))
        body.append(deepcopy(paras[8]))
        scope = fill(paras[13], content["scope"])
        for br in scope.findall(".//w:br", NS):
            br.getparent().remove(br)
        for k, source in enumerate(content.get("sources", [])):
            r = E.SubElement(scope, W + "r")
            text = E.SubElement(r, W + "t")
            text.text = "  "
            text.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            link = E.SubElement(scope, W + "hyperlink")
            link.set("{" + rns + "}id", f"gameSource{k}")
            r = E.SubElement(link, W + "r")
            text = E.SubElement(r, W + "t")
            text.text = source["label"]
        body.append(scope)
        for j, (heading, sentences) in enumerate(report["sections"].items()):
            if not 4 <= len(sentences) <= 8:
                raise ValueError(f"{heading}: expected 4–8 authored sentences")
            block = deepcopy(paras[9] if j == 0 else paras[10])
            texts = block.findall(".//w:t", NS)
            for t in texts:
                t.text = ""
            texts[0].text = heading + ":"
            texts[1].text = " ".join(sentences)
            body.append(block)
    body.append(section)
    parts["word/document.xml"] = E.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    parts[relpath] = E.tostring(
        rels, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(a.output, "w", ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    with ZipFile(a.template) as before, ZipFile(a.output) as after:
        changed = [n for n in before.namelist() if before.read(n) != after.read(n)]
        assert set(changed) <= {"word/document.xml", relpath}
    (a.output.parent / "word_export_validation.json").write_text(
        json.dumps(
            {
                "template_sha256": hashlib.sha256(a.template.read_bytes()).hexdigest(),
                "changed_package_parts": changed,
                "reports": len(content["reports"]),
                "sentence_counts": {
                    r["metadata"][3]: {k: len(v) for k, v in r["sections"].items()}
                    for r in content["reports"]
                },
            },
            indent=2,
        )
    )
    print(a.output)


if __name__ == "__main__":
    main()
