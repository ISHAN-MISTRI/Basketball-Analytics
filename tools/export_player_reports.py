"""Fill a preserved Michael report template for every roster player."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E

from basketball_ai.player_reports import build_player_report, SECTIONS
from basketball_ai.workspace import read_json, write_rows
from basketball_ai.model import sha256

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
NS = {"w": W[1:-1]}
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def fill(pattern, text, heading=False):
    paragraph = deepcopy(pattern)
    nodes = paragraph.findall(".//w:t", NS)
    if not nodes:
        raise ValueError("Template text slot missing")
    for node in nodes:
        node.text = ""
    nodes[0].text = text
    nodes[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for element in paragraph.findall(".//w:br", NS) + paragraph.findall(
        ".//w:lastRenderedPageBreak", NS
    ):
        element.getparent().remove(element)
    if heading:
        properties = paragraph.find("w:pPr", NS)
        if properties is None:
            properties = E.SubElement(paragraph, W + "pPr")
        E.SubElement(properties, W + "keepNext")
    return paragraph


def export_docx(template_parts, report, sources, target, report_date):
    parts = dict(template_parts)
    root = E.fromstring(parts["word/document.xml"])
    body = root.find("w:body", NS)
    paragraphs = body.findall("w:p", NS)
    if len(paragraphs) < 24 or "BODY/ATHLETICISM" not in "".join(
        paragraphs[10].xpath(".//w:t/text()", namespaces=NS)
    ):
        raise ValueError("Expected Michael's retained Kruz report paragraph pattern")
    section = deepcopy(body.find("w:sectPr", NS))
    for element in list(body):
        body.remove(element)
    body.extend([deepcopy(paragraphs[0]), deepcopy(paragraphs[1])])
    metadata = [
        f"DATE: {report_date} (report date; game date unverified)",
        "GAME: France vs Canada - FIBA U17 Basketball World Cup",
        "SCOUT: AI-generated draft for Michael Schneiderman",
        f"PLAYER/#: {report['name']} #{report['jersey']}",
        "SCHOOL/TEAM: " + ("Canada U17" if report["team"] == "CAN" else "France U17"),
    ]
    for pattern, text in zip(paragraphs[2:7], metadata):
        body.append(fill(pattern, text))
    measurements = deepcopy(paragraphs[7])
    nodes = measurements.findall(".//w:t", NS)
    if len(nodes) != 8:
        raise ValueError("Measurement slot structure changed")
    for node, text in zip(
        nodes,
        [
            "CLASS:",
            " Pending   ",
            "HEIGHT:",
            " Pending ",
            "WEIGHT:",
            " Pending ",
            "POSITION",
            ": Pending",
        ],
    ):
        node.text = text
        node.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    body.extend([measurements, deepcopy(paragraphs[8])])
    scope = fill(
        paragraphs[11],
        "SCOPE: Five-minute reviewed clip; official full-game totals; partial AI dribbles. Unverified judgments remain pending. Sources: ",
    )
    relationships = E.fromstring(parts["word/_rels/document.xml.rels"])
    rns = "http://schemas.openxmlformats.org/package/2006/relationships"
    for i, source in enumerate(sources):
        rid = f"scoutingSource{i}"
        E.SubElement(
            relationships,
            "{" + rns + "}Relationship",
            Id=rid,
            Type=REL + "/hyperlink",
            Target=source["url"],
            TargetMode="External",
        )
        link = E.SubElement(scope, W + "hyperlink")
        link.set("{" + REL + "}id", rid)
        run = E.SubElement(link, W + "r")
        run.append(deepcopy(paragraphs[11].find("w:r/w:rPr", NS)))
        E.SubElement(run, W + "t").text = source["label"]
        if i < len(sources) - 1:
            run = E.SubElement(scope, W + "r")
            run.append(deepcopy(paragraphs[11].find("w:r/w:rPr", NS)))
            separator = E.SubElement(run, W + "t")
            separator.text = "; "
            separator.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    body.extend([scope, deepcopy(paragraphs[9])])
    for index, (name, sentences) in enumerate(report["sections"].items()):
        heading_index = [10, 12, 14, 16, 18, 10][index]
        prose_index = [11, 13, 15, 17, 19, 19][index]
        body.append(fill(paragraphs[heading_index], name.upper() + ":", heading=True))
        body.append(fill(paragraphs[prose_index], " ".join(sentences)))
        if index < 5:
            body.append(deepcopy(paragraphs[9]))
    body.append(section)
    parts["word/document.xml"] = E.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    parts["word/_rels/document.xml.rels"] = E.tostring(
        relationships, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    if "docProps/core.xml" in parts:
        properties = E.fromstring(parts["docProps/core.xml"])
        names = {
            "dc": "http://purl.org/dc/elements/1.1/",
            "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
        }
        for ns, key, value in [
            ("dc", "title", report["name"] + " - France vs Canada scouting draft"),
            ("dc", "creator", "Basketball AI"),
            ("cp", "lastModifiedBy", "Basketball AI"),
        ]:
            node = properties.find("{" + names[ns] + "}" + key)
            if node is None:
                node = E.SubElement(properties, "{" + names[ns] + "}" + key)
            node.text = value
        parts["docProps/core.xml"] = E.tostring(
            properties, xml_declaration=True, encoding="UTF-8", standalone=True
        )
    with ZipFile(target, "x", ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            archive.writestr(name, data)
    changed = [name for name, data in template_parts.items() if parts[name] != data]
    if set(changed) - {
        "word/document.xml",
        "word/_rels/document.xml.rels",
        "docProps/core.xml",
    }:
        raise ValueError("A preserve-only template part changed")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in [
        "template",
        "official",
        "roster",
        "reviewed",
        "shot-descriptions",
        "control",
        "provenance",
        "output",
    ]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--report-date", default=datetime.now().strftime("%m/%d/%Y"))
    args = parser.parse_args()
    official = read_json(args.official)
    roster = read_json(args.roster)
    reviewed = read_json(args.reviewed)["events"]
    control = read_json(args.control)
    if official.get("scope") != "full_game" or set(official["players"]) != {
        p["player_id"] for p in roster
    }:
        raise ValueError("Matching full-game reference and roster required")
    if (
        control.get("automatic") is not True
        or control.get("reads_official_statistics") is not False
    ):
        raise ValueError("Independent automatic dribble estimates required")
    for event in reviewed:
        if event.get("automatic") is not False or event.get("status") != "accepted":
            raise ValueError("Reviewed events must remain labelled")
    with args.shot_descriptions.open(encoding="utf-8-sig") as stream:
        descriptions = {r["id"]: r["description"] for r in csv.DictReader(stream)}
    dribbles = {p["player_id"]: p for p in control["player_dribbles"]}
    with ZipFile(args.template) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = read_json(args.provenance)
    sources = [
        dict(label="FIBA box score", url=provenance["source_url"]),
        dict(label="Game film", url="https://www.youtube.com/watch?v=LW87yF2KZ-U"),
    ]
    reports = []
    manifest = []
    csv_reports = []
    for person in roster:
        report = build_player_report(
            person,
            official["players"][person["player_id"]],
            reviewed,
            dribbles[person["player_id"]],
            descriptions,
        )
        filename = re.sub(
            r'[<>:"/\\|?*]',
            "_",
            f"{person['team']} {person['jersey']} - {person['name']} - Scouting report.docx",
        )
        changed = export_docx(
            parts, report, sources, args.output / filename, args.report_date
        )
        reports.append(report)
        manifest.append(
            dict(
                **person,
                filename=filename,
                sha256=sha256(args.output / filename),
                sentence_counts={
                    key: len(value) for key, value in report["sections"].items()
                },
                status=report["status"],
                changed_package_parts=changed,
            )
        )
        csv_reports.append(
            {
                **person,
                **{key: " ".join(value) for key, value in report["sections"].items()},
                "scope": report["scope"],
                "status": report["status"],
                "evidence_ids": "; ".join(report["evidence_ids"]),
            }
        )
    write_rows(args.output / "Player scouting reports - narrative.csv", csv_reports)
    (args.output / "Player scouting reports.json").write_text(
        json.dumps(
            dict(reports=reports, sources=sources), ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    result = dict(
        report_count=len(reports),
        sections=list(SECTIONS),
        sentence_range=[4, 6],
        reports=manifest,
        bundle_filename="All player Word reports.zip",
        source_scope="Reviewed five-minute film; official full-game stats; partial AI dribbles",
        qualitative_grades_complete=False,
        report_date=args.report_date,
        input_sha256={
            key: sha256(getattr(args, key))
            for key in [
                "template",
                "official",
                "roster",
                "reviewed",
                "shot_descriptions",
                "control",
                "provenance",
            ]
        },
    )
    (args.output / "word_reports_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with ZipFile(
        args.output / "All player Word reports.zip", "x", ZIP_DEFLATED
    ) as archive:
        for row in manifest:
            archive.write(args.output / row["filename"], row["filename"])
        archive.write(
            args.output / "word_reports_manifest.json", "word_reports_manifest.json"
        )
    print(
        json.dumps(
            dict(
                reports=len(reports),
                sentence_counts={
                    key: len(value) for key, value in reports[0]["sections"].items()
                },
                output=str(args.output),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
