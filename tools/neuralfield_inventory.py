"""Statically inspect one pinned NeuralField archive without executing its contents."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import quote
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"private/empirical/neuralfield-inspection.zip"
PIN = "2d7f2470748967d4add086d378814e048bcb30c7"
CONTENT_HASH = "3a5b23149481ae31e977333342d0fe7a71e76460817ca694faa7e84c5dfeee1d"
URL = "https://github.com/michaelerule/neuralfield/blob/"+PIN+"/"
MIGRATION = "gpu_webgl2_migration_unstable/"
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
ROW = re.compile(r"\[\s*'([^'\n]+)'\s*,\s*'([^'\n]+)'\s*\]\s*,?")
PRESETS = re.compile(r"^[ \t]*presets\s*=\s*\[[ \t]*\r?\n(.*?)^\s*\]", re.M | re.S)


def literals(source):
    """Allow numeric assignments and two waveform identifiers only."""
    data = {}
    for token in source.split(";"):
        if not token.strip():
            continue
        key, sep, raw = token.strip().partition("=")
        key, raw = key.strip(), raw.strip()
        if not sep or not re.fullmatch(r"[a-zA-Z]\w*", key) or key in data:
            raise ValueError("Invalid or repeated assignment")
        if key == "waveform" and raw in ('"sine"', '"square"'):
            data[key] = raw.strip('"')
        elif re.fullmatch(NUMBER, raw) and math.isfinite(float(raw)):
            data[key] = float(raw)
        else:
            raise ValueError("Unexpected nonliteral preset")
    return data


def parse_presets(text):
    """Parse the audited GPU array layout. Fail closed on changes."""
    block, = PRESETS.finditer(text)
    if ROW.sub("", block[1]).strip():
        raise ValueError("Unexpected entries in preset array")
    return [{"label": entry[1].strip(), "line": text.count("\n", 0, block.start(1)+entry.start())+1,
             "values": literals(entry[2])} for entry in ROW.finditer(block[1])]


def contents(archive):
    prefix = "neuralfield-"+PIN+"/"
    with zipfile.ZipFile(archive) as z:
        if z.comment != PIN.encode() or any(not p.startswith(prefix) for p in z.namelist()):
            raise ValueError("Wrong NeuralField commit")
        files = {f.filename[len(prefix):]: z.read(f) for f in z.infolist() if not f.is_dir()}
    digest = hashlib.sha256()
    for path, data in sorted(files.items()):
        digest.update(path.encode()+b"\0"+hashlib.sha256(data).digest())
    return files, digest.hexdigest()


def evidence(text):
    """Line numbers are leads. A declaration or label alone proves no runtime behavior."""
    findings = {}
    for tag, pattern in {
        "rights_reserved": r"all rights reserved",
        "spiral": r"spiral",
        "chaos": r"chaos|chaotic",
        "presets": r"^\s*presets\s*=\s*\[",
        "packed_rate": r"DecodeFloatXY\([Uu]\.",
        "float_target": r"format\s*:\s*gl\.RGBA(?:32|16)F",
        "repeat": r"(?:clip_mode\s*=|wrap\s*:)\s*gl\.REPEAT",
        "rate_mask": r"\*\s*m\.x\s*;",
        "exponential_step": r"exp\(-dt/Te\)",
        "cpu_float": r"new Float32Array",
        "stimulus": r"(?:const Stim\s*=|function Stim\()",
        "eigenvalues": r"eigenvalue",
    }.items():
        match = re.search(pattern, text, re.I | re.M)
        if match:
            findings[tag] = text.count("\n", 0, match.start())+1
    return findings


def inventory(archive=ARCHIVE):
    files, digest = contents(archive)
    if digest != CONTENT_HASH:
        raise ValueError("Archive content differs from audited tree")
    pages = []
    demos = {}
    cpu = {}
    for path, data in sorted(files.items()):
        if not path.endswith(".html") or path.endswith("/index.html") or path == "index.html":
            continue
        text = data.decode("utf-8", "replace")
        row = {"path": path, "url": URL+quote(path), "markers": evidence(text)}
        if path.startswith(MIGRATION):
            older = files.get("gpu/"+path[len(MIGRATION):])
            row["gpu_counterpart"] = ("absent" if older is None else
                                      "same HTML" if data == older else "changed HTML")
        pages.append(row)
        selected = re.search(r"^gpu/wilson_cowan/wilson_cowan_gpu_(v12c|v18)_", path)
        if path.startswith(MIGRATION):
            selected = re.search(r"/wilson_cowan_gpu_(v19|v20|v21)_", path)
        if selected:
            entries = parse_presets(text)
            demos[selected[1]] = {"url": row["url"], "preset_count": len(entries),
                                  "startup": entries[0]["label"], "presets": entries}
        if path.startswith("cpu/old/flicker_publish"):
            pattern = r"function (\w+)\(\)\s*\{\s*loadstring\('([^']+)'\)"
            cpu[path] = [{"control": m[1], "line": text.count("\n", 0, m.start())+1,
                          "values": literals(m[2])} for m in re.finditer(pattern, text)]
        if path in ("cpu/wilson_cowan/wilson_cowan_cpu_adapt.html",
                    "cpu/old/spiral_instability/spiral_instability_demo.html",
                    "cpu/old/synaptic_version/synaptic_field.html"):
            pattern = r"\[\s*'([^']{1,60})'\s*,\s*'(\w+)'\s*,\s*'([^']+)'\s*\]"
            cpu[path] = [{"control": m[1], "initialization": m[2],
                          "line": text.count("\n", 0, m.start())+1, "values": literals(m[3])}
                         for m in re.finditer(pattern, text)]

    for version in ("v20", "v21"):
        for i, (row, old) in enumerate(zip(demos[version]["presets"],
                                           demos["v18"]["presets"], strict=True)):
            if row.pop("values") != old["values"]:
                raise ValueError(f"{version} diverged from v18 at index {i}")
            row["same_values_as_v18_index"] = i

    older = [(p, files[MIGRATION+p[4:]] == data)
             for p, data in files.items() if p.startswith("gpu/")]
    return {"format": "neuralfield-inventory-v1", "reviewed": "2026-12-12",
            "model_family": "rule_flicker_ei", "source_key": "michaelerule-neuralfield",
            "implementation_status": "static software inventory",
            "public_claim_level": "source inspection only",
            "rights_status": "metadata and factual parameters only, check file notices",
            "calibration_claim_allowed": False, "external_code_executed": False,
            "commit": PIN, "content_sha256": digest, "file_count": len(files),
            "file_counts": dict(Counter(p.split("/")[0] for p in sorted(files))),
            "gpu_files_identical_in_migration": sum(ok for _, ok in older),
            "gpu_files_changed_in_migration": sorted(p for p, ok in older if not ok),
            "migration_additions": sorted(p for p in files if p.startswith(MIGRATION)
                                           and "gpu/"+p[len(MIGRATION):] not in files),
            "non_index_html_count": len(pages),
            "directories": dict(Counter(p["path"].rsplit("/", 1)[0] for p in pages)),
            "pages": pages, "demos": demos, "cpu_controls": cpu}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(inventory(args.archive), indent=2, allow_nan=False)
    if args.output:
        args.output.write_bytes((data+"\n").encode())
    else:
        print(data)
