"""Bundle the public static laboratory as a single offline HTML file."""
import argparse
import base64
import json
from pathlib import Path
import re

VIEWER=Path(__file__).resolve().parents[1]/"viewer"


def bundle():
    html=(VIEWER/"field.html").read_text(encoding="utf-8")
    css=(VIEWER/"field.css").read_text(encoding="utf-8")
    payload=(VIEWER/"laboratory.json").read_bytes()
    if json.loads(payload)["format"]!="field-laboratory-v1":
        raise ValueError("Unexpected report format")
    data_url="data:application/json;base64,"+base64.b64encode(payload).decode("ascii")
    html=html.replace('<link rel="stylesheet" href="field.css">',"<style>"+css+"</style>")
    html=html.replace('href="experiments.html">← V1 form constants','href="#field">V1 form constants')
    html=html.replace('href="laboratory.json" download','id="reportFile" download="laboratory.json"')
    for name in ("coupled-core.js","field-renderer.js","field.js"):
        js=(VIEWER/name).read_text(encoding="utf-8")
        if name=="field.js":
            js=js.replace('fetch("laboratory.json")','fetch(document.getElementById("reportFile").href)')
            js=js.replace('if(location.pathname.includes("/assets/"))','if(false)')
            js='document.getElementById("reportFile").href="'+data_url+'";\n'+js
        if re.search(r"</script",js,re.I):
            raise ValueError("Cannot inline script safely")
        html=html.replace(f'<script src="{name}"></script>',"<script>"+js+"</script>")
    if '<script src=' in html or 'href="field.css"' in html or 'fetch("laboratory.json")' in html:
        raise ValueError("Unbundled dependency")
    return html


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    args.out.write_text(bundle(),encoding="utf-8",newline="\n")
