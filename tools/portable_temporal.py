"""Bundle the temporal comparison with aggregate reports for offline viewing."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FILES = ("temporal","temporal-controls","temporal-observations","temporal-fields","physiology","gain-transfer")


def bundle():
    html = (ROOT/"viewer/temporal.html").read_text(encoding="utf-8")
    script = (ROOT/"viewer/temporal.js").read_text(encoding="utf-8")
    data = [json.loads((ROOT/f"reports/{name}.json").read_bytes()) for name in FILES]
    if any(row["calibration_claim_allowed"] is not False for row in data):
        raise ValueError("Check claim level before export")
    if any(len(row["first_seed_e_at_start_u8"])!=1368 for row in data[3]["checks"]):
        raise ValueError("Missing sheet samples")
    if re.search(r"</script",script,re.I):
        raise ValueError("Cannot inline script safely")
    safe = json.dumps(data,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    html = html.replace('<a href="validation.html">All checks</a>',"")
    return html.replace('<script src="temporal.js"></script>',
                        '<script type="application/json" id="studyData">'+safe+'</script>\n'
                        '<script>'+script+'</script>')


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    args.out.write_text(bundle(),encoding="utf-8",newline="\n")
