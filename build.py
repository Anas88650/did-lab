"""
build.py — assemble web/index.html from its parts.

The published page must be a single self-contained file (the artifact host blocks
every external request), but keeping one 1500-line HTML file as the source of truth
is how engines and UI code drift apart. So the engine, the app and the styles live
in their own files and are inlined here. Never edit web/index.html by hand.

    python build.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")


def read(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


def main():
    html = read("index.template.html")
    styles = read("styles.css")
    engine = read("didlab.js")
    app = read("app.js")

    # the app falls back to require() under Node; in the browser the engine is a global
    app = app.replace('var D = (typeof DIDLAB !== "undefined") ? DIDLAB : require("./didlab.js");',
                      "var D = DIDLAB;")

    for token, payload, label in (("/*<<STYLES>>*/", styles, "styles.css"),
                                  ("/*<<ENGINE>>*/", engine, "didlab.js"),
                                  ("/*<<APP>>*/", app, "app.js")):
        if token not in html:
            sys.exit(f"build failed: {token} missing from index.template.html")
        html = html.replace(token, payload)

    out = os.path.join(WEB, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)

    # a self-contained page must not reference any external host
    bad = re.findall(r'(?:src|href)\s*=\s*["\'](https?:)?//[^"\']+', html)
    if bad:
        sys.exit(f"build failed: external references found: {bad[:3]}")

    print(f"built web/index.html  ({len(html)/1024:.0f} KB)")
    print(f"  styles.css {len(styles)/1024:.1f} KB · didlab.js {len(engine)/1024:.1f} KB · app.js {len(app)/1024:.1f} KB")


if __name__ == "__main__":
    main()
