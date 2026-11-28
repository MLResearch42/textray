"""Chart JavaScript and safe JSON embedding shared by the HTML report and result pages.

Reports inline the Vega / Vega-Lite / Vega-Embed JavaScript (from ``vl-convert-python``) so a
saved file renders with no internet access. Chart specs contain document text, so they are
escaped before going inside a ``<script>`` element.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import altair as alt


def script_safe_json(json_text: str) -> str:
    """Make JSON safe to place inside an HTML ``<script>`` element.

    A document containing ``</script>`` would otherwise end the script block early and
    turn the rest of its text into live HTML. ``<``, ``>`` and ``&`` only occur inside JSON
    strings, where the ``\\uXXXX`` escapes decode to the same characters.
    """
    return (
        json_text.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def _vl_convert_version() -> str:
    # vl-convert names Vega-Lite versions like "v6_4"; Altair reports "v6.4.1".
    return "_".join(alt.SCHEMA_VERSION.split(".")[:2])


@lru_cache(maxsize=1)
def inline_vega_bundle() -> str | None:
    """Vega + Vega-Lite + Vega-Embed as one script, or ``None`` if vl-convert is missing."""
    try:
        import vl_convert
    except ImportError:
        return None
    vlc: Any = vl_convert  # its type stubs wrongly mark the optional snippet as required
    try:
        bundle = vlc.javascript_bundle(None, vl_version=_vl_convert_version())
    except Exception:
        try:
            bundle = vlc.javascript_bundle(None)
        except Exception:
            return None
    return str(bundle).replace("</script", "<\\/script").replace("</SCRIPT", "<\\/SCRIPT")


def cdn_script_tags() -> str:
    """Script tags loading the Vega versions that match the installed Altair from jsDelivr."""
    versions = {
        "vega": alt.VEGA_VERSION,
        "vega-lite": alt.VEGALITE_VERSION,
        "vega-embed": alt.VEGAEMBED_VERSION,
    }
    return "\n".join(
        f'<script src="https://cdn.jsdelivr.net/npm/{name}@{version}"></script>'
        for name, version in versions.items()
    )


def vega_script_block(inline: bool = True) -> tuple[str, bool]:
    """HTML that defines ``window.vegaEmbed``, and whether it works offline.

    The inline bundle runs inside a function so it can appear more than once on a page
    (e.g. several notebook outputs) without redeclaring its top-level names.
    """
    bundle = inline_vega_bundle() if inline else None
    if bundle:
        return (
            "<script>if (!window.vegaEmbed) { (function () {\n" + bundle + "\n})(); }</script>",
            True,
        )
    return cdn_script_tags(), False


def vega_embed_call(element_id: str, spec_json: str) -> str:
    """JavaScript statement rendering ``spec_json`` into the element with ``element_id``.

    Works immediately when ``window.vegaEmbed`` is already defined (inline offline bundle),
    and polls briefly if scripts are still loading asynchronously from a CDN.
    """
    target = json.dumps("#" + element_id)
    safe_spec = script_safe_json(spec_json)
    return (
        "(function(){"
        f"var el={target},spec={safe_spec},tries=0;"
        "function run(){"
        "if(window.vegaEmbed){"
        "window.vegaEmbed(el,spec,{actions:true}).catch(function(err){"
        "var n=document.querySelector(el);"
        "if(n){n.innerHTML='<div style=\"color:#991B1B;background:#FEF2F2;padding:8px 12px;"
        "border-radius:6px;font-size:12px;\">Chart render error: '+String(err)+'</div>';}"
        "});"
        "}else if(tries++<100){setTimeout(run,50);}"
        "else{var n=document.querySelector(el);"
        "if(n){n.innerHTML='<div style=\"color:#92400E;background:#FFFBEB;padding:8px 12px;"
        'border-radius:6px;font-size:12px;">Vega-Embed failed to load. Check network access '
        "or install vl-convert-python for offline rendering.</div>';}}"
        "}run();})();"
    )


OFFLINE_HELP = (
    "Charts in this file load their JavaScript from the internet (cdn.jsdelivr.net) and "
    "will be blank offline. Install vl-convert-python and rebuild to embed it."
)

PRINT_CSS = """
@media print {
  @page { margin: 14mm; }
  body { background: #FFFFFF !important; color: #000000; }
  .no-print, .vega-actions { display: none !important; }
  .card, section, .chart-wrap, .chart-box, .alert { break-inside: avoid; box-shadow: none !important; }
  header.hero { background: #FFFFFF !important; color: #000000 !important; border: 1px solid #CBD5E1; }
  header.hero .hero-meta, header.hero .badge { color: #000000 !important; background: none !important; }
  a { color: inherit; text-decoration: none; }
  .chart-wrap, .table-scroll { overflow: visible !important; }
}
"""

# Expand collapsed data tables when printing / saving as PDF.
PRINT_JS = (
    "window.addEventListener('beforeprint', function () {"
    " document.querySelectorAll('details').forEach(function (d) { d.open = true; }); });"
)
