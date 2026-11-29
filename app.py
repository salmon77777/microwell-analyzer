"""Presentation-only media/export hotfix for the locked WellScope analysis build.

Keep wellscope_robust_app.py, wellscope_core.py and the model byte-for-byte
unchanged. Only the entrypoint's presentation hooks are replaced. No assay
measurements, model hashes, thresholds, QC rules or decision logic are changed.
"""
import base64
import hashlib
import html
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.figure import Figure

import wellscope_robust_app as robust
from wellscope_core import AnalysisError

OUTPUT_BUILD = "media-hotfix-1"
OUTPUT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
# Bound the size of a single inline WebSocket message. Larger downloads retain
# the original native route and can be split into selected-image exports.
MAX_INLINE_BYTES = 24 * 1024 * 1024

_CSS = """
<style>
:root { color-scheme: light dark; }
body { margin: 0; font: 14px Arial,sans-serif; }
.asset { text-align: center; }
img.preview { display: block; width: 100%; height: auto; object-fit: contain;
    margin: 0 auto 6px; background: white; }
button { font: inherit; padding: 7px 12px; border-radius: 6px;
    border: 1px solid #888; background: transparent; color: inherit;
    cursor: pointer; }
button:hover { border-color: #2d8863; }
.caption { margin: 3px 0 7px; font-size: 13px; }
.status { margin-left: 8px; font-size: 12px; }
</style>
"""
# The payload is embedded in the current session's iframe. No HTTP media URL,
# remote storage, external JavaScript, or server-side temporary path is used.
_SCRIPT = """
<script>
function saveBytes(encoded, filename, mime) {
  try {
    const binary = atob(encoded);
    const parts = [];
    for (let offset = 0; offset < binary.length; offset += 1048576) {
      const end = Math.min(offset + 1048576, binary.length);
      const chunk = new Uint8Array(end - offset);
      for (let i = offset; i < end; i++) chunk[i - offset] = binary.charCodeAt(i);
      parts.push(chunk);
    }
    const url = URL.createObjectURL(new Blob(parts, {type: mime}));
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    document.getElementById("status").textContent = "Download requested";
  } catch (err) {
    document.getElementById("status").textContent = "Download error: " + err.message;
  }
}
const button = document.getElementById("save");
if (button) button.addEventListener("click", () => {
  const img = document.getElementById("preview");
  const encoded = img ? img.src.split(",", 2)[1] :
      document.getElementById("payload").textContent;
  saveBytes(encoded, button.dataset.filename, button.dataset.mime);
});
</script>
"""


def _base64(data):
    return base64.b64encode(data).decode("ascii")


def _button(label, filename, mime):
    # Untrusted names/labels must remain text or escaped HTML attributes.
    esc = html.escape
    return (
        '<button type="button" id="save" data-filename="'
        + esc(str(filename), quote=True)
        + '" data-mime="' + esc(str(mime), quote=True) + '">'
        + esc(str(label)) + '</button><span class="status" id="status" '
        'role="status" aria-live="polite"></span>'
    )


def download_bytes(label, data, file_name=None, mime=None, **kwargs):
    """Use a browser Blob download; retain native fallback for oversized files."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        data = bytes(data)
    else:
        return st.download_button(label, data, file_name=file_name, mime=mime, **kwargs)
    if len(data) > MAX_INLINE_BYTES:
        st.warning("파일이 커서 직접 저장 한도(24 MiB)를 넘었습니다. "
                   "기본 다운로드를 사용하거나 이미지별 Figure/CSV를 저장하세요.")
        return st.download_button(label, data, file_name=file_name, mime=mime, **kwargs)
    content = (
        _CSS + '<div style="padding:3px 0">'
        + _button(label, file_name or "wellscope_result", mime or "application/octet-stream")
        + '</div><script type="application/octet-stream" id="payload">'
        + _base64(data) + '</script>' + _SCRIPT
    )
    components.html(content, height=54, scrolling=False)
    # All existing robust UI download calls ignore the widget's return value.
    return False


def show_png(data, label, file_name, max_height=380):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        st.error(f"{label}: PNG 생성 실패")
        return
    content = (
        _CSS + '<div class="asset"><img class="preview" id="preview" alt="'
        + html.escape(label, quote=True) + '" style="max-height:'
        + str(int(max_height)) + 'px" src="data:image/png;base64,' + _base64(data)
        + '"><div class="caption">' + html.escape(label) + '</div>'
        + _button("PNG 저장", file_name, "image/png") + '</div>' + _SCRIPT
    )
    components.html(content, height=max_height + 82, scrolling=True)


def show_plot(fig, label="Signal distribution", file_name="signal_distribution.png"):
    show_png(robust.figure_bytes(fig), label, file_name, max_height=320)


class OutputStreamlit:
    """Delegate every non-media operation to the original Streamlit module."""
    def __getattr__(self, name):
        return getattr(st, name)

    def download_button(self, label, data, file_name=None, mime=None, **kwargs):
        return download_bytes(label, data, file_name, mime, **kwargs)

    def pyplot(self, fig=None, **kwargs):
        if fig is None:
            return st.pyplot(fig, **kwargs)
        show_plot(fig)


def native_scatter(record, zw):
    """Visualize actual valid per-well native signals, without changing scoring."""
    scored = robust.score_image(record, zw)
    table, s = scored["wells"], scored["summary"]
    valid = table.loc[table.valid].copy()
    values = valid["corrected_signal_native"].to_numpy(float)
    index = np.arange(1, len(values) + 1)
    finite = np.isfinite(values)
    high = (valid["classification"].to_numpy() == "High signal") & finite
    low = finite & ~high
    fig = Figure(figsize=(6.4, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.scatter(index[low], values[low], s=5, c="#929b96", alpha=.65,
               linewidths=0, label="Other valid wells")
    if high.any():
        ax.scatter(index[high], values[high], s=9, c="#288653", alpha=.85,
                   linewidths=0, label="High-Z wells")
    cutoff = s.get("effective_threshold_native")
    if cutoff is not None and np.isfinite(cutoff):
        ax.axhline(float(cutoff), color="#377db1", linestyle="--", linewidth=1,
                   label=f"Image-specific cutoff = {cutoff:.3f}")
    ax.set_xlabel("Measurable well index (stored order)")
    ax.set_ylabel("Background-corrected signal (a.u.)")
    ax.spines[["top", "right"]].set_visible(False)
    if not finite.any():
        ax.text(.5, .5, "No finite valid signals", transform=ax.transAxes,
                ha="center", va="center")
    ax.legend(frameon=False, fontsize=8)
    return fig


def extended_report(record, data, zw, decision=None, reviewed=False):
    # Preserve the original report and its original, honest decision/evidence text.
    report = robust.report_html(record, data, zw, decision, reviewed).decode("utf-8")
    scatter = robust.figure_bytes(native_scatter(record, zw))
    native_hist = robust.figure_bytes(robust.signal_figure(record, zw, False))
    extra = (
        '<h3>Per-well background-corrected fluorescence</h3>'
        '<img alt="Per-well corrected signal" src="data:image/png;base64,'
        + _base64(scatter) + '">'
        '<p>The native cutoff is image-specific (median + Zw × robust scale). '
        'Valid well order is the stored measurement order, not independent replicates.</p>'
        '<h3>Background-corrected fluorescence distribution</h3>'
        '<img alt="Corrected native signal histogram" src="data:image/png;base64,'
        + _base64(native_hist) + '">'
        '<p>Presentation build: ' + OUTPUT_BUILD + ' | SHA256: ' + OUTPUT_SHA256 + '</p>'
    )
    marker = "<details><summary>Analysis record</summary>"
    if marker not in report:
        raise AnalysisError("보고서 형식이 변경되었습니다. 출력 호환성을 확인하세요.")
    return report.replace(marker, extra + marker, 1).encode("utf-8")


def figure_export(record, data, zw, decision=None, reviewed=False):
    """Private single-image figure package, generated only on explicit request."""
    scored = robust.score_image(record, zw)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for label, arr in robust.display_images(data, record, zw).items():
            z.writestr(label + ".png", robust.png_bytes(arr))
        z.writestr("per_well_corrected_signal.png", robust.figure_bytes(native_scatter(record, zw)))
        z.writestr("robust_Z_histogram.png", robust.figure_bytes(robust.signal_figure(record, zw, True)))
        z.writestr("corrected_signal_histogram.png", robust.figure_bytes(robust.signal_figure(record, zw, False)))
        z.writestr("wells.csv", robust.csv_bytes(scored["wells"]))
        z.writestr("analysis_record.json", robust.json_bytes({
            "image_summary": scored["summary"], "specimen_decision": decision,
            "operator_reviewed": reviewed, "output_build": OUTPUT_BUILD,
            "output_sha256": OUTPUT_SHA256,
        }))
        z.writestr("report.html", extended_report(record, data, zw, decision, reviewed))
        z.writestr("READ_ME.txt",
                   "PRIVATE RESEARCH DATA. Do not upload this package to a public repository.\n"
                   "PNG image previews are display-sized (longest side <= 1100 px); "
                   "measurements use original pixels. Histograms use automatic bins per image; "
                   "use wells.csv with common bins/axes for quantitative comparison.\n"
                   + robust.EVIDENCE_NOTE + "\n")
    return out.getvalue()


def render_record(records, images, zw, decision=None, reviewed=False):
    # Use the locked engine's exact analysis objects and scoring function.
    name = st.selectbox("확인할 이미지", list(records), key="r121_preview_image")
    record = records[name]
    scored = robust.score_image(record, zw)
    s = scored["summary"]
    a, b, c, d = st.columns(4)
    a.metric("측정 가능 well", f"{s['N']:,}")
    b.metric("고신호 well KZ", robust.fmt(s["K_Z"], 0))
    c.metric("이미지 점수 qZ (%)", robust.fmt(s["qZ_pct"]))
    d.metric("QC 의심 well · 유지됨", str(s["artifact_suspect_wells"]))
    if s["status"] != "ready":
        st.error("판정 보류: " + s["hold_reasons"])
    g = s["geometry"]
    st.caption(f"{g['columns']} × {g['rows']} | "
               f"pitch {g['pitch_x_px']:.3f}/{g['pitch_y_px']:.3f} px | "
               f"{g['geometry_source']} | "
               f"M={robust.fmt(s['median_corrected_signal'])}, MAD={robust.fmt(s['MAD'])}")
    st.caption(f"Output UI: {OUTPUT_BUILD} | Analysis/model unchanged")
    prefix = robust.safe_name(name)
    tabs = st.tabs(["격자·분류", "신호 분포", "well 데이터", "기록·보고서"])
    with tabs[0]:
        rendered = robust.display_images(images[name], record, zw)
        cols = st.columns(2)
        for i, (label, arr) in enumerate(rendered.items()):
            with cols[i % 2]:
                show_png(robust.png_bytes(arr), label, prefix + "_" + label + ".png")
        st.caption("QC_suspects의 자주색 표시는 의심 위치이며 기포 확정이 아닙니다. "
                   "그 위치는 자동으로 분모에서 제외하지 않았습니다. "
                   "PNG는 표시용 크기이며 측정은 원본 픽셀에서 수행됩니다.")
    with tabs[1]:
        show_plot(native_scatter(record, zw), "Per-well corrected signal",
                  prefix + "_per_well_corrected_signal.png")
        left, right = st.columns(2)
        with left:
            show_plot(robust.signal_figure(record, zw, True), "Robust Z distribution",
                      prefix + "_robust_Z_histogram.png")
        with right:
            show_plot(robust.signal_figure(record, zw, False), "Corrected signal distribution",
                      prefix + "_corrected_signal_histogram.png")
        st.caption("히스토그램은 해당 이미지의 분포입니다. "
                   "조건 비교용 최종 Figure에서는 동일 bin/축을 사용하세요.")
    with tabs[2]:
        st.dataframe(scored["wells"], hide_index=True)
        download_bytes("well CSV 저장", robust.csv_bytes(scored["wells"]),
                       file_name=prefix + "_wells.csv", mime="text/csv",
                       key="r121_one_well_csv")
    with tabs[3]:
        st.json(robust.clean_json(s))
        signature = robust.object_hash({"s": s, "d": decision, "review": reviewed,
                                        "output": OUTPUT_SHA256})
        if st.button("HTML 보고서 생성", key="r121_make_html"):
            report = extended_report(record, images[name], zw, decision, reviewed)
            st.session_state["r121_report"] = (signature, report)
        saved = st.session_state.get("r121_report")
        if saved and saved[0] == signature:
            download_bytes("HTML 보고서 저장", saved[1], file_name=prefix + "_report.html",
                           mime="text/html", key="r121_html_download")
            components.html(saved[1].decode("utf-8"), height=900, scrolling=True)
        if st.button("Figure용 이미지·그래프 ZIP 준비", key="media_fix_figure_prepare"):
            st.session_state["media_fix_figure_zip"] = (
                signature, figure_export(record, images[name], zw, decision, reviewed))
        bundle = st.session_state.get("media_fix_figure_zip")
        if bundle and bundle[0] == signature:
            download_bytes("Figure용 ZIP 저장", bundle[1],
                           file_name=prefix + "_FIGURE_PRIVATE.zip", mime="application/zip",
                           key="media_fix_figure_download")
        st.caption("Figure ZIP은 선택한 이미지 한 장의 실제 PNG, 그래프, well CSV 및 HTML을 포함합니다.")


def main():
    # Explicit UI extension point: do not monkey-patch the shared Streamlit
    # package, model hash constants, or any analysis/decision functions.
    robust.st = OutputStreamlit()
    robust.render_record = render_record
    try:
        robust.main()
    except AnalysisError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
