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

OUTPUT_BUILD = "publication-ui-2"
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


# Language is a presentation preference only. Preserve original widget values,
# data column keys, model identity, classification and review state.
_EN = {
    "코드·계산 점검": "Code and calculation checks",
    "계산 self-check 실행": "Run calculation self-check",
    "계산 self-check 통과. 영상/실험 검증을 뜻하지 않습니다.": "Calculation self-check passed. This is not image or experimental validation.",
    "Self-check 실패. 분석을 진행하지 마세요.": "Self-check failed. Do not proceed with analysis.",
    "현재 코드 ZIP 준비": "Prepare source-code ZIP",
    "수정본 코드 ZIP 저장": "Download source-code ZIP",
    "작업": "Mode",
    "시료 분석": "Sample analysis",
    "개발 모델 / 내부 검증": "Model development / internal validation",
    "모델": "Model",
    "세션/기본 모델": "Session / default model",
    "JSON 업로드": "Upload model JSON",
    "모델 없이 신호 확인": "Inspect signals without a model",
    "이 버전에서 만든 모델을 선택하세요.": "Select a model created with this version.",
    "아직 robust 모델이 없습니다. 개발 분석에서 새로 만드세요.": "No robust model is available. Load a model or create one in development mode.",
    "측정·QC 설정은 불러온 모델로 고정됩니다.": "Measurement and QC settings are locked to the loaded model.",
    "측정 조건 · 개발용 설정": "Measurement settings (development)",
    "촬영·반응 protocol ID": "Acquisition / reaction protocol ID",
    "측정 채널": "Measurement channel",
    "격자 연결 실패 시 보수적 fallback 시도": "Attempt conservative fallback if grid fitting fails",
    "반지름 비율은 0.22 / 0.34 / 0.46 pitch입니다. QC 의심 표시는 자동 제외가 아닙니다. 평균 중심 pixel 포화율 >20%는 이 검토본의 판정 보류 기준이며, 실험적으로 검증된 허용치가 아닙니다.": "Radius ratios are 0.22 / 0.34 / 0.46 of pitch. QC suspects are not automatically excluded. Mean central pixel clipping >20% triggers a hold in this research build; it is not an experimentally validated limit.",
    "qZ는 상대 고신호 well의 비율이며 GMO 함량이 아닙니다. 이상 영역은 기본적으로 표시만 하며, 판정 결과에 맞춰 삭제하지 않습니다.": "qZ is the fraction of high-Z wells, not GMO content. Suspect regions are flagged, not removed to fit a desired classification.",
    "원본 PNG/JPEG/단일 TIFF 또는 이미지 ZIP": "Upload original PNG, JPEG, single-page TIFF or image ZIP",
    "원본 이미지를 선택하세요. 기존 v1.1/v1.2 absolute 모델은 사용하지 않습니다.": "Select original images. Legacy v1.1/v1.2 absolute-threshold models are not supported.",
    "제외 기록 CSV · 선택 사항": "Exclusion record CSV (optional)",
    "열: image_id,well_id,reason. 독립적인 QC 근거와 사전에 정한 규칙이 있을 때만 사용하세요. 이미지 ID는 ZIP 경로를 포함한 현재 목록과 같아야 합니다.": "Columns: image_id, well_id, reason. Use only with independent QC evidence and predefined rules. Image IDs must match the current list, including ZIP paths.",
    "제외 기록": "Exclusion record",
    "이미지 분석 실행": "Analyze image",
    "입력 또는 설정이 변경되었습니다. 이미지 분석을 실행하세요.": "Inputs or settings changed. Run image analysis.",
    "일부 이미지 분석이 실패했습니다. 실패 자료를 삭제한 것으로 취급하지 않습니다.": "Some image analyses failed. Failed data are retained in the record.",
    "분석 완료 이미지가 없습니다.": "No images were analyzed successfully.",
    "모든 격자와 QC 표시를 검토했고, 촬영·반응·DNA 투입/희석 조건의 비교 가능성을 확인했습니다.": "I reviewed all grids and QC flags and confirmed comparable acquisition, reaction and DNA input/dilution conditions.",
    "여러 장을 선택했다면 같은 독립 specimen의 계획된 시야들이어야 합니다. 다른 농도/반복 시료들을 한 번에 합쳐 판정하지 마세요.": "Multiple images must be planned views of the same specimen. Do not pool different concentrations or independent replicates for a specimen decision.",
    "개발에 사용한 이미지가 포함됩니다. 독립 검증이 아닙니다.": "Includes model-development images. Not independent validation.",
    "점수가 개발 관찰 범위 밖입니다. 모델의 일반화 근거를 확인하세요.": "Score is outside the development range. Check the evidence for generalization.",
    "최종 시료 판정은 QC 검토 완료 및 모든 입력 이미지 분석 후 적용됩니다.": "Final screening requires QC review and successful analysis of all input images.",
    "정규화 신호까지만 표시합니다. Zw/Ts가 없으므로 GMO 분류를 하지 않습니다.": "Normalized signals only. No GMO screening without Zw and Ts.",
    "표준 라벨과 독립 반복 단위": "Reference labels and independent replicate units",
    "실제 혼합비 (%)": "Assigned mixture (%)",
    "독립 specimen ID": "Independent specimen ID",
    "같이 제외할 CV group": "Held-out CV group",
    "예: 0_R1의 여러 시야는 같은 specimen_id. 같은 실험 run에 속해 함께 제외해야 하는 자료는 같은 cv_group. 파일명의 숫자로 독립 반복을 자동 추정하지 않습니다.": "Use one specimen_id for multiple views of the same specimen (e.g. 0_R1). Use one cv_group for observations held out together. Independent replicates are not inferred from filenames.",
    "0% 대조군 Z 백분위 (%)": "0% control Z percentile (%)",
    "Specimen당 계획 이미지 수": "Planned images per specimen",
    "연구 혼합비 경계 (%)": "Study mixture boundary (%)",
    "실제 혼합비, 독립 시료 단위, CV group 및 계획 이미지 수를 확인했습니다.": "I verified assigned mixtures, independent specimens, CV groups and planned image counts.",
    "개발 모델 생성": "Fit development model",
    "CV group 하나씩 제외하여 내부 검증": "Leave-one-group-out internal validation",
    "Robust 모델 JSON 저장": "Download robust model JSON",
    "이 세션에서 모델 사용": "Use model in this session",
    "왼쪽에서 시료 분석 → 세션/기본 모델을 선택하세요.": "Select Sample analysis → Session / default model in the sidebar.",
    "MODEL NOT SEPARABLE: 기준 전후가 겹쳐 모델을 저장하지 않습니다.": "MODEL NOT SEPARABLE: groups overlap. No locked model was saved.",
    "개발 모델의 분리는 독립 검증 정확도가 아닙니다.": "Development-set separation is not independent validation accuracy.",
    "내부 교차검증 결과": "Internal cross-validation results",
    "내부 검증 CSV 저장": "Download internal validation CSV",
    "실패 fold와 판정 보류도 표에 남깁니다. 이 자료를 보며 방법을 고른 이력이 있으므로, 이 결과는 탐색 후 내부 검증이며 외부 독립 검증은 아닙니다.": "Failed folds and indeterminate decisions remain in the table. This is internal validation after method exploration, not independent external validation.",
    "이미지별 측정 결과": "Image analysis results",
    "확인할 이미지": "Select image",
    "측정 가능 well": "Measurable wells",
    "고신호 well KZ": "High-Z wells (KZ)",
    "이미지 점수 qZ (%)": "Image score qZ (%)",
    "QC 의심 well · 유지됨": "QC suspect wells (retained)",
    "격자·분류": "Grid and classification",
    "신호 분포": "Signal distribution",
    "well 데이터": "Well data",
    "기록·보고서": "Reports and export",
    "QC_suspects의 자주색 표시는 의심 위치이며 기포 확정이 아닙니다. 그 위치는 자동으로 분모에서 제외하지 않았습니다. PNG는 표시용 크기이며 측정은 원본 픽셀에서 수행됩니다.": "Magenta QC flags are suspect locations, not confirmed bubbles. They were not automatically excluded. Preview PNGs are display-sized; measurements use original pixels.",
    "히스토그램은 해당 이미지의 분포입니다. 조건 비교용 최종 Figure에서는 동일 bin/축을 사용하세요.": "Histograms describe this image. Use common bins and axes for quantitative comparisons.",
    "well CSV 저장": "Download well CSV",
    "HTML 보고서 생성": "Generate full HTML report",
    "HTML 보고서 저장": "Download full HTML report",
    "Figure용 이미지·그래프 ZIP 준비": "Prepare Figure image/data ZIP",
    "Figure용 ZIP 저장": "Download Figure ZIP",
    "Figure ZIP은 선택한 이미지 한 장의 실제 PNG, 그래프, well CSV 및 HTML을 포함합니다.": "Figure ZIP includes actual images, plots, well CSV and HTML for the selected image.",
    "논문용 영문 보고서 생성": "Generate English publication report",
    "논문용 영문 보고서 저장": "Download English publication report",
    "논문용 영문 보고서는 실제 분석 결과를 정리한 출력물입니다. 최종 판정은 QC 검토 완료 후에만 표시됩니다.": "The English publication report uses actual analysis results. Final classification is shown only after successful QC review and model application.",
    "전체 분석 결과 ZIP 준비": "Prepare full analysis ZIP",
    "분석 결과 ZIP 저장": "Download analysis ZIP",
    "PNG 저장": "Download PNG",
    "파일이 커서 직접 저장 한도(24 MiB)를 넘었습니다. 기본 다운로드를 사용하거나 이미지별 Figure/CSV를 저장하세요.": "File exceeds the 24 MiB direct-download limit. Use the native download or export per-image Figure/CSV files.",
    "측정/QC 설정이 저장 모델과 다릅니다.": "Measurement/QC settings differ from the saved model.",
    "영상 bit depth 또는 채널 형식이 다릅니다.": "Image bit depth or channel format differs from the model.",
    "영상 크기가 모델의 촬영 조건과 다릅니다.": "Image dimensions differ from the model acquisition conditions.",
    "영상의 native pitch가 모델 범위 밖입니다.": "Native image pitch is outside the model range.",
    "동일 이미지 중복입니다.": "Duplicate image.",
    "이 추가 모듈은 올려주신 wellscope_core.py v1.2.0을 기준으로 작성됐습니다.": "This module requires wellscope_core.py v1.2.0.",
}
def is_english():
    return st.session_state.get("wellscope_ui_language", "English") == "English"

def tr(value):
    if not isinstance(value, str) or not is_english():
        return value
    if value in _EN:
        return _EN[value]
    for ko, en in (
        ("미검증 검토본", "Research prototype (not externally validated)"),
        ("specimen당 이미지 수=", "images per specimen="),
        ("— GMO 불검출 인증이 아닙니다.", "— not certification of GMO absence."),
        ("시료 판정 보류: ", "Specimen decision on hold: "),
        ("QC 판정 보류: ", "QC hold: "),
        ("판정 보류: ", "Decision on hold: "),
        ("개발 모델 잠금 가능: ", "Development model can be locked: "),
        ("PNG 생성 실패", "PNG generation failed"),
        ("분석 실패 이미지가 포함됩니다: ", "Includes failed image: "),
        ("서로 다른 독립 시료를 한 specimen으로 합치지 마세요.", "Do not pool independent specimens."),
    ):
        value = value.replace(ko, en)
    # Preserve original diagnostics that are not in the UI translation catalog.
    for ko, en in _EN.items():
        if ko.startswith(("측정/QC", "영상 ", "영상의", "동일 이미지")):
            value = value.replace(ko, en)
    return value

def compact_view():
    return bool(st.session_state.get("wellscope_compact_ui", True))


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
    label = tr(label)
    if isinstance(data, str):
        data = data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        data = bytes(data)
    else:
        return st.download_button(label, data, file_name=file_name, mime=mime, **kwargs)
    if len(data) > MAX_INLINE_BYTES:
        st.warning(tr("파일이 커서 직접 저장 한도(24 MiB)를 넘었습니다. "
                   "기본 다운로드를 사용하거나 이미지별 Figure/CSV를 저장하세요."))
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
        st.error(tr(f"{label}: PNG 생성 실패"))
        return
    content = (
        _CSS + '<div class="asset"><img class="preview" id="preview" alt="'
        + html.escape(label, quote=True) + '" style="max-height:'
        + str(int(max_height)) + 'px" src="data:image/png;base64,' + _base64(data)
        + '"><div class="caption">' + html.escape(label) + '</div>'
        + _button(tr("PNG 저장"), file_name, "image/png") + '</div>' + _SCRIPT
    )
    components.html(content, height=max_height + 82, scrolling=True)


def show_plot(fig, label="Signal distribution", file_name="signal_distribution.png"):
    show_png(robust.figure_bytes(fig), label, file_name, max_height=320)


class OutputStreamlit:
    """Localize presentation while delegating all engine and widget state."""
    def __init__(self, target=None):
        self._target = st if target is None else target

    def __enter__(self):
        self._target.__enter__()
        return self

    def __exit__(self, *args):
        return self._target.__exit__(*args)

    def set_page_config(self, *args, **kwargs):
        self._target.set_page_config(*args, **kwargs)
        st.sidebar.radio("Language / 언어", ["English", "한국어"],
                         key="wellscope_ui_language", horizontal=True)
        st.sidebar.checkbox("Compact view / 간결한 화면", value=True,
                            key="wellscope_compact_ui")
        st.sidebar.caption("Output: " + OUTPUT_BUILD)

    def __getattr__(self, name):
        attr = getattr(self._target, name)
        if name in ("sidebar", "column_config"):
            return OutputStreamlit(attr)
        if name == "columns":
            return lambda *args, **kwargs: [OutputStreamlit(c) for c in attr(*args, **kwargs)]
        if name == "tabs":
            return lambda labels, *args, **kwargs: [OutputStreamlit(c) for c in attr([tr(v) for v in labels], *args, **kwargs)]
        if name == "expander":
            return lambda label, *args, **kwargs: OutputStreamlit(attr(tr(label), *args, **kwargs))
        if name == "radio":
            def radio(label, options, *args, **kwargs):
                # Keep original option values for the locked engine's branches.
                if kwargs.get("key") in ("r121_workflow", "r121_model_choice"):
                    kwargs.setdefault("format_func", tr)
                return attr(tr(label), options, *args, **kwargs)
            return radio
        if name == "info":
            return self.info
        if name in ("button", "checkbox", "file_uploader", "selectbox",
                    "text_input", "number_input", "metric", "caption", "title",
                    "subheader", "warning", "error", "success", "NumberColumn",
                    "TextColumn"):
            return lambda label, *args, **kwargs: attr(tr(label), *args, **kwargs)
        if name == "write":
            return lambda *args, **kwargs: attr(*(tr(v) for v in args), **kwargs)
        return attr

    def info(self, body, *args, **kwargs):
        if compact_view():
            if body == "qZ는 상대 고신호 well의 비율이며 GMO 함량이 아닙니다. 이상 영역은 기본적으로 표시만 하며, 판정 결과에 맞춰 삭제하지 않습니다.":
                self._target.caption("Research screening · qZ is not GMO content." if is_english()
                                     else "연구용 선별 · qZ는 GMO 함량이 아닙니다.")
                with self._target.expander("Analysis notes" if is_english() else "분석 안내", expanded=False):
                    st.write(tr(body))
                return
            if body == "측정·QC 설정은 불러온 모델로 고정됩니다.":
                return self._target.caption(tr(body))
            if isinstance(body, str) and body.startswith("Predicted <"):
                return self._target.write(tr(body))
        # Missing models, stale inputs and decision holds remain visible.
        return self._target.info(tr(body), *args, **kwargs)

    def download_button(self, label, data, file_name=None, mime=None, **kwargs):
        return download_bytes(label, data, file_name, mime, **kwargs)

    def pyplot(self, fig=None, **kwargs):
        if fig is None:
            return self._target.pyplot(fig, **kwargs)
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


def publication_report(record, data, zw, decision=None, reviewed=False):
    """English compact Figure-oriented report; no synthetic or inferred results."""
    scored = robust.score_image(record, zw)
    s = scored["summary"]
    esc = html.escape
    def val(value, digits=4):
        return robust.fmt(value, digits)
    def uri(blob):
        return "data:image/png;base64," + _base64(blob)
    labels = {"raw": "Original image", "grid": "Grid localization",
              "calls": "Signal calls", "QC_suspects": "QC suspects"}
    images = "".join(
        '<figure><figcaption>' + labels[key] + '</figcaption><img alt="'
        + labels[key] + '" src="' + uri(robust.png_bytes(arr)) + '"></figure>'
        for key, arr in robust.display_images(data, record, zw).items()
    )
    if decision is None:
        decision_label = "Screening not applied (model, review or compatibility pending)"
        decision_detail = "QC review: " + ("completed" if reviewed else "pending")
        evidence = "Research prototype; no final specimen decision in this report."
    else:
        boundary = float(decision["study_boundary_pct"])
        decision_label = (f"Predicted ≥{boundary:g}% study class" if decision["predicted_positive"]
                          else f"Predicted <{boundary:g}% study class")
        decision_detail = (
            f"Specimen qZ = {val(decision['qZ_pct'])}% · "
            f"Ts = {val(decision['sample_cutoff'])}% · "
            f"Views = {decision['image_count']} · QC review: completed"
        )
        evidence = ("Development-image reanalysis — not independent validation."
                    if decision["training_image_match"]
                    else "New specimen — performance not established by this output.")
        if decision["outside_training_score_range"]:
            evidence += " Score outside the development range."
    metrics = "".join(
        '<div class="metric"><span>' + esc(k) + '</span><strong>'
        + esc(v) + '</strong></div>'
        for k, v in (("Measurable wells (N)", f"{s['N']:,}"),
                     ("High-Z wells (KZ)", val(s["K_Z"], 0)),
                     ("Image qZ (%)", val(s["qZ_pct"])),
                     ("QC suspects (retained)", str(s["artifact_suspect_wells"])))
    )
    scatter = uri(robust.figure_bytes(native_scatter(record, zw)))
    zhist = uri(robust.figure_bytes(robust.signal_figure(record, zw, True)))
    details = {"image_summary": s, "specimen_decision": decision,
               "operator_reviewed": reviewed, "output_build": OUTPUT_BUILD,
               "output_sha256": OUTPUT_SHA256}
    css = """
<style>
*{box-sizing:border-box}body{font:15px Arial,sans-serif;color:#202624;background:white;
max-width:1200px;margin:20px auto;padding:20px}
h1{font-size:27px;margin:0 0 4px}h2{font-size:16px;margin:12px 0}
.meta,.note{font-size:12px;color:#46514b;line-height:1.5}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:14px 0}
.metric{border-top:1px solid #829187;padding:8px 4px;text-align:center}
.metric span{display:block;font-size:12px}.metric strong{display:block;font-size:24px;margin-top:6px}
.images,.plots{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.plots{grid-template-columns:repeat(2,1fr);margin-top:16px}
figure{margin:0;text-align:center}figcaption{font-size:14px;font-weight:600;margin-bottom:6px}
img{display:block;width:100%;height:auto}
.decision{border-top:1px solid #829187;border-bottom:1px solid #829187;padding:12px 0;margin-top:12px}
.decision strong{font-size:20px}.decision p{margin:5px 0;font-size:13px}
details{margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}
@media(max-width:700px){.metrics,.images{grid-template-columns:repeat(2,1fr)}.plots{grid-template-columns:1fr}}
@media print{body{margin:0;padding:8px}.images,.metrics,.plots,.decision{break-inside:avoid}}
</style>"""
    model_id = decision["model_id"] if decision else "No final specimen decision"
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>WellScope LAMP | Publication report</title>' + css
        + '<h1>WellScope LAMP</h1><div class="meta">Publication report · Analysis '
        + esc(robust.VERSION) + ' · Output ' + esc(OUTPUT_BUILD)
        + ' · Research prototype</div><h2>' + esc(str(s["image_id"])) + '</h2>'
        + '<div class="metrics">' + metrics + '</div>'
        + '<div class="meta">Image status: ' + esc(str(s["status"]))
        + ' · Zw = ' + esc(val(zw)) + ' · Image-specific signal cutoff = '
        + esc(val(s.get("effective_threshold_native"))) + ' a.u. · Excluded wells = '
        + esc(str(s["excluded_wells"])) + '</div>'
        + ('<p class="note">Hold: ' + esc(str(s["hold_reasons"])) + '</p>' if s["status"] != "ready" else "")
        + '<div class="images">' + images + '</div>'
        + '<div class="plots"><figure><figcaption>Per-well corrected signal</figcaption>'
        + '<img alt="Per-well corrected signal" src="' + scatter + '"></figure>'
        + '<figure><figcaption>Robust Z distribution</figcaption>'
        + '<img alt="Robust Z distribution" src="' + zhist + '"></figure></div>'
        + '<div class="decision"><strong>' + esc(decision_label) + '</strong>'
        + '<p>' + esc(decision_detail) + '</p><p>' + esc(evidence) + '</p></div>'
        + '<p class="note">Cyan: grid; yellow: high-Z wells; red: below Zw; grey: excluded; '
        'magenta: QC suspects (retained, not confirmed bubbles). qZ is a high-Z well fraction, '
        'not measured GMO content. A below-threshold result does not certify GMO absence. '
        'Measurements use original pixels. Histograms use image-specific bins; '
        'use wells.csv with common axes and bins for quantitative comparison.</p>'
        + '<p class="meta">Model: ' + esc(str(model_id)) + ' · Output SHA256: '
        + esc(OUTPUT_SHA256) + '</p><details><summary>Analysis record and QC provenance</summary><pre>'
        + esc(robust.json_bytes(details).decode("utf-8")) + '</pre></details></html>'
    ).encode("utf-8")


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
        z.writestr("publication_report_EN.html", publication_report(record, data, zw, decision, reviewed))
        z.writestr("READ_ME.txt",
                   "PRIVATE RESEARCH DATA. Do not upload this package to a public repository.\n"
                   "PNG image previews are display-sized (longest side <= 1100 px); "
                   "measurements use original pixels. Histograms use automatic bins per image; "
                   "use wells.csv with common bins/axes for quantitative comparison.\n"
                   + robust.EVIDENCE_NOTE + "\n")
    return out.getvalue()


def render_record(records, images, zw, decision=None, reviewed=False):
    ui = OutputStreamlit()
    # Use the locked engine's exact analysis objects and scoring function.
    name = ui.selectbox("확인할 이미지", list(records), key="r121_preview_image")
    record = records[name]
    scored = robust.score_image(record, zw)
    s = scored["summary"]
    a, b, c, d = ui.columns(4)
    a.metric("측정 가능 well", f"{s['N']:,}")
    b.metric("고신호 well KZ", robust.fmt(s["K_Z"], 0))
    c.metric("이미지 점수 qZ (%)", robust.fmt(s["qZ_pct"]))
    d.metric("QC 의심 well · 유지됨", str(s["artifact_suspect_wells"]))
    if s["status"] != "ready":
        ui.error("판정 보류: " + s["hold_reasons"])
    g = s["geometry"]
    ui.caption(f"{g['columns']} × {g['rows']} | "
               f"pitch {g['pitch_x_px']:.3f}/{g['pitch_y_px']:.3f} px | "
               f"{g['geometry_source']} | "
               f"M={robust.fmt(s['median_corrected_signal'])}, MAD={robust.fmt(s['MAD'])}")
    ui.caption(f"Output UI: {OUTPUT_BUILD} | Analysis/model unchanged")
    prefix = robust.safe_name(name)
    tabs = ui.tabs(["격자·분류", "신호 분포", "well 데이터", "기록·보고서"])
    with tabs[0]:
        rendered = robust.display_images(images[name], record, zw)
        cols = ui.columns(2)
        for i, (label, arr) in enumerate(rendered.items()):
            with cols[i % 2]:
                show_png(robust.png_bytes(arr), label, prefix + "_" + label + ".png")
        ui.caption("QC_suspects의 자주색 표시는 의심 위치이며 기포 확정이 아닙니다. "
                   "그 위치는 자동으로 분모에서 제외하지 않았습니다. "
                   "PNG는 표시용 크기이며 측정은 원본 픽셀에서 수행됩니다.")
    with tabs[1]:
        show_plot(native_scatter(record, zw), "Per-well corrected signal",
                  prefix + "_per_well_corrected_signal.png")
        left, right = ui.columns(2)
        with left:
            show_plot(robust.signal_figure(record, zw, True), "Robust Z distribution",
                      prefix + "_robust_Z_histogram.png")
        with right:
            show_plot(robust.signal_figure(record, zw, False), "Corrected signal distribution",
                      prefix + "_corrected_signal_histogram.png")
        ui.caption("히스토그램은 해당 이미지의 분포입니다. "
                   "조건 비교용 최종 Figure에서는 동일 bin/축을 사용하세요.")
    with tabs[2]:
        ui.dataframe(scored["wells"], hide_index=True)
        download_bytes("well CSV 저장", robust.csv_bytes(scored["wells"]),
                       file_name=prefix + "_wells.csv", mime="text/csv",
                       key="r121_one_well_csv")
    with tabs[3]:
        ui.json(robust.clean_json(s))
        signature = robust.object_hash({"s": s, "d": decision, "review": reviewed,
                                        "output": OUTPUT_SHA256})
        if ui.button("HTML 보고서 생성", key="r121_make_html"):
            report = extended_report(record, images[name], zw, decision, reviewed)
            ui.session_state["r121_report"] = (signature, report)
        saved = ui.session_state.get("r121_report")
        if saved and saved[0] == signature:
            download_bytes("HTML 보고서 저장", saved[1], file_name=prefix + "_report.html",
                           mime="text/html", key="r121_html_download")
            components.html(saved[1].decode("utf-8"), height=900, scrolling=True)
        ui.caption("논문용 영문 보고서는 실제 분석 결과를 정리한 출력물입니다. 최종 판정은 QC 검토 완료 후에만 표시됩니다.")
        if ui.button("논문용 영문 보고서 생성", key="publication_en_prepare"):
            ui.session_state["publication_en_report"] = (
                signature, publication_report(record, images[name], zw, decision, reviewed))
        publication = ui.session_state.get("publication_en_report")
        if publication and publication[0] == signature:
            download_bytes("논문용 영문 보고서 저장", publication[1],
                           file_name=prefix + "_publication_EN.html",
                           mime="text/html", key="publication_en_download")
            components.html(publication[1].decode("utf-8"), height=1000, scrolling=True)
        if ui.button("Figure용 이미지·그래프 ZIP 준비", key="media_fix_figure_prepare"):
            ui.session_state["media_fix_figure_zip"] = (
                signature, figure_export(record, images[name], zw, decision, reviewed))
        bundle = ui.session_state.get("media_fix_figure_zip")
        if bundle and bundle[0] == signature:
            download_bytes("Figure용 ZIP 저장", bundle[1],
                           file_name=prefix + "_FIGURE_PRIVATE.zip", mime="application/zip",
                           key="media_fix_figure_download")
        ui.caption("Figure ZIP은 선택한 이미지 한 장의 실제 PNG, 그래프, well CSV 및 HTML을 포함합니다.")


def main():
    # Explicit UI extension point: do not monkey-patch the shared Streamlit
    # package, model hash constants, or any analysis/decision functions.
    robust.st = OutputStreamlit()
    robust.render_record = render_record
    try:
        robust.main()
    except AnalysisError as exc:
        st.error(tr(str(exc)))


if __name__ == "__main__":
    main()
