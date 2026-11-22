"""Camera-trap empty-frame filter: demo and review dashboard (Step 10).

    streamlit run app/streamlit_app.py

Score a folder (or uploaded images) with a trained filter model -- by default the deployed
INT8 MobileNet (``results/quant/mobilenet_fe_static_int8_mixed``) -- or open the output of a
``ctfilter filter`` run; browse kept / discarded images; move the threshold and see the
decisions change live. With labels (a ``labels.csv`` next to the images, or uploaded) the
dashboard shows recall, the share of empty frames removed, precision and the confusion matrix.
All logic lives in ``ctfilter.review`` (tested); this file is only the interface.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from ctfilter.cli import load_filter_model
from ctfilter.review import (
    apply_threshold,
    attach_labels,
    load_filter_run,
    metrics_at_threshold,
    score_folder,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = [
    "results/quant/mobilenet_fe_static_int8_mixed",
    "results/mobilenet_fe",
    "results/quant/mobilenet_fe_onnx_fp32",
]
TARGET_RECALL = 0.95

st.set_page_config(page_title="Camera-trap filter", page_icon="🦌", layout="wide")


# ----------------------------------------------------------------------------- cached work


@st.cache_resource(show_spinner="Loading model…")
def get_model(model_dir: str):
    return load_filter_model(model_dir)


def folder_signature(folder: Path) -> str:
    """Changes when files are added, removed or modified (cache key)."""
    h = hashlib.sha1()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            s = p.stat()
            h.update(f"{p}:{s.st_size}:{s.st_mtime_ns}".encode())
    return h.hexdigest()


@st.cache_data(show_spinner="Scoring images…", max_entries=8)
def cached_scores(folder: str, model_dir: str, signature: str):
    return score_folder(folder, get_model(model_dir))


@st.cache_data(max_entries=8)
def cached_run(out_dir: str, signature: str):
    return load_filter_run(out_dir)


def save_uploads(files) -> Path:
    """Write uploaded images to a per-session temporary folder (replaced on new uploads)."""
    key = tuple((f.name, f.size) for f in files)
    if st.session_state.get("upload_key") != key:
        d = Path(tempfile.mkdtemp(prefix="ctfilter_upload_"))
        for f in files:
            (d / Path(f.name).name).write_bytes(f.getbuffer())
        st.session_state.upload_key, st.session_state.upload_dir = key, str(d)
    return Path(st.session_state.upload_dir)


# ----------------------------------------------------------------------------- sidebar

st.sidebar.title("🦌 Camera-trap filter")
existing = [m for m in DEFAULT_MODELS if (ROOT / m).exists()]
model_dir = st.sidebar.text_input(
    "Model run folder",
    value=existing[0] if existing else DEFAULT_MODELS[0],
    help="A training run (checkpoints/best.pt) or a quantised run (model.onnx).",
)
source = st.sidebar.radio(
    "Images", ["Score a folder", "Upload images", "Open a filter run"], horizontal=False
)

df = info = None
labels_path = None
try:
    if source == "Score a folder":
        folder = Path(st.sidebar.text_input("Image folder", value="data/sample"))
        folder = folder if folder.is_absolute() else ROOT / folder
        if not folder.is_dir():
            st.info(f"Folder not found: `{folder}`")
            st.stop()
        df, info = cached_scores(str(folder), str(ROOT / model_dir), folder_signature(folder))
        labels_path = folder / "labels.csv"
    elif source == "Upload images":
        files = st.sidebar.file_uploader(
            "Images (JPEG / PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
        )
        if not files:
            st.info("Upload some camera-trap images in the sidebar.")
            st.stop()
        folder = save_uploads(files)
        df, info = cached_scores(str(folder), str(ROOT / model_dir), folder_signature(folder))
    else:
        out = Path(st.sidebar.text_input("Filter output folder", value="data/sample_out"))
        out = out if out.is_absolute() else ROOT / out
        if not (out / "decisions.csv").exists():
            st.info(f"No `decisions.csv` in `{out}` (run `ctfilter filter` first).")
            st.stop()
        df, info = cached_run(str(out), folder_signature(out))
        info = {**info, "threshold": info.get("threshold")}
except (FileNotFoundError, ValueError) as e:
    st.error(f"Could not load: {e}")
    st.stop()

uploaded_labels = st.sidebar.file_uploader("labels.csv (optional)", type=["csv"])
if uploaded_labels is not None:
    df = attach_labels(df, pd.read_csv(uploaded_labels))
elif labels_path is not None and labels_path.exists():
    df = attach_labels(df, pd.read_csv(labels_path))
has_labels = "label" in df and df["label"].notna().any()

# threshold
model_thr = float(info["threshold"])
valid = df["score"].dropna()
lo = float(min(valid.min(), model_thr) - 0.5) if len(valid) else model_thr - 5
hi = float(max(valid.max(), model_thr) + 0.5) if len(valid) else model_thr + 5
lo, hi = round(lo, 2), round(hi, 2)
if st.sidebar.button("Reset to the model threshold") or "thr" not in st.session_state:
    st.session_state.thr = model_thr
st.session_state.thr = float(min(max(st.session_state.thr, lo), hi))  # data may have changed
thr = st.sidebar.slider(
    "Threshold (logit)",
    min_value=lo,
    max_value=hi,
    step=0.05,
    key="thr",
    help="Images scoring at or above the threshold are kept. Lower = keep more. The model "
    f"threshold ({model_thr:+.3f}) was chosen on validation data for ≥ 95% animal recall.",
)

# filters
light = st.sidebar.selectbox("Lighting", ["All", "Colour / day", "IR night"])
view = df.copy()
if light != "All":
    night = view["is_night"].astype("boolean").fillna(False)
    view = view[night] if light == "IR night" else view[~night]
if "location" in view and view["location"].notna().any():
    locs = sorted(view["location"].dropna().astype(str).unique())
    pick = st.sidebar.multiselect("Camera / location", locs)
    if pick:
        view = view[view["location"].astype(str).isin(pick)]

# ----------------------------------------------------------------------------- main

st.title("Empty-frame filter")
backend = info.get("backend", "")
st.caption(
    f"Model `{Path(str(info.get('model', model_dir))).name}` · {info.get('arch', '')} "
    f"{'· ' + backend if backend else ''} · model threshold {model_thr:+.3f} · "
    f"current {thr:+.3f}"
)

view = view.assign(decision=apply_threshold(view, thr))
m = metrics_at_threshold(view, thr)
cols = st.columns(6 if has_labels else 4)
cols[0].metric("Images", m["n"])
cols[1].metric("Kept", m["kept"])
cols[2].metric("Discarded", f"{m['discarded']} ({100 * m['discarded_share']:.0f}%)")
if "ms_per_image" in info:
    cols[3].metric("CPU time / image", f"{info['ms_per_image']:.0f} ms")
else:
    cols[3].metric("Errors (kept)", m["errors"])
if has_labels:
    rec = m["recall"]
    cols[4].metric(
        "Animals kept (recall)",
        f"{100 * rec:.1f}%",
        delta=f"{100 * (rec - TARGET_RECALL):+.1f} pp vs 95%",
        delta_color="normal",
    )
    cols[5].metric("Empty frames removed", f"{100 * m['empty_removed']:.1f}%")

if has_labels:
    with st.expander("Confusion matrix (labelled images)", expanded=True):
        cm = pd.DataFrame(
            [[m["tp"], m["fn"]], [m["fp"], m["tn"]]],
            index=["Animal (label 1)", "Empty (label 0)"],
            columns=["Kept", "Discarded"],
        )
        c1, c2 = st.columns([1, 2])
        c1.dataframe(cm)
        c2.markdown(
            f"- **Missed animals** (discarded, label 1): **{m['fn']}**\n"
            f"- **Empty frames still kept**: {m['fp']}\n"
            f"- Precision of kept: {100 * m['precision']:.1f}%"
        )


def gallery(d: pd.DataFrame, key: str, n_cols: int = 5, limit: int = 40) -> None:
    order = st.radio(
        "Order",
        ["Closest to the threshold", "Lowest score", "Highest score"],
        horizontal=True,
        key=f"order_{key}",
    )
    d = d.assign(margin=(d["score"] - thr).abs())
    d = (
        d.sort_values("margin")
        if order.startswith("Closest")
        else d.sort_values("score", ascending=order.startswith("Lowest"))
    )
    if d.empty:
        st.write("No images.")
        return
    shown = d.head(limit)
    grid = st.columns(n_cols)
    for i, (_, r) in enumerate(shown.iterrows()):
        cap = f"{r['score']:+.2f}" if pd.notna(r["score"]) else "unreadable"
        if has_labels and pd.notna(r.get("label")):
            cap += " · animal" if int(r["label"]) == 1 else " · empty"
            if (int(r["label"]) == 1) != (r["decision"] != "discard"):
                cap += " ⚠️"
        if pd.notna(r.get("is_night")) and bool(r["is_night"]):
            cap += " · IR night"
        with grid[i % n_cols]:
            if Path(r["path"]).exists() and pd.notna(r["score"]):
                st.image(r["path"], caption=cap, use_column_width=True)
            else:
                st.caption(f"{r['file']}: {cap}")
    if len(d) > limit:
        st.caption(f"Showing {limit} of {len(d)}.")


tab_d, tab_k, tab_t = st.tabs(
    [f"Discarded ({m['discarded']})", f"Kept ({m['kept']})", "Table / export"]
)
with tab_d:
    gallery(view[view["decision"] == "discard"], "discard")
with tab_k:
    gallery(view[view["decision"] != "discard"], "keep")
with tab_t:
    out_cols = [
        c for c in ("file", "score", "decision", "label", "is_night", "location") if c in view
    ]
    table = view[out_cols].sort_values("score")
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button(
        "Download decisions.csv (current threshold)",
        table.to_csv(index=False).encode(),
        file_name="decisions.csv",
        mime="text/csv",
    )
    st.markdown("Copy the images into `keep/` and `discard/` with the same settings:")
    st.code(
        f"ctfilter filter --input <images> --output <out> --model {model_dir} "
        f"--threshold {thr:.3f}",
        language="bash",
    )
