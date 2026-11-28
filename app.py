"""PW Smart Annotation System - Streamlit Web Application."""

import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.pipeline import PipelineRunner, compute_sha256, run_render_only
from src.schema import AnnotationPlan

TEMP_UPLOAD_DIR = "build/temp_uploads"
DEFAULT_IMAGE_PATH = "inputs/background.png"
DEFAULT_AUDIO_PATH = "inputs/audio.mpeg"
DEFAULT_OUTPUT_PATH = "output/final.mp4"
RESOLVED_JSON_PATH = "build/annotations.resolved.json"
TRANSCRIPT_PATH = "build/transcript.json"


def ensure_temp_dir() -> str:
    """Ensure temporary upload directory exists."""
    os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)
    return TEMP_UPLOAD_DIR


def validate_json_string(json_str: str) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """Validate JSON syntax, timing sanity, and AnnotationPlan schema."""
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        return False, f"JSON Syntax Error: {e}", None

    if not isinstance(data, dict):
        return False, "Validation Error: Root element must be a JSON object.", None

    events = data.get("events")
    if not isinstance(events, list) or len(events) == 0:
        return False, "Validation Error: Annotation plan contains 0 events.", None

    # Check timing sanity before schema
    for ev in events:
        if isinstance(ev, dict) and "t_start" in ev and "t_end" in ev:
            try:
                if float(ev["t_start"]) > float(ev["t_end"]):
                    return False, f"Timing Error: Event [{ev.get('id')}] has t_start ({ev['t_start']}) > t_end ({ev['t_end']}).", None
            except (ValueError, TypeError):
                pass

    try:
        plan = AnnotationPlan.from_data(data)
        return True, None, data
    except Exception as e:
        return False, f"Schema Validation Error: {e}", None


def render_app():
    """Main Streamlit UI renderer."""
    import streamlit as st

    st.set_page_config(
        page_title="PW Smart Annotation System",
        page_icon="✏️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ==============================================================================
    # SESSION STATE INITIALIZATION
    # ==============================================================================
    if "image_path" not in st.session_state:
        st.session_state.image_path = DEFAULT_IMAGE_PATH if os.path.isfile(DEFAULT_IMAGE_PATH) else None
    if "audio_path" not in st.session_state:
        st.session_state.audio_path = DEFAULT_AUDIO_PATH if os.path.isfile(DEFAULT_AUDIO_PATH) else None
    if "output_video" not in st.session_state:
        st.session_state.output_video = DEFAULT_OUTPUT_PATH if os.path.isfile(DEFAULT_OUTPUT_PATH) else None
    if "resolved_json" not in st.session_state:
        if os.path.isfile(RESOLVED_JSON_PATH):
            with open(RESOLVED_JSON_PATH, "r", encoding="utf-8") as f:
                st.session_state.resolved_json = f.read()
        else:
            st.session_state.resolved_json = ""
    if "transcript_data" not in st.session_state:
        if os.path.isfile(TRANSCRIPT_PATH):
            try:
                with open(TRANSCRIPT_PATH, "r", encoding="utf-8") as f:
                    st.session_state.transcript_data = json.load(f)
            except Exception:
                st.session_state.transcript_data = None
        else:
            st.session_state.transcript_data = None

    # ==============================================================================
    # SIDEBAR: CONFIGURATION & PIPELINE STATUS
    # ==============================================================================
    with st.sidebar:
        st.title("⚙️ System Settings")
        st.markdown("Configure generation parameters.")

        fps = st.slider("Target Framerate (FPS)", min_value=15, max_value=60, value=30, step=5)
        sync_offset = st.slider(
            "Audio Sync Offset (seconds)",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.05,
            help="Pen lead time relative to spoken narration (t_start = anchor - offset).",
        )
        use_fallback = st.checkbox(
            "Force Manual Fallback",
            value=False,
            help="Bypass Gemini API and use verified manual annotations template.",
        )
        force_regen = st.checkbox(
            "Force Full Regeneration",
            value=False,
            help="Ignore cached intermediate stages and recompute from scratch.",
        )

        st.markdown("---")
        st.markdown("### 📁 Quick Actions")
        if st.button("Load Bundled Sample Inputs"):
            st.session_state.image_path = DEFAULT_IMAGE_PATH
            st.session_state.audio_path = DEFAULT_AUDIO_PATH
            if os.path.isfile(TRANSCRIPT_PATH):
                with open(TRANSCRIPT_PATH, "r", encoding="utf-8") as f:
                    st.session_state.transcript_data = json.load(f)
            if os.path.isfile(RESOLVED_JSON_PATH):
                with open(RESOLVED_JSON_PATH, "r", encoding="utf-8") as f:
                    st.session_state.resolved_json = f.read()
            st.success("Loaded bundled sample slide & audio!")
            st.rerun()

        st.markdown("---")
        st.caption("PW-Annotator v1.0 • Physics Wallah Educational AI")

    # ==============================================================================
    # MAIN PAGE HEADER
    # ==============================================================================
    st.title("PW Smart Annotation System")
    st.markdown(
        "Automated end-to-end educational video synthesizer. Upload question slide and teacher narration "
        "to generate perfectly synchronized, handwritten-style whiteboard annotations."
    )
    st.markdown("---")

    # ==============================================================================
    # SECTION 1: UPLOAD QUESTION AND AUDIO
    # ==============================================================================
    st.subheader("1. Upload Question & Narration")
    col1, col2 = st.columns(2)

    with col1:
        uploaded_image = st.file_uploader(
            "Upload Question Slide Image",
            type=["png", "jpg", "jpeg"],
            help="Accepts slide images with question text and optional diagrams.",
        )
        if uploaded_image is not None:
            temp_dir = ensure_temp_dir()
            safe_name = f"upload_{int(time.time())}_{uploaded_image.name}"
            img_dest = os.path.join(temp_dir, safe_name)
            with open(img_dest, "wb") as f:
                f.write(uploaded_image.getbuffer())
            st.session_state.image_path = img_dest
            st.success(f"Image uploaded: {uploaded_image.name}")

        if st.session_state.image_path and os.path.isfile(st.session_state.image_path):
            st.image(st.session_state.image_path, caption="Question Slide Preview", use_container_width=True)
        else:
            st.info("No slide image loaded. Upload an image above or click 'Load Bundled Sample Inputs'.")

    with col2:
        uploaded_audio = st.file_uploader(
            "Upload Teacher Audio Narration",
            type=["mpeg", "mp3", "wav"],
            help="Accepts spoken explanation from the teacher.",
        )
        if uploaded_audio is not None:
            temp_dir = ensure_temp_dir()
            safe_name = f"upload_{int(time.time())}_{uploaded_audio.name}"
            audio_dest = os.path.join(temp_dir, safe_name)
            with open(audio_dest, "wb") as f:
                f.write(uploaded_audio.getbuffer())
            st.session_state.audio_path = audio_dest
            st.success(f"Audio uploaded: {uploaded_audio.name}")

        if st.session_state.audio_path and os.path.isfile(st.session_state.audio_path):
            st.audio(st.session_state.audio_path)
        else:
            st.info("No audio narration loaded. Upload audio above or click 'Load Bundled Sample Inputs'.")

    st.markdown("---")

    # ==============================================================================
    # SECTION 2: GENERATE ANNOTATIONS
    # ==============================================================================
    st.subheader("2. Pipeline Generation")

    can_generate = (
        st.session_state.image_path is not None
        and os.path.isfile(st.session_state.image_path)
        and st.session_state.audio_path is not None
        and os.path.isfile(st.session_state.audio_path)
    )

    col_gen, col_stat = st.columns([1, 3])
    with col_gen:
        generate_clicked = st.button("🚀 Generate Annotations", type="primary", disabled=not can_generate)

    if generate_clicked:
        st.markdown("#### Execution Progress")
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(idx: int, name: str, msg: str, status: str):
            pct = int(idx * 20)
            progress_bar.progress(pct)
            status_icon = "⏳" if status == "running" else ("✅" if status == "completed" else "⚡")
            status_text.markdown(f"**Stage {idx}/5 ({name})**: {status_icon} {msg}")

        try:
            runner = PipelineRunner(
                image_path=st.session_state.image_path,
                audio_path=st.session_state.audio_path,
                output_path=DEFAULT_OUTPUT_PATH,
                fps=fps,
                sync_offset=sync_offset,
                fallback=use_fallback,
                force=force_regen,
                progress_callback=update_progress,
            )
            res = runner.run()
            progress_bar.progress(100)
            status_text.success("🎉 Pipeline executed successfully!")
            st.session_state.output_video = res["output_video"]

            # Refresh loaded artifacts in session state
            if os.path.isfile(RESOLVED_JSON_PATH):
                with open(RESOLVED_JSON_PATH, "r", encoding="utf-8") as f:
                    st.session_state.resolved_json = f.read()
            if os.path.isfile(TRANSCRIPT_PATH):
                with open(TRANSCRIPT_PATH, "r", encoding="utf-8") as f:
                    st.session_state.transcript_data = json.load(f)

            st.rerun()

        except Exception as e:
            status_text.error(f"❌ Pipeline failed: {e}")

    st.markdown("---")

    # ==============================================================================
    # SECTION 3: TRANSCRIPTION DISPLAY
    # ==============================================================================
    st.subheader("3. Teacher Narration & Transcript")
    if st.session_state.transcript_data:
        tdata = st.session_state.transcript_data
        lang = tdata.get("language", "en")
        dur = tdata.get("duration", 0.0)
        w_count = len(tdata.get("words", []))

        st.markdown(f"**Detected Language:** `{lang}` | **Duration:** `{dur:.2f}s` | **Total Words:** `{w_count}`")

        with st.expander("📖 View Speech Segments & Transcript Text", expanded=False):
            for s in tdata.get("segments", []):
                st.markdown(f"**`[{s['start']:05.2f}s → {s['end']:05.2f}s]`** {s['text']}")

        with st.expander("🔍 Word-Level Timestamp Alignment Table", expanded=False):
            words = tdata.get("words", [])
            st.dataframe(
                [
                    {"Index": i, "Word": w["word"], "Start (s)": w["start"], "End (s)": w["end"]}
                    for i, w in enumerate(words[:100])
                ],
                use_container_width=True,
            )
    else:
        st.info("Run generation to view speech transcription.")

    st.markdown("---")

    # ==============================================================================
    # SECTION 4: ANNOTATION TIMELINE
    # ==============================================================================
    st.subheader("4. Synchronized Annotation Timeline")
    if st.session_state.resolved_json:
        try:
            rdata = json.loads(st.session_state.resolved_json)
            events = rdata.get("events", [])
            timeline_rows = []
            for e in events:
                timeline_rows.append({
                    "ID": e.get("id"),
                    "Type": e.get("type"),
                    "Start (s)": f"{e.get('t_start', 0.0):.2f}",
                    "End (s)": f"{e.get('t_end', 0.0):.2f}",
                    "Duration": f"{e.get('duration', e.get('t_end', 0.0) - e.get('t_start', 0.0)):.2f}s",
                    "Anchor Word": f"Word #{e.get('anchor_word_index')}" if e.get("anchor_word_index") is not None else "-",
                    "Target / Zone": e.get("target") or e.get("zone") or "-",
                    "Text": e.get("text") or "-",
                })
            st.dataframe(timeline_rows, use_container_width=True)
        except Exception as e:
            st.warning(f"Unable to parse timeline from resolved JSON: {e}")
    else:
        st.info("No resolved annotations available yet.")

    st.markdown("---")

    # ==============================================================================
    # SECTION 5: EDITABLE ANNOTATION JSON & RE-RENDER
    # ==============================================================================
    st.subheader("5. Edit Annotation Plan & Re-render")
    st.markdown(
        "Modify annotation properties, styles, or timestamps directly in the JSON editor below. "
        "Click **Re-render** to produce an updated video without repeating transcription or image OCR."
    )

    col_edit, col_render = st.columns([3, 1])

    with col_edit:
        edited_json = st.text_area(
            "Resolved Annotations JSON (build/annotations.resolved.json)",
            value=st.session_state.resolved_json,
            height=320,
            help="Valid JSON adhering to the AnnotationPlan schema.",
        )

    is_valid, err_msg, validated_dict = validate_json_string(edited_json)

    with col_render:
        st.markdown("#### Actions")
        if is_valid:
            st.success("✅ JSON syntax & schema valid!")
        else:
            st.error(f"❌ {err_msg}")

        rerender_clicked = st.button("🔄 Re-render Video", type="secondary", disabled=not is_valid)

    if rerender_clicked and is_valid:
        try:
            with st.spinner("Re-rendering video directly from updated annotations..."):
                # 1. Save edited JSON to active resolved path
                with open(RESOLVED_JSON_PATH, "w", encoding="utf-8") as f:
                    f.write(edited_json)
                st.session_state.resolved_json = edited_json

                # 2. Run fast render-only
                out_v = run_render_only(
                    resolved_path=RESOLVED_JSON_PATH,
                    output_path=DEFAULT_OUTPUT_PATH,
                    image_path=st.session_state.image_path or DEFAULT_IMAGE_PATH,
                    audio_path=st.session_state.audio_path or DEFAULT_AUDIO_PATH,
                    fps=fps,
                )
                st.session_state.output_video = out_v["output_video"]
                st.success("Re-render complete!")
                st.rerun()
        except Exception as e:
            st.error(f"Re-rendering failed: {e}")

    st.markdown("---")

    # ==============================================================================
    # SECTION 6: VIDEO PREVIEW & DOWNLOAD
    # ==============================================================================
    st.subheader("6. Final Video Preview & Download")
    if st.session_state.output_video and os.path.isfile(st.session_state.output_video):
        vid_path = st.session_state.output_video
        vid_size_mb = os.path.getsize(vid_path) / (1024 * 1024)

        st.markdown(f"**File:** `{vid_path}` | **Size:** `{vid_size_mb:.2f} MB`")
        st.video(vid_path)

        with open(vid_path, "rb") as vf:
            video_bytes = vf.read()

        st.download_button(
            label="📥 Download Annotated Video (MP4)",
            data=video_bytes,
            file_name=os.path.basename(vid_path),
            mime="video/mp4",
            type="primary",
        )
    else:
        st.info("Final video has not been generated yet. Click 'Generate Annotations' or 'Re-render Video'.")


# Only run UI loop when executed as a script or via `streamlit run`
if __name__ == "__main__" or "streamlit" in sys.argv[0]:
    render_app()
