"""
Intelligent Computer Vision System for Automated Monitoring and
Behavioral Analysis of Milkfish (Bangus, Chanos chanos)

Pipeline (recorded video only, no live camera):
    OpenCV frame -> CLAHE -> YOLOv8 detection -> DeepSORT tracking
    -> movement metrics (speed, direction, turning, trajectory,
       inter-fish distance, group alignment, cohesion, active/inactive)
    -> behavior categories + swimming pattern
    -> alerts (unusual movement, inactive fish, environmental disturbance).

Run from the project folder:
    streamlit run dashboard.py

Put your trained YOLOv8 weights next to this file as  best.pt
(or change the path in Settings).  Place config.toml inside a
folder named  .streamlit  so the 2 GB upload limit takes effect.

LOGO: put logo.png / logo.jpg next to this file, or paste your old
LOGO_B64 string back into the LOGO_B64 line below.

FIX 2: a fish that is lost and comes back within 10 s keeps its old ID
(reuse_lost_id); tracker defaults tuned to reduce ID changes.
FIX 1: every YOLO detection is now drawn and counted. Detections that DeepSORT
has not confirmed yet are drawn as grey "?" boxes and counted as "awaiting ID".
"""
from __future__ import annotations

import base64
import math
import os
import shutil
import tempfile
import time
import traceback
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Milkfish Vision Monitor",
    page_icon=":material/set_meal:",
    layout="wide",
    initial_sidebar_state="auto",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:  # pragma: no cover
    _v = (1, 40)
WIDE = {"width": "stretch"} if _v >= (1, 51) else {"use_container_width": True}

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
NORMAL = "Normal Swimming"
SCHOOL = "Schooling"
FEED = "Feeding-related Activity"
UNUSUAL = "Unusual Movement Patterns"
BEHAVIORS = [NORMAL, SCHOOL, FEED, UNUSUAL]

# unusual-movement reasons (English keys, used in CSV)
R_ABRUPT = "abrupt direction change"
R_ERRATIC = "erratic path"
R_FAST = "very high speed"
R_LEFT = "left school abruptly"
R_DISTURB = "environmental disturbance"

# group swimming patterns
PATTERNS = ["Parallel", "Circular", "Converging", "Scattering",
            "Dispersed", "Resting", "Mixed"]
PAT_KEY = {p: "pat_" + p.lower() for p in PATTERNS}

# compass directions as seen on screen (image y axis points down)
ARROWS = ["\u2192", "\u2198", "\u2193", "\u2199", "\u2190", "\u2196", "\u2191", "\u2197"]
DIR_KEYS = ["dir_e", "dir_se", "dir_s", "dir_sw", "dir_w", "dir_nw", "dir_n", "dir_ne"]
SHORT_REASON = {"abrupt direction change": "abrupt turn", "erratic path": "erratic",
                "very high speed": "too fast", "left school abruptly": "left school",
                "environmental disturbance": "disturbance"}


def compass_idx(angle_deg: float) -> int:
    return int(round(angle_deg / 45.0)) % 8

BEH_BGR = {
    NORMAL: (120, 200, 80),
    SCHOOL: (230, 170, 40),
    FEED: (40, 170, 245),
    UNUSUAL: (60, 60, 235),
}
BEH_HEX = {
    NORMAL: "#50c878",
    SCHOOL: "#28aae6",
    FEED: "#f5aa28",
    UNUSUAL: "#eb3c3c",
}

NAV = [
    ("Dashboard", ":material/dashboard:"),
    ("Analytics", ":material/monitoring:"),
    ("Alert", ":material/notifications:"),
    ("Settings", ":material/settings:"),
]

VIDEO_TYPES = ["mp4", "mkv", "avi", "mov", "m4v", "wmv", "webm"]

# ----------------------------------------------------------------------------
# Languages: English / Hiligaynon
# Each entry is  key: (English, Hiligaynon).  Edit the Hiligaynon text here
# if you want different wording. Data in the CSV files always stays English.
# ----------------------------------------------------------------------------
LANGS = ["English", "Hiligaynon"]

TR = {
    "app_subtitle": ("Behavioral analysis of Chanos chanos",
                     "Pagtuon sang batasan sang bangus (Chanos chanos)"),
    "theme": ("Theme", "Tema"),
    "language": ("Language", "Pinulongan"),
    "navigation": ("Navigation", "Nabigasyon"),
    "nav_Dashboard": ("Dashboard", "Dashboard"),
    "nav_Analytics": ("Analytics", "Analitika"),
    "nav_Alert": ("Alert", "Pahibalo"),
    "nav_Settings": ("Settings", "Mga Setting"),
    "monitoring": ("Monitoring", "Pagsubaybay"),
    "start": ("Start", "Sugdan"),
    "stop": ("Stop", "Hunong"),
    "reset": ("Reset analysis", "I-reset ang analisis"),
    "critical_alerts": ("Critical alerts", "Kritikal nga mga pahibalo"),
    "vibrate": ("Vibrate on Critical", "Mag-uyog kon kritikal"),
    "sound": ("Alert Sound", "Tunog sang pahibalo"),
    "video_source": ("Video source (max 2GB)", "Video nga i-upload (hangtod 2GB)"),
    "spinner_prep": ("Preparing video...", "Ginahanda ang video..."),
    # status
    "st_No video": ("No video", "Wala pa sing video"),
    "st_Ready": ("Ready", "Handa"),
    "st_Running": ("Running", "Nagadalagan"),
    "st_Paused": ("Paused", "Ginhunong"),
    "st_Completed": ("Completed", "Natapos"),
    # behaviors
    "beh_normal": ("Normal Swimming", "Normal nga Paglangoy"),
    "beh_school": ("Schooling", "Pagtilipon (Schooling)"),
    "beh_feed": ("Feeding-related Activity",
                 "Aktibidad nga may kaangtanan sa pagpakaon"),
    "beh_unusual": ("Unusual Movement Patterns", "Indi kinaandan nga Pagkilos"),
    # swimming patterns
    "pat_parallel": ("Parallel (same direction)", "Pareho nga direksyon"),
    "pat_circular": ("Circular / milling", "Nagaligid"),
    "pat_converging": ("Converging", "Nagatipon sa isa ka lugar"),
    "pat_scattering": ("Scattering", "Kalit nga pagkalat"),
    "pat_dispersed": ("Dispersed", "Nagabulagbulag"),
    "pat_resting": ("Resting / stationary", "Nagapahuway"),
    "pat_mixed": ("Mixed", "Halo-halo"),
    # dashboard cards
    "k_fish_detected": ("Fish detected", "Isda nga nakita"),
    "k_pending": ("awaiting ID", "ginahulat ang ID"),
    "k_est_fish": ("Estimated fish in tank", "Estimado nga ihap sang isda sa tangke"),
    "k_unique_ids": ("Unique IDs", "Lain-lain nga mga ID"),
    "k_avg_speed": ("Avg swimming speed", "Average nga kadasig sang paglangoy"),
    "k_dominant": ("Dominant behavior", "Pinakamadamo nga batasan"),
    "k_active": ("Active fish", "Aktibo nga isda"),
    "k_inactive": ("Inactive fish", "Wala nagakilos nga isda"),
    "k_cohesion": ("Cohesion", "Pagtipon (Cohesion)"),
    "k_pattern": ("Swimming pattern", "Pattern sang paglangoy"),
    "k_direction": ("Direction", "Direksyon"),
    "col_id": ("ID", "ID"),
    "col_spd": ("Speed (BL/s)", "Kadasig (BL/s)"),
    "col_behavior": ("Behavior", "Batasan"),
    "col_pattern": ("Pattern", "Pattern"),
    "col_type": ("Type", "Klase"),
    "col_count": ("Count", "Ihap"),
    "col_reason": ("Observed behavior", "Natalupangdan nga batasan"),
    "col_fish_n": ("Fish", "Isda"),
    "col_ids": ("IDs", "Mga ID"),
    "at_unusual": ("Unusual movement", "Indi kinaandan nga pagkilos"),
    "at_inactive": ("Inactive fish", "Wala nagakilos nga isda"),
    "at_disturbance": ("Environmental disturbance", "Kagamo sa palibot"),
    "sum_title": ("Overall observation result", "Kabilugan nga resulta sang obserbasyon"),
    "sum_partial": ("partial: analysis stopped before the end of the video",
                    "bahin lang: nahunong ang analisis antes matapos ang video"),
    "sum_est_fish": ("Estimated fish in tank", "Estimado nga ihap sang isda sa tangke"),
    "sum_events": ("Unusual events", "Indi kinaandan nga hitabo"),
    "sum_v_ok": ("Normal: no significant abnormal behavior was observed.",
                 "Normal: wala sing mabug-at nga indi kinaandan nga batasan nga natalupangdan."),
    "sum_v_watch": ("Minor irregularities were observed. Review the alert log.",
                    "May gagmay nga indi regular nga natalupangdan. Tan-awa ang log sang pahibalo."),
    "sum_v_attn": ("Attention needed: significant unusual behavior was observed.",
                   "Kinahanglan sang atensyon: may mabug-at nga indi kinaandan nga batasan nga natalupangdan."),
    "sum_text": (
        "Over {dur} of video, the group mostly showed {beh} ({pct}%), and the main "
        "swimming pattern was {pat}. {alerts} alert(s) were logged.",
        "Sa sulod sang {dur} nga video, ang grupo kadaklan nagpakita sang {beh} "
        "({pct}%), kag ang pinakamadamo nga pattern sang paglangoy amo ang {pat}. "
        "May {alerts} ka pahibalo nga natala."),
    "sum_duration": ("Duration analysed", "Oras nga na-analisa"),
    "sum_active_pct": ("Active time", "Oras nga aktibo"),
    "sum_alert_types": ("Alerts by type", "Pahibalo suno sa klase"),
    "sum_reasons": ("Observed unusual behavior", "Natalupangdan nga indi kinaandan nga batasan"),
    "sum_none": ("None", "Wala"),
    "rec_label": ("Recommended action", "Girekomendar nga buhaton"),
    "rec_abrupt": (
        "Check for a sudden stressor nearby (shadow, noise, predator, water movement). "
        "Watch whether it repeats and check dissolved oxygen and water quality.",
        "Susiha kon may kalit nga nakahadlok sa palibot (landong, tunog, manggagaha, "
        "paglihok sang tubig). Obserbahi kon magbalik-balik kag susiha ang dissolved "
        "oxygen kag kalidad sang tubig."),
    "rec_erratic": (
        "Possible stress or poor water quality. Measure dissolved oxygen, temperature, "
        "pH, salinity and ammonia; if it persists, inspect fish for parasites or injury.",
        "Mahimo stress ukon dalumon nga kalidad sang tubig. Sukata ang dissolved oxygen, "
        "temperatura, pH, salinity kag ammonia; kon magapadayon, usisaha ang isda kon "
        "may parasito ukon pilas."),
    "rec_fast": (
        "Check for startling or chasing, or low oxygen causing darting. Check dissolved "
        "oxygen and aeration, and look for predators or aggressive fish.",
        "Susiha kon may nagakabigla ukon nagagukod sa isda, ukon kulang ang oxygen. "
        "Susiha ang dissolved oxygen kag aerator, kag tan-awa kon may manggagaha ukon "
        "agresibo nga isda."),
    "rec_left": (
        "A fish separating from the school may be sick or injured. Watch it closely; if "
        "it keeps separating, stops or looks weak, isolate and examine it.",
        "Ang isa ka isda nga nagabulag mahimo may sakit ukon pilas. Bantayi sing maayo; "
        "kon padayon nga magabulag, magahunong ukon daw luya, ibulag kag usisaha."),
    "rec_disturb": (
        "Check for sudden noise, vibration, shadows, predators, or a change in aeration, "
        "power or water quality. Keep the area quiet, check dissolved oxygen and water "
        "parameters, and hold feeding until the fish settle.",
        "Susiha kon may kalit nga tunog, pagpangurog, landong, manggagaha, ukon pagbag-o "
        "sang aerator, kuryente ukon kalidad sang tubig. Hipuson ang palibot, sukata ang "
        "dissolved oxygen kag water parameters, kag likawi ang pagpakaon tubtob "
        "magmalinong ang isda."),
    "rec_irregular": (
        "Keep observing and confirm with water-quality readings and a second look at "
        "the footage.",
        "Padayon nga obserbahi kag ikumpirma sa pagsukod sang kalidad sang tubig kag "
        "pagtan-aw liwat sang footage."),
    "rec_inactive": (
        "Check whether the fish are resting, sick, or affected by low oxygen or cold "
        "water. Measure dissolved oxygen and temperature, inspect the fish for signs of "
        "illness, and remove dead fish promptly.",
        "Susiha kon nagapahuway lang, may sakit, ukon naapektuhan sang kulang nga "
        "oxygen ukon mabugnaw nga tubig. Sukata ang dissolved oxygen kag temperatura, "
        "usisaha ang isda kon may sintomas sang sakit, kag kuhaa dayon ang patay."),
    "sum_rec_note": (
        "Recommendations are guidance based on behavior indicators only. Confirm with "
        "water-quality readings and a physical inspection of the fish.",
        "Ang mga rekomendasyon giya lamang nga gikan sa mga indikasyon sang batasan. "
        "Ikumpirma sa pagsukod sang kalidad sang tubig kag pisikal nga pag-usisa sa isda."),
    "k_fish": ("Fish (ID)", "Isda (ID)"),
    "k_unusual": ("Unusual movement", "Indi kinaandan nga pagkilos"),
    "no_unusual": ("None observed", "Wala natalupangdan"),
    "k_unusual_log": ("Unusual movement log", "Talaan sang indi kinaandan nga pagkilos"),
    "ev_events": ("events", "ka hitabo"),
    "ev_ongoing": ("ongoing", "nagapadayon"),
    "ev_ended": ("ended", "natapos"),
    "ev_status": ("Status", "Kahimtangan"),
    "r_irregular": ("irregular movement", "indi regular nga pagkilos"),
    "dir_e": ("\u2192 Right", "\u2192 Pakadto sa kanan"),
    "dir_se": ("\u2198 Down-right", "\u2198 Idalom-kanan"),
    "dir_s": ("\u2193 Down", "\u2193 Pakadto sa idalom"),
    "dir_sw": ("\u2199 Down-left", "\u2199 Idalom-wala"),
    "dir_w": ("\u2190 Left", "\u2190 Pakadto sa wala"),
    "dir_nw": ("\u2196 Up-left", "\u2196 Ibabaw-wala"),
    "dir_n": ("\u2191 Up", "\u2191 Pakadto sa ibabaw"),
    "dir_ne": ("\u2197 Up-right", "\u2197 Ibabaw-kanan"),
    "dir_cw": ("\u21bb Clockwise", "\u21bb Suno sa ligid sang orasan"),
    "dir_ccw": ("\u21ba Counter-clockwise", "\u21ba Kontra sa ligid sang orasan"),
    "dir_in": ("Inward (toward center)", "Pakadto sa tunga sang grupo"),
    "dir_out": ("Outward (away from center)", "Palayo sa tunga sang grupo"),
    "dir_still": ("Stationary", "Wala nagakilos"),
    "dir_varied": ("Varied directions", "Lain-lain nga direksyon"),
    "chip_file": ("File", "File"),
    "chip_resolution": ("Resolution", "Resolusyon"),
    "chip_fps": ("Frame rate", "Frame rate"),
    "chip_duration": ("Duration", "Kalawigon"),
    "chip_size": ("Size", "Kadakuon"),
    "chip_status": ("Status", "Kahimtangan"),
    "empty_upload": (
        "Open the sidebar (arrow at the top-left on phones), upload a recorded "
        "video under Video source, then press Start.",
        "Buksi ang sidebar (ang arrow sa ibabaw nga wala sa telepono), i-upload "
        "ang narekord nga video sa idalom sang Video source, dayon pindota ang Sugdan."),
    "frame_progress": ("Frame {pos} / {total}", "Frame {pos} / {total}"),
    "frame_progress_t": ("Frame {pos} / {total}  |  {t}", "Frame {pos} / {total}  |  {t}"),
    "model_missing": (
        "YOLOv8 model not found at '{path}'. Put your weights beside dashboard.py "
        "or set the path in Settings.",
        "Wala makita ang YOLOv8 model sa '{path}'. Ibutang ang imo weights tupad "
        "sa dashboard.py ukon ilisan ang path sa Settings."),
    "loading": (
        "Loading YOLOv8 model and DeepSORT tracker. The first run can take a minute "
        "(the tracker may download its feature model).",
        "Gina-load ang YOLOv8 model kag DeepSORT tracker. Ang una nga pagdalagan "
        "mahimo magdugay sang isa ka minuto (mahimo mag-download ang tracker sang "
        "feature model)."),
    "err_start": ("Could not start the pipeline: {e}",
                  "Indi mapasugod ang pipeline: {e}"),
    "err_run": ("Analysis stopped at frame {idx}: {e}",
                "Nahunong ang analisis sa frame {idx}: {e}"),
    "err_details": ("Error details", "Detalye sang error"),
    # analytics
    "no_results": ("No results yet. Upload a video and press Start on the sidebar.",
                   "Wala pa sing resulta. Mag-upload sang video kag pindota ang "
                   "Sugdan sa sidebar."),
    "frames_analysed": ("Frames analysed", "Mga frame nga na-analisa"),
    "avg_fish_frame": ("Avg fish / frame", "Average nga isda kada frame"),
    "peak_count": ("Peak count", "Pinakamataas nga ihap"),
    "unique_tracks": ("Unique tracks", "Lain-lain nga mga track"),
    "sub_beh_dist": ("Behavior distribution", "Pagpanghatag sang batasan"),
    "share_pct": ("Share (%)", "Bahin (%)"),
    "sub_beh_time": ("Behavior over time (fish per category)",
                     "Batasan sa paglabay sang oras (isda kada klase)"),
    "sub_fish_count": ("Fish count", "Ihap sang isda"),
    "sub_speed": ("Mean speed (body lengths / s) and group alignment",
                  "Average nga kadasig (kadako sang lawas / s) kag pag-alinyar sang grupo"),
    "sub_active": ("Active vs inactive fish", "Aktibo kontra wala nagakilos nga isda"),
    "sub_cohesion": ("Group cohesion (%)", "Pagtipon sang grupo (%)"),
    "sub_pattern": ("Swimming pattern distribution",
                    "Pagpanghatag sang pattern sang paglangoy"),
    "col_speed": ("Mean speed (BL/s)", "Average nga kadasig (BL/s)"),
    "col_align": ("Group alignment", "Pag-alinyar sang grupo"),
    "col_cohesion": ("Cohesion (%)", "Pagtipon (%)"),
    "sub_per_fish": ("Per-fish tracking summary", "Katingban sang pagsubay kada isda"),
    "sub_traj": ("Swimming trajectories", "Dalan sang paglangoy"),
    "dl_timeline": ("Download timeline (CSV)", "I-download ang timeline (CSV)"),
    "dl_tracks": ("Download per-fish summary (CSV)",
                  "I-download ang katingban kada isda (CSV)"),
    "dl_alerts": ("Download alert log (CSV)", "I-download ang log sang pahibalo (CSV)"),
    "col_track_id": ("Track ID", "Track ID"),
    "col_first": ("First seen (s)", "Una nga nakita (s)"),
    "col_last": ("Last seen (s)", "Katapusan nga nakita (s)"),
    "col_samples": ("Samples", "Mga sample"),
    "col_max_speed": ("Max speed (BL/s)", "Pinakamataas nga kadasig (BL/s)"),
    "col_path": ("Path length (BL)", "Kalawigon sang dalan (BL)"),
    "col_turn": ("Mean turn (deg)", "Average nga liko (deg)"),
    "col_unusual_pct": ("Unusual (%)", "Indi kinaandan (%)"),
    # alerts
    "al_total": ("Total alerts", "Tanan nga pahibalo"),
    "al_critical": ("Critical", "Kritikal"),
    "al_warning": ("Warning", "Pahimangno"),
    "al_last": ("Last alert", "Katapusan nga pahibalo"),
    "al_none": ("No alerts so far.", "Wala pa sing pahibalo."),
    "al_video": ("video", "video"),
    "al_fish": ("fish", "isda"),
    "al_logged": ("logged", "natala"),
    "al_filter": ("Filter severity", "I-filter suno sa kabug-at sang pahibalo"),
    "ac_video_time": ("Video time", "Oras sa video"),
    "ac_severity": ("Severity", "Kabug-at"),
    "ac_fish_ids": ("Fish IDs", "ID sang isda"),
    "ac_affected": ("Affected", "Naapektuhan"),
    "ac_message": ("Message", "Mensahe"),
    "ac_logged": ("Logged at", "Natala sang"),
    "sev_critical": ("Critical", "Kritikal"),
    "sev_warning": ("Warning", "Pahimangno"),
    "alert_msg": ("Unusual movement observed ({r}).",
                  "Natalupangdan ang indi kinaandan nga pagkilos ({r})."),
    "alert_msg_irregular": ("Unusual movement observed (irregular movement).",
                            "Natalupangdan ang indi kinaandan nga pagkilos "
                            "(indi regular nga pagkilos)."),
    "alert_msg_inactive": ("Inactive fish: no movement for {s} s.",
                           "Wala nagakilos nga isda sa sulod sang {s} s."),
    "alert_msg_disturb": (
        "Possible environmental disturbance: fish were close together, then "
        "scattered rapidly.",
        "Posible nga kagamo sa palibot: nagatipon ang mga isda, dayon kalit "
        "nga nagkalat."),
    "r_abrupt": ("abrupt direction change", "kalit nga pagbag-o sang direksyon"),
    "r_erratic": ("erratic path", "indi matupong nga dalan"),
    "r_fast": ("very high speed", "grabe kadasig"),
    "r_left": ("left the school abruptly (stopped / changed direction)",
               "kalit nga nagbiya sa grupo (nahunong / nagbag-o sang direksyon)"),
    "r_disturb": ("environmental disturbance", "kagamo sa palibot"),
    # settings
    "s_tab1": ("Model and detection", "Model kag pagpangita"),
    "s_tab2": ("Preprocessing and tracking", "Preprocessing kag pagsubay"),
    "s_tab3": ("Behavior thresholds", "Mga threshold sang batasan"),
    "s_tab4": ("Feeding and alerts", "Pagpakaon kag mga pahibalo"),
    "s_caption": (
        "Behavior thresholds are starting values. Calibrate them against your own "
        "reference footage of normal swimming before drawing conclusions.",
        "Ang mga threshold sang batasan mga una nga bili lamang. I-calibrate ini sa "
        "imo kaugalingon nga reference footage sang normal nga paglangoy antes "
        "maghimo sang konklusyon."),
    "s_weights": ("YOLOv8 weights path", "Path sang YOLOv8 weights"),
    "s_weights_help": ("Relative to this folder or an absolute path.",
                       "Relatibo sa sini nga folder ukon bug-os nga path."),
    "s_found": ("Model file found.", "Nakita ang model file."),
    "s_notfound": ("Model file not found.", "Wala makita ang model file."),
    "s_conf": ("Confidence threshold", "Confidence threshold"),
    "s_iou": ("NMS IoU threshold", "NMS IoU threshold"),
    "s_imgsz": ("Inference image size", "Kadako sang imahe sa inference"),
    "s_clahe": ("Apply CLAHE (local contrast enhancement)",
                "Gamiton ang CLAHE (pagpaayo sang local contrast)"),
    "s_clip": ("CLAHE clip limit", "CLAHE clip limit"),
    "s_tile": ("CLAHE tile grid size", "CLAHE tile grid size"),
    "s_stride": ("Process every Nth frame", "Proseso kada ika-N nga frame"),
    "s_maxw": ("Max working width (px)", "Pinakamataas nga kalapad sang pagtrabaho (px)"),
    "s_fast": ("Fast tracking (lightweight appearance features, much faster)",
               "Dasig nga pagsubay (gaan nga appearance features, mas dasig)"),
    "s_fast_help": (
        "Replaces the MobileNet embedder of DeepSORT with a small colour "
        "histogram. Turn off if IDs swap too often.",
        "Gina-ilisan ang MobileNet embedder sang DeepSORT sang gamay nga colour "
        "histogram. Patya kon masyado nga kanunay nagaliwat ang mga ID."),
    "s_ds_age": ("Max age (frames a lost track is kept)",
                 "Max age (mga frame nga ginatago ang nawala nga track)"),
    "s_ds_ninit": ("Frames to confirm a track (n_init)",
                   "Mga frame para makumpirma ang track (n_init)"),
    "s_ds_cos": ("Max cosine distance", "Max cosine distance"),
    "s_bl_caption": ("BL = body lengths, so speeds do not depend on camera zoom.",
                     "BL = kadako sang lawas, gani indi nagadepende ang kadasig sa "
                     "zoom sang camera."),
    "s_min_move": ("Stationary below (BL/s)", "Wala nagakilos kon sa idalom sang (BL/s)"),
    "s_unusual_fast": ("Unusually fast above (BL/s)", "Grabe kadasig kon sobra sa (BL/s)"),
    "s_abrupt": ("Abrupt turn (degrees between updates)",
                 "Kalit nga liko (degree sa tunga sang mga update)"),
    "s_erratic": ("Erratic path (mean turn, degrees)",
                  "Indi matupong nga dalan (average nga liko, degree)"),
    "s_school_dist": ("Schooling neighbor distance (BL)",
                      "Distansya sang kaingod sa pagtilipon (BL)"),
    "s_school_angle": ("Schooling heading tolerance (degrees)",
                       "Tolerance sang direksyon sa pagtilipon (degree)"),
    "s_school_min": ("Minimum fish in a school",
                     "Pinakamenos nga isda sa isa ka grupo"),
    "s_school_pol": ("Group alignment threshold", "Threshold sang pag-alinyar sang grupo"),
    "s_school_mem": ("Schooling memory (s)",
                     "Memorya sang pagtilipon (s)"),
    "s_school_mem_help": (
        "A fish that was schooling within this time and now stops or turns "
        "away is flagged as unusual.",
        "Ang isda nga nagatilipon sa sulod sini nga oras kag subong nahunong "
        "ukon nagliko palayo, ginamarkahan nga indi kinaandan."),
    "s_break_angle": ("Leaving-school turn angle (degrees)",
                      "Anggulo sang liko sa pagbiya sa grupo (degree)"),
    "s_scatter_ratio": ("Scatter: group radius growth ratio",
                        "Pagkalat: ratio sang pagdako sang radius sang grupo"),
    "s_scatter_ratio_help": (
        "Group radius now vs about 1-2 s ago. Higher means a more violent scatter.",
        "Radius sang grupo subong kon ikumpara sang mga 1-2 s ang nagligad. "
        "Kon mas mataas, mas grabe ang pagkalat."),
    "s_scatter_speed": ("Scatter: minimum mean speed (BL/s)",
                        "Pagkalat: pinakamenos nga average nga kadasig (BL/s)"),
    "s_feed_known": ("I know when feeding happened in this video",
                     "Nahibaluan ko kon san-o ang pagpakaon sa sini nga video"),
    "s_feed_start": ("Feeding start (s)", "Pagsugod sang pagpakaon (s)"),
    "s_feed_end": ("Feeding end (s)", "Katapusan sang pagpakaon (s)"),
    "s_feed_speed": ("Feeding-related minimum speed (BL/s)",
                     "Pinakamenos nga kadasig para sa pagpakaon (BL/s)"),
    "s_feed_contract": ("Group contraction ratio", "Ratio sang pagpilit sang grupo"),
    "s_feed_contract_help": (
        "Group radius now vs about 2 s ago. Lower means fish converge more.",
        "Radius sang grupo subong kon ikumpara sang mga 2 s ang nagligad. Kon mas "
        "mubo, mas nagatipon ang mga isda."),
    "s_alerts_head": ("Alerts", "Mga pahibalo"),
    "s_inactive_sec": ("Inactive alert after (video seconds without moving)",
                       "Pahibalo sang wala nagakilos pagkatapos sang (segundo)"),
    "s_alert_frames": ("Unusual movement must persist (processed frames)",
                       "Dapat magpadayon ang indi kinaandan nga pagkilos (mga frame "
                       "nga naproseso)"),
    "s_alert_cd": ("Cooldown between alerts (video seconds)",
                   "Paghulat sa tunga sang mga pahibalo (segundo sang video)"),
    "s_alert_crit": ("Critical when this share of fish is unusual",
                     "Kritikal kon amo sini ang bahin sang isda nga indi kinaandan"),
    "s_restore": ("Restore defaults", "Ibalik ang default"),
}

BEH_KEY = {NORMAL: "beh_normal", SCHOOL: "beh_school",
           FEED: "beh_feed", UNUSUAL: "beh_unusual"}
REASON_KEYS = {R_ABRUPT: "r_abrupt", R_ERRATIC: "r_erratic", R_FAST: "r_fast",
               R_LEFT: "r_left", R_DISTURB: "r_disturb",
               "irregular movement": "r_irregular"}
REC_KEYS = {R_ABRUPT: "rec_abrupt", R_ERRATIC: "rec_erratic", R_FAST: "rec_fast",
            R_LEFT: "rec_left", R_DISTURB: "rec_disturb",
            "irregular movement": "rec_irregular", "inactive": "rec_inactive"}


def rec_keys(kind, reasons):
    """Which recommendations apply to an alert."""
    if kind == "inactive":
        return ["inactive"]
    if kind == "disturbance":
        return [R_DISTURB]
    ks = [x for x in str(reasons).split(", ") if x in REC_KEYS]
    return ks or ["irregular movement"]


def T(key: str, **kw) -> str:
    """Text in the selected language (falls back to English)."""
    idx = 1 if st.session_state.get("lang") == "Hiligaynon" else 0
    entry = TR.get(key)
    if entry is None:
        return key
    text = entry[idx] or entry[0]
    return text.format(**kw) if kw else text


def beh(b: str) -> str:
    return T(BEH_KEY[b]) if b in BEH_KEY else b


def pat(p: str) -> str:
    return T(PAT_KEY[p]) if p in PAT_KEY else p


def status_label(s: str) -> str:
    return T("st_" + s)


def sev_label(sev: str) -> str:
    return T("sev_" + sev.lower())


def alert_rec_text(a: dict) -> str:
    return " ".join(T(REC_KEYS[k]) for k in rec_keys(a.get("type", "unusual"),
                                                    a.get("reasons", "")))


def alert_text(a: dict) -> str:
    kind = a.get("type", "unusual")
    if kind == "inactive":
        return T("alert_msg_inactive", s=f'{float(a.get("detail", 5)):g}')
    if kind == "disturbance":
        return T("alert_msg_disturb")
    rs = [x for x in str(a.get("reasons", "")).split(", ") if x]
    names = [T(REASON_KEYS[x]) for x in rs if x in REASON_KEYS]
    return T("alert_msg", r=", ".join(names)) if names else T("alert_msg_irregular")


THEMES = {
    "Brackish Emerald": dict(
        side="#0c2a22", side_text="#e6f4ee", side_muted="#7fa898",
        main="#f1f7f4", card="#ffffff", border="#dbe7e1",
        text="#10261e", muted="#5d7a6d", accent="#10b981", soft="#e3f5ec"),
    "Oceanic Aqua": dict(
        side="#0e2433", side_text="#e8f1f5", side_muted="#7f9db0",
        main="#f2f7f9", card="#ffffff", border="#dce8ee",
        text="#0f2430", muted="#5b7482", accent="#14b8a6", soft="#e6f6f2"),
    "Midnight Pond": dict(
        side="#0a1020", side_text="#e7eaf5", side_muted="#7d86a8",
        main="#eceff6", card="#ffffff", border="#d9deea",
        text="#141a2e", muted="#5f6985", accent="#6366f1", soft="#e8eaff"),
    "Coastal Slate": dict(
        side="#1e2a35", side_text="#eaeff3", side_muted="#8497a6",
        main="#f3f4f6", card="#ffffff", border="#dde1e6",
        text="#1b2630", muted="#617080", accent="#4f7cac", soft="#e7eef6"),
}

DEFAULTS = {
    "page": "Dashboard",
    "theme": "Oceanic Aqua",
    "lang": "English",
    "running": False,
    "vibrate": True,
    "sound": True,
    # model / detection
    "model_path": "best.pt",
    "conf": 0.45,
    "iou": 0.50,
    "imgsz": 640,
    # preprocessing / speed
    "use_clahe": True,
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "stride": 3,
    "max_width": 800,
    "fast_track": False,
    # DeepSORT
    "ds_max_age": 90,
    "ds_n_init": 3,
    "ds_max_cos": 0.40,
    # behavior thresholds (BL = body lengths)
    "min_move": 0.30,
    "unusual_speed": 6.0,
    "abrupt_turn": 70,
    "erratic_turn": 40,
    "school_dist": 3.0,
    "school_angle": 35,
    "school_min": 3,
    "school_pol": 0.60,
    "school_memory": 3.0,
    "school_break_angle": 60,
    "scatter_ratio": 1.5,
    "scatter_speed": 2.5,
    # feeding-related
    "feed_enabled": False,
    "feed_start": 0.0,
    "feed_end": 0.0,
    "feed_speed": 1.5,
    "feed_contract": 0.92,
    # alerts
    "inactive_sec": 5.0,
    "alert_frames": 5,
    "alert_cooldown": 8.0,
    "alert_crit_ratio": 0.40,
}

for _k, _v0 in DEFAULTS.items():
    st.session_state.setdefault(_k, _v0)
# Streamlit drops widget state for widgets not drawn on the current page;
# re-assigning keeps every setting alive while the user changes pages.
for _k in DEFAULTS:
    st.session_state[_k] = st.session_state[_k]

st.session_state.setdefault("video_path", None)
st.session_state.setdefault("video_sig", None)
st.session_state.setdefault("video_info", None)
st.session_state.setdefault("preview", None)
st.session_state.setdefault("last_frame", None)


# ----------------------------------------------------------------------------
# Analysis state
# ----------------------------------------------------------------------------
def angdiff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def iou_ltrb(a, b) -> float:
    """Intersection-over-union of two (left, top, right, bottom) boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def reuse_lost_id(A, ltrb, t_sec, seen, max_gap=10.0, max_dist_bl=4.0):
    """Find a recently lost track near this new track, so the fish keeps its ID."""
    cx, cy = (ltrb[0] + ltrb[2]) / 2.0, (ltrb[1] + ltrb[3]) / 2.0
    best, bd = None, 1e9
    for old in A.tracks.values():
        gap = t_sec - old.last_t
        if old.id in seen or gap <= 0 or gap > max_gap or not old.pts:
            continue
        px, py = old.pts[-1]
        d = math.hypot(cx - px, cy - py) / max(old.bl or 1.0, 1.0)
        if d < max_dist_bl and d < bd:
            best, bd = old, d
    if best is not None:
        # clear stale motion history so the gap does not look like a fast jump
        best.pts.clear()
        best.turns.clear()
        best.heading = None
        best.still_since = None
        best.inactive_alerted = False
    return best


class TrackStat:
    """Movement statistics of one DeepSORT track."""

    def __init__(self, tid: int, t_sec: float):
        self.id = tid
        self.first_t = t_sec
        self.last_t = t_sec
        self.pts = deque(maxlen=8)
        self.trail = deque(maxlen=40)
        self.path: list = []
        self.bl = None
        self.box = (0, 0, 0, 0)
        self.heading = None
        self.turns = deque(maxlen=12)
        self.raw_labels = deque(maxlen=7)
        self.label = NORMAL
        self.reason = ""
        self.speed = 0.0
        self.spd_s = 0.0              # smoothed speed (used for active/inactive)
        self.n = 0
        self.sum_speed = 0.0
        self.max_speed = 0.0
        self.dist = 0.0
        self.turn_sum = 0.0
        self.turn_n = 0
        self.counts = Counter()
        self.reason_counts = Counter()
        self.dir_counts = Counter()   # how often the fish swam in each direction
        # inactivity
        self.still_since = None
        self.inactive_alerted = False
        # schooling memory
        self.last_school_t = -1e9
        self.school_heading = None

    def update(self, box, t_sec, dt, cfg):
        l, t, r, b = box
        self.box = (int(l), int(t), int(r), int(b))
        cx, cy = (l + r) / 2.0, (t + b) / 2.0
        size = max(r - l, b - t, 1.0)
        self.bl = size if self.bl is None else 0.9 * self.bl + 0.1 * size
        if self.pts:
            px, py = self.pts[-1]
            self.dist += math.hypot(cx - px, cy - py) / self.bl
        self.pts.append((cx, cy))
        self.trail.append((int(cx), int(cy)))
        if len(self.path) < 30000:
            self.path.append((round(cx, 1), round(cy, 1)))

        k = min(3, len(self.pts) - 1)
        speed, heading = 0.0, None
        if k >= 1:
            x0, y0 = self.pts[-1 - k]
            dx, dy = cx - x0, cy - y0
            speed = math.hypot(dx, dy) / (k * dt) / self.bl
            if speed >= cfg["min_move"]:
                heading = math.degrees(math.atan2(dy, dx))
        turn = 0.0
        if heading is not None and self.heading is not None:
            turn = angdiff(heading, self.heading)
            self.turn_sum += turn
            self.turn_n += 1
        self.turns.append(turn)
        self.heading = heading
        self.speed = speed
        self.spd_s = speed if self.n == 0 else 0.6 * self.spd_s + 0.4 * speed
        self.n += 1
        self.sum_speed += speed
        self.max_speed = max(self.max_speed, speed)
        self.last_t = t_sec

        # inactivity timer (resets as soon as the fish moves again)
        if self.n >= 2 and self.spd_s < cfg["min_move"]:
            if self.still_since is None:
                self.still_since = t_sec
        elif self.n >= 2:
            self.still_since = None
            self.inactive_alerted = False


class Analysis:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pos = 0
        self.n_proc = 0
        self.finished = False
        self.tracker = None
        self.fast_track = False
        self.tracks: dict[int, TrackStat] = {}
        self.timeline: list[dict] = []
        self.alerts: list[dict] = []
        self.radius_hist = deque(maxlen=200)
        self.pat_hist = deque(maxlen=5)
        self.pattern_counts = Counter()
        self.live_fish = []
        self.unusual_run = 0
        self.last_alert_t = -1e9
        self.last_disturb_t = -1e9
        self.disturb_until = -1e9
        self.behavior_counts = Counter()
        self.peak = 0
        self.work_size = (0, 0)
        self.bg = None
        self.alias = {}               # new DeepSORT id -> reused old fish id
        self.events = []              # persistent unusual-movement log


if "A" not in st.session_state:
    st.session_state.A = Analysis()


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def fmt_t(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def to_int_id(tid) -> int:
    """DeepSORT returns track ids as strings; keep them as integers."""
    try:
        return int(tid)
    except (TypeError, ValueError):
        return abs(hash(str(tid))) % 100000


def id_color(tid):
    hsv = np.uint8([[[(to_int_id(tid) * 47) % 180, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def resolve_path(p: str) -> str:
    if os.path.isfile(p):
        return p
    alt = os.path.join(BASE_DIR, p)
    return alt if os.path.isfile(alt) else p


@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_resource
def has_gpu() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def make_tracker(cfg):
    from deep_sort_realtime.deepsort_tracker import DeepSort
    common = dict(
        max_age=int(cfg["ds_max_age"]),
        n_init=int(cfg["ds_n_init"]),
        max_cosine_distance=float(cfg["ds_max_cos"]),
        nms_max_overlap=1.0,
    )
    if cfg["fast_track"]:
        # no CNN embedder: appearance vectors are supplied by hist_embeds()
        return DeepSort(embedder=None, **common)
    gpu = has_gpu()
    return DeepSort(embedder="mobilenet", half=gpu, bgr=True,
                    embedder_gpu=gpu, **common)


_EMB_FALLBACK = np.full(32, 1.0 / math.sqrt(32), dtype=np.float32)


def hist_embeds(frame, dets):
    """Cheap appearance vector per detection (HSV hue + saturation histogram)."""
    H, W = frame.shape[:2]
    out = []
    for (l, t, w, h), _c, _n in dets:
        x1, y1 = max(0, int(l)), max(0, int(t))
        x2, y2 = min(W, int(l + w)), min(H, int(t + h))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            out.append(_EMB_FALLBACK)
            continue
        hsv = cv2.cvtColor(cv2.resize(crop, (16, 16)), cv2.COLOR_BGR2HSV)
        hh = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
        hs = cv2.calcHist([hsv], [1], None, [16], [0, 256]).ravel()
        v = np.concatenate([hh, hs]).astype(np.float32)
        nv = float(np.linalg.norm(v))
        out.append(v / nv if nv > 0 else _EMB_FALLBACK)
    return out


_CLAHE = {}


def apply_clahe(frame, clip, tile):
    key = (float(clip), int(tile))
    cl = _CLAHE.get(key)
    if cl is None:
        cl = _CLAHE[key] = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(key[1], key[1]))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((cl.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def settings_snapshot() -> dict:
    return {k: st.session_state[k] for k in DEFAULTS}


def current_status() -> str:
    ss = st.session_state
    if not ss.video_path:
        return "No video"
    if ss.running:
        return "Running"
    A = ss.A
    if A.finished:
        return "Completed"
    if A.pos > 0:
        return "Paused"
    return "Ready"


# ----------------------------------------------------------------------------
# Video upload handling
# ----------------------------------------------------------------------------
def read_video_info(path: str, name: str, size: int):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 1e-3 or fps > 240:
        fps = 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok, frame = cap.read()
    cap.release()
    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None
    info = dict(name=name, size_mb=size / 1_048_576, fps=fps, frames=frames,
                width=w, height=h, duration=frames / fps if frames else 0.0)
    return info, preview


def handle_upload():
    ss = st.session_state
    up = ss.get("uploader")
    if up is None:
        if ss.video_sig is not None:  # file removed by the user
            old = ss.video_path
            ss.video_path = ss.video_sig = ss.video_info = ss.preview = ss.last_frame = None
            ss.running = False
            ss.A = Analysis()
            if old and os.path.exists(old):
                try:
                    os.remove(old)
                except OSError:
                    pass
        return
    sig = (up.name, up.size)
    if sig == ss.video_sig:
        return
    old = ss.video_path
    with st.spinner(T("spinner_prep")):
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        fd, path = tempfile.mkstemp(suffix=suffix, prefix="milkfish_")
        with os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(up, f, length=16 * 1024 * 1024)
        info, preview = read_video_info(path, up.name, up.size)
    if old and os.path.exists(old):
        try:
            os.remove(old)
        except OSError:
            pass
    ss.video_path, ss.video_sig = path, sig
    ss.video_info, ss.preview, ss.last_frame = info, preview, None
    ss.running = False
    ss.A = Analysis()


# ----------------------------------------------------------------------------
# Control callbacks
# ----------------------------------------------------------------------------
def go_page(name: str):
    ss = st.session_state
    ss.page = name
    if ss.running:  # processing only runs on the Dashboard page
        ss.running = False


def on_start():
    ss = st.session_state
    if not ss.video_path:
        return
    if ss.A.finished:
        ss.A.reset()
        ss.last_frame = None
    ss.page = "Dashboard"
    ss.running = True


def on_stop():
    st.session_state.running = False


def on_reset():
    ss = st.session_state
    ss.running = False
    ss.A = Analysis()
    ss.last_frame = None


def restore_defaults():
    keep = {"page", "theme", "lang", "running", "vibrate", "sound"}
    for k, v in DEFAULTS.items():
        if k not in keep:
            st.session_state[k] = v


# ----------------------------------------------------------------------------
# Computer-vision core
# ----------------------------------------------------------------------------
def make_alert(kind, sev, t_sec, ids, affected, reasons, message, detail=0.0):
    return dict(type=kind, video_time=fmt_t(t_sec), time_s=round(t_sec, 2),
                severity=sev, fish_ids=", ".join(str(i) for i in ids),
                affected=affected, message=message, reasons=reasons, detail=detail,
                recommendation=" ".join(TR[REC_KEYS[k]][0] for k in rec_keys(kind, reasons)),
                logged_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def analyze_frame(frame, idx, A: Analysis, model, cfg, fps, dt):
    """CLAHE -> YOLOv8 -> DeepSORT -> behavior / pattern / alerts for one frame."""
    t_sec = idx / fps

    # resize for speed
    h0, w0 = frame.shape[:2]
    if cfg["max_width"] and w0 > cfg["max_width"]:
        s = cfg["max_width"] / w0
        frame = cv2.resize(frame, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    A.work_size = (w, h)

    proc = apply_clahe(frame, cfg["clahe_clip"], cfg["clahe_tile"]) if cfg["use_clahe"] else frame
    if A.bg is None:
        A.bg = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ---- YOLOv8 detection
    res = model.predict(proc, conf=float(cfg["conf"]), iou=float(cfg["iou"]),
                        imgsz=int(cfg["imgsz"]), half=has_gpu(), verbose=False)[0]
    dets = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            dets.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         float(c), "milkfish"))

    # ---- DeepSORT tracking
    if A.fast_track:
        tracks = A.tracker.update_tracks(dets, embeds=hist_embeds(proc, dets))
    else:
        tracks = A.tracker.update_tracks(dets, frame=proc)
    act: list[TrackStat] = []
    seen = set()
    for tr in tracks:
        if not tr.is_confirmed() or tr.time_since_update > 0:
            continue
        raw = to_int_id(tr.track_id)
        tid = A.alias.get(raw, raw)
        ltrb = tr.to_ltrb()
        if tid not in A.tracks:
            # brand-new id: maybe it is a fish that was lost a moment ago
            old = reuse_lost_id(A, ltrb, t_sec, seen)
            if old is not None:
                A.alias[raw] = tid = old.id
        if tid in seen:
            continue
        seen.add(tid)
        ts = A.tracks.get(tid)
        if ts is None:
            ts = A.tracks[tid] = TrackStat(tid, t_sec)
        ts.update(ltrb, t_sec, dt, cfg)
        act.append(ts)

    # ---- every YOLO detection must be shown: match confirmed tracks 1-to-1
    #      to detections; the leftover detections are "pending" (no ID yet)
    det_ltrb = [(d[0][0], d[0][1], d[0][0] + d[0][2], d[0][1] + d[0][3]) for d in dets]
    used = set()
    for t in act:
        best, bi = 0.0, -1
        for j, db in enumerate(det_ltrb):
            if j in used:
                continue
            v = iou_ltrb(db, t.box)
            if v > best:
                best, bi = v, j
        if bi >= 0 and best >= 0.2:
            used.add(bi)
    pending = [db for j, db in enumerate(det_ltrb) if j not in used]
    n_det = len(det_ltrb)

    # ---- group metrics (vectorised)
    n = len(act)
    pol = nn_bl = cohesion = circ = radius = circ_signed = 0.0
    grp_heading, n_headed = None, 0
    ratio, ref_r = 1.0, None
    centroid = None
    D = None
    ok = np.zeros((n, n), bool)
    is_school = np.zeros(n, bool)
    cosc = np.full(n, np.nan)
    H = np.full(n, np.nan)
    spd = np.zeros(n)
    act_mask = np.zeros(n, bool)
    if n:
        with np.errstate(all="ignore"):
            P = np.array([t.pts[-1] for t in act], dtype=float)
            BL = np.array([t.bl for t in act], dtype=float)
            H = np.array([t.heading if t.heading is not None else np.nan for t in act])
            has_h = ~np.isnan(H)
            rad = np.radians(H)
            spd = np.array([t.speed for t in act])
            act_mask = np.array([t.spd_s >= cfg["min_move"] for t in act])

            n_headed = int(has_h.sum())
            if n_headed >= 1:           # mean swimming direction of the group
                grp_heading = math.degrees(math.atan2(float(np.sin(rad[has_h]).mean()),
                                                      float(np.cos(rad[has_h]).mean())))
            if n_headed >= 2:           # group alignment (polarization)
                pol = float(np.hypot(np.cos(rad[has_h]).mean(), np.sin(rad[has_h]).mean()))

            if n >= 2:                  # inter-fish distance + schooling pairs
                D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
                nn_bl = float(np.mean((D + np.eye(n) * 1e9).min(axis=1)) / BL.mean())
                thr = cfg["school_dist"] * 0.5 * (BL[:, None] + BL[None, :])
                ang = np.abs((H[:, None] - H[None, :] + 180.0) % 360.0 - 180.0)
                ok = (D <= thr) & (ang <= cfg["school_angle"])
                np.fill_diagonal(ok, False)
                if n >= cfg["school_min"]:
                    is_school = ok.sum(axis=1) >= cfg["school_min"] - 1

            centroid = P.mean(axis=0)
            vec = centroid - P
            dist_c = np.linalg.norm(vec, axis=1)
            radius = float(dist_c.mean() / BL.mean())
            if n >= 2:                  # cohesion: 1 = tight group, 0 = spread out
                cohesion = 1.0 / (1.0 + radius / max(float(cfg["school_dist"]), 0.1))
            valid = has_h & (dist_c > 1e-6)
            if valid.any():             # +1 heading to centroid, -1 away from it
                cosc[valid] = (np.cos(rad[valid]) * vec[valid, 0]
                               + np.sin(rad[valid]) * vec[valid, 1]) / dist_c[valid]
            if valid.sum() >= 3:        # rotation around centroid (milling)
                cross = (-vec[valid, 0] * np.sin(rad[valid])
                         + vec[valid, 1] * np.cos(rad[valid])) / dist_c[valid]
                circ_signed = float(cross.mean())
                circ = abs(circ_signed)

        A.radius_hist.append((t_sec, radius))
        ref = None
        for ts_, r_ in A.radius_hist:
            if ts_ >= t_sec - 2.0:
                ref = (ts_, r_)
                break
        if ref and t_sec - ref[0] >= 1.0 and ref[1] > 1e-6:
            ratio = radius / ref[1]
            ref_r = ref[1]

    mean_spd = float(spd.mean()) if n else 0.0
    n_active = int(act_mask.sum())
    n_inactive = n - n_active
    moving_frac = n_active / n if n else 0.0

    # ---- environmental disturbance: close together, then scatter fast
    valid_c = ~np.isnan(cosc)
    away_frac = float((cosc[valid_c] < -0.3).mean()) if valid_c.any() else 0.0
    disturbed = bool(n >= cfg["school_min"] and ref_r is not None
                     and ref_r <= cfg["school_dist"]
                     and ratio >= cfg["scatter_ratio"]
                     and mean_spd >= cfg["scatter_speed"]
                     and away_frac >= 0.5)
    if disturbed:
        A.disturb_until = t_sec + 2.0
    in_disturb = t_sec <= A.disturb_until

    # ---- schooling memory (for "left the school" detection)
    for i, t in enumerate(act):
        if is_school[i]:
            t.last_school_t = t_sec
            nb = ok[i]
            if nb.any():
                t.school_heading = math.degrees(math.atan2(
                    float(np.sin(np.radians(H[nb])).mean()),
                    float(np.cos(np.radians(H[nb])).mean())))

    in_window = bool(cfg["feed_enabled"] and cfg["feed_start"] <= t_sec <= cfg["feed_end"])
    feeding_flag = n >= cfg["school_min"] and (
        (ratio < cfg["feed_contract"] and pol < cfg["school_pol"]) or in_window)

    # ---- behavior classification per fish
    counts = Counter()
    for i, t in enumerate(act):
        cos_c = None if np.isnan(cosc[i]) else float(cosc[i])

        abrupt = any(a >= cfg["abrupt_turn"] for a in list(t.turns)[-5:])
        erratic = len(t.turns) >= 8 and (sum(t.turns) / len(t.turns)) >= cfg["erratic_turn"]
        fast = t.speed >= cfg["unusual_speed"]

        # a fish that was schooling a moment ago, and now stops or turns away
        # while the rest of the group keeps moving
        leaving = False
        if (not is_school[i] and n >= cfg["school_min"] and moving_frac >= 0.5
                and t_sec - t.last_school_t <= cfg["school_memory"]):
            stopped = t.spd_s < cfg["min_move"]
            turned = (t.heading is not None and t.school_heading is not None
                      and angdiff(t.heading, t.school_heading) >= cfg["school_break_angle"])
            leaving = stopped or turned

        if feeding_flag:
            unusual = fast and (abrupt or erratic)
        else:
            unusual = fast or abrupt or erratic
        feeding = (feeding_flag and t.speed >= cfg["feed_speed"]
                   and (in_window or (cos_c is not None and cos_c > 0.3)))

        if in_disturb:
            raw, t.reason = UNUSUAL, R_DISTURB
        elif leaving:
            raw, t.reason = UNUSUAL, R_LEFT
        elif unusual:
            raw = UNUSUAL
            t.reason = R_ABRUPT if abrupt else R_ERRATIC if erratic else R_FAST
        elif feeding:
            raw, t.reason = FEED, ""
        elif is_school[i]:
            raw, t.reason = SCHOOL, ""
        else:
            raw, t.reason = NORMAL, ""

        t.raw_labels.append(raw)
        rl = list(t.raw_labels)
        if rl.count(UNUSUAL) >= 3 or (in_disturb and raw == UNUSUAL):
            t.label = UNUSUAL
        else:
            t.label = Counter(rl).most_common(1)[0][0]
        t.counts[t.label] += 1
        t.dir_counts[DIR_KEYS[compass_idx(t.heading)] if t.heading is not None
                     else "dir_still"] += 1
        if t.label == UNUSUAL:
            t.reason_counts[t.reason or "irregular movement"] += 1
        A.behavior_counts[t.label] += 1
        counts[t.label] += 1

    n_unusual = counts[UNUSUAL]
    dominant = counts.most_common(1)[0][0] if counts else "-"
    A.peak = max(A.peak, n_det)
    A.n_proc += 1

    # ---- swimming pattern of the whole group (smoothed over 5 frames)
    if n < 2:
        raw_pat = "-"
    elif in_disturb:
        raw_pat = "Scattering"
    elif n_active / n < 0.2:
        raw_pat = "Resting"
    elif ratio < cfg["feed_contract"] and pol < cfg["school_pol"]:
        raw_pat = "Converging"
    elif pol >= cfg["school_pol"]:
        raw_pat = "Parallel"
    elif circ >= 0.5:
        raw_pat = "Circular"
    elif cohesion < 0.35:
        raw_pat = "Dispersed"
    else:
        raw_pat = "Mixed"
    A.pat_hist.append(raw_pat)
    pattern = Counter(A.pat_hist).most_common(1)[0][0]
    if pattern != "-":
        A.pattern_counts[pattern] += 1

    # ---- swimming direction (group + per fish) and unusual-movement reasons
    if pattern == "Scattering":
        dkey = "dir_out"
    elif pattern == "Converging":
        dkey = "dir_in"
    elif pattern == "Resting":
        dkey = "dir_still"
    elif pattern == "Circular":
        dkey = "dir_cw" if circ_signed > 0 else "dir_ccw"   # y axis down: + = clockwise
    elif grp_heading is not None and (pol >= 0.3 or n_headed == 1):
        dkey = DIR_KEYS[compass_idx(grp_heading)]
    elif n == 0:
        dkey = "-"
    elif n_headed == 0:
        dkey = "dir_still"
    else:
        dkey = "dir_varied"
    A.live_fish = sorted(
        [(t.id, DIR_KEYS[compass_idx(t.heading)] if t.heading is not None else "dir_still",
          t.speed, t.label) for t in act], key=lambda x: x[0])
    ugroups: dict = {}
    for t in act:
        if t.label == UNUSUAL:
            ugroups.setdefault(t.reason or "irregular movement", []).append(str(t.id))
    udetail = ";".join(f"{r}|{','.join(ids)}" for r, ids in ugroups.items())

    # fish_count = every YOLO detection; tracked = confirmed IDs; pending = no ID yet
    row = dict(time_s=round(t_sec, 2), frame=idx, fish_count=n_det,
               tracked=n, pending=len(pending),
               active=n_active, inactive=n_inactive,
               mean_speed_bls=round(mean_spd, 3), alignment=round(pol, 3),
               cohesion=round(cohesion * 100, 1), nn_dist_bl=round(nn_bl, 3),
               pattern=pattern, direction=dkey,
               unusual_detail=udetail,
               normal=counts[NORMAL], schooling=counts[SCHOOL],
               feeding=counts[FEED], unusual=n_unusual, dominant=dominant)
    A.timeline.append(row)

    # ---- persistent unusual-movement log (events stay on screen, never removed)
    for reason, ids in ugroups.items():
        ids_i = {int(i) for i in ids}
        ev = None
        for e in reversed(A.events[-20:]):
            if e["reason"] == reason and t_sec - e["t1"] <= 3.0:
                ev = e
                break
        if ev is None:
            A.events.append({"reason": reason, "ids": set(ids_i), "t0": t_sec, "t1": t_sec})
        else:
            ev["ids"] |= ids_i
            ev["t1"] = t_sec

    # ---- alerts
    new_alerts = []

    # 1) environmental disturbance (immediate, always critical)
    if disturbed and t_sec - A.last_disturb_t >= cfg["alert_cooldown"]:
        new_alerts.append(make_alert(
            "disturbance", "Critical", t_sec, [t.id for t in act], f"{n}/{n}",
            R_DISTURB,
            "Possible environmental disturbance: fish were close together, "
            "then scattered rapidly."))
        A.last_disturb_t = t_sec

    # 2) unusual movement of individual fish (disturbance fish excluded)
    reg_bad = [t for t in act if t.label == UNUSUAL and t.reason != R_DISTURB]
    A.unusual_run = A.unusual_run + 1 if reg_bad else 0
    if A.unusual_run >= cfg["alert_frames"] and t_sec - A.last_alert_t >= cfg["alert_cooldown"]:
        ratio_u = len(reg_bad) / max(n, 1)
        sev = "Critical" if (len(reg_bad) >= 2 and ratio_u >= cfg["alert_crit_ratio"]) else "Warning"
        reasons = sorted({t.reason for t in reg_bad if t.reason})
        new_alerts.append(make_alert(
            "unusual", sev, t_sec, [t.id for t in reg_bad], f"{len(reg_bad)}/{n}",
            ", ".join(reasons),
            f"Unusual movement observed ({', '.join(reasons) or 'irregular movement'})."))
        A.last_alert_t = t_sec

    # 3) inactive fish: not moving for N seconds (once per stop)
    idle = [t for t in act if t.still_since is not None and not t.inactive_alerted
            and t_sec - t.still_since >= cfg["inactive_sec"]]
    if idle:
        for t in idle:
            t.inactive_alerted = True
        new_alerts.append(make_alert(
            "inactive", "Warning", t_sec, [t.id for t in idle], f"{len(idle)}/{n}",
            "", f"Inactive fish: no movement for {cfg['inactive_sec']:g} s.",
            detail=float(cfg["inactive_sec"])))
    A.alerts.extend(new_alerts)

    # ---- annotate
    out = frame.copy()
    scale = max(0.5, w / 1280.0 * 0.9)
    for t in act:
        col = BEH_BGR[t.label]
        if len(t.trail) > 1:
            cv2.polylines(out, [np.array(t.trail, np.int32).reshape(-1, 1, 2)],
                          False, col, 1, cv2.LINE_AA)
        x1, y1, x2, y2 = t.box
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        txt = f"#{t.id} {t.speed:.1f}BL/s"
        if t.label == UNUSUAL:
            txt += " | " + SHORT_REASON.get(t.reason, "unusual")
        if t.spd_s < cfg["min_move"]:
            txt += " idle"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(out, txt, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * scale, (255, 255, 255), 1, cv2.LINE_AA)

    # detections that have no confirmed ID yet: grey box with "?"
    for (px1, py1, px2, py2) in pending:
        px1, py1, px2, py2 = int(px1), int(py1), int(px2), int(py2)
        cv2.rectangle(out, (px1, py1), (px2, py2), (170, 170, 170), 1)
        cv2.putText(out, "?", (px1 + 3, max(12, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * scale, (230, 230, 230), 1, cv2.LINE_AA)

    hud = f"Fish: {n_det}   t={fmt_t(t_sec)}"
    cv2.rectangle(out, (0, 0), (int(230 * scale) + 40, int(28 * scale) + 12), (20, 20, 20), -1)
    cv2.putText(out, hud, (8, int(22 * scale) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.65 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), row, new_alerts


def alert_fx(placeholder, cfg):
    js = []
    if cfg["vibrate"]:
        js.append("try{navigator.vibrate&&navigator.vibrate([300,120,300]);}catch(e){}")
    if cfg["sound"]:
        js.append("try{const c=new (window.AudioContext||window.webkitAudioContext)();"
                  "const o=c.createOscillator();const g=c.createGain();o.type='sine';"
                  "o.frequency.value=880;g.gain.value=.15;o.connect(g);g.connect(c.destination);"
                  "o.start();setTimeout(()=>{o.stop();c.close();},450);}catch(e){}")
    if js:
        with placeholder:
            components.html(f"<script>/*{time.time()}*/{''.join(js)}</script>", height=0)


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
# Paste your old logo string here if you want to keep it inside the file.
LOGO_B64 = ""

_FALLBACK_LOGO = (
    "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='%2314b8a6'/>"
    "<path d='M10 32c8-12 24-14 36-4l8-6v20l-8-6c-12 10-28 8-36-4z' fill='white'/>"
    "<circle cx='22' cy='29' r='2' fill='%2314b8a6'/></svg>")


def logo_uri(accent: str = "") -> str:
    """Logo shown beside the title. To change it, put logo.png / logo.jpg
    (square, about 160x160 px) next to dashboard.py."""
    for name, mime in (("logo.png", "image/png"), ("logo.jpg", "image/jpeg"),
                       ("logo.jpeg", "image/jpeg")):
        path = os.path.join(BASE_DIR, name)
        if os.path.isfile(path):
            try:
                with open(path, "rb") as f:
                    return f"data:{mime};base64," + base64.b64encode(f.read()).decode()
            except OSError:
                pass
    if LOGO_B64:
        return "data:image/jpeg;base64," + LOGO_B64
    return _FALLBACK_LOGO


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

.stApp{background:__MAIN__;font-size:15px;}
.stApp,.stApp p,.stApp label,.stApp li,.stApp h1,.stApp h2,.stApp h3,.stApp h4,
.stApp input,.stApp textarea,.stApp button p,.stApp td,.stApp th{
  font-family:'Inter',-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding:1.3rem 1.8rem 2.5rem;max-width:1400px;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div{background:__SIDE__;}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] small{color:__SIDE_TEXT__;}
section[data-testid="stSidebar"] .block-container{padding-top:1.2rem;}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{background:transparent;}

section[data-testid="stSidebar"] [data-baseweb="select"] > div{
  background:#ffffff;border-radius:10px;border:1px solid #d5e2e8;}
section[data-testid="stSidebar"] [data-baseweb="select"] *{color:#14212b !important;}
ul[role="listbox"] li[aria-selected="true"]{background:__SOFT__ !important;}

section[data-testid="stSidebar"] .sec{
  font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;
  color:__SIDE_MUTED__;margin:1.2rem 0 .35rem;font-weight:600;}
section[data-testid="stSidebar"] .brand{
  font-weight:600;font-size:.98rem;line-height:1.25;margin:.2rem 0 .9rem;color:__SIDE_TEXT__;
  letter-spacing:-.005em;}
section[data-testid="stSidebar"] .brand small{
  display:block;font-weight:400;font-size:.72rem;color:__SIDE_MUTED__;margin-top:3px;
  letter-spacing:0;}

/* minimalist sidebar buttons: ghost by default */
section[data-testid="stSidebar"] button{
  border:none;background:transparent;border-radius:8px;min-height:2.15rem;
  box-shadow:none;transition:background .15s ease;}
section[data-testid="stSidebar"] button:hover{background:rgba(255,255,255,.07);}
section[data-testid="stSidebar"] button p{font-size:.86rem;font-weight:500;}
section[data-testid="stSidebar"] button:disabled{opacity:.38;}
.st-key-nav button{justify-content:flex-start;}
.st-key-nav button[kind="primary"],
.st-key-nav button[data-testid="stBaseButton-primary"]{
  background:rgba(255,255,255,.09);box-shadow:inset 3px 0 0 __ACCENT__;}
.st-key-nav button[kind="primary"] p,
.st-key-nav button[data-testid="stBaseButton-primary"] p{color:#ffffff;font-weight:600;}
.st-key-btn_start button{background:__ACCENT__ !important;}
.st-key-btn_start button p{color:#ffffff;font-weight:600;}
.st-key-btn_start button:hover{filter:brightness(1.08);}
.st-key-btn_stop button{border:1px solid rgba(255,255,255,.16);}
.st-key-btn_stop button:not(:disabled) p{color:#ffa3a3;}
.st-key-btn_reset button p{color:__SIDE_MUTED__;}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{
  background:__SOFT__;border:1.5px dashed __ACCENT__;border-radius:12px;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{color:#1b3a44 !important;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{
  background:#ffffff;border:1px solid #cfe0e0;}

/* ---------- header with logo ---------- */
.topbar{display:flex;align-items:center;justify-content:space-between;
  gap:10px;margin-bottom:1rem;}
.topbar .ttl{display:flex;align-items:center;gap:13px;min-width:0;}
.topbar .logo{width:44px;height:44px;border-radius:12px;flex:none;display:block;
  object-fit:cover;border:1px solid __BORDER__;}
.topbar h1{font-size:1.3rem;margin:0;padding:0;color:__TEXT__;font-weight:600;
  letter-spacing:-.015em;line-height:1.2;}
.topbar .sub{color:__MUTED__;font-size:.82rem;margin-top:2px;}
.pill{display:inline-flex;align-items:center;gap:7px;padding:5px 12px;border-radius:999px;
  background:__CARD__;border:1px solid __BORDER__;font-size:.78rem;color:__TEXT__;
  font-weight:600;white-space:nowrap;flex:none;}
.pill i{width:8px;height:8px;border-radius:50%;display:inline-block;background:#9aa7b0;}
.pill.running i{background:#10b981;box-shadow:0 0 0 4px rgba(16,185,129,.2);}
.pill.paused i{background:#f59e0b;}
.pill.completed i{background:__ACCENT__;}

/* ---------- cards, chips ---------- */
.grid4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:12px;}
.grid5{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:6px 0 14px;}
.card{background:__CARD__;border:1px solid __BORDER__;border-radius:12px;padding:12px 14px;}
.card .k{font-size:.66rem;text-transform:uppercase;letter-spacing:.07em;color:__MUTED__;
  font-weight:600;}
.card .v{font-size:1.4rem;font-weight:600;color:__TEXT__;margin-top:3px;line-height:1.2;
  overflow-wrap:anywhere;font-variant-numeric:tabular-nums;letter-spacing:-.01em;}
.card .v.sm{font-size:.98rem;}
.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:10px;}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px;align-items:start;}
.card .d{font-size:.8rem;color:__TEXT__;margin-top:6px;line-height:1.5;overflow-wrap:anywhere;}
.card .d b{color:__MUTED__;font-weight:600;}
.card.alert{border-left:4px solid #ef4444;}
.card .v.ok{color:__MUTED__;font-weight:500;}
.mt{width:100%;border-collapse:collapse;font-size:.8rem;margin-top:8px;}
.mt th{text-align:left;font-size:.64rem;text-transform:uppercase;letter-spacing:.07em;
  color:__MUTED__;font-weight:600;padding:4px 10px 6px 0;border-bottom:1px solid __BORDER__;}
.mt td{padding:5px 10px 5px 0;color:__TEXT__;border-bottom:1px solid __BORDER__;
  font-variant-numeric:tabular-nums;white-space:nowrap;}
.mt tr:last-child td{border-bottom:none;}
.mt .dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;}
.tblwrap{max-height:240px;overflow:auto;}
.verdict{background:__CARD__;border:1px solid __BORDER__;border-left:4px solid #10b981;
  border-radius:12px;padding:12px 16px;margin:6px 0 4px;}
.verdict.warn{border-left-color:#f59e0b;}
.verdict.bad{border-left-color:#ef4444;}
.verdict b{color:__TEXT__;font-size:.98rem;font-weight:600;}
.verdict .d{color:__MUTED__;font-size:.84rem;margin-top:4px;line-height:1.5;}
.grid1{display:grid;grid-template-columns:1fr;gap:10px;margin-top:10px;}
.rec{font-size:.76rem;color:__MUTED__;line-height:1.5;margin-top:5px;padding-left:8px;
  border-left:2px solid __BORDER__;}
.rec b{color:__TEXT__;font-weight:600;}
.mt td .wrap{white-space:normal;display:inline-block;min-width:240px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;}
.chip{background:__CARD__;border:1px solid __BORDER__;border-radius:10px;padding:6px 11px;
  font-size:.77rem;color:__TEXT__;max-width:100%;overflow-wrap:anywhere;}
.chip b{color:__MUTED__;font-weight:600;margin-right:6px;font-size:.66rem;
  text-transform:uppercase;letter-spacing:.06em;}
.empty{background:#0b1a24;border-radius:14px;color:#9fb4c0;display:flex;align-items:center;
  justify-content:center;min-height:360px;text-align:center;padding:2rem;font-size:.92rem;
  line-height:1.5;}
.sev{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.72rem;font-weight:600;}
.sev.Critical{background:#fde2e2;color:#b42318;}
.sev.Warning{background:#fff1d6;color:#a15c00;}
.alertcard{background:__CARD__;border:1px solid __BORDER__;border-left:4px solid #f59e0b;
  border-radius:10px;padding:10px 14px;margin-bottom:8px;}
.alertcard.Critical{border-left-color:#ef4444;}
.alertcard .m{color:__TEXT__;font-size:.88rem;margin-top:4px;}
.alertcard .t{color:__MUTED__;font-size:.74rem;}
.legend{display:flex;gap:6px 14px;flex-wrap:wrap;margin:8px 0 2px;font-size:.75rem;color:__MUTED__;}
.legend span i{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:6px;}
[data-testid="stMain"] img{border-radius:12px;}
[data-testid="stMain"] h3{font-size:.98rem !important;font-weight:600 !important;
  color:__TEXT__;letter-spacing:-.005em;}

/* ---------- minimalist main-area buttons ---------- */
[data-testid="stMain"] button{border-radius:10px;border:1px solid __BORDER__;
  box-shadow:none;background:__CARD__;}
[data-testid="stMain"] button p{font-size:.85rem;font-weight:500;color:__TEXT__;}

/* quick Start/Stop bar: phones and tablets only (sidebar is a drawer there) */
.st-key-mbar{margin:-.2rem 0 .6rem;}
.st-key-mbar [data-testid="stHorizontalBlock"]{
  flex-direction:row !important;flex-wrap:nowrap !important;gap:.5rem;}
.st-key-mbar [data-testid="stColumn"],
.st-key-mbar [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important;width:auto !important;}
.st-key-m_start button{background:__ACCENT__ !important;border-color:__ACCENT__ !important;}
.st-key-m_start button p{color:#ffffff !important;font-weight:600;}
.st-key-m_stop button:not(:disabled) p{color:#b42318 !important;}
.st-key-mbar button:disabled{opacity:.45;}
@media(min-width:992px){.st-key-mbar{display:none;}}

/* ---------- phones / small screens ---------- */
@media(max-width:991px){
  .block-container{padding:3.4rem .9rem 2rem;}
}
@media(max-width:700px){
  .grid4,.grid5,.grid3{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}
  .grid3 .card:last-child{grid-column:1 / -1;}
  .grid2{grid-template-columns:1fr;gap:8px;}
  .mt td{white-space:normal;}
  .grid5 .card:last-child{grid-column:1 / -1;}
  .card{padding:10px 12px;}
  .card .v{font-size:1.18rem;}
  .card .v.sm{font-size:.9rem;}
  .topbar .logo{width:36px;height:36px;border-radius:10px;}
  .topbar .ttl{gap:10px;}
  .topbar h1{font-size:1.05rem;}
  .topbar .sub{font-size:.72rem;}
  .pill{padding:4px 10px;font-size:.72rem;}
  .chip{font-size:.72rem;padding:5px 9px;}
  .empty{min-height:220px;padding:1.2rem;font-size:.85rem;}
  .legend{font-size:.7rem;}
}
</style>
"""


def inject_css():
    th = THEMES[st.session_state.theme]
    css = CSS
    for key, val in th.items():
        css = css.replace(f"__{key.upper()}__", val)
    st.markdown(css, unsafe_allow_html=True)


def section(label: str):
    st.markdown(f'<div class="sec">{label}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sidebar (all controls live here)
# ----------------------------------------------------------------------------
def sidebar():
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div class="brand">Milkfish Vision Monitor'
                    f'<small>{T("app_subtitle")}</small></div>',
                    unsafe_allow_html=True)
        st.selectbox(T("theme"), list(THEMES), key="theme", label_visibility="collapsed")
        st.selectbox(T("language"), LANGS, key="lang", label_visibility="collapsed")

        section(T("navigation"))
        with st.container(key="nav"):
            for name, icon in NAV:
                st.button(T("nav_" + name), key=f"nav_{name}", icon=icon,
                          type="primary" if ss.page == name else "secondary",
                          on_click=go_page, args=(name,), **WIDE)

        section(T("monitoring"))
        c1, c2 = st.columns(2)
        with c1:
            st.button(T("start"), key="btn_start", icon=":material/play_arrow:",
                      type="primary", disabled=ss.running or not ss.video_path,
                      on_click=on_start, **WIDE)
        with c2:
            st.button(T("stop"), key="btn_stop", icon=":material/stop:",
                      disabled=not ss.running, on_click=on_stop, **WIDE)
        st.button(T("reset"), key="btn_reset", icon=":material/restart_alt:",
                  disabled=ss.running or not ss.video_path, on_click=on_reset, **WIDE)

        section(T("critical_alerts"))
        st.toggle(T("vibrate"), key="vibrate")
        st.toggle(T("sound"), key="sound")

        section(T("video_source"))
        st.file_uploader("Video source", type=VIDEO_TYPES, key="uploader",
                         label_visibility="collapsed")


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def header(title: str):
    status = current_status()
    cls = status.lower() if status in ("Running", "Paused", "Completed") else ""
    logo = logo_uri(THEMES[st.session_state.theme]["accent"])
    st.markdown(
        f'<div class="topbar"><div class="ttl">'
        f'<img class="logo" src="{logo}" alt="Milkfish logo">'
        f'<div><h1>Milkfish Vision Monitor</h1>'
        f'<div class="sub">{T("nav_" + title)} &middot; {T("app_subtitle")}</div></div></div>'
        f'<div class="pill {cls}"><i></i>{status_label(status)}</div></div>',
        unsafe_allow_html=True)


def quick_controls():
    """Start/Stop shown in the page on phones, where the sidebar is a hidden drawer."""
    ss = st.session_state
    with st.container(key="mbar"):
        c1, c2 = st.columns(2)
        with c1:
            st.button(T("start"), key="m_start", icon=":material/play_arrow:",
                      disabled=ss.running or not ss.video_path, on_click=on_start, **WIDE)
        with c2:
            st.button(T("stop"), key="m_stop", icon=":material/stop:",
                      disabled=not ss.running, on_click=on_stop, **WIDE)


def card(k, v, small=False, sub=""):
    s = f'<div class="d">{sub}</div>' if sub else ""
    return (f'<div class="card"><div class="k">{k}</div>'
            f'<div class="v{" sm" if small else ""}">{v}</div>{s}</div>')


def mini_table(headers, rows) -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="mt"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def beh_dot(b: str) -> str:
    return f'<span class="dot" style="background:{BEH_HEX[b]}"></span>{beh(b)}'


def pattern_card_html(A: Analysis, last) -> str:
    if not last:
        return card(T("k_pattern"), "-", True)
    d = last.get("direction", "-")
    dtxt = T(d) if d in TR else "-"
    rows = [[f"#{fid}", T(dk), f"{spd:.1f}", beh_dot(lab)]
            for fid, dk, spd, lab in getattr(A, "live_fish", [])]
    table = ('<div class="tblwrap">' + mini_table(
        [T("col_id"), T("k_direction"), T("col_spd"), T("col_behavior")], rows)
        + "</div>") if rows else ""
    return (f'<div class="card"><div class="k">{T("k_pattern")}</div>'
            f'<div class="v sm">{pat(last["pattern"])}</div>'
            f'<div class="d"><b>{T("k_direction")}:</b> {dtxt}</div>{table}</div>')


def unusual_now(A: Analysis):
    """Most recent frame with unusual movement within the last 3 video seconds."""
    if not A.timeline:
        return None
    t_last = A.timeline[-1]["time_s"]
    for r in reversed(A.timeline[-40:]):
        if r.get("unusual_detail") and t_last - r["time_s"] <= 3.0:
            return r
    return None


def unusual_card_html(r) -> str:
    if not r:
        return (f'<div class="card"><div class="k">{T("k_unusual")}</div>'
                f'<div class="v sm ok">{T("no_unusual")}</div></div>')
    lines = []
    for part in r["unusual_detail"].split(";"):
        reason, ids = part.split("|")
        name = T(REASON_KEYS[reason]) if reason in REASON_KEYS else reason
        lines.append(f'<div class="d"><b>{name}:</b> #{ids.replace(",", ", #")}</div>')
        if reason in REC_KEYS:
            lines.append(f'<div class="rec"><b>{T("rec_label")}:</b> {T(REC_KEYS[reason])}</div>')
    return (f'<div class="card alert"><div class="k">{T("k_unusual")} &middot; '
            f'{fmt_t(r["time_s"])}</div>' + "".join(lines) + "</div>")


def unusual_log_html(A: Analysis) -> str:
    """Organised, cumulative list of every unusual movement found so far."""
    n = len(A.events)
    head = f'{T("k_unusual_log")} &middot; {n} {T("ev_events")}'
    if not n:
        return (f'<div class="card"><div class="k">{head}</div>'
                f'<div class="v sm ok">{T("no_unusual")}</div></div>')
    t_now = A.timeline[-1]["time_s"] if A.timeline else 0.0
    rows = []
    for e in reversed(A.events):                      # newest first
        live = t_now - e["t1"] <= 3.0
        status = (f'<span class="dot" style="background:#ef4444"></span>{T("ev_ongoing")}'
                  if live else
                  f'<span class="dot" style="background:#9aa7b0"></span>{T("ev_ended")}')
        span = fmt_t(e["t0"]) if int(e["t0"]) == int(e["t1"]) else f'{fmt_t(e["t0"])} - {fmt_t(e["t1"])}'
        name = T(REASON_KEYS[e["reason"]]) if e["reason"] in REASON_KEYS else e["reason"]
        ids = sorted(e["ids"])
        id_txt = ", ".join(f"#{i}" for i in ids[:10]) + (" ..." if len(ids) > 10 else "")
        rec = T(REC_KEYS[e["reason"]]) if e["reason"] in REC_KEYS else ""
        rows.append([span, status, f'<span class="wrap" style="min-width:150px">{name}</span>',
                     id_txt, f'<span class="wrap">{rec}</span>'])
    table = ('<div class="tblwrap" style="max-height:340px">' + mini_table(
        [T("ac_video_time"), T("ev_status"), T("col_reason"), T("col_ids"), T("rec_label")],
        rows) + "</div>")
    return f'<div class="card alert"><div class="k">{head}</div>{table}</div>'


def live_cards_html(A: Analysis) -> str:
    last = A.timeline[-1] if A.timeline else None
    cur = last["fish_count"] if last else "-"
    pend = last.get("pending", 0) if last else 0
    sub = f'{pend} {T("k_pending")}' if pend else ""
    spd = f'{last["mean_speed_bls"]:.2f} BL/s' if last else "-"
    b = beh(last["dominant"]) if last else "-"
    act = last["active"] if last else "-"
    ina = last["inactive"] if last else "-"
    coh = f'{last["cohesion"]:.0f}%' if last else "-"
    return ('<div class="grid4">'
            + card(T("k_fish_detected"), cur, sub=sub) + card(T("k_active"), act)
            + card(T("k_inactive"), ina) + card(T("k_cohesion"), coh)
            + '</div><div class="grid3">'
            + card(T("k_unique_ids"), len(A.tracks)) + card(T("k_avg_speed"), spd)
            + card(T("k_dominant"), b, True)
            + '</div><div class="grid1">' + unusual_log_html(A)
            + "</div>")


def info_chips_html(info) -> str:
    if not info:
        return ""
    items = [(T("chip_file"), info["name"]),
             (T("chip_resolution"), f'{info["width"]} x {info["height"]}'),
             (T("chip_fps"), f'{info["fps"]:.2f} fps'),
             (T("chip_duration"), fmt_t(info["duration"])),
             (T("chip_size"), f'{info["size_mb"]:.1f} MB'),
             (T("chip_status"), status_label(current_status()))]
    return '<div class="chips">' + "".join(
        f'<div class="chip"><b>{k}</b>{v}</div>' for k, v in items) + "</div>"


def legend_html() -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{BEH_HEX[b]}"></i>{beh(b)}</span>'
        for b in BEHAVIORS) + "</div>"


def show_frame(ui_video, rgb):
    # JPEG transfer is much lighter than PNG for live video
    ui_video.image(rgb, channels="RGB", output_format="JPEG", **WIDE)


def summary_pattern_card_html(A: Analysis) -> str:
    """Swimming pattern + direction of the whole video, and one row per fish."""
    dirs = Counter(r["direction"] for r in A.timeline
                   if r.get("direction") not in (None, "-"))
    dom_p = A.pattern_counts.most_common(1)[0][0] if A.pattern_counts else "-"
    ptxt = pat(dom_p) if dom_p != "-" else "-"
    dtxt = T(dirs.most_common(1)[0][0]) if dirs else "-"
    rows = []
    for t in sorted(A.tracks.values(), key=lambda x: x.id):
        if not t.n:
            continue
        dk = t.dir_counts.most_common(1)[0][0] if t.dir_counts else "dir_still"
        dl = t.counts.most_common(1)[0][0] if t.counts else NORMAL
        rows.append([f"#{t.id}", T(dk), f"{t.sum_speed / max(t.n, 1):.1f}", beh_dot(dl)])
    table = ('<div class="tblwrap">' + mini_table(
        [T("col_id"), T("k_direction"), T("col_speed"), T("col_behavior")], rows)
        + "</div>") if rows else ""
    return (f'<div class="card"><div class="k">{T("k_pattern")}</div>'
            f'<div class="v sm">{ptxt}</div>'
            f'<div class="d"><b>{T("k_direction")}:</b> {dtxt}</div>{table}</div>')


def summary_unusual_card_html(A: Analysis) -> str:
    """Every unusual movement seen in the video: reason, fish IDs, time span, action."""
    agg = {}
    for r in A.timeline:
        if not r.get("unusual_detail"):
            continue
        for part in r["unusual_detail"].split(";"):
            reason, ids = part.split("|")
            e = agg.setdefault(reason, {"ids": set(), "t0": r["time_s"], "t1": r["time_s"]})
            e["ids"].update(int(i) for i in ids.split(",") if i)
            e["t1"] = r["time_s"]
    if not agg:
        return (f'<div class="card"><div class="k">{T("k_unusual")}</div>'
                f'<div class="v sm ok">{T("no_unusual")}</div></div>')
    lines = []
    for reason, e in sorted(agg.items(), key=lambda kv: -len(kv[1]["ids"])):
        name = T(REASON_KEYS[reason]) if reason in REASON_KEYS else reason
        ids = sorted(e["ids"])
        id_txt = ", ".join(f"#{i}" for i in ids[:15]) + (" ..." if len(ids) > 15 else "")
        lines.append(f'<div class="d"><b>{name}:</b> {id_txt} '
                     f'({fmt_t(e["t0"])} - {fmt_t(e["t1"])})</div>')
        if reason in REC_KEYS:
            lines.append(f'<div class="rec"><b>{T("rec_label")}:</b> {T(REC_KEYS[reason])}</div>')
    return (f'<div class="card alert"><div class="k">{T("k_unusual")}</div>'
            + "".join(lines) + "</div>")


def render_summary(A: Analysis, partial: bool = False):
    """Overall result of the observation, shown after the video has finished."""
    df = pd.DataFrame(A.timeline)
    tot = sum(A.behavior_counts.values()) or 1
    share = {b: 100.0 * A.behavior_counts[b] / tot for b in BEHAVIORS}
    n_c = sum(1 for a in A.alerts if a["severity"] == "Critical")
    n_w = len(A.alerts) - n_c
    if n_c or share[UNUSUAL] >= 10:
        vk, cls = "sum_v_attn", "bad"
    elif A.alerts or share[UNUSUAL] >= 3:
        vk, cls = "sum_v_watch", "warn"
    else:
        vk, cls = "sum_v_ok", "good"
    dom_b = max(BEHAVIORS, key=lambda b: A.behavior_counts[b])
    dom_p = A.pattern_counts.most_common(1)[0][0] if A.pattern_counts else "-"
    dur = fmt_t(df["time_s"].max())
    # active share is measured over tracked (ID-confirmed) fish only
    active_pct = 100.0 * df["active"].sum() / max(int(df["tracked"].sum()), 1)
    text = T("sum_text", dur=dur, beh=beh(dom_b), pct=f"{share[dom_b]:.0f}",
             pat=pat(dom_p), alerts=len(A.alerts))

    by_type = Counter(a.get("type", "unusual") for a in A.alerts)
    inactive_ids = set()
    for a in A.alerts:
        if a.get("type") == "inactive":
            inactive_ids.update(int(i) for i in str(a["fish_ids"]).split(", ") if i)

    def ids_txt(ids):
        ids = sorted(ids)
        return ", ".join(f"#{i}" for i in ids[:10]) + (" ..." if len(ids) > 10 else "")

    agg = {}
    for t in A.tracks.values():
        for r in t.reason_counts:
            agg.setdefault(r, []).append(t.id)
    def wrap(x):
        return f'<span class="wrap">{x}</span>'

    rrows = [[T(REASON_KEYS[r]) if r in REASON_KEYS else r, len(ids), ids_txt(ids),
              wrap(T(REC_KEYS[r]) if r in REC_KEYS else "")]
             for r, ids in sorted(agg.items(), key=lambda kv: -len(kv[1]))]
    if inactive_ids:
        rrows.append([T("at_inactive"), len(inactive_ids), ids_txt(inactive_ids),
                      wrap(T("rec_inactive"))])
    none_row = [[T("sum_none"), "", "", ""]]

    brows = [[beh_dot(b), f"{share[b]:.1f}"] for b in BEHAVIORS]
    prows = [[pat(p), f"{100.0 * A.pattern_counts[p] / max(sum(A.pattern_counts.values()), 1):.1f}"]
             for p in PATTERNS if A.pattern_counts[p]] or [["-", ""]]
    arows = [[T("at_" + k), by_type[k]] for k in ("unusual", "inactive", "disturbance")]

    def box(title, table):
        return (f'<div class="card"><div class="k">{title}</div>'
                f'<div class="tblwrap">{table}</div></div>')

    st.subheader(T("sum_title") + (f" ({T('sum_partial')})" if partial else ""))
    st.markdown(
        f'<div class="verdict {cls}"><b>{T(vk)}</b><div class="d">{text}</div></div>'
        '<div class="grid4">'
        + card(T("sum_duration"), dur)
        + card(T("sum_est_fish"), int(df["fish_count"].median()))
        + card(T("peak_count"), A.peak)
        + card(T("k_avg_speed"), f'{df["mean_speed_bls"].mean():.2f} BL/s')
        + '</div><div class="grid4">'
        + card(T("k_cohesion"), f'{df["cohesion"].mean():.0f}%')
        + card(T("sum_active_pct"), f"{active_pct:.0f}%")
        + card(T("al_total"), f"{len(A.alerts)} ({n_c} / {n_w})")
        + card(T("sum_events"), len(A.events))
        + '</div><div class="grid2">'
        + box(T("sub_beh_dist"), mini_table([T("col_behavior"), T("share_pct")], brows))
        + box(T("sub_pattern"), mini_table([T("col_pattern"), T("share_pct")], prows))
        + '</div><div class="grid1">'
        + box(T("sum_alert_types"), mini_table([T("col_type"), T("col_count")], arows))
        + box(T("sum_reasons"), mini_table(
            [T("col_reason"), T("col_fish_n"), T("col_ids"), T("rec_label")],
            rrows or none_row))
        + "</div>", unsafe_allow_html=True)
    st.markdown('<div class="grid1">' + summary_pattern_card_html(A) + "</div>",
                unsafe_allow_html=True)
    st.caption(T("sum_rec_note"))


def page_dashboard(cfg):
    ss = st.session_state
    A: Analysis = ss.A
    info = ss.video_info
    header("Dashboard")
    quick_controls()

    ui_video = st.empty()
    ui_prog = st.empty()
    st.markdown(legend_html(), unsafe_allow_html=True)
    st.markdown(info_chips_html(info), unsafe_allow_html=True)
    ui_sum = st.empty()          # overall result appears here, above the live cards
    ui_cards = st.empty()
    ui_fx = st.empty()

    model_path = resolve_path(cfg["model_path"])
    if not os.path.isfile(model_path):
        st.warning(T("model_missing", path=cfg["model_path"]))

    # first paint
    if ss.last_frame is not None:
        show_frame(ui_video, ss.last_frame)
    elif ss.preview is not None:
        show_frame(ui_video, ss.preview)
    else:
        ui_video.markdown(f'<div class="empty">{T("empty_upload")}</div>',
                          unsafe_allow_html=True)
    ui_cards.markdown(live_cards_html(A), unsafe_allow_html=True)
    if info and info["frames"]:
        ui_prog.progress(min(1.0, A.pos / info["frames"]),
                         text=T("frame_progress", pos=A.pos, total=info["frames"]))

    if ss.running:
        run_loop(cfg, ui_video, ui_prog, ui_cards, ui_fx)
    elif A.timeline:
        with ui_sum.container():
            render_summary(A, partial=not A.finished)


def run_loop(cfg, ui_video, ui_prog, ui_cards, ui_fx):
    ss = st.session_state
    A: Analysis = ss.A
    info = ss.video_info
    model_path = resolve_path(cfg["model_path"])
    if not os.path.isfile(model_path):
        ss.running = False
        return
    ui_prog.info(T("loading"))
    try:
        model = load_model(model_path)
        if A.tracker is None:
            A.fast_track = bool(cfg["fast_track"])
            A.tracker = make_tracker(cfg)
    except Exception as e:  # missing packages / bad weights / no internet
        ss.running = False
        ui_prog.error(T("err_start", e=f"{type(e).__name__}: {e}"))
        with st.expander(T("err_details")):
            st.code(traceback.format_exc())
        return

    cap = cv2.VideoCapture(ss.video_path)
    if A.pos > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, A.pos)
    fps = info["fps"]
    stride = max(1, int(cfg["stride"]))
    dt = stride / fps
    total = max(1, info["frames"])
    last_ui = 0.0

    while ss.running:
        if not cap.grab():
            A.finished = True
            ss.running = False
            break
        idx = A.pos
        A.pos += 1
        if idx % stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        try:
            rgb, row, alerts = analyze_frame(frame, idx, A, model, cfg, fps, dt)
        except Exception as e:
            ss.running = False
            cap.release()
            ui_prog.error(T("err_run", idx=idx, e=f"{type(e).__name__}: {e}"))
            with st.expander(T("err_details")):
                st.code(traceback.format_exc())
            return
        ss.last_frame = rgb

        # throttle browser updates so the UI never slows the analysis down
        now = time.time()
        if now - last_ui >= 0.08:
            last_ui = now
            show_frame(ui_video, rgb)
            ui_prog.progress(min(1.0, A.pos / total),
                             text=T("frame_progress_t", pos=A.pos, total=info["frames"],
                                    t=fmt_t(idx / fps)))
            ui_cards.markdown(live_cards_html(A), unsafe_allow_html=True)

        critical = False
        for alert in alerts:
            icon = ":material/warning:"
            st.toast(f"{sev_label(alert['severity'])}: {alert_text(alert)}", icon=icon)
            critical = critical or alert["severity"] == "Critical"
        if critical:
            alert_fx(ui_fx, cfg)
    cap.release()
    if A.finished:
        st.rerun()


TRACK_COLS = {"Track ID": "col_track_id", "First seen (s)": "col_first",
              "Last seen (s)": "col_last", "Samples": "col_samples",
              "Mean speed (BL/s)": "col_speed", "Max speed (BL/s)": "col_max_speed",
              "Path length (BL)": "col_path", "Mean turn (deg)": "col_turn",
              "Dominant behavior": "k_dominant", "Unusual (%)": "col_unusual_pct"}


def page_analytics(cfg):
    A: Analysis = st.session_state.A
    header("Analytics")
    if not A.timeline:
        st.info(T("no_results"))
        return

    df = pd.DataFrame(A.timeline)
    dom = beh(A.behavior_counts.most_common(1)[0][0]) if A.behavior_counts else "-"
    st.markdown(
        '<div class="grid5">'
        + card(T("frames_analysed"), A.n_proc)
        + card(T("avg_fish_frame"), f'{df["fish_count"].mean():.1f}')
        + card(T("peak_count"), A.peak)
        + card(T("k_est_fish"), int(df["fish_count"].median()))
        + card(T("k_dominant"), dom, True) + "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader(T("sub_beh_dist"))
        tot = sum(A.behavior_counts.values()) or 1
        bd = pd.DataFrame({T("share_pct"): [round(100 * A.behavior_counts[b] / tot, 1)
                                            for b in BEHAVIORS]},
                          index=[beh(b) for b in BEHAVIORS])
        st.bar_chart(bd)
        st.dataframe(bd, **WIDE)
    with c2:
        st.subheader(T("sub_beh_time"))
        st.line_chart(df.set_index("time_s")[["normal", "schooling", "feeding", "unusual"]]
                      .rename(columns={"normal": beh(NORMAL), "schooling": beh(SCHOOL),
                                       "feeding": beh(FEED), "unusual": beh(UNUSUAL)}))

    c3, c4 = st.columns(2)
    with c3:
        st.subheader(T("sub_fish_count"))
        st.line_chart(df.set_index("time_s")[["fish_count"]]
                      .rename(columns={"fish_count": T("k_fish_detected")}))
    with c4:
        st.subheader(T("sub_speed"))
        st.line_chart(df.set_index("time_s")[["mean_speed_bls", "alignment"]]
                      .rename(columns={"mean_speed_bls": T("col_speed"),
                                       "alignment": T("col_align")}))

    c5, c6 = st.columns(2)
    with c5:
        st.subheader(T("sub_active"))
        st.line_chart(df.set_index("time_s")[["active", "inactive"]]
                      .rename(columns={"active": T("k_active"),
                                       "inactive": T("k_inactive")}))
    with c6:
        st.subheader(T("sub_cohesion"))
        st.line_chart(df.set_index("time_s")[["cohesion"]]
                      .rename(columns={"cohesion": T("col_cohesion")}))

    st.subheader(T("sub_pattern"))
    ptot = sum(A.pattern_counts.values()) or 1
    pdist = pd.DataFrame({T("share_pct"): [round(100 * A.pattern_counts[p] / ptot, 1)
                                           for p in PATTERNS]},
                         index=[pat(p) for p in PATTERNS])
    st.bar_chart(pdist)

    st.subheader(T("sub_per_fish"))
    rows = []
    for t in A.tracks.values():
        dm = t.counts.most_common(1)[0][0] if t.counts else "-"
        un = 100 * t.counts[UNUSUAL] / max(t.n, 1)
        rows.append({"Track ID": t.id, "First seen (s)": round(t.first_t, 1),
                     "Last seen (s)": round(t.last_t, 1), "Samples": t.n,
                     "Mean speed (BL/s)": round(t.sum_speed / max(t.n, 1), 2),
                     "Max speed (BL/s)": round(t.max_speed, 2),
                     "Path length (BL)": round(t.dist, 1),
                     "Mean turn (deg)": round(t.turn_sum / max(t.turn_n, 1), 1),
                     "Dominant behavior": dm, "Unusual (%)": round(un, 1)})
    tdf = pd.DataFrame(rows).sort_values("Track ID")      # English, used for CSV
    tshow = tdf.copy()
    tshow["Dominant behavior"] = tshow["Dominant behavior"].map(beh)
    tshow = tshow.rename(columns={k: T(v) for k, v in TRACK_COLS.items()})
    st.dataframe(tshow, hide_index=True, **WIDE)

    st.subheader(T("sub_traj"))
    w, h = A.work_size
    if w and h:
        canvas = np.full((h, w, 3), 14, np.uint8)
        if A.bg is not None:
            canvas = (A.bg.astype(np.float32) * 0.35).astype(np.uint8)
        for t in A.tracks.values():
            if len(t.path) > 1:
                col = tuple(reversed(id_color(t.id)))  # BGR -> RGB canvas
                cv2.polylines(canvas, [np.array(t.path, np.int32).reshape(-1, 1, 2)],
                              False, col, 2, cv2.LINE_AA)
                x, y = t.path[-1]
                cv2.putText(canvas, str(t.id), (int(x) + 4, int(y) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        st.image(canvas, channels="RGB", **WIDE)

    d1, d2 = st.columns(2)
    d1.download_button(T("dl_timeline"), df.to_csv(index=False).encode(),
                       "milkfish_timeline.csv", "text/csv", **WIDE)
    d2.download_button(T("dl_tracks"), tdf.to_csv(index=False).encode(),
                       "milkfish_tracks.csv", "text/csv", **WIDE)


def page_alert(cfg):
    A: Analysis = st.session_state.A
    header("Alert")
    n_c = sum(1 for a in A.alerts if a["severity"] == "Critical")
    n_w = len(A.alerts) - n_c
    st.markdown('<div class="grid4">' + card(T("al_total"), len(A.alerts))
                + card(T("al_critical"), n_c) + card(T("al_warning"), n_w)
                + card(T("al_last"), A.alerts[-1]["video_time"] if A.alerts else "-")
                + "</div>", unsafe_allow_html=True)
    st.write("")
    if not A.alerts:
        st.info(T("al_none"))
        return
    for a in reversed(A.alerts[-5:]):
        st.markdown(
            f'<div class="alertcard {a["severity"]}"><span class="sev {a["severity"]}">'
            f'{sev_label(a["severity"])}</span> &nbsp;<span class="t">'
            f'{T("al_video")} {a["video_time"]}'
            f' | {T("al_fish")} {a["fish_ids"]} ({a["affected"]})'
            f' | {T("al_logged")} {a["logged_at"]}</span>'
            f'<div class="m">{alert_text(a)}</div>'
            f'<div class="rec"><b>{T("rec_label")}:</b> {alert_rec_text(a)}</div></div>',
            unsafe_allow_html=True)
    sev = st.multiselect(T("al_filter"), ["Critical", "Warning"],
                         default=["Critical", "Warning"], format_func=sev_label)
    adf = pd.DataFrame(A.alerts)                          # English, used for CSV
    adf = adf[adf["severity"].isin(sev)]
    show = adf[["video_time", "severity", "fish_ids", "affected", "message",
                "recommendation", "logged_at"]].copy()
    show["severity"] = show["severity"].map(sev_label)
    show["message"] = [alert_text(r) for r in adf.to_dict("records")]
    show["recommendation"] = [alert_rec_text(r) for r in adf.to_dict("records")]
    show = show.rename(columns={"video_time": T("ac_video_time"),
                                "severity": T("ac_severity"),
                                "fish_ids": T("ac_fish_ids"),
                                "affected": T("ac_affected"),
                                "message": T("ac_message"),
                                "recommendation": T("rec_label"),
                                "logged_at": T("ac_logged")})
    st.dataframe(show, hide_index=True, **WIDE)
    st.download_button(T("dl_alerts"), adf.to_csv(index=False).encode(),
                       "milkfish_alerts.csv", "text/csv")


def page_settings(cfg):
    header("Settings")
    st.caption(T("s_caption"))
    t1, t2, t3, t4 = st.tabs([T("s_tab1"), T("s_tab2"), T("s_tab3"), T("s_tab4")])
    with t1:
        st.text_input(T("s_weights"), key="model_path", help=T("s_weights_help"))
        ok = os.path.isfile(resolve_path(st.session_state.model_path))
        st.caption(T("s_found") if ok else T("s_notfound"))
        st.slider(T("s_conf"), 0.05, 0.95, step=0.05, key="conf")
        st.slider(T("s_iou"), 0.10, 0.95, step=0.05, key="iou")
        st.selectbox(T("s_imgsz"), [320, 480, 640, 800, 960, 1280], key="imgsz")
    with t2:
        st.toggle(T("s_fast"), key="fast_track", help=T("s_fast_help"))
        st.toggle(T("s_clahe"), key="use_clahe")
        st.slider(T("s_clip"), 1.0, 8.0, step=0.5, key="clahe_clip")
        st.slider(T("s_tile"), 2, 16, key="clahe_tile")
        st.slider(T("s_stride"), 1, 10, key="stride")
        st.selectbox(T("s_maxw"), [640, 800, 960, 1280, 1600], key="max_width")
        st.markdown("**DeepSORT**")
        st.slider(T("s_ds_age"), 5, 90, key="ds_max_age")
        st.slider(T("s_ds_ninit"), 1, 10, key="ds_n_init")
        st.slider(T("s_ds_cos"), 0.10, 0.90, step=0.05, key="ds_max_cos")
    with t3:
        st.caption(T("s_bl_caption"))
        st.slider(T("s_min_move"), 0.0, 2.0, step=0.05, key="min_move")
        st.slider(T("s_unusual_fast"), 1.0, 20.0, step=0.5, key="unusual_speed")
        st.slider(T("s_abrupt"), 20, 150, key="abrupt_turn")
        st.slider(T("s_erratic"), 10, 120, key="erratic_turn")
        st.slider(T("s_school_dist"), 1.0, 10.0, step=0.5, key="school_dist")
        st.slider(T("s_school_angle"), 10, 90, key="school_angle")
        st.slider(T("s_school_min"), 2, 10, key="school_min")
        st.slider(T("s_school_pol"), 0.1, 1.0, step=0.05, key="school_pol")
        st.slider(T("s_school_mem"), 0.5, 10.0, step=0.5, key="school_memory",
                  help=T("s_school_mem_help"))
        st.slider(T("s_break_angle"), 20, 150, key="school_break_angle")
        st.slider(T("s_scatter_ratio"), 1.1, 3.0, step=0.05, key="scatter_ratio",
                  help=T("s_scatter_ratio_help"))
        st.slider(T("s_scatter_speed"), 0.5, 10.0, step=0.5, key="scatter_speed")
    with t4:
        st.toggle(T("s_feed_known"), key="feed_enabled")
        c1, c2 = st.columns(2)
        c1.number_input(T("s_feed_start"), min_value=0.0, step=1.0, key="feed_start")
        c2.number_input(T("s_feed_end"), min_value=0.0, step=1.0, key="feed_end")
        st.slider(T("s_feed_speed"), 0.5, 8.0, step=0.1, key="feed_speed")
        st.slider(T("s_feed_contract"), 0.5, 1.0, step=0.01, key="feed_contract",
                  help=T("s_feed_contract_help"))
        st.markdown(f"**{T('s_alerts_head')}**")
        st.slider(T("s_inactive_sec"), 1.0, 60.0, step=1.0, key="inactive_sec")
        st.slider(T("s_alert_frames"), 1, 30, key="alert_frames")
        st.slider(T("s_alert_cd"), 1.0, 60.0, step=1.0, key="alert_cooldown")
        st.slider(T("s_alert_crit"), 0.1, 1.0, step=0.05, key="alert_crit_ratio")
    st.button(T("s_restore"), on_click=restore_defaults)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
handle_upload()
inject_css()
sidebar()

_cfg = settings_snapshot()
{"Dashboard": page_dashboard, "Analytics": page_analytics,
 "Alert": page_alert, "Settings": page_settings}[st.session_state.page](_cfg)
