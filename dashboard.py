"""
Intelligent Computer Vision System for Automated Monitoring and
Behavioral Analysis of Milkfish (Bangus, Chanos chanos) - hatchery baseline

Pipeline (recorded video only, no live camera):
    OpenCV frame -> CLAHE -> YOLOv8 detection -> DeepSORT tracking
    -> movement metrics (speed, direction, turning, trajectory,
       inter-fish distance, group alignment P, cohesion, depth layer, size)
    -> normal states (Schooling / Feeding / Normal Swimming badges)
    -> hatchery alert states (sustained conditions, in video time):
         4A Surface Gasping        CRITICAL
         4B Bottom Sinking/Lethargy WARNING
         4C Wall-Pressing          CRITICAL
         4D Frantic Darting        CRITICAL
         2-Warn Feed Refusal       WARNING
    -> recommended hatchery actions shown on the UI.

Run from the project folder:
    streamlit run dashboard.py

Put your trained YOLOv8 weights next to this file as  best.pt
(or change the path in Settings).  Place config.toml inside a
folder named  .streamlit  so the 2 GB upload limit takes effect.

LOGO: put logo.png / logo.jpg next to this file, or paste your old
LOGO_B64 string back into the LOGO_B64 line below.

BASELINE NOTES
* Speeds are in body lengths per second (BL/s).  The baseline document gives
  both multiples and BL/s (0.40x = 3.0 BL/s, 2.50x = 20 BL/s), so 1.0x is
  about 7.5 BL/s.  Change "Baseline speed (1.0x)" in Settings to calibrate.
* Depth layers use y_norm = (fish centre y) / (frame height), so the camera
  must be a SIDE VIEW of the tank (top of image = water surface).
* Lux cannot be measured from video: use the "Daylight (>= 100 lux)" switch.
* Sustain times are in VIDEO seconds and are configurable (5 min, 1 min, ...).
"""
from __future__ import annotations

import base64
import math
import os
import shutil
import tempfile
import time
import traceback
import warnings
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# deep-sort-realtime imports pkg_resources, which prints a harmless deprecation warning
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*",
                        category=UserWarning)

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_FILE = os.path.join(BASE_DIR, "logo.png")   # header logo + browser-tab icon


def _page_icon():
    """logo.png as the browser-tab icon; falls back to a built-in icon."""
    if os.path.isfile(LOGO_FILE):
        try:
            from PIL import Image
            return Image.open(LOGO_FILE)
        except Exception:
            pass
    return ":material/set_meal:"


st.set_page_config(
    page_title="Milkfish Vision Monitor",
    page_icon=_page_icon(),
    layout="wide",
    initial_sidebar_state="auto",
)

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

# hatchery alert states (English reasons, used in CSV)
R_GASP = "surface gasping"
R_SINK = "bottom sinking / lethargy"
R_WALL = "wall-pressing"
R_DART = "frantic darting / whirling"
R_REFUSE = "feed refusal"
KINDS = ["gasp", "sink", "wall", "dart", "refusal"]
KIND_REASON = {"gasp": R_GASP, "sink": R_SINK, "wall": R_WALL,
               "dart": R_DART, "refusal": R_REFUSE}
KIND_SEV = {"gasp": "Critical", "sink": "Warning", "wall": "Critical",
            "dart": "Critical", "refusal": "Warning"}
SHORT_REASON = {R_GASP: "gasping", R_SINK: "sinking", R_WALL: "wall",
                R_DART: "darting", R_REFUSE: "no feeding"}

# thresholds that are fixed (not in the baseline table)
CONTRACT_RATIO = 0.92      # group radius shrinking -> "Converging" pattern
SCATTER_RATIO = 1.5        # group radius growing  -> "Scattering" pattern

# group swimming patterns
PATTERNS = ["Parallel", "Circular", "Converging", "Scattering",
            "Dispersed", "Resting", "Mixed"]
PAT_KEY = {p: "pat_" + p.lower() for p in PATTERNS}

# compass directions as seen on screen (image y axis points down)
ARROWS = ["\u2192", "\u2198", "\u2193", "\u2199", "\u2190", "\u2196", "\u2191", "\u2197"]
DIR_KEYS = ["dir_e", "dir_se", "dir_s", "dir_sw", "dir_w", "dir_nw", "dir_n", "dir_ne"]


def compass_idx(angle_deg: float) -> int:
    return int(round(angle_deg / 45.0)) % 8


# baseline colours: Schooling green, Feeding blue, Normal teal, Unusual red
BEH_BGR = {
    NORMAL: (166, 184, 20),
    SCHOOL: (120, 200, 80),
    FEED: (230, 170, 40),
    UNUSUAL: (60, 60, 235),
}
BEH_HEX = {
    NORMAL: "#14b8a6",
    SCHOOL: "#50c878",
    FEED: "#28aae6",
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
# Each entry is  key: (English, Hiligaynon).  Data in the CSV stays English.
# Recommendation texts use "|" to separate the numbered steps.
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
    # behaviors (normal states + unusual)
    "beh_normal": ("Normal Swimming", "Normal nga Paglangoy"),
    "beh_school": ("Schooling", "Pagtilipon (Schooling)"),
    "beh_feed": ("Feeding", "Pagkaon (Feeding)"),
    "beh_unusual": ("Unusual Movement Patterns", "Indi kinaandan nga Pagkilos"),
    "bdg_normal": ("NORMAL / TRANSITIONAL", "NORMAL / PAGBAG-O"),
    "bdg_school": ("HEALTHY BASELINE", "MAAYO NGA BASELINE"),
    "bdg_feed": ("ACTIVE FEEDING", "NAGAKAON"),
    "bdg_unusual": ("ALERT STATE", "KAHIMTANGAN NGA MAY PAHIBALO"),
    # swimming patterns
    "pat_parallel": ("Parallel (same direction)", "Pareho nga direksyon"),
    "pat_circular": ("Circular / milling", "Nagaligid"),
    "pat_converging": ("Converging", "Nagatipon sa isa ka lugar"),
    "pat_scattering": ("Scattering", "Kalit nga pagkalat"),
    "pat_dispersed": ("Dispersed", "Nagabulagbulag"),
    "pat_resting": ("Resting / stationary", "Nagapahuway"),
    "pat_mixed": ("Mixed", "Halo-halo"),
    # hatchery alert states
    "at_gasp": ("Surface gasping", "Pagsinghap sa ibabaw"),
    "at_sink": ("Bottom sinking / lethargy", "Pagtunod sa idalom / kaluya"),
    "at_wall": ("Wall-pressing", "Pagdikit sa dingding"),
    "at_dart": ("Frantic darting / whirling", "Kalit nga pagdalagan / pagpanguliling"),
    "at_refusal": ("Feed refusal", "Indi pagkaon"),
    "ttl_gasp": ("🚨 Surface Gasping / Potential Hypoxia",
                 "🚨 Pagsinghap sa Ibabaw / Posible nga Kulang sang Oxygen"),
    "ttl_sink": ("⚠️ Bottom Sinking & Lethargy Detected",
                 "⚠️ Nakita ang Pagtunod sa Idalom kag Kaluya"),
    "ttl_wall": ("🚨 Wall-Pressing & School Breakdown",
                 "🚨 Pagdikit sa Dingding kag Pagbungkag sang Grupo"),
    "ttl_dart": ("🚨 Frantic Erratic Darting / Whirling",
                 "🚨 Kalit kag Hubog nga Pagdalagan / Pagpanguliling"),
    "ttl_refusal": ("⚠️ Poor Feeding Response / Feed Refusal",
                    "⚠️ Dalumon nga Pagkaon / Indi Pagkaon"),
    "msg_gasp": ("Fry are crowding the surface layer with sluggish movement "
                 "(probable DO < 3.5-4.0 mg/L).",
                 "Nagatipon ang fry sa ibabaw nga bahin sang tubig kag luya ang "
                 "paglihok (posible nga DO < 3.5-4.0 mg/L)."),
    "msg_sink": ("Fry are drifting passively near the tank floor "
                 "(probable starvation or weak stock).",
                 "Ang fry nagalutaw lang malapit sa idalom sang tangke "
                 "(posible nga gutom ukon luya nga stock)."),
    "msg_wall": ("Fry have abandoned horizontal schooling and are pressing against "
                 "the tank wall/camera housing.",
                 "Gin-biyaan sang fry ang pahalang nga pagtilipon kag nagadikit "
                 "sa dingding sang tangke/camera."),
    "msg_dart": ("Extreme escape bursts and sharp uncoordinated turns detected "
                 "across the water column.",
                 "Nakita ang grabe nga pagdalagan nga pagtago kag kalit nga indi "
                 "magkaangay nga pagliko sa tanan nga kahaluman sang tubig."),
    "msg_refusal": ("Fry failed to initiate expected S-flexure feeding bursts after "
                    "feed was dispensed.",
                    "Wala nagsugod ang fry sang inaasahan nga S-flexure nga pagkaon "
                    "pagkatapos mahatag ang pagkaon."),
    # recommended hatchery actions ("|" separates the steps)
    "rec_gasp": (
        "Increase aeration immediately (boost blower pressure or drop emergency air stones).|"
        "Siphon tank bottom to remove dead rotifers and decaying microalgae.|"
        "Perform a 20-30% gentle water exchange with well-aerated, matched-salinity water.",
        "Dugangi dayon ang aeration (pabaslanon ang blower ukon butangan sang emergency "
        "nga air stone).|"
        "Siphon-a ang idalom sang tangke para makuha ang patay nga rotifer kag "
        "nagabulok nga microalgae.|"
        "Mag-ilis sang 20-30% sang tubig, mahinay lang, gamit ang tubig nga maayo ang "
        "aeration kag pareho ang salinity."),
    "rec_sink": (
        "Check gut fullness visually (look for distinct orange/dark guts after feeding).|"
        "Verify and enrich live feed (maintain 5-10 rotifers/mL or 1-3 Artemia/mL "
        "enriched with HUFA).|"
        "Siphon out moribund/dead fry to prevent bacterial buildup.",
        "Tan-awa kon busog ang tiyan (may kitaon nga orange/madulom nga tiyan pagkatapos "
        "magkaon).|"
        "Susiha kag pasustansyahi ang buhi nga pagkaon (5-10 ka rotifer/mL ukon "
        "1-3 ka Artemia/mL nga may HUFA).|"
        "Kuhaa ang malapit na mapatay/patay nga fry agod malikawan ang pagdamo sang "
        "bakterya."),
    "rec_wall": (
        "Halt any ongoing water exchange immediately.|"
        "Check temperature (26-30°C) and salinity (ensure changes do not exceed "
        "2-3 ppt/hour).|"
        "Dim harsh overhead lighting temporarily to reduce visual shock.",
        "Hunonga dayon ang nagapadayon nga pag-ilis sang tubig.|"
        "Susiha ang temperatura (26-30°C) kag salinity (indi dapat lapas sa 2-3 ppt "
        "kada oras ang pagbag-o).|"
        "Pabugnawa temporaryo ang masyado nga masiga nga suga sa ibabaw agod mahupay "
        "ang kahadlok."),
    "rec_dart": (
        "Eliminate physical disturbances (block sudden shadows, pump vibrations, or "
        "loud noises).|"
        "Test water for residual chlorine (apply sodium thiosulfate if detected).|"
        "If corkscrew whirling persists in isolated fry, quarantine the tank and screen "
        "for Viral Nervous Necrosis (VNN).",
        "Kuhaa ang mga kagamo (likawi ang kalit nga landong, pagpangurog sang pump, ukon "
        "makusog nga tunog).|"
        "Susiha ang tubig kon may residual chlorine (butangan sang sodium thiosulfate "
        "kon makita).|"
        "Kon padayon ang pagpanguliling sa pila ka fry, ibulag ang tangke kag ipa-screen "
        "para sa Viral Nervous Necrosis (VNN)."),
    "rec_refusal": (
        "Stop adding feed immediately to prevent ammonia spikes.|"
        "Check tank illumination (ensure >= 100-500 lux; milkfish fry are strictly "
        "visual feeders).|"
        "Test ammonia and nitrite levels before the next feeding cycle.",
        "Hunonga dayon ang pagdugang sang pagkaon agod indi mataas ang ammonia.|"
        "Susiha ang suga sa tangke (dapat >= 100-500 lux; ang bangus nga fry "
        "nagakaon lang kon makita ang pagkaon).|"
        "Sukata ang ammonia kag nitrite antes ang masunod nga pagpakaon."),
    "rec_irregular": ("Keep observing and confirm with water-quality readings.",
                      "Padayon nga obserbahi kag ikumpirma sa pagsukod sang kalidad "
                      "sang tubig."),
    "sum_rec_note": (
        "Recommendations are guidance based on behavior indicators only. Confirm with "
        "water-quality readings and a physical inspection of the fish.",
        "Ang mga rekomendasyon giya lamang nga gikan sa mga indikasyon sang batasan. "
        "Ikumpirma sa pagsukod sang kalidad sang tubig kag pisikal nga pag-usisa sa isda."),
    # status log (info only, no alert)
    "k_notes": ("Status log", "Talaan sang kahimtangan"),
    "no_notes": ("No events yet", "Wala pa sing hitabo"),
    "note_feed_start": ("Feeding started: S-flexure strikes detected.",
                        "Nagsugod ang pagkaon: nakita ang S-flexure nga pagkaon."),
    "note_feed_end": ("Feeding finished. Duration: {d}.",
                      "Natapos ang pagkaon. Kalawigon: {d}."),
    "note_satiation": ("✅ Satiation reached: fry resumed mid-water horizontal schooling.",
                       "✅ Busog na: nagbalik ang fry sa pahalang nga pagtilipon sa tunga "
                       "sang tubig."),
    # baseline monitor
    "k_monitor": ("Baseline monitor", "Monitor sang baseline"),
    "mon_state": ("Condition", "Kahimtangan"),
    "mon_live": ("Live values", "Karon nga mga bili"),
    "mon_status": ("Status", "Estado"),
    "mon_ok": ("OK", "Maayo"),
    "mon_watch": ("watching {e} / {n} s", "ginabantayan {e} / {n} s"),
    "mon_alert": ("ALERT", "PAHIBALO"),
    "mon_na": ("n/a (feed time not set)", "wala (wala natalana ang oras sang pagkaon)"),
    "mon_fed": ("feeding seen: {v}", "may pagkaon nga nakita: {v}"),
    "yes": ("yes", "huo"),
    "no": ("no", "indi"),
    "mon_gasp_fmt": ("surface {a}% | {b}x speed | P {c}",
                     "ibabaw {a}% | {b}x kadasig | P {c}"),
    "mon_sink_fmt": ("bottom {a}% | {b}x speed | P {c}",
                     "idalom {a}% | {b}x kadasig | P {c}"),
    "mon_wall_fmt": ("oversized {a}% | P {c}", "daku nga larawan {a}% | P {c}"),
    "mon_dart_fmt": ("{b}x speed | P {c} | sharp turns {a}%",
                     "{b}x kadasig | P {c} | kalit nga liko {a}%"),
    # dashboard cards
    "k_fish_detected": ("Fish detected", "Isda nga nakita"),
    "k_pending": ("awaiting ID", "ginahulat ang ID"),
    "k_est_fish": ("Estimated fish in tank", "Estimado nga ihap sang isda sa tangke"),
    "k_unique_ids": ("Unique IDs", "Lain-lain nga mga ID"),
    "k_avg_speed": ("Avg swimming speed", "Average nga kadasig sang paglangoy"),
    "k_dominant": ("Dominant behavior", "Pinakamadamo nga batasan"),
    "k_state": ("Group state", "Kahimtangan sang grupo"),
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
    "sum_title": ("Overall observation result", "Kabilugan nga resulta sang obserbasyon"),
    "sum_partial": ("partial: analysis stopped before the end of the video",
                    "bahin lang: nahunong ang analisis antes matapos ang video"),
    "sum_est_fish": ("Estimated fish in tank", "Estimado nga ihap sang isda sa tangke"),
    "sum_events": ("Unusual events", "Indi kinaandan nga hitabo"),
    "sum_v_ok": ("Normal: no hatchery alert condition was observed.",
                 "Normal: wala sing natalupangdan nga kondisyon nga may pahibalo."),
    "sum_v_watch": ("Minor irregularities were observed. Review the alert log.",
                    "May gagmay nga indi regular nga natalupangdan. Tan-awa ang log sang pahibalo."),
    "sum_v_attn": ("Attention needed: a critical hatchery condition was observed.",
                   "Kinahanglan sang atensyon: may kritikal nga kondisyon sa hatchery nga natalupangdan."),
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
    "k_fish": ("Fish (ID)", "Isda (ID)"),
    "k_unusual": ("Unusual movement", "Indi kinaandan nga pagkilos"),
    "no_unusual": ("None observed", "Wala natalupangdan"),
    "k_unusual_log": ("Unusual movement log", "Talaan sang indi kinaandan nga pagkilos"),
    "ev_events": ("events", "ka hitabo"),
    "ev_ongoing": ("ongoing", "nagapadayon"),
    "ev_ended": ("ended", "natapos"),
    "ev_status": ("Status", "Kahimtangan"),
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
    "sub_speed": ("Mean speed (body lengths / s) and group alignment P",
                  "Average nga kadasig (kadako sang lawas / s) kag pag-alinyar sang grupo P"),
    "sub_depth": ("Depth layers and oversized fish (% of fish)",
                  "Kahaluman sang tubig kag daku nga larawan (% sang isda)"),
    "col_surface": ("Surface layer (%)", "Ibabaw nga bahin (%)"),
    "col_bottom": ("Bottom layer (%)", "Idalom nga bahin (%)"),
    "col_over": ("Oversized foreground (%)", "Daku nga foreground (%)"),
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
    "ac_title": ("Alert", "Pahibalo"),
    "ac_fish_ids": ("Fish IDs", "ID sang isda"),
    "ac_affected": ("Affected", "Naapektuhan"),
    "ac_message": ("Message", "Mensahe"),
    "ac_logged": ("Logged at", "Natala sang"),
    "sev_critical": ("Critical", "Kritikal"),
    "sev_warning": ("Warning", "Pahimangno"),
    # settings
    "s_tab1": ("Model and detection", "Model kag pagpangita"),
    "s_tab2": ("Preprocessing and tracking", "Preprocessing kag pagsubay"),
    "s_tab3": ("Hatchery baseline", "Baseline sang hatchery"),
    "s_tab4": ("Feeding and alerts", "Pagpakaon kag mga pahibalo"),
    "s_caption": (
        "Thresholds follow the hatchery baseline for milkfish fry. Calibrate the "
        "baseline speed and layers against your own reference footage of normal "
        "swimming before drawing conclusions.",
        "Ang mga threshold nagasunod sa baseline sang hatchery para sa bangus nga fry. "
        "I-calibrate ang baseline nga kadasig kag mga layer sa imo kaugalingon nga "
        "reference footage sang normal nga paglangoy antes maghimo sang konklusyon."),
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
    "s_bl_caption": ("BL = body lengths, so speeds do not depend on camera zoom. "
                     "Depth layers assume a side-view camera (top of image = water surface).",
                     "BL = kadako sang lawas, gani indi nagadepende ang kadasig sa "
                     "zoom sang camera. Ang mga layer sang kahaluman nagapasubad nga "
                     "side-view ang camera (ibabaw sang imahe = ibabaw sang tubig)."),
    "s_general": ("General", "Kabilugan"),
    "s_baseline": ("Baseline speed = 1.0x (BL/s)", "Baseline nga kadasig = 1.0x (BL/s)"),
    "s_daylight": ("Daylight (>= 100 lux) during this video",
                   "Adlaw (>= 100 lux) sa sini nga video"),
    "s_daylight_help": ("Needed for the wall-pressing alert. Switch off for night "
                        "or dim recordings (dispersed resting is normal at < 10 lux).",
                        "Kinahanglan para sa pahibalo sang pagdikit sa dingding. Patya "
                        "para sa gabii ukon madulom nga video (normal ang pagbulagbulag "
                        "kon < 10 lux)."),
    "s_min_move": ("Stationary below (BL/s)", "Wala nagakilos kon sa idalom sang (BL/s)"),
    "s_school_dist": ("Schooling neighbor distance (BL)",
                      "Distansya sang kaingod sa pagtilipon (BL)"),
    "s_school_angle": ("Schooling heading tolerance (degrees)",
                       "Tolerance sang direksyon sa pagtilipon (degree)"),
    "s_school_min": ("Minimum fish in a school / for group alerts",
                     "Pinakamenos nga isda sa grupo / para sa pahibalo sang grupo"),
    "s_school_pol": ("Group alignment threshold (schooling)",
                     "Threshold sang pag-alinyar sang grupo (schooling)"),
    "s_h_gasp": ("4A Surface gasping (CRITICAL)", "4A Pagsinghap sa ibabaw (KRITIKAL)"),
    "s_h_sink": ("4B Bottom sinking / lethargy (WARNING)",
                 "4B Pagtunod sa idalom / kaluya (PAHIMANGNO)"),
    "s_h_wall": ("4C Wall-pressing (CRITICAL)", "4C Pagdikit sa dingding (KRITIKAL)"),
    "s_h_dart": ("4D Frantic darting / whirling (CRITICAL)",
                 "4D Kalit nga pagdalagan / pagpanguliling (KRITIKAL)"),
    "s_surface_y": ("Surface layer: y_norm below", "Ibabaw nga layer: y_norm sa idalom sang"),
    "s_bottom_y": ("Bottom layer: y_norm above", "Idalom nga layer: y_norm sobra sa"),
    "s_frac": ("Share of fish above this triggers", "Bahin sang isda nga magpa-trigger"),
    "s_speed_x": ("Speed below (x baseline)", "Kadasig sa idalom sang (x baseline)"),
    "s_pol_lt": ("Group alignment P below", "Pag-alinyar sang grupo P sa idalom sang"),
    "s_sustain": ("Must persist for (video seconds)",
                  "Dapat magpadayon sa sulod sang (segundo sang video)"),
    "s_wall_size": ("Oversized fish: length above (x median)",
                    "Daku nga larawan: kalawigon sobra sa (x median)"),
    "s_dart_speed": ("Mean speed above (x baseline)", "Average nga kadasig sobra sa (x baseline)"),
    "s_dart_turn": ("Sharp turn angle (degrees)", "Anggulo sang kalit nga liko (degree)"),
    "s_dart_turn_frac": ("Share of fish making sharp turns",
                         "Bahin sang isda nga nagakalit sang liko"),
    "s_feed_known": ("Feed was dispensed in this video (feed logged)",
                     "May gin-hatag nga pagkaon sa sini nga video (natala ang pagkaon)"),
    "s_feed_start": ("Feed dispensed at (video s)", "Oras sang paghatag sang pagkaon (video s)"),
    "s_refuse_min": ("Feed refusal: wait after feeding (video minutes)",
                     "Indi pagkaon: paghulat pagkatapos hatagan (minuto sang video)"),
    "s_feed_lo": ("Feeding speed from (x baseline)", "Kadasig sang pagkaon halin sa (x baseline)"),
    "s_feed_hi": ("Feeding speed up to (x baseline)", "Kadasig sang pagkaon tubtob sa (x baseline)"),
    "s_feed_nnd": ("Feeding nearest-neighbor distance up to (BL)",
                   "Distansya sang pinakaluyo nga kaingod tubtob sa (BL)"),
    "s_alerts_head": ("Alerts", "Mga pahibalo"),
    "s_alert_cd": ("Cooldown between repeated alerts (video seconds)",
                   "Paghulat sa tunga sang liwat nga pahibalo (segundo sang video)"),
    "s_restore": ("Restore defaults", "Ibalik ang default"),
}

BEH_KEY = {NORMAL: "beh_normal", SCHOOL: "beh_school",
           FEED: "beh_feed", UNUSUAL: "beh_unusual"}
BADGE_KEY = {NORMAL: "bdg_normal", SCHOOL: "bdg_school",
             FEED: "bdg_feed", UNUSUAL: "bdg_unusual"}
REASON_KEYS = {R_GASP: "at_gasp", R_SINK: "at_sink", R_WALL: "at_wall",
               R_DART: "at_dart", R_REFUSE: "at_refusal"}
REC_KEYS = {R_GASP: "rec_gasp", R_SINK: "rec_sink", R_WALL: "rec_wall",
            R_DART: "rec_dart", R_REFUSE: "rec_refusal"}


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


def rec_steps(reason: str, html: bool = True, english: bool = False) -> str:
    """Numbered recommended hatchery actions for one alert state."""
    key = REC_KEYS.get(reason, "rec_irregular")
    raw = TR[key][0] if english else T(key)
    parts = [f"{i}. {p.strip()}" for i, p in enumerate(raw.split("|"), 1)]
    return ("<br>" if html else " ").join(parts)


def alert_rec_text(a: dict, html: bool = False) -> str:
    return rec_steps(a.get("reasons", ""), html=html)


def alert_title(a: dict) -> str:
    return T("ttl_" + a.get("type", "gasp"))


def alert_text(a: dict) -> str:
    return T("msg_" + a.get("type", "gasp"))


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
    # general movement / schooling (BL = body lengths)
    "baseline_speed": 7.5,      # 1.0x baseline in BL/s (0.40x = 3.0, 2.50x = 20)
    "daylight": True,           # >= 100 lux
    "min_move": 0.30,
    "school_dist": 3.0,
    "school_angle": 35,
    "school_min": 3,
    "school_pol": 0.60,
    # depth layers (y_norm = y / frame height, side view)
    "surface_y": 0.15,
    "bottom_y": 0.85,
    # 4A surface gasping
    "gasp_frac": 0.15,
    "gasp_speed_x": 0.40,
    "gasp_pol": 0.35,
    "gasp_sec": 300,
    # 4B bottom sinking / lethargy
    "sink_frac": 0.10,
    "sink_speed_x": 0.30,
    "sink_pol": 0.30,
    "sink_sec": 60,
    # 4C wall-pressing
    "wall_size_x": 2.2,
    "wall_frac": 0.15,
    "wall_pol": 0.30,
    "wall_sec": 10,
    # 4D frantic darting / whirling
    "dart_speed_x": 2.50,
    "dart_pol": 0.25,
    "dart_turn": 90,
    "dart_turn_frac": 0.25,
    "dart_sec": 10,
    # feeding
    "feed_enabled": False,
    "feed_start": 0.0,
    "refuse_min": 15.0,
    "feed_speed_lo": 1.35,
    "feed_speed_hi": 2.20,
    "feed_nnd": 0.80,
    # alerts
    "alert_cooldown": 60,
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
        self.still_since = None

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

        if self.n >= 2 and self.spd_s < cfg["min_move"]:
            if self.still_since is None:
                self.still_since = t_sec
        elif self.n >= 2:
            self.still_since = None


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
        self.behavior_counts = Counter()
        self.peak = 0
        self.work_size = (0, 0)
        self.bg = None
        self.alias = {}               # new DeepSORT id -> reused old fish id
        self.events = []              # persistent unusual-movement log
        # baseline state machines
        self.since = {}               # kind -> video time the condition started
        self.last_true = {}           # kind -> last video time the condition was true
        self.last_alert = {}          # kind -> last alert video time
        self.monitor = []             # live rows for the baseline monitor card
        # feeding
        self.feed_seen = False
        self.refusal_alerted = False
        self.feed_ep = None           # [t0, t1, noted]
        self.feed_episodes = []
        self.await_sat = False
        self.notes = []               # info-only status log (no alert)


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
    kw = dict(embedder="mobilenet", bgr=True, embedder_gpu=gpu, **common)
    try:                         # newer deep-sort-realtime replaced 'half' by 'quantize'
        import inspect
        if "quantize" not in inspect.signature(DeepSort.__init__).parameters:
            kw["half"] = gpu     # older versions still need 'half'
    except Exception:
        pass
    return DeepSort(**kw)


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
def make_alert(kind, sev, t_sec, ids, affected):
    """Alert record. Text fields are English (CSV); the UI translates by 'type'."""
    reason = KIND_REASON[kind]
    return dict(type=kind, video_time=fmt_t(t_sec), time_s=round(t_sec, 2),
                severity=sev, fish_ids=", ".join(str(i) for i in ids),
                affected=affected, reasons=reason,
                title=TR["ttl_" + kind][0], message=TR["msg_" + kind][0],
                recommendation=rec_steps(reason, html=False, english=True),
                logged_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def make_note(t_sec, key, **kw):
    return dict(time_s=round(t_sec, 2), video_time=fmt_t(t_sec), key=key, kw=kw)


def sustain(A, key, cond, t_sec, need, grace=3.0):
    """True once `cond` has held for `need` video seconds (gaps up to `grace` s allowed)."""
    st0 = A.since.get(key)
    if cond:
        A.last_true[key] = t_sec
        if st0 is None:
            A.since[key] = st0 = t_sec
    elif st0 is not None and t_sec - A.last_true.get(key, t_sec) > grace:
        A.since[key] = st0 = None
    elapsed = 0.0 if st0 is None else t_sec - st0
    return (st0 is not None and elapsed >= need), elapsed


def analyze_frame(frame, idx, A: Analysis, model, cfg, fps, dt):
    """CLAHE -> YOLOv8 -> DeepSORT -> normal states / hatchery baseline alerts."""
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
    ratio = 1.0
    P = np.zeros((0, 2))
    BL = np.ones(0)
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
            if n_headed >= 2:           # group alignment P (polarization)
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

    mean_spd = float(spd.mean()) if n else 0.0
    n_active = int(act_mask.sum())
    n_inactive = n - n_active
    valid_c = ~np.isnan(cosc)
    away_frac = float((cosc[valid_c] < -0.3).mean()) if valid_c.any() else 0.0

    # =======================================================================
    # HATCHERY BASELINE METRICS
    # =======================================================================
    base = max(float(cfg["baseline_speed"]), 0.1)        # 1.0x speed in BL/s
    mean_x = mean_spd / base
    enough = n >= max(2, int(cfg["school_min"]))
    ynorm = (P[:, 1] / max(h, 1)) if n else np.zeros(0)  # 0 = surface, 1 = bottom
    surf = ynorm < cfg["surface_y"]
    bott = ynorm > cfg["bottom_y"]
    f_surf = float(surf.mean()) if n else 0.0
    f_bott = float(bott.mean()) if n else 0.0
    spd_surf = float(spd[surf].mean()) if surf.any() else 0.0
    spd_bott = float(spd[bott].mean()) if bott.any() else 0.0
    med_bl = float(np.median(BL)) if n else 1.0
    over = BL > cfg["wall_size_x"] * med_bl               # oversized foreground
    f_over = float(over.mean()) if n else 0.0
    sharp = np.array([max(list(t.turns)[-5:] or [0.0]) >= cfg["dart_turn"] for t in act],
                     dtype=bool) if n else np.zeros(0, bool)
    f_sharp = float(sharp.mean()) if n else 0.0
    bands = np.digitize(ynorm, [1 / 3, 2 / 3]) if n else np.zeros(0, int)
    all_depths = bool(n and len(set(bands.tolist())) == 3)  # fish in top, middle and bottom

    # feeding window (feed logged): used to suppress the wall-pressing alert
    feed_window = bool(cfg["feed_enabled"] and cfg["feed_start"] <= t_sec
                       <= cfg["feed_start"] + cfg["refuse_min"] * 60.0)
    # Feeding state: speed 1.35x-2.20x baseline and NND <= 0.80 BL
    feeding_now = bool(
        n >= 2 and cfg["feed_speed_lo"] * base <= mean_spd <= cfg["feed_speed_hi"] * base
        and nn_bl <= cfg["feed_nnd"]
        and (not cfg["feed_enabled"] or t_sec >= cfg["feed_start"]))

    live = {
        "gasp": bool(enough and f_surf > cfg["gasp_frac"]
                     and spd_surf < cfg["gasp_speed_x"] * base and pol < cfg["gasp_pol"]),
        "sink": bool(enough and f_bott > cfg["sink_frac"]
                     and spd_bott < cfg["sink_speed_x"] * base and pol < cfg["sink_pol"]),
        "wall": bool(enough and cfg["daylight"] and not feed_window
                     and f_over > cfg["wall_frac"] and pol < cfg["wall_pol"]),
        "dart": bool(enough and mean_spd > cfg["dart_speed_x"] * base
                     and pol < cfg["dart_pol"] and f_sharp >= cfg["dart_turn_frac"]
                     and all_depths),
    }
    need = {"gasp": cfg["gasp_sec"], "sink": cfg["sink_sec"],
            "wall": cfg["wall_sec"], "dart": cfg["dart_sec"]}
    conf, elapsed = {}, {}
    for k in ("gasp", "sink", "wall", "dart"):
        conf[k], elapsed[k] = sustain(A, k, live[k], t_sec, need[k])

    # ---- behavior classification per fish
    counts = Counter()
    for i, t in enumerate(act):
        reason = ""
        if conf["dart"] and (sharp[i] or t.speed >= cfg["dart_speed_x"] * base):
            reason = R_DART
        elif conf["wall"] and over[i]:
            reason = R_WALL
        elif conf["gasp"] and surf[i] and t.speed < cfg["gasp_speed_x"] * base:
            reason = R_GASP
        elif conf["sink"] and bott[i] and t.speed < cfg["sink_speed_x"] * base:
            reason = R_SINK
        t.reason = reason

        if reason:
            raw = UNUSUAL
        elif feeding_now and t.speed >= cfg["feed_speed_lo"] * base:
            raw = FEED
        elif is_school[i]:
            raw = SCHOOL
        else:
            raw = NORMAL
        t.raw_labels.append(raw)
        if raw == UNUSUAL:
            t.label = UNUSUAL
        else:
            rl = [x for x in t.raw_labels if x != UNUSUAL] or [raw]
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

    # group state badge: Alert > Feeding > Schooling > Normal swimming
    if any(conf.values()) or n_unusual:
        gstate = UNUSUAL
    elif feeding_now:
        gstate = FEED
    elif n and float(is_school.mean()) >= 0.5:
        gstate = SCHOOL
    else:
        gstate = NORMAL

    # ---- feeding episodes + info-only status log
    if feeding_now:
        if A.feed_ep is None:
            A.feed_ep = [t_sec, t_sec, False]
        A.feed_ep[1] = t_sec
        A.feed_seen = True
        if not A.feed_ep[2] and A.feed_ep[1] - A.feed_ep[0] >= 3.0:
            A.feed_ep[2] = True
            A.notes.append(make_note(A.feed_ep[0], "note_feed_start"))
    elif A.feed_ep is not None and t_sec - A.feed_ep[1] >= 10.0:
        if A.feed_ep[2]:
            A.feed_episodes.append((A.feed_ep[0], A.feed_ep[1]))
            A.notes.append(make_note(A.feed_ep[1], "note_feed_end",
                                     d=f"{A.feed_ep[1] - A.feed_ep[0]:.0f} s"))
            A.await_sat = True
        A.feed_ep = None
    if (A.await_sat and enough and pol >= cfg["school_pol"]
            and f_surf <= cfg["gasp_frac"] and f_bott <= cfg["sink_frac"]
            and not any(conf.values())):
        A.notes.append(make_note(t_sec, "note_satiation"))
        A.await_sat = False

    # ---- swimming pattern of the whole group (smoothed over 5 frames)
    if n < 2:
        raw_pat = "-"
    elif ratio >= SCATTER_RATIO and away_frac >= 0.5:
        raw_pat = "Scattering"
    elif n_active / n < 0.2:
        raw_pat = "Resting"
    elif ratio < CONTRACT_RATIO and pol < cfg["school_pol"]:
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

    row = dict(time_s=round(t_sec, 2), frame=idx, fish_count=n_det,
               tracked=n, pending=len(pending),
               active=n_active, inactive=n_inactive,
               mean_speed_bls=round(mean_spd, 3), speed_x=round(mean_x, 3),
               alignment=round(pol, 3),
               cohesion=round(cohesion * 100, 1), nn_dist_bl=round(nn_bl, 3),
               surface_pct=round(f_surf * 100, 1), bottom_pct=round(f_bott * 100, 1),
               oversized_pct=round(f_over * 100, 1), sharp_turn_pct=round(f_sharp * 100, 1),
               pattern=pattern, direction=dkey, state=gstate,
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
    for k in ("dart", "wall", "gasp", "sink"):
        if conf[k] and t_sec - A.last_alert.get(k, -1e9) >= cfg["alert_cooldown"]:
            ids = [t.id for t in act if t.reason == KIND_REASON[k]] or [t.id for t in act]
            new_alerts.append(make_alert(k, KIND_SEV[k], t_sec, ids, f"{len(ids)}/{n}"))
            A.last_alert[k] = t_sec

    # 2-Warn feed refusal: feed logged, but no Feeding state within the wait time
    ref_met = bool(cfg["feed_enabled"] and t_sec >= cfg["feed_start"] and not A.feed_seen)
    ref_el = max(0.0, t_sec - cfg["feed_start"]) if ref_met else 0.0
    ref_need = cfg["refuse_min"] * 60.0
    if ref_met and not A.refusal_alerted and ref_el >= ref_need:
        ids = [t.id for t in act]
        new_alerts.append(make_alert("refusal", KIND_SEV["refusal"], t_sec, ids,
                                     f"{n}/{n}"))
        A.refusal_alerted = True
        A.events.append({"reason": R_REFUSE, "ids": set(ids), "t0": t_sec, "t1": t_sec})
    A.alerts.extend(new_alerts)

    # ---- live rows for the baseline monitor card
    pc = f"{pol:.2f}"
    A.monitor = [
        ("gasp", live["gasp"], elapsed["gasp"], need["gasp"], conf["gasp"],
         ("mon_gasp_fmt", dict(a=f"{f_surf * 100:.0f}", b=f"{spd_surf / base:.2f}", c=pc))),
        ("sink", live["sink"], elapsed["sink"], need["sink"], conf["sink"],
         ("mon_sink_fmt", dict(a=f"{f_bott * 100:.0f}", b=f"{spd_bott / base:.2f}", c=pc))),
        ("wall", live["wall"], elapsed["wall"], need["wall"], conf["wall"],
         ("mon_wall_fmt", dict(a=f"{f_over * 100:.0f}", b="", c=pc))),
        ("dart", live["dart"], elapsed["dart"], need["dart"], conf["dart"],
         ("mon_dart_fmt", dict(a=f"{f_sharp * 100:.0f}", b=f"{mean_x:.2f}", c=pc))),
        ("refusal", ref_met, ref_el, ref_need, A.refusal_alerted,
         ("mon_fed", dict(v=("yes" if A.feed_seen else "no")))
         if cfg["feed_enabled"] else ("mon_na", {})),
    ]

    # ---- annotate
    out = frame.copy()
    scale = max(0.5, w / 1280.0 * 0.9)
    for yy in (cfg["surface_y"], cfg["bottom_y"]):          # depth layer guides
        y_px = int(h * yy)
        for x0 in range(0, w, 24):
            cv2.line(out, (x0, y_px), (min(w, x0 + 10), y_px), (150, 150, 150), 1)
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
LOGO_B64 = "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"

_FALLBACK_LOGO = (
    "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='%2314b8a6'/>"
    "<path d='M10 32c8-12 24-14 36-4l8-6v20l-8-6c-12 10-28 8-36-4z' fill='white'/>"
    "<circle cx='22' cy='29' r='2' fill='%2314b8a6'/></svg>")


def logo_uri(accent: str = "") -> str:
    """Header logo: logo.png next to dashboard.py, else the embedded copy."""
    for path, mime in ((LOGO_FILE, "image/png"),
                       (os.path.join(BASE_DIR, "logo.jpg"), "image/jpeg"),
                       (os.path.join(BASE_DIR, "logo.jpeg"), "image/jpeg")):
        if os.path.isfile(path):
            try:
                with open(path, "rb") as f:
                    return f"data:{mime};base64," + base64.b64encode(f.read()).decode()
            except OSError:
                pass
    if LOGO_B64:
        return "data:image/png;base64," + LOGO_B64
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
/* hide Streamlit's running figure and Deploy button (keep Stop) */
[data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"],
.stDeployButton{display:none !important;}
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
.alertcard .ttl2{color:__TEXT__;font-size:.94rem;font-weight:600;margin-top:6px;}
.alertcard .m{color:__TEXT__;font-size:.88rem;margin-top:4px;}
.alertcard .t{color:__MUTED__;font-size:.74rem;}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.62rem;
  font-weight:700;letter-spacing:.06em;color:#fff;margin-left:6px;vertical-align:middle;}
.mstat{font-weight:600;}
.mstat.alert{color:#b42318;}
.mstat.watch{color:#a15c00;}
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


def state_badge(b: str) -> str:
    """Group state with its coloured badge (Green / Blue / Teal / Red)."""
    return (f'<span class="dot" style="background:{BEH_HEX[b]}"></span>{beh(b)}'
            f'<span class="badge" style="background:{BEH_HEX[b]}">{T(BADGE_KEY[b])}</span>')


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
        rec = rec_steps(e["reason"]) if e["reason"] in REC_KEYS else ""
        rows.append([span, status, f'<span class="wrap" style="min-width:150px">{name}</span>',
                     id_txt, f'<span class="wrap">{rec}</span>'])
    table = ('<div class="tblwrap" style="max-height:340px">' + mini_table(
        [T("ac_video_time"), T("ev_status"), T("col_reason"), T("col_ids"), T("rec_label")],
        rows) + "</div>")
    return f'<div class="card alert"><div class="k">{head}</div>{table}</div>'


def monitor_card_html(A: Analysis) -> str:
    """Live view of every baseline condition: values, timer and status."""
    if not A.monitor:
        return ""
    rows = []
    for kind, met, el, need, confirmed, (fk, fkw) in A.monitor:
        live_txt = T(fk, **fkw)
        if confirmed:
            stt = f'<span class="mstat alert">{T("mon_alert")}</span>'
        elif met and need > 0 and fk != "mon_na":
            stt = f'<span class="mstat watch">{T("mon_watch", e=f"{el:.0f}", n=f"{need:.0f}")}</span>'
        else:
            stt = T("mon_ok") if fk != "mon_na" else "-"
        name = T("at_" + kind)
        rows.append([f'<span class="wrap" style="min-width:140px">{name}</span>',
                     f'<span class="wrap" style="min-width:200px">{live_txt}</span>', stt])
    table = ('<div class="tblwrap" style="max-height:260px">' + mini_table(
        [T("mon_state"), T("mon_live"), T("mon_status")], rows) + "</div>")
    return f'<div class="card"><div class="k">{T("k_monitor")}</div>{table}</div>'


def notes_card_html(A: Analysis) -> str:
    """Info-only status log (feeding started/ended, satiation reached)."""
    if not A.notes:
        return (f'<div class="card"><div class="k">{T("k_notes")}</div>'
                f'<div class="v sm ok">{T("no_notes")}</div></div>')
    lines = "".join(f'<div class="d"><b>{n["video_time"]}</b> {T(n["key"], **n["kw"])}</div>'
                    for n in reversed(A.notes[-8:]))
    return f'<div class="card"><div class="k">{T("k_notes")}</div>{lines}</div>'


def live_cards_html(A: Analysis) -> str:
    last = A.timeline[-1] if A.timeline else None
    cur = last["fish_count"] if last else "-"
    pend = last.get("pending", 0) if last else 0
    sub = f'{pend} {T("k_pending")}' if pend else ""
    spd = f'{last["mean_speed_bls"]:.2f} BL/s' if last else "-"
    gst = state_badge(last["state"]) if last else "-"
    act = last["active"] if last else "-"
    ina = last["inactive"] if last else "-"
    coh = f'{last["cohesion"]:.0f}%' if last else "-"
    return ('<div class="grid4">'
            + card(T("k_fish_detected"), cur, sub=sub) + card(T("k_active"), act)
            + card(T("k_inactive"), ina) + card(T("k_cohesion"), coh)
            + '</div><div class="grid3">'
            + card(T("k_unique_ids"), len(A.tracks)) + card(T("k_avg_speed"), spd)
            + card(T("k_state"), gst, True)
            + '</div><div class="grid2">' + monitor_card_html(A) + notes_card_html(A)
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

    by_type = Counter(a.get("type", "gasp") for a in A.alerts)

    def ids_txt(ids):
        ids = sorted(ids)
        return ", ".join(f"#{i}" for i in ids[:10]) + (" ..." if len(ids) > 10 else "")

    def wrap(x):
        return f'<span class="wrap">{x}</span>'

    agg = {}
    for t in A.tracks.values():
        for r in t.reason_counts:
            agg.setdefault(r, []).append(t.id)
    for a in A.alerts:                      # group-level states with no per-fish label
        r = a.get("reasons", "")
        if r == R_REFUSE:
            agg.setdefault(r, [])
    rrows = [[T(REASON_KEYS[r]) if r in REASON_KEYS else r,
              len(ids) if ids else "-", ids_txt(ids) if ids else "",
              wrap(rec_steps(r) if r in REC_KEYS else "")]
             for r, ids in sorted(agg.items(), key=lambda kv: -len(kv[1]))]
    none_row = [[T("sum_none"), "", "", ""]]

    brows = [[beh_dot(b), f"{share[b]:.1f}"] for b in BEHAVIORS]
    prows = [[pat(p), f"{100.0 * A.pattern_counts[p] / max(sum(A.pattern_counts.values()), 1):.1f}"]
             for p in PATTERNS if A.pattern_counts[p]] or [["-", ""]]
    arows = [[T("at_" + k), by_type[k]] for k in KINDS]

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
    st.markdown('<div class="grid1">' + summary_pattern_card_html(A) + notes_card_html(A)
                + "</div>", unsafe_allow_html=True)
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
            st.toast(f"{sev_label(alert['severity'])}: {alert_title(alert)}", icon=icon)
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
        st.subheader(T("sub_depth"))
        st.line_chart(df.set_index("time_s")[["surface_pct", "bottom_pct", "oversized_pct"]]
                      .rename(columns={"surface_pct": T("col_surface"),
                                       "bottom_pct": T("col_bottom"),
                                       "oversized_pct": T("col_over")}))
    with c6:
        st.subheader(T("sub_active"))
        st.line_chart(df.set_index("time_s")[["active", "inactive"]]
                      .rename(columns={"active": T("k_active"),
                                       "inactive": T("k_inactive")}))

    c7, _c8 = st.columns(2)
    with c7:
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
        st.markdown(notes_card_html(A), unsafe_allow_html=True)
        return
    for a in reversed(A.alerts[-5:]):
        st.markdown(
            f'<div class="alertcard {a["severity"]}"><span class="sev {a["severity"]}">'
            f'{sev_label(a["severity"])}</span> &nbsp;<span class="t">'
            f'{T("al_video")} {a["video_time"]}'
            f' | {T("al_fish")} {a["fish_ids"]} ({a["affected"]})'
            f' | {T("al_logged")} {a["logged_at"]}</span>'
            f'<div class="ttl2">{alert_title(a)}</div>'
            f'<div class="m">{alert_text(a)}</div>'
            f'<div class="rec"><b>{T("rec_label")}:</b><br>{alert_rec_text(a, html=True)}</div></div>',
            unsafe_allow_html=True)
    st.markdown(notes_card_html(A), unsafe_allow_html=True)
    st.write("")
    sev = st.multiselect(T("al_filter"), ["Critical", "Warning"],
                         default=["Critical", "Warning"], format_func=sev_label)
    adf = pd.DataFrame(A.alerts)                          # English, used for CSV
    adf = adf[adf["severity"].isin(sev)]
    show = adf[["video_time", "severity", "title", "fish_ids", "affected", "message",
                "recommendation", "logged_at"]].copy()
    recs = adf.to_dict("records")
    show["severity"] = show["severity"].map(sev_label)
    show["title"] = [alert_title(r) for r in recs]
    show["message"] = [alert_text(r) for r in recs]
    show["recommendation"] = [alert_rec_text(r) for r in recs]
    show = show.rename(columns={"video_time": T("ac_video_time"),
                                "severity": T("ac_severity"),
                                "title": T("ac_title"),
                                "fish_ids": T("ac_fish_ids"),
                                "affected": T("ac_affected"),
                                "message": T("ac_message"),
                                "recommendation": T("rec_label"),
                                "logged_at": T("ac_logged")})
    st.dataframe(show, hide_index=True, **WIDE)
    st.download_button(T("dl_alerts"), adf.to_csv(index=False).encode(),
                       "milkfish_alerts.csv", "text/csv")


def _state_sliders(prefix: str, frac=True, speed=True, pol=True):
    """Shared sliders of one baseline state (frac / speed / P)."""
    if frac:
        st.slider(T("s_frac"), 0.05, 0.60, step=0.05, key=f"{prefix}_frac")
    if speed:
        st.slider(T("s_speed_x"), 0.05, 1.00, step=0.05, key=f"{prefix}_speed_x")
    if pol:
        st.slider(T("s_pol_lt"), 0.05, 0.90, step=0.05, key=f"{prefix}_pol")


def page_settings(cfg):
    header("Settings")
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
        st.markdown(f"**{T('s_general')}**")
        st.slider(T("s_baseline"), 1.0, 30.0, step=0.5, key="baseline_speed")
        st.toggle(T("s_daylight"), key="daylight", help=T("s_daylight_help"))
        st.slider(T("s_min_move"), 0.0, 2.0, step=0.05, key="min_move")
        st.slider(T("s_school_dist"), 1.0, 10.0, step=0.5, key="school_dist")
        st.slider(T("s_school_angle"), 10, 90, key="school_angle")
        st.slider(T("s_school_min"), 2, 10, key="school_min")
        st.slider(T("s_school_pol"), 0.1, 1.0, step=0.05, key="school_pol")
        st.slider(T("s_surface_y"), 0.05, 0.40, step=0.01, key="surface_y")
        st.slider(T("s_bottom_y"), 0.60, 0.95, step=0.01, key="bottom_y")

        st.markdown(f"**{T('s_h_gasp')}**")
        _state_sliders("gasp")
        st.slider(T("s_sustain"), 5, 900, step=5, key="gasp_sec")

        st.markdown(f"**{T('s_h_sink')}**")
        _state_sliders("sink")
        st.slider(T("s_sustain"), 5, 600, step=5, key="sink_sec")

        st.markdown(f"**{T('s_h_wall')}**")
        st.slider(T("s_wall_size"), 1.2, 4.0, step=0.1, key="wall_size_x")
        st.slider(T("s_frac"), 0.05, 0.60, step=0.05, key="wall_frac")
        st.slider(T("s_pol_lt"), 0.05, 0.90, step=0.05, key="wall_pol")
        st.slider(T("s_sustain"), 2, 300, key="wall_sec")

        st.markdown(f"**{T('s_h_dart')}**")
        st.slider(T("s_dart_speed"), 1.0, 5.0, step=0.1, key="dart_speed_x")
        st.slider(T("s_pol_lt"), 0.05, 0.90, step=0.05, key="dart_pol")
        st.slider(T("s_dart_turn"), 45, 150, key="dart_turn")
        st.slider(T("s_dart_turn_frac"), 0.05, 1.00, step=0.05, key="dart_turn_frac")
        st.slider(T("s_sustain"), 2, 120, key="dart_sec")
    with t4:
        st.toggle(T("s_feed_known"), key="feed_enabled")
        st.number_input(T("s_feed_start"), min_value=0.0, step=1.0, key="feed_start")
        st.slider(T("s_refuse_min"), 0.5, 60.0, step=0.5, key="refuse_min")
        st.slider(T("s_feed_lo"), 0.5, 3.0, step=0.05, key="feed_speed_lo")
        st.slider(T("s_feed_hi"), 1.0, 4.0, step=0.05, key="feed_speed_hi")
        st.slider(T("s_feed_nnd"), 0.2, 3.0, step=0.05, key="feed_nnd")
        st.markdown(f"**{T('s_alerts_head')}**")
        st.slider(T("s_alert_cd"), 5, 600, step=5, key="alert_cooldown")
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
