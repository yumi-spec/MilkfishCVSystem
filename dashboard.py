"""
Intelligent Computer Vision for Automated Monitoring and Behavioral Analysis
(Chanos chanos) - hatchery baseline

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
folder named  .streamlit  so the upload limit takes effect.

LOGO: put logo.png in the same folder as this file (repo root, branch main).
It is loaded by its location for the header, sidebar and browser tab.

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
import io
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
# Title and embedded logo (milkfish fingerlings, PNG as base64)
# ----------------------------------------------------------------------------
APP_TITLE = ("Intelligent Computer Vision for Automated Monitoring "
             "and Behavioral Analysis")
APP_SPECIES = "(Chanos chanos)"
# Fallback if logo.png cannot be read from disk (public repo, branch main)
LOGO_URL = "https://raw.githubusercontent.com/yumi-spec/milkfishcvsystem/main/logo.png"

LOGO_B64 = ""   # not used: the logo is loaded from logo.png in the repo

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_FILE = os.path.join(BASE_DIR, "logo.png")   # optional external logo file


def _page_icon():
    """Embedded logo (or logo.png) as the browser-tab icon; built-in icon as fallback."""
    try:
        from PIL import Image
        if os.path.isfile(LOGO_FILE):
            return Image.open(LOGO_FILE)
        if LOGO_B64:
            return Image.open(io.BytesIO(base64.b64decode(LOGO_B64)))
    except Exception:
        pass
    return ":material/set_meal:"


st.set_page_config(
    page_title=f"{APP_TITLE} {APP_SPECIES}",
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
UNSURE = "Unclassified"
BEHAVIORS = [NORMAL, SCHOOL, FEED, UNUSUAL, UNSURE]
SHOWN = [NORMAL, SCHOOL, FEED, UNUSUAL]   # "Unclassified" is not shown on the dashboard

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
    UNSURE: (150, 150, 150),
}
BEH_HEX = {
    NORMAL: "#14b8a6",
    SCHOOL: "#50c878",
    FEED: "#28aae6",
    UNUSUAL: "#eb3c3c",
    UNSURE: "#969696",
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
    "app_subtitle": (APP_SPECIES, APP_SPECIES),
    "theme": ("Theme", "Tema"),
    "language": ("Language", "Lengwahe"),
    "navigation": ("Navigation", "Nabigasyon"),
    "nav_Dashboard": ("Dashboard", "Dashboard"),
    "nav_Analytics": ("Analytics", "Analitika"),
    "nav_Alert": ("Alert", "Patimaan"),
    "nav_Settings": ("Settings", "Setting"),
    "monitoring": ("Monitoring", "Monitor"),
    "start": ("Start", "Umpisahan"),
    "stop": ("Stop", "Pundo"),
    "reset": ("Reset analysis", "I-reset ang analisis"),
    "critical_alerts": ("Critical alerts", "Kritikal nga patimaan"),
    "vibrate": ("Vibrate on Critical", "Mag Virate kon kritikal"),
    "sound": ("Alert Sound", "Tunog sang pahibalo"),
    "video_source": ("Video source (max 2GB)", "Video nga i-upload (asta sa 2GB)"),
    "spinner_prep": ("Preparing video...", "ginapreparar"),
    # status
    "st_No video": ("No video", "Wala sing video"),
    "st_Ready": ("Ready", "handa"),
    "st_Running": ("Running", "gaandar"),
    "st_Paused": ("Paused", "nag untat"),
    "st_Completed": ("Completed", "Natapos"),
    # behaviors (normal states + unusual)
    "beh_normal": ("Normal Swimming", "Normal nga Paglangoy sang bangrus"),
    "beh_school": ("Schooling", "Pagtililipon sa paglangoy"),
    "beh_feed": ("Feeding", "Pagkaon "),
    "beh_unusual": ("Unusual Swimming Pattern", "Indi maayo nga Paglangoy sang bangrus"),
    "bdg_normal": ("NORMAL / TRANSITIONAL", "NORMAL / PAGBAG-O"),
    "bdg_school": ("HEALTHY BASELINE", "MAAYO NGA BASELINE"),
    "bdg_feed": ("ACTIVE FEEDING", "NAGAKAON"),
    "bdg_unusual": ("ALERT STATE", "KAHIMTANGAN NGA MAY PAHIBALO"),
    # swimming patterns
    "pat_parallel": ("Parallel (same direction)", "Pareho nga direksyon"),
    "pat_circular": ("Circular", "Nagalibot ang paglangoy sang bangrus "),
    "pat_converging": ("Converging", "Nagatipon sa isa ka lugar"),
    "pat_scattering": ("Scattering", "Ga lapta"),
    "pat_dispersed": ("Dispersed", "Nagaburulag"),
    "pat_resting": ("Resting", "Wala Gahulag"),
    "pat_mixed": ("Mixed", "Halo-halo"),
    # hatchery alert states
    "at_gasp": ("Surface gasping", "Pagsinghap sa ibabaw"),
    "at_sink": ("Bottom sinking", "paglubog sa idalom"),
    "at_wall": ("Wall-pressing", "Pagdikit sa dingding"),
    "at_dart": ("Frantic darting / whirling", "Makulba kag paspas nga paglangoy, pakadto pakari"),
    "at_refusal": ("Feed refusal", "Pagbalibad sang pagkaon"),
    "ttl_gasp": ("🚨 Surface Gasping / Potential Hypoxia",
                 "🚨 Pagsinghap sa Ibabaw / Posible nga Kulang sang Oxygen"),
    "ttl_sink": ("⚠️ Bottom Sinking & Lethargy Detected",
                 "⚠️ Nakita ang Pagpadalom kag Kaluya sang bangrus"),
    "ttl_wall": ("🚨 Wall-Pressing & School Breakdown",
                 "🚨 Pagdikit sa Dingding kag Pagbungkag sang Grupo samtag galanguoy"),
    "ttl_dart": ("🚨 Frantic Erratic Darting / Whirling",
                 "🚨 wala isa nga dereksyon sa paglangoy kag pakadto pakari"),
    "ttl_refusal": ("⚠️ Poor Feeding Response / Feed Refusal",
                    "⚠️ Mahina nga Pagkaon"),
    "msg_gasp": ("Fry are crowding the surface layer with sluggish movement "
                 "(probable DO < 3.5-4.0 mg/L).",
                 "Nagatipon ang fry sa ibabaw nga bahin sang tubig kag luya ang "
                 "paghulag (posible nga DO < 3.5-4.0 mg/L)."),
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
    "s_realtime": ("Play video live (real-time speed, smooth playback)",
                   "Ipakita ang video nga live (kadasig sang tuod nga video, hapuhap nga pagpakita)"),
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


# ---------------- fingerling threshold table ----------------
R_ERRATIC, R_WEAK, R_ISOL, R_BUOY = "erratic_swim", "weak_swim", "isolated_fish", "buoyancy_problem"
R_GASP = "surface_gasp"
KINDS = ["buoyancy", "gasp", "erratic", "weak", "isolated"]
KIND_REASON = dict(zip(KINDS, [R_BUOY, R_GASP, R_ERRATIC, R_WEAK, R_ISOL]))
KIND_SEV = dict(zip(KINDS, ["Critical", "Critical", "Warning", "Warning", "Warning"]))
SHORT_REASON = {r: r for r in KIND_REASON.values()}
REASON_KEYS = {r: "at_" + k for k, r in KIND_REASON.items()}
REC_KEYS = {r: "rec_" + k for k, r in KIND_REASON.items()}
# kind: (name, message EN, message HIL, action EN, action HIL)
_NEW = {
    "erratic": ("erratic_swim", "Heading change > 45 deg/s and speed variance > 50%.",
                "Kalit nga pagliko kag nagabag-o-bag-o nga kadasig.",
                "Check water quality (DO, ammonia).|Inspect for stressors.",
                "Susiha ang tubig (DO, ammonia).|Pangitaa ang kagamo."),
    "weak": ("weak_swim", "Speed below 20% of school average for over 3 s.",
             "Mahinay gid ang paglangoy sobra 3 ka segundo.",
             "Inspect fish health.|Check temperature, DO and salinity.",
             "Susiha ang kahimtangan sang isda.|Susiha ang temperatura, DO kag salinity."),
    "isolated": ("isolated_fish", "Over 4 body lengths from the school centre.",
                 "Nabulag sa grupo sobra 4 ka kalawigon sang lawas.",
                 "Monitor the individual; possible early stress or disease.",
                 "Bantayi ang isda; posible nga stress ukon balatian."),
    "gasp": ("surface_gasp", "3 or more surfacing events within 10 s.",
             "3 ukon sobra nga pagsaka sa ibabaw sa sulod sang 10 s.",
             "Check DO immediately.|Increase aeration.",
             "Susiha dayon ang DO.|Dugangi ang aeration."),
    "buoyancy": ("buoyancy_problem", "Sinking/floating over 2 s with unstable posture.",
                 "Nagatunod/nagalutaw sobra 2 s kag indi lig-on ang postura.",
                 "Remove fish for inspection; possible severe stress or disease.",
                 "Kuhaa ang isda para usisaon; posible nga grabe nga stress ukon balatian."),
}
for _k, (_n, _me, _mh, _re, _rh) in _NEW.items():
    TR["at_" + _k] = (_n, _n)
    TR["ttl_" + _k] = (_n, _n)
    TR["msg_" + _k] = (_me, _mh)
    TR["rec_" + _k] = (_re, _rh)
TR["mon_count"] = ("{n} fish now", "{n} ka isda subong")


TR.update({
    "feed_btn": ("Feeding: tap when feed is given", "Pagpakaon: pindota kon magpakaon"),
    "feed_stop": ("Feeding mode ON: tap to end", "Nagapakaon: pindota kon tapos na"),
    "feed_on": ("Feeding button ON.", "Ginsugdan ang pagpakaon."),
    "feed_off": ("Feeding button OFF.", "Natapos ang pagpakaon."),
})


BEH_KEY[UNSURE] = "beh_unsure"
BADGE_KEY[UNSURE] = "bdg_unsure"
TR["beh_unsure"] = ("Unclassified", "Wala naklasipikar")
TR["bdg_unsure"] = ("NO RULE MATCHED", "WALA SING NAGTUPONG")


def T(key: str, **kw) -> str:
    """Text in the selected language (falls back to English)."""
    idx = 1 if st.session_state.get("lang") == "Hiligaynon" else 0
    entry = TR.get(key)
    if entry is None:
        return key
    text = entry[idx] or entry[0]
    return text.format(**kw) if kw else text


def top_beh(counts, default=NORMAL):
    """Most frequent shown behavior of a Counter (Unclassified is ignored)."""
    best = max(SHOWN, key=lambda b: counts.get(b, 0))
    return best if counts.get(best, 0) > 0 else default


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
    "imgsz": 480,               # lighter default for small hosts
    # preprocessing / speed
    "use_clahe": False,         # lighter default; enable in Settings if needed
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "stride": 5,
    "max_width": 640,
    "fast_track": True,         # no MobileNet embedder: far less RAM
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
    "surface_y": 0.10,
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
    # playback
    "realtime": True,           # play the video live at its own speed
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
        best.trail.clear()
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
        self.trail = deque(maxlen=20)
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
        if len(self.path) < 3000:     # capped to keep memory low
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
        self.overlay = None           # last drawn boxes, reused on in-between frames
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
        self.feed_mode = False        # set by the Feeding button
        self.feed_base = None         # group speed before feeding (BL/s)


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


def on_feed():
    """Feeding button: tap when feed is given, tap again when it ends."""
    A = st.session_state.A
    A.feed_mode = not A.feed_mode
    t_now = A.timeline[-1]["time_s"] if A.timeline else 0.0
    if A.feed_mode:
        v = [r["mean_speed_bls"] for r in A.timeline
             if t_now - r["time_s"] <= 10.0 and r["tracked"]]
        A.feed_base = sum(v) / len(v) if v else None
    A.notes.append(make_note(t_now, "feed_on" if A.feed_mode else "feed_off"))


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


def draw_overlay(out, ov, cfg, t_sec):
    """Draw depth guides, boxes, trails, labels and the HUD onto a BGR frame."""
    h, w = out.shape[:2]
    scale = max(0.5, w / 1280.0 * 0.9)
    for yy in (cfg["surface_y"], cfg["bottom_y"]):          # depth layer guides
        y_px = int(h * yy)
        for x0 in range(0, w, 24):
            cv2.line(out, (x0, y_px), (min(w, x0 + 10), y_px), (150, 150, 150), 1)
    for (x1, y1, x2, y2), col, txt, trail in ov["tracks"]:
        if len(trail) > 1:
            cv2.polylines(out, [np.array(trail, np.int32).reshape(-1, 1, 2)],
                          False, col, 1, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(out, txt, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    # detections that have no confirmed ID yet: grey box with "?"
    for (px1, py1, px2, py2) in ov["pending"]:
        px1, py1, px2, py2 = int(px1), int(py1), int(px2), int(py2)
        cv2.rectangle(out, (px1, py1), (px2, py2), (170, 170, 170), 1)
        cv2.putText(out, "?", (px1 + 3, max(12, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * scale, (230, 230, 230), 1, cv2.LINE_AA)
    hud = f"Fish: {ov['n']}   t={fmt_t(t_sec)}"
    cv2.rectangle(out, (0, 0), (int(230 * scale) + 40, int(28 * scale) + 12), (20, 20, 20), -1)
    cv2.putText(out, hud, (8, int(22 * scale) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.65 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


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

    # ---- YOLOv8 detection  (the deprecated 'half' argument was removed)
    res = model.predict(proc, conf=float(cfg["conf"]), iou=float(cfg["iou"]),
                        imgsz=int(cfg["imgsz"]), verbose=False)[0]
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
    # THRESHOLD TABLE CLASSIFICATION
    # =======================================================================
    base = max(float(cfg["baseline_speed"]), 0.1)
    mean_x = mean_spd / base
    enough = n >= 3
    ynorm = (P[:, 1] / max(h, 1)) if n else np.zeros(0)
    f_surf = float((ynorm < 0.10).mean()) if n else 0.0
    f_bott = float((ynorm > cfg["bottom_y"]).mean()) if n else 0.0
    f_over = f_sharp = 0.0
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) if n else np.zeros((0, 0))
    is_school = np.zeros(n, bool)
    counts = Counter()
    for i, t in enumerate(act):
        hist = getattr(t, "hist", None)
        if hist is None or (hist and t_sec - hist[-1][0] > 1.0):
            hist = t.hist = deque()
            t.surf_events, t.in_surf, t.weak_since = deque(), None, None
        x, y = float(P[i, 0]), float(P[i, 1])
        bw, bh = t.box[2] - t.box[0], t.box[3] - t.box[1]
        hist.append((t_sec, t.speed, t.heading, x, y, bw / max(bh, 1)))
        while t_sec - hist[0][0] > 10.0:
            hist.popleft()
        last1 = [s for s in hist if t_sec - s[0] <= 1.0]
        last3 = [s for s in hist if t_sec - s[0] <= 3.0]

        v = np.array([s[1] for s in last3])
        ready = len(v) >= 4 and t_sec - last3[0][0] >= 1.0
        cv = float(v.std() / max(v.mean(), 1e-6))          # speed variance
        turns = [(angdiff(b[2], a[2]), b[0] - a[0]) for a, b in zip(last1, last1[1:])
                 if a[2] is not None and b[2] is not None]
        rate = sum(d for d, _ in turns) / max(sum(s for _, s in turns), 1e-6)

        others = np.delete(np.arange(n), i)
        # surfacing: each entry into the top 10% of the frame
        yn = y / h
        if yn < 0.10:
            if t.in_surf is False:
                t.surf_events.append(t_sec)
            t.in_surf = True
        elif yn > 0.12:
            t.in_surf = False
        while t.surf_events and t_sec - t.surf_events[0] > 10.0:
            t.surf_events.popleft()

        # sinking / floating for over 2 s with unstable box shape
        win = [s for s in hist if t_sec - s[0] <= 2.5]
        buoy = False
        if t_sec - win[0][0] > 2.0:
            dy = np.diff([s[4] for s in win])
            net_y, net_x = float(dy.sum()), win[-1][3] - win[0][3]
            ar = np.array([s[5] for s in win])
            buoy = bool(abs(net_y) > max(abs(net_x), 0.5 * t.bl)
                        and (np.sign(dy) == np.sign(net_y)).mean() >= 0.8
                        and ar.std() / ar.mean() > 0.30)

        # weak: below 20% of the other fish's average for over 3 s
        weak_now = n >= 3 and t.speed < 0.20 * float(spd[others].mean())
        t.weak_since = (t.weak_since if t.weak_since is not None else t_sec) if weak_now else None
        weak = t.weak_since is not None and t_sec - t.weak_since > 3.0

        isolated = bool(n >= 3 and np.linalg.norm(
            P[i] - np.median(P[others], axis=0)) > 4.0 * t.bl)

        # feeding: +40% speed, tight cluster, upward movement
        before = [s[1] for s in hist if t_sec - s[0] > 1.0]
        path = sum(math.hypot(b[3] - a[3], b[4] - a[4]) for a, b in zip(last1, last1[1:]))
        # speed before the button was tapped; else this fish's own recent speed
        ref_spd = A.feed_base or (float(np.mean(before)) if len(before) >= 4 else 0.0)
        feeding = bool(
            A.feed_mode and ref_spd > cfg["min_move"]
            and np.mean([s[1] for s in last1]) > 1.4 * ref_spd
            and (D[i, others] < 2.0 * t.bl).sum() >= 2
            and path > 0 and (last1[0][4] - y) / path > 0.30)

        if t.heading is not None:
            is_school[i] = any(D[i, j] < 1.5 * t.bl and act[j].heading is not None
                               and angdiff(t.heading, act[j].heading) < 25 for j in others)

        reason = (R_BUOY if buoy else
                  R_GASP if len(t.surf_events) >= 3 else
                  R_ERRATIC if ready and rate > 45 and cv > 0.50 else
                  R_WEAK if weak else
                  R_ISOL if isolated else "")
        t.reason = reason
        calm = ready and cv < 0.15 and rate < 20      # normal_swim rule
        raw = (UNUSUAL if reason else FEED if feeding else SCHOOL if is_school[i]
               else NORMAL if calm else UNSURE)
        t.raw_labels.append(raw)
        t.label = raw
        t.counts[raw] += 1
        t.dir_counts[DIR_KEYS[compass_idx(t.heading)] if t.heading is not None
                     else "dir_still"] += 1
        if reason:
            t.reason_counts[reason] += 1
        A.behavior_counts[raw] += 1
        counts[raw] += 1

    feeding_now = counts[FEED] > 0
    conf = {k: any(t.reason == r for t in act) for k, r in KIND_REASON.items()}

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
               feeding=counts[FEED], unusual=n_unusual, unclassified=counts[UNSURE], dominant=dominant)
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
    new_alerts, A.monitor = [], []
    for k in KINDS:
        ids = [t.id for t in act if t.reason == KIND_REASON[k]]
        if ids and t_sec - A.last_alert.get(k, -1e9) >= cfg["alert_cooldown"]:
            new_alerts.append(make_alert(k, KIND_SEV[k], t_sec, ids, f"{len(ids)}/{n}"))
            A.last_alert[k] = t_sec
        A.monitor.append((k, bool(ids), 0, 0, bool(ids), ("mon_count", dict(n=len(ids)))))
    A.alerts.extend(new_alerts)

    # ---- annotate (the overlay is cached so in-between frames can reuse it)
    tr_ov = []
    for t in act:
        txt = f"#{t.id} {t.speed:.1f}BL/s"
        tag = (SHORT_REASON.get(t.reason, "unusual") if t.label == UNUSUAL else
               {NORMAL: "normal_swim", SCHOOL: "schooling", FEED: "feeding",
                UNSURE: ""}[t.label])
        if tag:
            txt += " | " + tag
        tr_ov.append((t.box, BEH_BGR[t.label], txt, list(t.trail)))
    A.overlay = dict(tracks=tr_ov, pending=list(pending), n=n_det)
    out = draw_overlay(frame.copy(), A.overlay, cfg, t_sec)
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
_FALLBACK_LOGO = (
    "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='%2314b8a6'/>"
    "<path d='M10 32c8-12 24-14 36-4l8-6v20l-8-6c-12 10-28 8-36-4z' fill='white'/>"
    "<circle cx='22' cy='29' r='2' fill='%2314b8a6'/></svg>")


def logo_uri(accent: str = "") -> str:
    """Header logo: the embedded copy first, else logo.png / logo.jpg beside the file."""
    for path, mime in ((LOGO_FILE, "image/png"),
                       (os.path.join(BASE_DIR, "logo.jpg"), "image/jpeg"),
                       (os.path.join(BASE_DIR, "logo.jpeg"), "image/jpeg")):
        if os.path.isfile(path):
            try:
                with open(path, "rb") as f:
                    return f"data:{mime};base64," + base64.b64encode(f.read()).decode()
            except OSError:
                pass
    return LOGO_URL or _FALLBACK_LOGO


# ----------------------------------------------------------------------------
# Responsive design (CSS). __NAME__ placeholders are filled from THEMES.
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--r:16px;--sh:0 1px 2px rgba(16,38,30,.05),0 6px 20px -8px rgba(16,38,30,.12);
  --acc2:color-mix(in srgb,__ACCENT__ 65%,#ffffff);}
.stApp{background:radial-gradient(1200px 500px at 85% -10%,__SOFT__ 0%,transparent 60%),__MAIN__;font-size:15px;}
.stApp,.stApp p,.stApp label,.stApp li,.stApp h1,.stApp h2,.stApp h3,.stApp h4,
.stApp input,.stApp textarea,.stApp button p,.stApp td,.stApp th{
  font-family:'Inter',-apple-system,'Segoe UI',Roboto,Arial,sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stStatusWidget"],[data-testid="stAppDeployButton"],.stDeployButton{display:none !important;}
.block-container{padding:1.4rem clamp(.9rem,3vw,2rem) 3rem;max-width:1600px;}
html{-webkit-text-size-adjust:100%;}
[data-testid="stMain"] img,[data-testid="stMain"] video,[data-testid="stMain"] canvas{max-width:100%;height:auto;}
[data-testid="stDataFrame"],[data-testid="stVegaLiteChart"]{max-width:100%;overflow-x:auto;}
[data-testid="stProgress"] > div > div > div{background:linear-gradient(90deg,__ACCENT__,var(--acc2));border-radius:99px;}
[data-testid="stProgress"] > div > div{border-radius:99px;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"],section[data-testid="stSidebar"] > div{
  background:linear-gradient(180deg,__SIDE__ 0%,color-mix(in srgb,__SIDE__ 82%,#000) 100%);}
section[data-testid="stSidebar"]{border-right:1px solid rgba(255,255,255,.06);}
section[data-testid="stSidebar"] p,section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,section[data-testid="stSidebar"] small{color:__SIDE_TEXT__;}
section[data-testid="stSidebar"] .block-container{padding-top:1.2rem;}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{background:transparent;}
section[data-testid="stSidebar"] [data-baseweb="select"] > div{
  background:rgba(255,255,255,.95);border-radius:12px;border:1px solid transparent;}
section[data-testid="stSidebar"] [data-baseweb="select"] *{color:#14212b !important;}
ul[role="listbox"] li[aria-selected="true"]{background:__SOFT__ !important;}
section[data-testid="stSidebar"] .sec{font-size:.66rem;letter-spacing:.14em;text-transform:uppercase;
  color:__SIDE_MUTED__;margin:1.4rem 0 .45rem;font-weight:600;display:flex;align-items:center;gap:8px;}
section[data-testid="stSidebar"] .sec::after{content:"";flex:1;height:1px;background:rgba(255,255,255,.08);}
section[data-testid="stSidebar"] .brand{display:flex;align-items:flex-start;gap:11px;padding:12px;
  margin:.2rem 0 1rem;border-radius:14px;background:rgba(255,255,255,.05);
  border:1px solid rgba(255,255,255,.07);font-weight:600;font-size:.8rem;line-height:1.3;color:__SIDE_TEXT__;}
section[data-testid="stSidebar"] .brand img{width:40px;height:40px;border-radius:11px;flex:none;object-fit:cover;
  box-shadow:0 0 0 2px rgba(255,255,255,.12);}
section[data-testid="stSidebar"] .brand small{display:block;font-weight:400;font-size:.72rem;font-style:italic;
  color:__SIDE_MUTED__;margin-top:3px;}
section[data-testid="stSidebar"] button{border:none;background:transparent;border-radius:11px;min-height:2.3rem;
  box-shadow:none;transition:background .15s ease,transform .15s ease;}
section[data-testid="stSidebar"] button:hover{background:rgba(255,255,255,.08);}
section[data-testid="stSidebar"] button:active{transform:scale(.98);}
section[data-testid="stSidebar"] button p{font-size:.86rem;font-weight:500;}
section[data-testid="stSidebar"] button:disabled{opacity:.35;}
.st-key-nav button{justify-content:flex-start;}
.st-key-nav button[kind="primary"],.st-key-nav button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(90deg,rgba(255,255,255,.14),rgba(255,255,255,.04));
  box-shadow:inset 3px 0 0 __ACCENT__;}
.st-key-nav button[kind="primary"] p,.st-key-nav button[data-testid="stBaseButton-primary"] p{color:#fff;font-weight:600;}
.st-key-btn_start button{background:linear-gradient(135deg,__ACCENT__,var(--acc2)) !important;
  box-shadow:0 6px 16px -6px __ACCENT__;}
.st-key-btn_start button p{color:#fff;font-weight:600;}
.st-key-btn_start button:hover{filter:brightness(1.08);}
.st-key-btn_stop button{border:1px solid rgba(255,255,255,.18);}
.st-key-btn_stop button:not(:disabled) p{color:#ffb4b4;}
.st-key-btn_reset button p{color:__SIDE_MUTED__;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{
  background:rgba(255,255,255,.06);border:1.5px dashed color-mix(in srgb,__ACCENT__ 70%,transparent);border-radius:14px;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{color:__SIDE_TEXT__ !important;}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{
  background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.15);}

/* ---------- header ---------- */
.topbar{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:1.1rem;
  flex-wrap:wrap;padding:14px 18px;background:__CARD__;border:1px solid __BORDER__;border-radius:var(--r);box-shadow:var(--sh);}
.topbar .ttl{display:flex;align-items:center;gap:14px;min-width:0;}
.topbar .logo{width:50px;height:50px;border-radius:14px;flex:none;object-fit:cover;
  box-shadow:0 0 0 3px __SOFT__;}
.topbar h1{font-size:1.02rem;margin:0;padding:0;color:__TEXT__;font-weight:650;letter-spacing:-.012em;line-height:1.25;}
.topbar .sub{color:__MUTED__;font-size:.8rem;margin-top:3px;}
.topbar .sub i{font-style:italic;}
.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;
  background:__SOFT__;border:1px solid __BORDER__;font-size:.76rem;color:__TEXT__;font-weight:600;white-space:nowrap;flex:none;}
.pill i{width:8px;height:8px;border-radius:50%;display:inline-block;background:#9aa7b0;}
.pill.running i{background:#10b981;animation:pulse 1.6s infinite;}
.pill.paused i{background:#f59e0b;}
.pill.completed i{background:__ACCENT__;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(16,185,129,.55)}100%{box-shadow:0 0 0 9px rgba(16,185,129,0)}}

/* ---------- cards ---------- */
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,150px),1fr));gap:12px;margin-top:14px;}
.grid5{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,140px),1fr));gap:12px;margin:6px 0 16px;}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:12px;margin-top:12px;}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:12px;margin-top:12px;align-items:start;}
.grid1{display:grid;grid-template-columns:1fr;gap:12px;margin-top:12px;}
.card{position:relative;overflow:hidden;background:__CARD__;border:1px solid __BORDER__;border-radius:var(--r);
  padding:14px 16px;box-shadow:var(--sh);transition:transform .15s ease,box-shadow .15s ease;}
.card:hover{transform:translateY(-2px);box-shadow:0 2px 4px rgba(16,38,30,.05),0 14px 28px -10px rgba(16,38,30,.2);}
.card::before{content:"";position:absolute;left:0;top:0;right:0;height:3px;
  background:linear-gradient(90deg,__ACCENT__,var(--acc2));opacity:.85;}
.card .k{font-size:.65rem;text-transform:uppercase;letter-spacing:.09em;color:__MUTED__;font-weight:600;}
.card .v{font-size:clamp(1.25rem,1.1rem + .9vw,1.7rem);font-weight:650;color:__TEXT__;margin-top:4px;line-height:1.15;
  overflow-wrap:anywhere;font-variant-numeric:tabular-nums;letter-spacing:-.02em;}
.card .v.sm{font-size:1rem;letter-spacing:-.005em;}
.card .v.ok{color:__MUTED__;font-weight:500;}
.card .d{font-size:.8rem;color:__TEXT__;margin-top:7px;line-height:1.55;overflow-wrap:anywhere;}
.card .d b{color:__MUTED__;font-weight:600;}
.card.alert{border-left:4px solid #ef4444;}
.card.alert::before{background:linear-gradient(90deg,#ef4444,#f59e0b);}
.mt{width:100%;border-collapse:separate;border-spacing:0;font-size:.8rem;margin-top:10px;}
.mt th{text-align:left;font-size:.63rem;text-transform:uppercase;letter-spacing:.08em;color:__MUTED__;
  font-weight:600;padding:6px 12px 8px 0;border-bottom:1px solid __BORDER__;position:sticky;top:0;background:__CARD__;}
.mt td{padding:8px 12px 8px 0;color:__TEXT__;border-bottom:1px solid __BORDER__;font-variant-numeric:tabular-nums;white-space:nowrap;}
.mt tr:hover td{background:__SOFT__;}
.mt tr:last-child td{border-bottom:none;}
.mt .dot,.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;}
.mt td .wrap{white-space:normal;display:inline-block;min-width:240px;}
.tblwrap{max-height:240px;overflow:auto;border-radius:10px;}
.tblwrap::-webkit-scrollbar{width:6px;height:6px}.tblwrap::-webkit-scrollbar-thumb{background:__BORDER__;border-radius:9px}
.verdict{background:linear-gradient(90deg,rgba(16,185,129,.10),__CARD__ 55%);border:1px solid __BORDER__;
  border-left:4px solid #10b981;border-radius:var(--r);padding:14px 18px;margin:8px 0 4px;box-shadow:var(--sh);}
.verdict.warn{border-left-color:#f59e0b;background:linear-gradient(90deg,rgba(245,158,11,.12),__CARD__ 55%);}
.verdict.bad{border-left-color:#ef4444;background:linear-gradient(90deg,rgba(239,68,68,.10),__CARD__ 55%);}
.verdict b{color:__TEXT__;font-size:.98rem;font-weight:650;}
.verdict .d{color:__MUTED__;font-size:.84rem;margin-top:4px;line-height:1.55;}
.rec{font-size:.76rem;color:__MUTED__;line-height:1.55;margin-top:6px;padding:6px 10px;
  border-left:3px solid __ACCENT__;background:__SOFT__;border-radius:0 8px 8px 0;}
.rec b{color:__TEXT__;font-weight:600;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;}
.chip{background:__CARD__;border:1px solid __BORDER__;border-radius:999px;padding:6px 13px;font-size:.77rem;
  color:__TEXT__;max-width:100%;overflow-wrap:anywhere;box-shadow:0 1px 2px rgba(16,38,30,.04);}
.chip b{color:__MUTED__;font-weight:600;margin-right:7px;font-size:.64rem;text-transform:uppercase;letter-spacing:.07em;}
.empty{background:radial-gradient(600px 300px at 50% 0%,#12303f,#0b1a24);border:1px dashed rgba(255,255,255,.18);
  border-radius:var(--r);color:#a9bfcb;display:flex;align-items:center;justify-content:center;min-height:clamp(220px,40vw,380px);
  text-align:center;padding:2rem;font-size:.92rem;line-height:1.6;}
.sev{display:inline-block;padding:2px 11px;border-radius:999px;font-size:.7rem;font-weight:700;letter-spacing:.03em;}
.sev.Critical{background:#fde2e2;color:#b42318;}
.sev.Warning{background:#fff1d6;color:#a15c00;}
.alertcard{background:__CARD__;border:1px solid __BORDER__;border-left:4px solid #f59e0b;border-radius:14px;
  padding:12px 16px;margin-bottom:10px;box-shadow:var(--sh);}
.alertcard.Critical{border-left-color:#ef4444;}
.alertcard .ttl2{color:__TEXT__;font-size:.95rem;font-weight:650;margin-top:7px;}
.alertcard .m{color:__TEXT__;font-size:.88rem;margin-top:4px;}
.alertcard .t{color:__MUTED__;font-size:.74rem;}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.6rem;font-weight:700;
  letter-spacing:.07em;color:#fff;margin-left:8px;vertical-align:middle;}
.mstat{font-weight:600;}.mstat.alert{color:#b42318;}.mstat.watch{color:#a15c00;}
.legend{display:flex;gap:8px 10px;flex-wrap:wrap;margin:10px 0 2px;font-size:.74rem;color:__MUTED__;}
.legend span{background:__CARD__;border:1px solid __BORDER__;border-radius:999px;padding:4px 11px;}
.legend span i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;}
[data-testid="stMain"] img{border-radius:var(--r);box-shadow:var(--sh);}
[data-testid="stMain"] h3{font-size:1rem !important;font-weight:650 !important;color:__TEXT__;letter-spacing:-.01em;}
[data-testid="stMain"] button{border-radius:12px;border:1px solid __BORDER__;box-shadow:var(--sh);
  background:__CARD__;transition:transform .15s ease,border-color .15s ease;}
[data-testid="stMain"] button:hover{border-color:__ACCENT__;transform:translateY(-1px);}
[data-testid="stMain"] button p{font-size:.85rem;font-weight:500;color:__TEXT__;}
[data-testid="stTabs"] [data-baseweb="tab"]{font-weight:600;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:__ACCENT__;}

.st-key-mbar{margin:-.2rem 0 .6rem;}
.st-key-mbar [data-testid="stHorizontalBlock"]{flex-direction:row !important;flex-wrap:nowrap !important;gap:.5rem;}
.st-key-mbar [data-testid="stColumn"],.st-key-mbar [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important;width:auto !important;}
.st-key-m_start button{background:linear-gradient(135deg,__ACCENT__,var(--acc2)) !important;border-color:transparent !important;}
.st-key-m_start button p{color:#fff !important;font-weight:600;}
.st-key-m_stop button:not(:disabled) p{color:#b42318 !important;}
.st-key-mbar button:disabled{opacity:.45;}
@media(min-width:992px){.st-key-mbar{display:none;}}
/* large screens / TV */
@media(min-width:1700px){.stApp{font-size:16px;}.block-container{max-width:1800px;}}
/* tablet */
@media(max-width:991px){
  .block-container{padding:3.4rem .9rem 2rem;}
  .topbar h1{font-size:.92rem;}
}
/* phone */
@media(max-width:700px){
  .grid4,.grid5{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}
  .grid3{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}
  .grid3 .card:last-child,.grid5 .card:last-child{grid-column:1 / -1;}
  .grid2{grid-template-columns:1fr;gap:8px;}
  .mt td{white-space:normal;}.mt td .wrap{min-width:140px;}
  .card{padding:11px 12px;}.card .v.sm{font-size:.9rem;}
  .topbar{padding:10px 12px;gap:8px;}.topbar .logo{width:40px;height:40px;border-radius:11px;}
  .topbar h1{font-size:.8rem;}.topbar .sub{font-size:.7rem;}
  .pill{padding:4px 10px;font-size:.7rem;}.chip{font-size:.72rem;padding:5px 10px;}
  .empty{padding:1.2rem;font-size:.85rem;}.legend{font-size:.7rem;}
  .verdict{padding:12px 14px;}
}
/* very small phones */
@media(max-width:380px){
  .grid4,.grid5,.grid3{grid-template-columns:1fr;}
  .topbar .ttl{gap:8px;}
}
/* touch devices: bigger tap targets, no hover jumps */
@media(pointer:coarse){
  [data-testid="stMain"] button,section[data-testid="stSidebar"] button{min-height:2.8rem;}
  .card:hover,[data-testid="stMain"] button:hover{transform:none;}
}
/* landscape phones */
@media(max-height:480px) and (orientation:landscape){.block-container{padding-top:2.6rem;}.empty{min-height:180px;}}
/* notches / safe areas */
@supports(padding:max(0px)){.block-container{padding-left:max(.9rem,env(safe-area-inset-left));padding-right:max(.9rem,env(safe-area-inset-right));padding-bottom:max(2rem,env(safe-area-inset-bottom));}}
@media(prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important;}}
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
        st.markdown(
            f'<div class="brand"><img src="{logo_uri()}" alt="logo">'
            f'<div>{APP_TITLE}<small>{T("app_subtitle")}</small></div></div>',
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
        f'<div><h1>{APP_TITLE}</h1>'
        f'<div class="sub"><i>{T("app_subtitle")}</i> &middot; {T("nav_" + title)}</div>'
        f'</div></div>'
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
        for b in SHOWN) + "</div>"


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
        dl = top_beh(t.counts)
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
    tot = sum(A.behavior_counts[b] for b in SHOWN) or 1
    share = {b: 100.0 * A.behavior_counts[b] / tot for b in SHOWN}
    n_c = sum(1 for a in A.alerts if a["severity"] == "Critical")
    n_w = len(A.alerts) - n_c
    if n_c or share[UNUSUAL] >= 10:
        vk, cls = "sum_v_attn", "bad"
    elif A.alerts or share[UNUSUAL] >= 3:
        vk, cls = "sum_v_watch", "warn"
    else:
        vk, cls = "sum_v_ok", "good"
    dom_b = max(SHOWN, key=lambda b: A.behavior_counts[b])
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

    brows = [[beh_dot(b), f"{share[b]:.1f}"] for b in SHOWN]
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
    st.button(T("feed_stop" if A.feed_mode else "feed_btn"), key="btn_feed",
              icon=":material/restaurant:", on_click=on_feed,
              disabled=not ss.video_path, **WIDE)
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
    realtime = bool(cfg.get("realtime", True))
    ui_gap = 0.04 if realtime else 0.08          # ~25 screen updates per second
    wall0, t0 = time.time(), A.pos / fps         # clock used to play at video speed

    while ss.running:
        if not cap.grab():
            A.finished = True
            ss.running = False
            break
        idx = A.pos
        A.pos += 1
        analyse = (idx % stride == 0)
        show = realtime and A.overlay is not None and (time.time() - last_ui >= ui_gap)
        if not analyse and not show:
            continue                              # skip quickly, nothing to draw
        ok, frame = cap.retrieve()
        if not ok:
            continue
        alerts = []
        if analyse:
            try:
                rgb, row, alerts = analyze_frame(frame, idx, A, model, cfg, fps, dt)
            except Exception as e:
                ss.running = False
                cap.release()
                ui_prog.error(T("err_run", idx=idx, e=f"{type(e).__name__}: {e}"))
                with st.expander(T("err_details")):
                    st.code(traceback.format_exc())
                return
        else:
            # in-between frame: show the real video with the latest detections drawn on it
            ww, wh = A.work_size
            f = frame if frame.shape[1] == ww else cv2.resize(
                frame, (ww, wh), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(draw_overlay(f.copy(), A.overlay, cfg, idx / fps),
                               cv2.COLOR_BGR2RGB)
        ss.last_frame = rgb

        if realtime:                              # wait so the video plays at its real speed
            ahead = wall0 + (idx / fps - t0) - time.time()
            if ahead > 0:
                time.sleep(min(ahead, 0.25))
        else:
            time.sleep(0.005)                     # yield so Streamlit can answer health checks

        now = time.time()
        if now - last_ui >= ui_gap:
            last_ui = now
            show_frame(ui_video, rgb)
            ui_prog.progress(min(1.0, A.pos / total),
                             text=T("frame_progress_t", pos=A.pos, total=info["frames"],
                                    t=fmt_t(idx / fps)))
            if analyse or idx % (stride * 2) == 0:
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
    dom = beh(top_beh(A.behavior_counts)) if A.behavior_counts else "-"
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
        tot = sum(A.behavior_counts[b] for b in SHOWN) or 1
        bd = pd.DataFrame({T("share_pct"): [round(100 * A.behavior_counts[b] / tot, 1)
                                            for b in SHOWN]},
                          index=[beh(b) for b in SHOWN])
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
        dm = top_beh(t.counts) if t.counts else "-"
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
        st.toggle(T("s_realtime"), key="realtime")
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

        st.markdown("""
| Label | Threshold (fixed) | Level |
|---|---|---|
| normal_swim | speed variance < 15%, heading change < 20°/s | Normal |
| schooling | neighbor < 1.5 BL, heading difference < 25° | Normal |
| feeding | speed up > 40%, cluster < 2 BL, upward > 30% | Normal |
| erratic_swim | heading > 45°/s, speed variance > 50% | Warning |
| weak_swim | < 20% of school speed for > 3 s | Warning |
| isolated_fish | > 4 BL from school centre | Warning |
| surface_gasp | 3+ surfacings in 10 s, top 10% | Critical |
| buoyancy_problem | sinking/floating > 2 s, instability > 30% | Critical |
""")
    with t4:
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
