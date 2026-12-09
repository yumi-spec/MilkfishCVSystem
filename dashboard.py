"""
Intelligent Computer Vision for Automated Monitoring and Behavioral Analysis
(Chanos chanos) - Swimming Behavior Monitoring System

Pipeline
  1. Pre-processing  : CLAHE contrast enhancement (always ON)
  2. Detection       : YOLOv8  (live total of detected milkfish per frame)
  3. Tracking        : DeepSORT (unique tracking ID per fish)
  4. Baseline        : the first N seconds of the video are used to learn what
                       NORMAL swimming looks like for this tank (speed, turning,
                       speed variability, cohesion, body aspect).
  5. Behavior        : every fish is judged against that baseline
                       (Normal / Schooling / Feeding / Abnormal).
  6. Alert           : when abnormal behavior is confirmed, an alert shows the
                       fish ID(s), swimming pattern and behavioral classification.
  7. Overall result  : after the analysis, all detected milkfish are summarised.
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

warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*",
                        category=UserWarning)

# ----------------------------------------------------------------------------
# Title and embedded logo
# ----------------------------------------------------------------------------
APP_TITLE = ("Intelligent Computer Vision for Automated Monitoring "
             "and Behavioral Analysis")
APP_SPECIES = "(Chanos chanos)"
LOGO_URL = "https://raw.githubusercontent.com/yumi-spec/milkfishcvsystem/main/logo.png"
LOGO_B64 = ""

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_FILE = os.path.join(BASE_DIR, "logo.png")

def _page_icon():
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
except Exception:
    _v = (1, 40)
WIDE = {"width": "stretch"} if _v >= (1, 51) else {"use_container_width": True}

# ----------------------------------------------------------------------------
# Constants: Normal vs Abnormal Swimming Behaviors
# ----------------------------------------------------------------------------
NORMAL = "Normal Swimming"
SCHOOL = "Schooling"
FEED = "Feeding-related Activity"
UNUSUAL = "Abnormal Swimming Behavior"
UNSURE = "Unclassified"
BEHAVIORS = [NORMAL, SCHOOL, FEED, UNUSUAL, UNSURE]
SHOWN = [NORMAL, SCHOOL, FEED, UNUSUAL]

R_ERRATIC = "Erratic or Frantic Movement"
R_SPIRAL = "Spiraling or Spinning"
R_WEAK = "Weak or Slow Swimming"
R_GASP = "Surface-Gasping"
R_BREAK = "Breaking Away From the School"
R_CORNER = "Cornering or Clustering"
R_JERKY = "Jerky or Uneven Movement"

R_F_WEAK = "Weak or Slow Response to Feed"
R_F_BROKEN = "Scattered or Broken Schooling"
R_F_ERRATIC = "Erratic or Panicked Swimming"
R_F_GASP = "Surface-Gasping Instead of Feeding"
R_F_BC = "Staying at Bottom or Corners During Feeding"
R_F_SPIRAL = "Tilting, Spiraling, or Loss of Orientation"

KINDS = [
    "erratic", "spiral", "weak", "gasp", "break", "corner", "jerky",
    "f_weak", "f_broken", "f_erratic", "f_gasp", "f_bc", "f_spiral",
]
KIND_REASON = {
    "erratic": R_ERRATIC,
    "spiral": R_SPIRAL,
    "weak": R_WEAK,
    "gasp": R_GASP,
    "break": R_BREAK,
    "corner": R_CORNER,
    "jerky": R_JERKY,
    "f_weak": R_F_WEAK,
    "f_broken": R_F_BROKEN,
    "f_erratic": R_F_ERRATIC,
    "f_gasp": R_F_GASP,
    "f_bc": R_F_BC,
    "f_spiral": R_F_SPIRAL,
}
KIND_SEV = {
    "erratic": "Critical",
    "spiral": "Critical",
    "weak": "Warning",
    "gasp": "Critical",
    "break": "Warning",
    "corner": "Warning",
    "jerky": "Warning",
    "f_weak": "Warning",
    "f_broken": "Warning",
    "f_erratic": "Critical",
    "f_gasp": "Critical",
    "f_bc": "Warning",
    "f_spiral": "Critical",
}
SHORT_REASON = {
    R_ERRATIC: "erratic/frantic",
    R_SPIRAL: "spiraling/spinning",
    R_WEAK: "weak/slow",
    R_GASP: "surface-gasping",
    R_BREAK: "breaking away",
    R_CORNER: "cornering/clustering",
    R_JERKY: "jerky/uneven",
    R_F_WEAK: "slow feed response",
    R_F_BROKEN: "broken feed school",
    R_F_ERRATIC: "panicked feeding",
    R_F_GASP: "gasping not feeding",
    R_F_BC: "bottom/corner feed",
    R_F_SPIRAL: "tilting/spiraling",
}

CONTRACT_RATIO = 0.92
SCATTER_RATIO = 1.5
PATTERNS = ["Parallel", "Circular", "Converging", "Scattering",
            "Dispersed", "Resting", "Mixed"]
PAT_KEY = {p: "pat_" + p.lower() for p in PATTERNS}
ARROWS = ["\u2192", "\u2198", "\u2193", "\u2199", "\u2190", "\u2196", "\u2191", "\u2197"]
DIR_KEYS = ["dir_e", "dir_se", "dir_s", "dir_sw", "dir_w", "dir_nw", "dir_n", "dir_ne"]

def compass_idx(angle_deg: float) -> int:
    return int(round(angle_deg / 45.0)) % 8

BEH_BGR = {
    NORMAL: (166, 184, 20),
    SCHOOL: (120, 200, 80),
    FEED: (230, 170, 40),
    UNUSUAL: (60, 60, 235),
    UNSURE: (150, 150, 150),
}
BEH_HEX = {
    NORMAL: "#14b8a6",
    SCHOOL: "#10b981",
    FEED: "#0ea5e9",
    UNUSUAL: "#ef4444",
    UNSURE: "#94a3b8",
}

NAV = [
    ("Dashboard", ":material/dashboard:"),
    ("Analytics", ":material/monitoring:"),
    ("Alert", ":material/notifications:"),
    ("Settings", ":material/settings:"),
]
VIDEO_TYPES = ["mp4", "mkv", "avi", "mov", "m4v", "wmv", "webm"]

# ----------------------------------------------------------------------------
# Baseline of NORMAL swimming
# ----------------------------------------------------------------------------
# Used until a baseline has been learned from the video (or when calibration
# is switched off in Settings).  All speeds are in body-lengths per second (BL/s).
BASE_DEFAULT = dict(
    src="default", n=0,
    spd_med=1.0, spd_sig=0.40,      # swimming speed
    turn_med=15.0, turn_sig=12.0,   # turning rate (deg/s)
    cv_med=0.25, cv_sig=0.15,       # speed variability (coefficient of variation)
    asp_med=2.0,                    # body bounding-box aspect ratio (w/h)
    coh_med=0.58,                   # school cohesion
    rad_med=2.0,                    # school radius (BL)
    nn_med=2.0,                     # nearest-neighbour distance (BL)
)
MIN_BASE_SAMPLES = 20

def _rob(x, rel_floor=0.0, abs_floor=0.0):
    """Robust (median, sigma) using MAD so a few odd samples do not skew the baseline."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, max(abs_floor, 1e-6)
    med = float(np.median(x))
    sig = float(np.median(np.abs(x - med))) * 1.4826
    return med, max(sig, rel_floor * abs(med), abs_floor)

def build_baseline(S: dict) -> dict:
    """Turn the samples collected during calibration into a baseline."""
    if len(S["speed"]) < MIN_BASE_SAMPLES:
        return dict(BASE_DEFAULT)
    b = dict(BASE_DEFAULT)
    b["src"] = "calibrated"
    b["n"] = len(S["speed"])
    b["spd_med"], b["spd_sig"] = _rob(S["speed"], 0.15, 0.05)
    b["turn_med"], b["turn_sig"] = _rob(S["turn"], 0.15, 6.0)
    b["cv_med"], b["cv_sig"] = _rob(S["cv"], 0.15, 0.06)
    if S["aspect"]:
        b["asp_med"], _ = _rob(S["aspect"])
    if S["cohesion"]:
        b["coh_med"], _ = _rob(S["cohesion"])
        b["rad_med"], _ = _rob(S["radius"])
        b["nn_med"], _ = _rob(S["nn"])
    return b

# ----------------------------------------------------------------------------
# Languages: English / Hiligaynon
# ----------------------------------------------------------------------------
LANGS = ["English", "Hiligaynon"]
TR = {
    "app_subtitle": (APP_SPECIES, APP_SPECIES),
    "theme": ("Themes", "Tema"),
    "language": ("English", "Hiligaynon"),
    "navigation": ("Menu", "Menu"),
    "nav_Dashboard": ("Dashboard", "Dashboard"),
    "nav_Analytics": ("Analytics", "Analitika"),
    "nav_Alert": ("Alert", "Patimaan"),
    "nav_Settings": ("Settings", "Setting"),
    "start": ("Start", "Start"),
    "stop": ("Stop", "Stop"),
    "upload": ("Upload", "Upload"),
    "reset": ("Reset", "I-reset"),
    "feed_on_btn": ("Feed ON", "Pakaon ON"),
    "feed_off_btn": ("Feed OFF", "Pakaon OFF"),
    "vibrate": ("Vibrate on Critical", "Mag Vibrate kon kritikal"),
    "sound": ("Alert Sound", "Tunog sang pahibalo"),
    "video_source": ("Video source (max 200MB)", "Video nga i-upload (asta sa 200MB)"),
    "spinner_prep": ("Preparing video...", "Ginapreparar..."),
    "st_No video": ("No video", "Wala sing video"),
    "st_Ready": ("Ready", "Handa"),
    "st_Running": ("Running", "Gaandar"),
    "st_Paused": ("Paused", "Nag-untat"),
    "st_Completed": ("Completed", "Natapos"),
    "beh_normal": ("Normal Swimming", "Normal nga Paglangoy"),
    "beh_school": ("Cohesive Schooling", "Pagtililipon sa Paglangoy"),
    "beh_feed": ("Feeding Activity", "Pagkaon"),
    "beh_unusual": ("Abnormal Swimming", "Indi Kinaandan nga Paglangoy"),
    "beh_unsure": ("Observing", "Gina-usisa"),
    "pat_parallel": ("Parallel", "Pareho nga direksyon"),
    "pat_circular": ("Circular", "Nagalibot"),
    "pat_converging": ("Converging", "Nagatipon"),
    "pat_scattering": ("Scattering", "Galapta"),
    "pat_dispersed": ("Dispersed", "Nagaburulag"),
    "pat_resting": ("Resting", "Wala Gahulag"),
    "pat_mixed": ("Mixed", "Halo-halo"),
    "at_erratic": ("Erratic / Frantic", "Makulba kag Paspas"),
    "at_spiral": ("Spiraling / Spinning", "Nagalibot / Nagapanguliling"),
    "at_weak": ("Weak / Slow", "Mahinay / Maluya"),
    "at_gasp": ("Surface-Gasping", "Pagsinghap sa Ibabaw"),
    "at_break": ("Breaking Away", "Pagbulag sa Grupo"),
    "at_corner": ("Cornering / Clustering", "Pagtipon sa Pamusod"),
    "at_jerky": ("Jerky / Uneven", "Pautod-utod nga Paglangoy"),
    "at_f_weak": ("Slow Feed Response", "Mahinay nga Sabat sa Pagkaon"),
    "at_f_broken": ("Broken Feed School", "Naguba ang Grupo sa Pagkaon"),
    "at_f_erratic": ("Panicked Feeding", "Makulba Samtang Nagapakaon"),
    "at_f_gasp": ("Gasping Instead of Feeding", "Nagasinghap Imbes Magkaon"),
    "at_f_bc": ("Bottom / Corner During Feed", "Ara sa Idalom / Pamusod"),
    "at_f_spiral": ("Tilting / Spiraling in Feed", "Nagatakilid / Nagalibot"),
    "ttl_erratic": ("Erratic or Frantic Movement", "Makulba kag Paspas nga Paglangoy"),
    "ttl_spiral": ("Spiraling or Spinning Detected", "Nakita ang Pagpanguliling / Paglibot"),
    "ttl_weak": ("Weak or Slow Swimming", "Mahinay ukon Maluya nga Paglangoy"),
    "ttl_gasp": ("Surface-Gasping / Low Oxygen", "Pagsinghap sa Ibabaw / Kulang Oxygen"),
    "ttl_break": ("Breaking Away From School", "May Isda nga Nagbulag sa Grupo"),
    "ttl_corner": ("Cornering or Clustering", "Nagatipon ang Isda sa Pamusod"),
    "ttl_jerky": ("Jerky or Uneven Movement", "Pautod-utod nga Paglangoy"),
    "ttl_f_weak": ("Weak or Slow Response to Feed", "Mahinay nga Sabat sa Pagkaon"),
    "ttl_f_broken": ("Scattered Schooling While Feeding", "Nagaburulag nga Grupo"),
    "ttl_f_erratic": ("Panicked Swimming During Feeding", "Makulba nga Paglangoy"),
    "ttl_f_gasp": ("Surface-Gasping Instead of Feeding", "Nagasinghap Imbes Magkaon"),
    "ttl_f_bc": ("Staying at Bottom or Corners", "Nagapabilin sa Idalom ukon Pamusod"),
    "ttl_f_spiral": ("Tilting or Spiraling During Feeding", "Nagatakilid ukon Nagalibot"),
    "msg_erratic": ("Swimming is much faster and more disorganized than this tank's baseline (sudden darting, rapid turning bursts).",
                    "Mas paspas kag indi organisado ang paglangoy kon ikumpara sa baseline (kalit nga pagdalagan, paspas nga pagliko)."),
    "msg_spiral": ("Circular spinning, whirling, or loss of upright body orientation detected.",
                   "Nakita ang nagalibot nga paglangoy, pagpanguliling, ukon pagkadula sang tadlong nga postura."),
    "msg_weak": ("Swimming is far slower than the baseline: drifting or sinking with tired, sluggish movement.",
                 "Mas mahinay ang paglangoy kon ikumpara sa baseline: nagalutaw ukon nagatunod nga maluya."),
    "msg_gasp": ("Fish stay near the water surface repeatedly gasping for air (indicates low dissolved oxygen).",
                 "Nagapabilin ang isda sa ibabaw sang tubig kag nagasinghap sang hangin (manubo ang oxygen)."),
    "msg_break": ("Individual fish are swimming alone away from the cohesive school (early sign of stress or sickness).",
                  "May mga isda nga nagalangoy nga isahanon palayo sa grupo (senyales sang stress ukon balatian)."),
    "msg_corner": ("Fish are gathering at tank corners, edges, or surface due to discomfort or poor water flow.",
                   "Nagatipon ang isda sa mga pamusod, kilid, ukon ibabaw tungod sa malain nga ilig sang tubig."),
    "msg_jerky": ("Stop-and-go swimming with direction changes and speed variation well above the baseline.",
                  "Pautod-utod nga paglangoy kag kalit nga pagliko nga labaw sa baseline."),
    "msg_f_weak": ("Fish show slow or delayed response to feed instead of rising briskly toward the surface.",
                   "Mahinay ukon na-delay ang sabat sang isda sa pagkaon imbes nga magsaka gilayon sa ibabaw."),
    "msg_f_broken": ("School becomes loose or fragmented during feeding instead of staying in a tight, coordinated group.",
                     "Nagaburulag ang grupo samtang nagapakaon imbes nga magpabilin nga hugot kag organisado."),
    "msg_f_erratic": ("Chaotic bursts, darting, or panicked swimming observed during feeding activity.",
                      "May kalit nga pagdalagan, pag-upok, ukon pagpanic nga nakita samtang nagapakaon."),
    "msg_f_gasp": ("Fish remain at the surface opening their mouth for air rather than feeding actively.",
                   "Nagapabilin sa ibabaw kag nagasinghap sang hangin ang isda imbes nga magkaon."),
    "msg_f_bc": ("Fish remain near tank bottom or corners/edges instead of moving toward the feeding area.",
                   "Nagapabilin sa idalom ukon pamusod/kilid ang isda imbes nga magkadto sa ginapakaunan."),
    "msg_f_spiral": ("Tilting, spiraling, or loss of upright body orientation observed during feeding.",
                     "May pagtakilid, paglibot, ukon pagkadula sang tadlong nga postura samtang nagapakaon."),
    "rec_erratic": (
        "Eliminate sudden shadows, pump vibrations, or loud noises around the tank.|"
        "Check dissolved oxygen, ammonia, and residual chlorine levels.|"
        "Observe if panic subsides once external disturbances are removed.",
        "Kuhaa ang kalit nga landong, pagpangurog sang pump, ukon makusog nga tunog.|"
        "Susiha ang dissolved oxygen, ammonia, kag residual chlorine.|"
        "Obserbahi kon magkalma ang paglangoy kon makuha na ang kagamo."),
    "rec_spiral": (
        "Check water quality immediately for toxic stress (chlorine, ammonia, nitrite).|"
        "Isolate affected spinning fish to prevent disease spread.|"
        "Screen persistent whirling cases for neurological stress or Viral Nervous Necrosis (VNN).",
        "Susiha dayon ang kalidad sang tubig kon may makahililo (chlorine, ammonia, nitrite).|"
        "Ibulag ang isda nga nagapanguliling agod indi makalaton.|"
        "Ipa-screen ang padayon nga nagapanguliling para sa neurological stress ukon VNN."),
    "rec_weak": (
        "Inspect fish visually for physical weakness, lesions, or empty guts.|"
        "Verify temperature, salinity, and dissolved oxygen are within optimal range.|"
        "Remove moribund fish promptly to maintain tank hygiene.",
        "Usisaon ang isda kon maluya, may samad, ukon wala unod ang tiyan.|"
        "Siguraduhon nga husto ang temperatura, salinity, kag dissolved oxygen.|"
        "Kuhaa dayon ang malapit na mapatay nga isda agod magpabilin nga matinlo ang tangke."),
    "rec_gasp": (
        "Increase aeration immediately (boost blower or add emergency air stones).|"
        "Siphon bottom organic waste and uneaten feed.|"
        "Perform a gentle 20–30% water exchange with well-aerated, matched-salinity water.",
        "Dugangi dayon ang aeration (pabaslanon ang blower ukon butangan sang air stone).|"
        "Siphon-a ang higko kag sobra nga pagkaon sa idalom.|"
        "Mag-ilis sang 20–30% sang tubig gamit ang well-aerated kag pareho nga salinity."),
    "rec_break": (
        "Monitor isolated individuals closely for early signs of stress or infection.|"
        "Check water parameters and verify uniform flow across the tank.|"
        "Quarantine persistently isolated or lethargic fish if symptoms worsen.",
        "Bantayi sing maayo ang nabulag nga isda para sa una nga senyales sang stress ukon balatian.|"
        "Susiha ang kalidad sang tubig kag patas nga ilig sa tangke.|"
        "I-quarantine ang isda kon magpadayon ang pagbulag ukon pagluya."),
    "rec_corner": (
        "Inspect tank water circulation and aeration distribution to eliminate dead zones.|"
        "Check temperature, salinity gradients, and overhead lighting intensity.|"
        "Halt abrupt water changes if fish are avoiding inflow areas.",
        "Susiha ang sirkulasyon sang tubig kag aeration agod madula ang dead zones.|"
        "Tan-awa ang temperatura, salinity, kag kasanag sang suga sa ibabaw.|"
        "Hunonga ang kalit nga pag-ilis sang tubig kon ginalikawan sang isda ang ilig."),
    "rec_jerky": (
        "Check for subtle water quality irritants (ammonia, pH fluctuations, temperature shifts).|"
        "Minimize visual and mechanical disturbances near the tank.|"
        "Continue monitoring until smooth, continuous schooling resumes.",
        "Susiha kon may iritasyon sa tubig (ammonia, pagbag-o sang pH ukon temperatura).|"
        "Buhini ang mga kagamo sa panan-awan kag makina malapit sa tangke.|"
        "Padayon nga obserbahi tubtob magbalik ang matalunsay nga paglangoy."),
    "rec_f_weak": (
        "Check dissolved oxygen (milkfish reduce/stop feeding near ~1.5 ppm DO) and water temperature.|"
        "Reduce feed ration temporarily so excess feed does not foul the water.|"
        "Inspect fish for stress, handling shock, or early signs of illness.",
        "Susiha ang dissolved oxygen (ang bangrus nagahinay/nagapundo magkaon kon manubo ang DO) kag temperatura.|"
        "Buhini anay ang pagkaon agod indi maghugaw ang tubig.|"
        "Usisaon ang isda kon may stress, handling shock, ukon balatian."),
    "rec_f_broken": (
        "Distribute feed evenly across the feeding zone rather than one spot.|"
        "Check tank flow uniformity and look for dominant/stressed individuals.|"
        "Observe schooling cohesion once feed is dispersed.",
        "Ipanagtag sing maayo ang pagkaon sa lugar sang pagpakaon.|"
        "Susiha ang ilig sang tubig kag ang kahimtangan sang grupo.|"
        "Obserbahi ang pagtililipon sang isda kon nagalapnag na ang pagkaon."),
    "rec_f_erratic": (
        "Stop sudden movements, shadows, or loud noises near the tank during feeding.|"
        "Check water quality (DO, ammonia, pH) for acute irritation or stress.|"
        "Resume feeding gradually only after calm, coordinated movement returns.",
        "Untata ang kalit nga paghulag, landong, ukon gahod samtang nagapakaon.|"
        "Susiha ang kalidad sang tubig (DO, ammonia, pH) kon may iritasyon.|"
        "Ipadayon ang pagpakaon kon kalmado na liwat ang paglangoy."),
    "rec_f_gasp": (
        "Pause feeding immediately and boost aeration (blower / air stones).|"
        "Test dissolved oxygen and remove uneaten feed to prevent oxygen drop.|"
        "Perform partial water exchange if DO remains low.",
        "Ipundo anay ang pagpakaon kag dugangi dayon ang aeration.|"
        "Sukda ang dissolved oxygen kag kuhaa ang sobra nga pagkaon.|"
        "Mag-ilis sang bahin sang tubig kon manubo pa ang DO."),
    "rec_f_bc": (
        "Avoid overfeeding while fish stay at the bottom or corners.|"
        "Check water circulation, bottom waste accumulation, and temperature/salinity.|"
        "Monitor fish health and acclimation before increasing feed ration.",
        "Indi pagsobrahan ang pagkaon samtang ara sa idalom ukon pamusod ang isda.|"
        "Susiha ang sirkulasyon sang tubig, higko sa idalom, kag temperatura/salinity.|"
        "Bantayi ang ikaayong lawas sang isda antes dugangan ang pagkaon."),
    "rec_f_spiral": (
        "Pause feeding and check water quality immediately for toxins or severe stress.|"
        "Isolate affected fish showing tilting, whirling, or loss of balance.|"
        "Check for neurological signs or disease and consult hatchery health protocols.",
        "Ipundo ang pagpakaon kag susiha dayon ang tubig kon may makahililo ukon grabe nga stress.|"
        "Ibulag ang isda nga nagatakilid ukon nagapanguliling.|"
        "Bantayi kon may neurological signs ukon balatian."),
    "rec_irregular": (
        "Keep observing swimming posture and confirm with water-quality checks.",
        "Padayon nga obserbahi ang postura sang paglangoy kag susiha ang kalidad sang tubig."),
    "feed_on": ("Feeding mode ON", "Ginsugdan ang pagpakaon"),
    "feed_off": ("Feeding mode OFF", "Natapos ang pagpakaon"),
    "note_feed_start": ("Feeding activity observed.", "Nakita ang pagkaon sang isda."),
    "note_feed_end": ("Feeding finished ({d}).", "Natapos ang pagkaon ({d})."),
    "note_satiation": ("Normal schooling resumed.", "Nagbalik ang normal nga pagtililipon."),
    "note_baseline": ("Baseline of normal swimming established.", "Natukod na ang baseline sang normal nga paglangoy."),
    # ---- live metrics ----
    "k_fish": ("Fish", "Isda"),
    "k_detected": ("Detected (Live)", "Nakita (Live)"),
    "k_active": ("Active", "Aktibo"),
    "k_inactive": ("Inactive", "Mahinay"),
    "k_cohesion": ("School Cohesion", "Pagtipon"),
    "k_fps": ("Video FPS", "Video FPS"),
    "k_unique_id": ("Unique ID", "Unique ID"),
    "k_baseline": ("Baseline", "Baseline"),
    "bl_calibrating": ("Calibrating {done}/{total} s", "Ginakalibra {done}/{total} s"),
    "bl_ready": ("Ready · {n} samples", "Handa · {n} samples"),
    "bl_default": ("Default reference", "Default nga reference"),
    "calib_note": ("Learning the baseline of normal swimming. Abnormal-behavior alerts start once calibration is done.",
                   "Ginatun-an ang baseline sang normal nga paglangoy. Magasugod ang alert pagkatapos sang calibration."),
    "alert_clear": ("No alert IDs", "Wala alert ID"),
    "alert_live": ("ALERT: Abnormal swimming behavior detected",
                   "PAHIBALO: May nakita nga indi kinaandan nga paglangoy"),
    "col_ids": ("Unique ID", "Unique ID"),
    "col_pattern": ("Swimming Pattern", "Pattern sang Paglangoy"),
    "col_behavior": ("Behavior", "Batasan"),
    "col_spd": ("Speed", "Kadasig"),
    "col_status": ("Status", "Kahimtangan"),
    "no_tracks": ("Upload a video and press Start to begin tracking.",
                  "Mag-upload sang video kag pindota ang Start."),
    "sum_title": ("Alert Summary", "Alert Summary"),
    "sum_partial": ("Partial", "Bahin lang"),
    "sum_empty": ("Alert summary will appear once alerts or video analysis are recorded.",
                  "Magagwa ang alert summary kon may pahibalo ukon analisis na."),
    "sum_v_ok": ("NORMAL: Smooth, upright, strong, and cohesive schooling.",
                 "NORMAL: Matalunsay, tadlong, mabaskog, kag nagatililipon."),
    "sum_v_watch": ("DEVIATION OBSERVED: Mild abnormal swimming behavior detected.",
                    "MAY DEVIATION: May nakita nga indi kinaandan nga paglangoy."),
    "sum_v_attn": ("ABNORMAL: Significant deviation from healthy swimming detected.",
                   "ABNORMAL: May daku nga deviation halin sa maayo nga paglangoy."),
    "sum_text": (
        "Duration: {dur} · Dominant: {beh} ({pct}%) · Pattern: {pat} · Alerts: {alerts}",
        "Kalawigon: {dur} · Pinakamadamo: {beh} ({pct}%) · Pattern: {pat} · Pahibalo: {alerts}"),
    "sum_duration": ("Duration", "Oras"),
    "sum_est_fish": ("Est. Fish", "Estimado nga Isda"),
    "k_avg_speed": ("Avg Speed", "Average Kadasig"),
    "sum_active_pct": ("Active Rate", "Aktibo (%)"),
    "col_reason": ("Abnormal Category", "Klase sang Abnormal"),
    "col_fish_n": ("Fish", "Isda"),
    "rec_label": ("Recommended Action", "Girekomendar nga Buhaton"),
    "dir_e": ("\u2192 Right", "\u2192 Kanan"),
    "dir_se": ("\u2198 Down-right", "\u2198 Idalom-kanan"),
    "dir_s": ("\u2193 Down", "\u2193 Idalom"),
    "dir_sw": ("\u2199 Down-left", "\u2199 Idalom-wala"),
    "dir_w": ("\u2190 Left", "\u2190 Wala"),
    "dir_nw": ("\u2196 Up-left", "\u2196 Ibabaw-wala"),
    "dir_n": ("\u2191 Up", "\u2191 Ibabaw"),
    "dir_ne": ("\u2197 Up-right", "\u2197 Ibabaw-kanan"),
    "dir_cw": ("\u21bb Clockwise", "\u21bb Clockwise"),
    "dir_ccw": ("\u21ba Counter-CW", "\u21ba Counter-CW"),
    "dir_in": ("\u2194 Inward", "\u2194 Pasulod"),
    "dir_out": ("\u2194 Outward", "\u2194 Pagwa"),
    "dir_still": ("\u2022 Stationary", "\u2022 Wala nagakilos"),
    "dir_varied": ("\u21c4 Varied", "\u21c4 Lain-lain"),
    "empty_upload": (
        "Live Video — Tap Upload to load a recorded video, then press Start.",
        "Live Video — Pindota ang Upload para magbutang sang video, dayon Start."),
    "frame_progress": ("Frame {pos} / {total}", "Frame {pos} / {total}"),
    "frame_progress_t": ("Frame {pos} / {total}  ·  {t}", "Frame {pos} / {total}  ·  {t}"),
    "model_missing": (
        "YOLOv8 model not found at '{path}'. Put your weights beside dashboard.py or update Settings.",
        "Wala makita ang YOLOv8 model sa '{path}'. Ibutang ang weights tupad sa dashboard.py ukon ilisan sa Settings."),
    "loading": ("Loading YOLOv8 & DeepSORT...", "Gina-load ang YOLOv8 kag DeepSORT..."),
    "err_start": ("Could not start pipeline: {e}", "Indi mapasugod ang pipeline: {e}"),
    "err_run": ("Analysis stopped at frame {idx}: {e}", "Nahunong ang analisis sa frame {idx}: {e}"),
    "err_details": ("Error details", "Detalye sang error"),
    "no_results": ("No results yet. Upload a video and press Start on the Dashboard.",
                   "Wala pa sing resulta. Mag-upload sang video kag pindota ang Start sa Dashboard."),
    "frames_analysed": ("Frames analysed", "Mga frame nga na-analisa"),
    "avg_fish_frame": ("Avg fish / frame", "Average nga isda kada frame"),
    "peak_count": ("Peak count", "Pinakamataas nga ihap"),
    "k_dominant": ("Dominant behavior", "Pinakamadamo nga batasan"),
    "sub_beh_dist": ("Behavior distribution", "Pagpanghatag sang batasan"),
    "share_pct": ("Share (%)", "Bahin (%)"),
    "sub_beh_time": ("Behavior over time", "Batasan sa paglabay sang oras"),
    "sub_fish_count": ("Fish count", "Ihap sang isda"),
    "sub_speed": ("Mean speed (BL/s) and alignment", "Average nga kadasig (BL/s) kag alinyar"),
    "sub_depth": ("Surface vs bottom layer (%)", "Ibabaw kontra idalom (%)"),
    "col_surface": ("Surface (%)", "Ibabaw (%)"),
    "col_bottom": ("Bottom (%)", "Idalom (%)"),
    "sub_active": ("Active vs inactive fish", "Aktibo kontra mahinay nga isda"),
    "sub_cohesion": ("School cohesion (%)", "Pagtipon sang grupo (%)"),
    "col_speed": ("Mean speed (BL/s)", "Average nga kadasig (BL/s)"),
    "col_align": ("Alignment", "Alinyar"),
    "col_cohesion": ("Cohesion (%)", "Pagtipon (%)"),
    "sub_per_fish": ("Per-fish tracking summary", "Katingban kada isda"),
    "sub_traj": ("Swimming trajectories", "Dalan sang paglangoy"),
    "sub_overall": ("Overall detected milkfish", "Tanan nga nakita nga bangrus"),
    "sub_baseline": ("Baseline (normal swimming reference)", "Baseline (reference sang normal nga paglangoy)"),
    "k_unique_fish": ("Unique milkfish IDs", "Unique nga ID sang bangrus"),
    "k_abn_fish": ("Fish with abnormal behavior", "Isda nga may abnormal"),
    "k_norm_fish": ("Fish with normal behavior", "Isda nga normal"),
    "k_total_alerts": ("Total alerts", "Tanan nga pahibalo"),
    "bl_speed": ("Speed (BL/s)", "Kadasig (BL/s)"),
    "bl_turn": ("Turn rate (deg/s)", "Kadasig sang liko (deg/s)"),
    "bl_cv": ("Speed variability (CV)", "Pagbag-o sang kadasig (CV)"),
    "bl_coh": ("School cohesion", "Pagtipon sang grupo"),
    "bl_asp": ("Body aspect ratio", "Aspect ratio sang lawas"),
    "bl_median": ("Baseline (median)", "Baseline (median)"),
    "bl_spread": ("Spread (σ)", "Spread (σ)"),
    "dl_timeline": ("Download timeline (CSV)", "I-download ang timeline (CSV)"),
    "dl_tracks": ("Download per-fish summary (CSV)", "I-download ang katingban kada isda (CSV)"),
    "dl_alerts": ("Download alert log (CSV)", "I-download ang log sang pahibalo (CSV)"),
    "col_track_id": ("Track ID", "Track ID"),
    "col_first": ("First seen (s)", "Una nakita (s)"),
    "col_last": ("Last seen (s)", "Katapusan nakita (s)"),
    "col_samples": ("Samples", "Samples"),
    "col_max_speed": ("Max speed (BL/s)", "Max kadasig (BL/s)"),
    "col_path": ("Path length (BL)", "Kalawigon sang dalan (BL)"),
    "col_turn": ("Mean turn (deg)", "Average liko (deg)"),
    "col_unusual_pct": ("Abnormal (%)", "Abnormal (%)"),
    "col_swim_pat": ("Swimming pattern", "Pattern sang paglangoy"),
    "col_abn_cats": ("Abnormal categories", "Klase sang abnormal"),
    "st_fish_normal": ("Normal", "Normal"),
    "st_fish_abn": ("Abnormal", "Abnormal"),
    "al_total": ("Total alerts", "Tanan nga pahibalo"),
    "al_critical": ("Critical", "Kritikal"),
    "al_warning": ("Warning", "Pahimangno"),
    "al_last": ("Last alert", "Katapusan nga pahibalo"),
    "al_none": ("No abnormal behavior alerts so far.", "Wala pa sing pahibalo sang abnormal nga paglangoy."),
    "al_video": ("Video", "Video"),
    "al_fish": ("Fish", "Isda"),
    "al_filter": ("Filter severity", "I-filter suno sa kabug-at"),
    "ac_video_time": ("Video time", "Oras sa video"),
    "ac_severity": ("Severity", "Kabug-at"),
    "ac_title": ("Alert", "Pahibalo"),
    "ac_fish_ids": ("Fish IDs", "ID sang isda"),
    "ac_affected": ("Affected", "Naapektuhan"),
    "ac_message": ("Message", "Mensahe"),
    "ac_logged": ("Logged at", "Natala sang"),
    "ac_class": ("Behavioral classification", "Klasipikasyon sang batasan"),
    "ac_pattern": ("Group swimming pattern", "Pattern sang grupo"),
    "ac_swim": ("Swimming pattern", "Pattern sang paglangoy"),
    "ac_fish_detail": ("Fish detail", "Detalye sang isda"),
    "sev_critical": ("Critical", "Kritikal"),
    "sev_warning": ("Warning", "Pahimangno"),
    "s_tab1": ("Model & Detection", "Model kag Pagpangita"),
    "s_tab2": ("Video & Tracking", "Video kag Pagsubay"),
    "s_tab3": ("Rules & Alerts", "Pagsulundan kag Pahibalo"),
    "s_weights": ("YOLOv8 weights path", "Path sang YOLOv8 weights"),
    "s_weights_help": ("Relative to this folder or an absolute path.", "Relatibo sa folder ukon bug-os nga path."),
    "s_found": ("Model file found.", "Nakita ang model file."),
    "s_notfound": ("Model file not found.", "Wala makita ang model file."),
    "s_conf": ("Confidence threshold", "Confidence threshold"),
    "s_iou": ("NMS IoU threshold", "NMS IoU threshold"),
    "s_imgsz": ("Inference image size", "Kadako sang imahe sa inference"),
    "s_clahe_always": ("CLAHE contrast enhancement is always ON.", "Ang CLAHE contrast enhancement pirme ON."),
    "s_clip": ("CLAHE clip limit", "CLAHE clip limit"),
    "s_tile": ("CLAHE tile grid size", "CLAHE tile grid size"),
    "s_stride": ("Process every Nth frame (higher = faster)", "Proseso kada ika-N nga frame (mas daku = mas dasig)"),
    "s_max_sec": ("Max seconds to process (0 = full video)", "Max segundo nga prosesohon (0 = bug-os nga video)"),
    "s_realtime": ("Pace playback in real time (slower)", "I-pace ang playback sa real time (mas mahinay)"),
    "s_maxw": ("Max working width (px)", "Pinakamataas nga kalapad (px)"),
    "s_fast": ("Fast tracking (lightweight histogram features)", "Dasig nga pagsubay"),
    "s_fast_help": ("Replaces MobileNet with a lightweight color histogram.", "Gina-ilisan ang MobileNet sang gaan nga colour histogram."),
    "s_ds_age": ("Max age (frames kept)", "Max age"),
    "s_ds_ninit": ("Frames to confirm track (n_init)", "Frames para makumpirma (n_init)"),
    "s_ds_cos": ("Max cosine distance", "Max cosine distance"),
    "s_alerts_head": ("Alert Preferences", "Setting sang Pahibalo"),
    "s_alert_cd": ("Cooldown between repeated alerts (seconds)", "Paghulat sa liwat nga pahibalo (segundo)"),
    "s_baseline_head": ("Baseline of normal swimming", "Baseline sang normal nga paglangoy"),
    "s_base_sec": ("Baseline calibration window (seconds, 0 = use default reference)",
                   "Calibration window sang baseline (segundo, 0 = default nga reference)"),
    "s_base_sec_help": ("The first seconds of the video are assumed to show NORMAL swimming "
                        "and are used to learn this tank's baseline.",
                        "Ang una nga segundo sang video gin-asumir nga normal nga paglangoy kag gamiton para sa baseline."),
    "s_base_sens": ("Deviation sensitivity (σ above baseline; lower = more sensitive)",
                    "Sensitivity sang deviation (σ labaw sa baseline; mas ubos = mas sensitibo)"),
    "s_persist": ("Confirm abnormal behavior after (seconds)", "Kumpirmahon ang abnormal pagkatapos sang (segundo)"),
    "s_restore": ("Restore defaults", "Ibalik ang default"),
}

BEH_KEY = {
    NORMAL: "beh_normal",
    SCHOOL: "beh_school",
    FEED: "beh_feed",
    UNUSUAL: "beh_unusual",
    UNSURE: "beh_unsure",
}
REASON_KEYS = {r: "at_" + k for k, r in KIND_REASON.items()}
REC_KEYS = {r: "rec_" + k for k, r in KIND_REASON.items()}

def T(key: str, **kw) -> str:
    idx = 1 if st.session_state.get("lang") == "Hiligaynon" else 0
    entry = TR.get(key)
    if entry is None:
        return key
    text = entry[idx] or entry[0]
    return text.format(**kw) if kw else text

def top_beh(counts, default=NORMAL):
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
    "Clean Light": dict(
        side="#ffffff", side_text="#0f172a", side_muted="#64748b",
        main="#f8fafc", card="#ffffff", border="#e2e8f0",
        text="#0f172a", muted="#64748b", accent="#0d9488", soft="#f0fdfa"),
    "Oceanic Aqua": dict(
        side="#0e2433", side_text="#f1f5f9", side_muted="#94a3b8",
        main="#f8fafc", card="#ffffff", border="#e2e8f0",
        text="#0f172a", muted="#64748b", accent="#0d9488", soft="#f0fdfa"),
    "Brackish Emerald": dict(
        side="#0c2a22", side_text="#f1f5f9", side_muted="#94a3b8",
        main="#f8fafc", card="#ffffff", border="#e2e8f0",
        text="#0f172a", muted="#64748b", accent="#059669", soft="#ecfdf5"),
    "Midnight Slate": dict(
        side="#0f172a", side_text="#f8fafc", side_muted="#94a3b8",
        main="#f8fafc", card="#ffffff", border="#e2e8f0",
        text="#0f172a", muted="#64748b", accent="#2563eb", soft="#eff6ff"),
}

DEFAULTS = {
    "page": "Dashboard",
    "theme": "Clean Light",
    "lang": "English",
    "running": False,
    "vibrate": False,
    "sound": False,
    "model_path": "best.pt",
    "conf": 0.45,
    "iou": 0.50,
    "imgsz": 384,
    "use_clahe": True,
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "stride": 8,
    "max_seconds": 0,
    "max_width": 480,
    "fast_track": True,
    "ds_max_age": 90,
    "ds_n_init": 3,
    "ds_max_cos": 0.40,
    "realtime": False,
    "alert_cooldown": 60,
    "baseline_seconds": 10,
    "base_sens": 2.5,
    "persist_sec": 1.0,
}

MIN_MOVE_BLS = 0.30
SCHOOL_DIST_BL = 3.0
SCHOOL_ANGLE_DEG = 35.0
SCHOOL_MIN_FISH = 3
SCHOOL_POL_MIN = 0.60
SURFACE_Y_MAX = 0.12
FEED_ZONE_Y_MAX = 0.35
BOTTOM_Y_MIN = 0.85
CORNER_MARGIN = 0.10

for _k, _v0 in DEFAULTS.items():
    st.session_state[_k] = st.session_state.get(_k, _v0)
st.session_state["use_clahe"] = True
st.session_state.setdefault("video_path", None)
st.session_state.setdefault("video_sig", None)
st.session_state.setdefault("video_info", None)
st.session_state.setdefault("preview", None)
st.session_state.setdefault("last_frame", None)

def angdiff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)

def iou_ltrb(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def reuse_lost_id(A, ltrb, t_sec, seen, max_gap=10.0, max_dist_bl=4.0):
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
        best.pts.clear()
        best.trail.clear()
        best.turns.clear()
        best.heading = None
        best.still_since = None
    return best

class TrackStat:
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
        self.spd_s = 0.0
        self.n = 0
        self.sum_speed = 0.0
        self.max_speed = 0.0
        self.dist = 0.0
        self.turn_sum = 0.0
        self.turn_n = 0
        self.counts = Counter()
        self.reason_counts = Counter()
        self.dir_counts = Counter()
        self.still_since = None
        # persistence of an abnormal reason (confirm before alerting)
        self.rs_reason = None
        self.rs_since = 0.0

    def update(self, box, t_sec, dt):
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
        if len(self.path) < 3000:
            self.path.append((round(cx, 1), round(cy, 1)))
        k = min(3, len(self.pts) - 1)
        speed, heading = 0.0, None
        if k >= 1 and dt > 0:
            x0, y0 = self.pts[-1 - k]
            dx, dy = cx - x0, cy - y0
            speed = math.hypot(dx, dy) / (k * dt) / self.bl
            if speed >= MIN_MOVE_BLS:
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
        if self.n >= 2 and self.spd_s < MIN_MOVE_BLS:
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
        self.alias = {}
        self.events = []
        self.overlay = None
        self.last_alert = {}
        self.monitor = []
        self.feed_seen = False
        self.feed_ep = None
        self.feed_episodes = []
        self.await_sat = False
        self.notes = []
        self.feed_mode = False
        self.feed_base = None
        self.feed_on_t = None
        # baseline of normal swimming
        self.baseline = None
        self.base_t0 = None
        self.base_samples = {k: [] for k in ("speed", "turn", "cv", "aspect",
                                              "cohesion", "radius", "nn")}
        # current group state (shown in live alert banner)
        self.cur_pattern = "-"

if "A" not in st.session_state:
    st.session_state.A = Analysis()

def fmt_t(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"

def to_int_id(tid) -> int:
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
        return DeepSort(embedder=None, **common)
    gpu = has_gpu()
    kw = dict(embedder="mobilenet", bgr=True, embedder_gpu=gpu, **common)
    try:
        import inspect
        if "quantize" not in inspect.signature(DeepSort.__init__).parameters:
            kw["half"] = gpu
    except Exception:
        pass
    return DeepSort(**kw)

_EMB_FALLBACK = np.full(32, 1.0 / math.sqrt(32), dtype=np.float32)

def hist_embeds(frame, dets):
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
    snap = {k: st.session_state[k] for k in DEFAULTS}
    snap["use_clahe"] = True
    return snap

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
        if ss.video_sig is not None:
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
    try:
        sig = (up.name, up.size)
    except Exception:
        return
    if sig == ss.video_sig:
        return
    old = ss.video_path
    fd, path = tempfile.mkstemp(suffix=os.path.splitext(up.name)[1] or ".mp4",
                                prefix="milkfish_")
    try:
        with st.spinner(T("spinner_prep")):
            with os.fdopen(fd, "wb") as f:
                up.seek(0)
                shutil.copyfileobj(up, f, length=16 * 1024 * 1024)
            info, preview = read_video_info(path, up.name, up.size)
    except Exception:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        return
    if old and os.path.exists(old):
        try:
            os.remove(old)
        except OSError:
            pass
    ss.video_path, ss.video_sig = path, sig
    ss.video_info, ss.preview, ss.last_frame = info, preview, None
    ss.running = False
    ss.A = Analysis()

def go_page(name: str):
    # Keep Analysis history intact when switching sections
    ss = st.session_state
    ss.page = name
    if ss.running:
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

def set_feed_mode(enable: bool):
    A = st.session_state.A
    if A.feed_mode == enable:
        return
    A.feed_mode = enable
    t_now = A.timeline[-1]["time_s"] if A.timeline else 0.0
    if enable:
        A.feed_on_t = t_now
        v = [r["mean_speed_bls"] for r in A.timeline
             if t_now - r["time_s"] <= 10.0 and r["tracked"]]
        A.feed_base = sum(v) / len(v) if v else None
        A.notes.append(make_note(t_now, "feed_on"))
    else:
        A.feed_on_t = None
        A.notes.append(make_note(t_now, "feed_off"))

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
    st.session_state["use_clahe"] = True

def make_alert(kind, sev, t_sec, ids, affected, pattern="-", info=None):
    """Alert record.
    info = [(fish_id, direction_key, speed_BLs), ...] for the affected fish.
    pattern = group swimming pattern at the time of the alert.
    """
    reason = KIND_REASON[kind]
    info = info or []
    return dict(type=kind, video_time=fmt_t(t_sec), time_s=round(t_sec, 2),
                severity=sev, fish_ids=", ".join(str(i) for i in ids),
                affected=affected, reasons=reason,
                classification=UNUSUAL,          # behavioral classification
                pattern=pattern,                 # group swimming pattern
                fish_info=info,                  # per-fish swimming pattern
                fish_detail="; ".join(f"#{i:02d} {TR[d][0]} {s:.2f} BL/s" for i, d, s in info),
                title=TR["ttl_" + kind][0], message=TR["msg_" + kind][0],
                recommendation=rec_steps(reason, html=False, english=True),
                logged_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

def make_note(t_sec, key, **kw):
    return dict(time_s=round(t_sec, 2), video_time=fmt_t(t_sec), key=key, kw=kw)

def draw_overlay(out, ov, t_sec):
    h, w = out.shape[:2]
    scale = max(0.5, w / 1280.0 * 0.9)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for yy in (SURFACE_Y_MAX, BOTTOM_Y_MIN):
        y_px = int(h * yy)
        for x0 in range(0, w, 24):
            cv2.line(out, (x0, y_px), (min(w, x0 + 10), y_px), (150, 150, 150), 1)
    for (x1, y1, x2, y2), col, txt, trail in ov["tracks"]:
        if len(trail) > 1:
            cv2.polylines(out, [np.array(trail, np.int32).reshape(-1, 1, 2)],
                          False, col, 1, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(txt, font, 0.5 * scale, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(out, txt, (x1 + 3, y1 - 4), font,
                    0.5 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    for (px1, py1, px2, py2) in ov["pending"]:
        px1, py1, px2, py2 = int(px1), int(py1), int(px2), int(py2)
        cv2.rectangle(out, (px1, py1), (px2, py2), (170, 170, 170), 1)
        cv2.putText(out, "?", (px1 + 3, max(12, py1 - 4)), font,
                    0.5 * scale, (230, 230, 230), 1, cv2.LINE_AA)
    if ov.get("alert"):
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (60, 60, 235), max(2, int(4 * scale)))
    hud = f"Detected: {ov['n']}  IDs: {ov.get('uid', 0)}  t={fmt_t(t_sec)}  CLAHE: ON"
    hud += "  CALIBRATING" if ov.get("cal") else "  BASELINE OK"
    if ov.get("alert"):
        hud += "  ALERT"
    (tw, th), _ = cv2.getTextSize(hud, font, 0.55 * scale, 1)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 14), (20, 20, 20), -1)
    cv2.putText(out, hud, (8, th + 6), font, 0.55 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out

def persisted(t, reason, t_sec, secs):
    """An abnormal reason must last `secs` seconds before it is confirmed."""
    if not reason:
        t.rs_reason = None
        return ""
    if t.rs_reason != reason:
        t.rs_reason, t.rs_since = reason, t_sec
    return reason if (t_sec - t.rs_since) >= float(secs) else ""

def analyze_frame(frame, idx, A: Analysis, model, cfg, fps, dt):
    t_sec = idx / fps
    # ---- baseline bookkeeping -------------------------------------------
    if A.base_t0 is None:
        A.base_t0 = t_sec
    base_win = float(cfg["baseline_seconds"])
    if A.baseline is None and base_win <= 0:
        A.baseline = dict(BASE_DEFAULT)
    calibrating = A.baseline is None
    B = A.baseline or BASE_DEFAULT
    K = float(cfg["base_sens"])          # deviation threshold in sigmas
    persist_sec = float(cfg["persist_sec"])

    h0, w0 = frame.shape[:2]
    if cfg["max_width"] and w0 > cfg["max_width"]:
        s = cfg["max_width"] / w0
        frame = cv2.resize(frame, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    A.work_size = (w, h)
    # 1) Pre-processing: CLAHE is always ON
    proc = apply_clahe(frame, cfg["clahe_clip"], cfg["clahe_tile"])
    if A.bg is None:
        A.bg = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # 2) Detection: YOLOv8
    res = model.predict(proc, conf=float(cfg["conf"]), iou=float(cfg["iou"]),
                        imgsz=int(cfg["imgsz"]), verbose=False)[0]
    dets = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            dets.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         float(c), "milkfish"))
    # 3) Tracking: DeepSORT -> unique ID per fish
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
            old = reuse_lost_id(A, ltrb, t_sec, seen)
            if old is not None:
                A.alias[raw] = tid = old.id
        if tid in seen:
            continue
        seen.add(tid)
        ts = A.tracks.get(tid)
        if ts is None:
            ts = A.tracks[tid] = TrackStat(tid, t_sec)
        ts.update(ltrb, t_sec, dt)
        act.append(ts)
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
    n_det = len(det_ltrb)          # LIVE total of detected milkfish in this frame
    n = len(act)
    pol = nn_bl = cohesion = circ = radius = circ_signed = 0.0
    grp_heading, n_headed = None, 0
    ratio = 1.0
    P = np.zeros((0, 2))
    BL = np.ones(0)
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
            act_mask = np.array([t.spd_s >= MIN_MOVE_BLS for t in act])
            n_headed = int(has_h.sum())
            if n_headed >= 1:
                grp_heading = math.degrees(math.atan2(float(np.sin(rad[has_h]).mean()),
                                                      float(np.cos(rad[has_h]).mean())))
            if n_headed >= 2:
                pol = float(np.hypot(np.cos(rad[has_h]).mean(), np.sin(rad[has_h]).mean()))
            if n >= 2:
                D_tmp = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
                nn_bl = float(np.mean((D_tmp + np.eye(n) * 1e9).min(axis=1)) / max(float(BL.mean()), 1e-6))
            centroid = P.mean(axis=0)
            vec = centroid - P
            dist_c = np.linalg.norm(vec, axis=1)
            radius = float(dist_c.mean() / max(float(BL.mean()), 1e-6))
            if n >= 2:
                cohesion = 1.0 / (1.0 + radius / SCHOOL_DIST_BL)
            valid = has_h & (dist_c > 1e-6)
            if valid.any():
                cosc[valid] = (np.cos(rad[valid]) * vec[valid, 0]
                               + np.sin(rad[valid]) * vec[valid, 1]) / dist_c[valid]
            if valid.sum() >= 3:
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
    enough = n >= SCHOOL_MIN_FISH
    ynorm = (P[:, 1] / max(h, 1)) if n else np.zeros(0)
    f_surf = float((ynorm < SURFACE_Y_MAX).mean()) if n else 0.0
    f_bott = float((ynorm > BOTTOM_Y_MIN).mean()) if n else 0.0
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) if n else np.zeros((0, 0))
    is_school = np.zeros(n, bool)
    counts = Counter()
    feeding_active = bool(A.feed_mode)
    feed_elapsed = (t_sec - A.feed_on_t) if (feeding_active and A.feed_on_t is not None) else 0.0

    # ---- reference values come from the BASELINE once it is available ----
    if calibrating:
        grp_ref_spd = max(mean_spd, 1.0)
    else:
        grp_ref_spd = max(B["spd_med"], 2 * MIN_MOVE_BLS)
    coh_floor = 0.35 if calibrating else max(0.20, 0.60 * B["coh_med"])
    asp_low = min(0.65, 0.5 * B["asp_med"])
    school_intact_group = (not enough) or (cohesion >= coh_floor and pol >= 0.35 and ratio < SCATTER_RATIO)

    for i, t in enumerate(act):
        hist = getattr(t, "hist", None)
        if hist is None or (hist and t_sec - hist[-1][0] > 1.0):
            hist = t.hist = deque()
            t.surf_events = deque()
            t.in_surf = None
            t.weak_since = None
            t.corner_since = None
        x, y = float(P[i, 0]), float(P[i, 1])
        bw, bh = t.box[2] - t.box[0], t.box[3] - t.box[1]
        aspect = bw / max(bh, 1)
        hist.append((t_sec, t.speed, t.heading, x, y, aspect))
        while hist and t_sec - hist[0][0] > 10.0:
            hist.popleft()
        last1 = [s for s in hist if t_sec - s[0] <= 1.0]
        last3 = [s for s in hist if t_sec - s[0] <= 3.0]
        v = np.array([s[1] for s in last3]) if last3 else np.array([t.speed])
        ready = len(v) >= 4 and len(last3) >= 1 and (t_sec - last3[0][0] >= 1.0)
        cv = float(v.std() / max(float(v.mean()), 1e-6))
        signed_turns = []
        abs_turns = []
        for a_s, b_s in zip(last1, last1[1:]):
            if a_s[2] is not None and b_s[2] is not None and b_s[0] > a_s[0]:
                diff_signed = (b_s[2] - a_s[2] + 180.0) % 360.0 - 180.0
                signed_turns.append(diff_signed)
                abs_turns.append((abs(diff_signed), b_s[0] - a_s[0]))
        turn_rate = sum(d for d, _ in abs_turns) / max(sum(s for _, s in abs_turns), 1e-6)
        net_spin = abs(sum(signed_turns))
        others = np.delete(np.arange(n), i)
        bl_i = max(float(t.bl or 1.0), 1.0)
        yn = y / max(h, 1)
        xn = x / max(w, 1)

        # ---- collect baseline samples while calibrating (normal swimming) ----
        if calibrating and ready and not feeding_active:
            A.base_samples["speed"].append(t.speed)
            A.base_samples["turn"].append(turn_rate)
            A.base_samples["cv"].append(cv)
            A.base_samples["aspect"].append(aspect)

        # ---- deviation from baseline (z-scores) ----
        z_turn = (turn_rate - B["turn_med"]) / B["turn_sig"]
        z_cv = (cv - B["cv_med"]) / B["cv_sig"]
        z_spd = (t.speed - B["spd_med"]) / B["spd_sig"]

        if yn < SURFACE_Y_MAX:
            if t.in_surf is False:
                t.surf_events.append(t_sec)
            t.in_surf = True
        elif yn > SURFACE_Y_MAX + 0.03:
            t.in_surf = False
        while t.surf_events and t_sec - t.surf_events[0] > 10.0:
            t.surf_events.popleft()
        surface_gasp = (len(t.surf_events) >= 3) or (
            yn < 0.08 and len(last3) >= 4 and all((s[4] / max(h, 1)) < 0.09 for s in last3)
        )
        win = [s for s in hist if t_sec - s[0] <= 2.5]
        tilted_or_sinking = False
        if len(win) >= 2 and (t_sec - win[0][0] > 1.8):
            dy = np.diff([s[4] for s in win])
            net_y, net_x = float(dy.sum()), win[-1][3] - win[0][3]
            ar = np.array([s[5] for s in win])
            ar_mean = float(ar.mean())
            tilted_or_sinking = bool(
                (abs(net_y) > max(abs(net_x), 0.5 * bl_i)
                 and len(dy) > 0 and (np.sign(dy) == np.sign(net_y)).mean() >= 0.8
                 and ar_mean > 1e-6 and (float(ar.std()) / ar_mean > 0.30))
                or (aspect < asp_low)
            )
        spiraling = bool(
            (ready and net_spin >= 270.0 and len(signed_turns) >= 3
             and all(np.sign(st_) == np.sign(signed_turns[0]) for st_ in signed_turns if st_ != 0))
            or tilted_or_sinking
        )
        # Erratic: much faster AND turning far more than the baseline, or turning/variability far above baseline
        frantic_burst = bool(
            ready and (
                (z_spd > K and t.speed > 1.8 * B["spd_med"] and z_turn > K)
                or (z_turn > 1.5 * K and z_cv > K)
            )
        )
        # Jerky: stop-and-go, turning and speed variability clearly above baseline
        jerky = bool(
            ready and not frantic_burst and not spiraling
            and ((z_cv > K and z_turn > 0.6 * K) or (z_turn > 1.2 * K and z_cv > 0.5 * K))
        )
        # Weak: much slower than the rest of the school, much slower than the baseline, or still on the bottom
        weak_now = (
            (n >= 3 and len(others) > 0 and t.speed < 0.25 * float(spd[others].mean()))
            or (t.speed < MIN_MOVE_BLS and yn > BOTTOM_Y_MIN)
            or (not calibrating and B["spd_med"] >= 2 * MIN_MOVE_BLS and t.speed < 0.30 * B["spd_med"])
        )
        t.weak_since = (t.weak_since if t.weak_since is not None else t_sec) if weak_now else None
        weak = t.weak_since is not None and (t_sec - t.weak_since >= 2.5)
        isolated = bool(
            n >= 3 and len(others) > 0
            and np.linalg.norm(P[i] - np.median(P[others], axis=0)) > 4.0 * bl_i
            and np.min(D[i, others]) > 2.5 * bl_i
        )
        at_corner_or_edge = (
            (xn < CORNER_MARGIN or xn > 1.0 - CORNER_MARGIN)
            and (yn < 0.18 or yn > 0.82)
        ) or (xn < 0.06 or xn > 0.94)
        near_neighbors = int((D[i, others] < 1.8 * bl_i).sum()) if len(others) > 0 else 0
        corner_now = at_corner_or_edge and (near_neighbors >= 2 or t.speed < 0.6 * grp_ref_spd)
        t.corner_since = (t.corner_since if t.corner_since is not None else t_sec) if corner_now else None
        cornering = t.corner_since is not None and (t_sec - t.corner_since >= 2.5)
        if t.heading is not None and len(others) > 0:
            is_school[i] = any(
                D[i, j] < SCHOOL_DIST_BL * bl_i
                and act[j].heading is not None
                and angdiff(t.heading, act[j].heading) < SCHOOL_ANGLE_DEG
                for j in others
            )

        if feeding_active:
            f_spiral = bool(spiraling or aspect < asp_low)
            f_gasp = bool(surface_gasp and not f_spiral)
            f_erratic = bool(
                not f_spiral and not f_gasp and (
                    frantic_burst or (ready and z_cv > 1.1 * K and z_turn > 0.8 * K)
                )
            )
            f_bc = bool(
                not f_spiral and not f_gasp and not f_erratic and (
                    (yn > BOTTOM_Y_MIN and (t.speed < 0.7 * grp_ref_spd or feed_elapsed >= 2.0))
                    or (at_corner_or_edge and yn > FEED_ZONE_Y_MAX and feed_elapsed >= 2.0)
                )
            )
            f_broken = bool(
                not f_spiral and not f_gasp and not f_erratic and not f_bc and (
                    isolated or (n >= SCHOOL_MIN_FISH and not is_school[i] and not school_intact_group)
                )
            )
            f_weak = bool(
                not f_spiral and not f_gasp and not f_erratic and not f_bc and not f_broken and (
                    (t.speed < MIN_MOVE_BLS)
                    or (feed_elapsed >= 2.5 and yn > FEED_ZONE_Y_MAX and t.speed < 0.65 * grp_ref_spd)
                )
            )
            reason = (
                R_F_SPIRAL if f_spiral else
                R_F_GASP if f_gasp else
                R_F_ERRATIC if f_erratic else
                R_F_BC if f_bc else
                R_F_BROKEN if f_broken else
                R_F_WEAK if f_weak else ""
            )
            if calibrating:
                reason = ""                      # no verdicts until the baseline exists
            reason = persisted(t, reason, t_sec, persist_sec)
            t.reason = reason
            rhythmic_ok = (not ready) or (z_cv <= 1.2 * K and z_turn <= 1.2 * K)
            if reason:
                raw = UNUSUAL
            elif rhythmic_ok and t.speed >= MIN_MOVE_BLS and aspect >= asp_low:
                raw = FEED
            else:
                raw = UNSURE
        else:
            reason = (
                R_GASP if surface_gasp else
                R_SPIRAL if spiraling else
                R_ERRATIC if frantic_burst else
                R_WEAK if weak else
                R_CORNER if cornering else
                R_BREAK if isolated else
                R_JERKY if jerky else ""
            )
            if calibrating:
                reason = ""                      # no verdicts until the baseline exists
            reason = persisted(t, reason, t_sec, persist_sec)
            t.reason = reason
            smooth_and_strong = (
                (not ready or (z_cv <= 0.8 * K and z_turn <= 0.8 * K))
                and (t.speed >= MIN_MOVE_BLS)
            )
            if reason:
                raw = UNUSUAL
            elif is_school[i] and smooth_and_strong:
                raw = SCHOOL
            elif smooth_and_strong:
                raw = NORMAL
            else:
                raw = UNSURE
        t.raw_labels.append(raw)
        t.label = raw
        t.counts[raw] += 1
        t.dir_counts[DIR_KEYS[compass_idx(t.heading)] if t.heading is not None
                     else "dir_still"] += 1
        if reason:
            t.reason_counts[reason] += 1
        A.behavior_counts[raw] += 1
        counts[raw] += 1

    # ---- finish baseline calibration (frame-level samples + finalise) ----
    if calibrating:
        if n >= 2:
            A.base_samples["cohesion"].append(cohesion)
            A.base_samples["radius"].append(radius)
            A.base_samples["nn"].append(nn_bl)
        waited = t_sec - A.base_t0
        enough_samples = len(A.base_samples["speed"]) >= MIN_BASE_SAMPLES
        if waited >= base_win and (enough_samples or waited >= 3 * base_win):
            A.baseline = build_baseline(A.base_samples)
            A.notes.append(make_note(t_sec, "note_baseline"))

    feeding_now = feeding_active and (counts[FEED] > 0)
    n_unusual = counts[UNUSUAL]
    dominant = counts.most_common(1)[0][0] if counts else "-"
    A.peak = max(A.peak, n_det)
    A.n_proc += 1

    if n_unusual > 0:
        gstate = UNUSUAL
    elif feeding_now:
        gstate = FEED
    elif n and float(is_school.mean()) >= 0.5:
        gstate = SCHOOL
    else:
        gstate = NORMAL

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
    if (A.await_sat and enough and pol >= SCHOOL_POL_MIN and n_unusual == 0):
        A.notes.append(make_note(t_sec, "note_satiation"))
        A.await_sat = False

    # ---- group swimming pattern (judged against baseline cohesion) ----
    if n < 2:
        raw_pat = "-"
    elif ratio >= SCATTER_RATIO and away_frac >= 0.5:
        raw_pat = "Scattering"
    elif n_active / n < 0.2:
        raw_pat = "Resting"
    elif ratio < CONTRACT_RATIO and pol < SCHOOL_POL_MIN:
        raw_pat = "Converging"
    elif pol >= SCHOOL_POL_MIN:
        raw_pat = "Parallel"
    elif circ >= 0.5:
        raw_pat = "Circular"
    elif cohesion < coh_floor:
        raw_pat = "Dispersed"
    else:
        raw_pat = "Mixed"
    A.pat_hist.append(raw_pat)
    pattern = Counter(A.pat_hist).most_common(1)[0][0]
    A.cur_pattern = pattern
    if pattern != "-":
        A.pattern_counts[pattern] += 1

    if pattern == "Scattering":
        dkey = "dir_out"
    elif pattern == "Converging":
        dkey = "dir_in"
    elif pattern == "Resting":
        dkey = "dir_still"
    elif pattern == "Circular":
        dkey = "dir_cw" if circ_signed > 0 else "dir_ccw"
    elif grp_heading is not None and (pol >= 0.3 or n_headed == 1):
        dkey = DIR_KEYS[compass_idx(grp_heading)]
    elif n == 0:
        dkey = "-"
    elif n_headed == 0:
        dkey = "dir_still"
    else:
        dkey = "dir_varied"

    A.live_fish = sorted(
        [(t.id,
          DIR_KEYS[compass_idx(t.heading)] if t.heading is not None else "dir_still",
          t.speed,
          t.label,
          t.reason) for t in act],
        key=lambda x: x[0]
    )

    ugroups: dict = {}
    for t in act:
        if t.label == UNUSUAL:
            ugroups.setdefault(t.reason or R_JERKY, []).append(str(t.id))
    udetail = ";".join(f"{r}|{','.join(ids)}" for r, ids in ugroups.items())

    row = dict(time_s=round(t_sec, 2), frame=idx, fish_count=n_det,
               tracked=n, pending=len(pending),
               active=n_active, inactive=n_inactive,
               mean_speed_bls=round(mean_spd, 3),
               alignment=round(pol, 3),
               cohesion=round(cohesion * 100, 1), nn_dist_bl=round(nn_bl, 3),
               surface_pct=round(f_surf * 100, 1), bottom_pct=round(f_bott * 100, 1),
               pattern=pattern, direction=dkey, state=gstate,
               feeding_mode=feeding_active, calibrating=calibrating,
               unusual_detail=udetail,
               normal=counts[NORMAL], schooling=counts[SCHOOL],
               feeding=counts[FEED], unusual=n_unusual, unclassified=counts[UNSURE],
               dominant=dominant)
    A.timeline.append(row)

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

    # ---- ALERTS: fish ID + swimming pattern + behavioral classification ----
    new_alerts, A.monitor = [], []
    for k in KINDS:
        hit = [t for t in act if t.reason == KIND_REASON[k]]
        ids = [t.id for t in hit]
        if ids and t_sec - A.last_alert.get(k, -1e9) >= cfg["alert_cooldown"]:
            info = [(t.id,
                     DIR_KEYS[compass_idx(t.heading)] if t.heading is not None else "dir_still",
                     float(t.speed)) for t in hit]
            new_alerts.append(make_alert(k, KIND_SEV[k], t_sec, ids, f"{len(ids)}/{n}",
                                         pattern=pattern, info=info))
            A.last_alert[k] = t_sec
        A.monitor.append((k, bool(ids), ("mon_count", dict(n=len(ids))) if ids else ("mon_clear", {})))
    A.alerts.extend(new_alerts)

    tr_ov = []
    for t in act:
        txt = f"#{t.id} {t.speed:.1f}BL/s"
        tag = (SHORT_REASON.get(t.reason, "abnormal") if t.label == UNUSUAL else
               {NORMAL: "normal", SCHOOL: "schooling", FEED: "feeding",
                UNSURE: ""}[t.label])
        if tag:
            txt += " | " + tag
        tr_ov.append((t.box, BEH_BGR[t.label], txt, list(t.trail)))
    A.overlay = dict(tracks=tr_ov, pending=list(pending), n=n_det,
                     uid=len(A.tracks), cal=calibrating, alert=n_unusual > 0)
    out = draw_overlay(frame.copy(), A.overlay, t_sec)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), row, new_alerts

_FALLBACK_LOGO = (
    "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='%230d9488'/>"
    "<path d='M10 32c8-12 24-14 36-4l8-6v20l-8-6c-12 10-28 8-36-4z' fill='white'/>"
    "<circle cx='22' cy='29' r='2' fill='%230d9488'/></svg>")

def logo_uri() -> str:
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

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --r: 12px;
}

.stApp {
  background: __MAIN__;
  font-size: 14px;
}
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3,
.stApp input, .stApp textarea, .stApp button p, .stApp td, .stApp th {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }
.block-container { padding: 1rem clamp(0.75rem, 2.5vw, 2rem) 2.5rem; max-width: 1380px; }

section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
  background: __SIDE__;
  border-right: 1px solid __BORDER__;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.1rem; }
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { background: transparent; }
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] small {
  color: __SIDE_TEXT__;
}

.sb-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 4px 12px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.2);
  margin-bottom: 10px;
}
.sb-brand img {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  object-fit: cover;
  flex: none;
}
.sb-brand-title {
  font-size: 0.78rem;
  font-weight: 650;
  line-height: 1.25;
  color: __SIDE_TEXT__;
}
.sb-brand-sub {
  font-size: 0.7rem;
  font-style: italic;
  color: __SIDE_MUTED__;
  margin-top: 2px;
}

section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: rgba(255, 255, 255, 0.92);
  border-radius: 9px;
  border: 1px solid __BORDER__;
  min-height: 34px;
}
section[data-testid="stSidebar"] [data-baseweb="select"] * {
  color: #0f172a !important;
  font-size: 0.78rem !important;
}

.sb-menu-lbl {
  font-size: 0.68rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: __SIDE_MUTED__;
  margin: 14px 0 6px 4px;
}

.st-key-nav button {
  justify-content: flex-start;
  border: none;
  background: transparent;
  border-radius: 9px;
  min-height: 2.25rem;
  margin-bottom: 2px;
  box-shadow: none;
}
.st-key-nav button:hover {
  background: rgba(148, 163, 184, 0.14);
}
.st-key-nav button[kind="primary"],
.st-key-nav button[data-testid="stBaseButton-primary"] {
  background: __SOFT__;
  border-left: 3px solid __ACCENT__;
}
.st-key-nav button[kind="primary"] p,
.st-key-nav button[data-testid="stBaseButton-primary"] p {
  color: __ACCENT__ !important;
  font-weight: 600;
}

.dash-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}
.dash-header h2 {
  font-size: 1.1rem !important;
  font-weight: 650 !important;
  margin: 0 !important;
  padding: 0 !important;
  color: __TEXT__;
  letter-spacing: -0.015em;
}
.status-tag {
  font-size: 0.72rem;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 999px;
  background: __CARD__;
  border: 1px solid __BORDER__;
  color: __MUTED__;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.status-tag i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #94a3b8;
  display: inline-block;
}
.status-tag.running i { background: #10b981; }
.status-tag.paused i { background: #f59e0b; }
.status-tag.completed i { background: __ACCENT__; }

.empty-video {
  background: #0f172a;
  border: 1px dashed #334155;
  border-radius: var(--r);
  color: #94a3b8;
  min-height: 240px;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 1.5rem;
  font-size: 0.86rem;
}
[data-testid="stMain"] img {
  border-radius: var(--r);
  border: 1px solid __BORDER__;
}

.dt-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  background: __CARD__;
  border: 1px solid __BORDER__;
  border-radius: 9px;
  padding: 6px 12px;
  margin: 6px 0 8px;
  font-size: 0.76rem;
  color: __MUTED__;
  font-variant-numeric: tabular-nums;
}
.dt-bar b {
  color: __TEXT__;
  font-weight: 600;
}

.st-key-ctrl_row_1 [data-testid="stHorizontalBlock"],
.st-key-ctrl_row_2 [data-testid="stHorizontalBlock"] {
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  gap: 8px !important;
}
.st-key-ctrl_row_1 [data-testid="stColumn"],
.st-key-ctrl_row_1 [data-testid="column"],
.st-key-ctrl_row_2 [data-testid="stColumn"],
.st-key-ctrl_row_2 [data-testid="column"] {
  min-width: 0 !important;
  flex: 1 1 0 !important;
  width: auto !important;
}

[data-testid="stMain"] button,
[data-testid="stMain"] [data-testid="stPopover"] > button {
  background: __CARD__;
  border: 1px solid __BORDER__;
  border-radius: 9px;
  min-height: 2.3rem;
  padding: 0 8px;
  box-shadow: none;
  transition: all 0.12s ease;
}
[data-testid="stMain"] button:hover {
  border-color: __ACCENT__;
}
[data-testid="stMain"] button p {
  font-size: 0.8rem;
  font-weight: 550;
  color: __TEXT__;
  white-space: nowrap;
}
[data-testid="stMain"] button:disabled {
  opacity: 0.45;
}

.st-key-btn_feed_on_active button {
  background: __SOFT__ !important;
  border-color: __ACCENT__ !important;
}
.st-key-btn_feed_on_active button p {
  color: __ACCENT__ !important;
  font-weight: 700 !important;
}
.st-key-btn_feed_off_active button {
  background: #f1f5f9 !important;
  border-color: #64748b !important;
}
.st-key-btn_feed_off_active button p {
  color: #0f172a !important;
  font-weight: 700 !important;
}

.st-key-btn_start button {
  background: __ACCENT__ !important;
  border-color: __ACCENT__ !important;
}
.st-key-btn_start button p {
  color: #ffffff !important;
  font-weight: 600 !important;
}
.st-key-btn_stop button:not(:disabled) {
  border-color: #fecaca !important;
  background: #fef2f2 !important;
}
.st-key-btn_stop button:not(:disabled) p {
  color: #dc2626 !important;
  font-weight: 600 !important;
}

.m-grid4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
}
.m-grid3 {
  display: grid;
  grid-template-columns: 1fr 1fr 2fr;
  gap: 8px;
  margin-top: 8px;
}
.m-card {
  background: __CARD__;
  border: 1px solid __BORDER__;
  border-radius: var(--r);
  padding: 10px 12px;
}
.m-card.uid-alert {
  background: #fef2f2;
  border-color: #fca5a5;
  border-left: 4px solid #ef4444;
}
.m-card .k {
  font-size: 0.66rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: __MUTED__;
}
.m-card.uid-alert .k { color: #dc2626; }
.m-card .v {
  font-size: 1.35rem;
  font-weight: 650;
  color: __TEXT__;
  margin-top: 3px;
  line-height: 1.15;
  font-variant-numeric: tabular-nums;
}
.m-card .sub-alert {
  margin-top: 5px;
  font-size: 0.72rem;
  font-weight: 600;
  color: #b91c1c;
}
.m-card .sub-ok {
  margin-top: 5px;
  font-size: 0.72rem;
  color: __MUTED__;
}

.m-panel {
  background: __CARD__;
  border: 1px solid __BORDER__;
  border-radius: var(--r);
  padding: 12px 14px;
  margin-top: 8px;
}
.m-panel-title {
  font-size: 0.7rem;
  font-weight: 650;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: __MUTED__;
  margin-bottom: 6px;
}
.m-tbl-wrap {
  max-height: 240px;
  overflow: auto;
}
.m-tbl {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.8rem;
}
.m-tbl th {
  text-align: left;
  font-size: 0.66rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: __MUTED__;
  padding: 7px 8px;
  border-bottom: 1px solid __BORDER__;
  background: __CARD__;
  position: sticky;
  top: 0;
}
.m-tbl td {
  padding: 8px 8px;
  border-bottom: 1px solid __BORDER__;
  color: __TEXT__;
  font-variant-numeric: tabular-nums;
  vertical-align: top;
}
.m-tbl tr:last-child td { border-bottom: none; }
.m-tbl tr:hover td { background: __MAIN__; }

.uid-sub-alert {
  margin-top: 3px;
  font-size: 0.7rem;
  font-weight: 650;
  color: #dc2626;
}

.dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  margin-right: 6px;
}
.pill-ok {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 600;
  background: #ecfdf5;
  color: #059669;
}
.pill-bad {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 600;
  background: #fef2f2;
  color: #dc2626;
}

.alert-banner {
  background: #fef2f2;
  border: 1px solid #fca5a5;
  border-left: 4px solid #ef4444;
  border-radius: var(--r);
  padding: 10px 12px;
  margin-top: 8px;
}
.alert-banner .ttl { font-size: 0.82rem; font-weight: 700; color: #b91c1c; }
.alert-banner .sub { font-size: 0.76rem; color: #475569; margin: 3px 0 6px; }
.alert-banner .m-tbl td, .alert-banner .m-tbl th { background: transparent; }
.calib-banner {
  background: #fffbeb;
  border: 1px solid #fcd34d;
  border-left: 4px solid #f59e0b;
  border-radius: var(--r);
  padding: 9px 12px;
  margin-top: 8px;
  font-size: 0.8rem;
  color: #92400e;
}

.verdict-strip {
  padding: 9px 12px;
  border-radius: 9px;
  background: __SOFT__;
  border-left: 3px solid __ACCENT__;
  margin-bottom: 8px;
  font-size: 0.83rem;
}
.verdict-strip.warn {
  background: #fffbeb;
  border-left-color: #f59e0b;
}
.verdict-strip.bad {
  background: #fef2f2;
  border-left-color: #ef4444;
}
.verdict-strip b { color: __TEXT__; }
.verdict-strip .sub { color: __MUTED__; font-size: 0.78rem; margin-top: 2px; }

.alertcard {
  background: __CARD__;
  border: 1px solid __BORDER__;
  border-left: 4px solid #f59e0b;
  border-radius: var(--r);
  padding: 12px 14px;
  margin-bottom: 8px;
}
.alertcard.Critical { border-left-color: #ef4444; }
.sev {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 650;
}
.sev.Critical { background: #fee2e2; color: #b91c1c; }
.sev.Warning { background: #fef3c7; color: #b45309; }

@media (max-width: 720px) {
  .m-grid4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .m-grid3 { grid-template-columns: 1fr; }
}
</style>
"""

def inject_css():
    th = THEMES[st.session_state.theme]
    css = CSS
    for key, val in th.items():
        css = css.replace(f"__{key.upper()}__", val)
    st.markdown(css, unsafe_allow_html=True)

def sidebar():
    ss = st.session_state
    with st.sidebar:
        st.markdown(
            f'<div class="sb-brand">'
            f'<img src="{logo_uri()}" alt="Logo">'
            f'<div><div class="sb-brand-title">{APP_TITLE}</div>'
            f'<div class="sb-brand-sub">{T("app_subtitle")}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox(T("theme"), list(THEMES), key="theme", label_visibility="collapsed")
        with c2:
            st.selectbox(T("language"), LANGS, key="lang", label_visibility="collapsed")

        st.markdown(f'<div class="sb-menu-lbl">{T("navigation")}</div>', unsafe_allow_html=True)
        with st.container(key="nav"):
            for name, icon in NAV:
                st.button(
                    T("nav_" + name),
                    key=f"nav_{name}",
                    icon=icon,
                    type="primary" if ss.page == name else "secondary",
                    on_click=go_page,
                    args=(name,),
                    **WIDE,
                )

def page_header(title: str):
    status = current_status()
    cls = status.lower() if status in ("Running", "Paused", "Completed") else ""
    st.markdown(
        f'<div class="dash-header">'
        f'<h2>{T("nav_" + title)}</h2>'
        f'<span class="status-tag {cls}"><i></i>{status_label(status)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

def datetime_bar_html(A: Analysis, info) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d  %I:%M:%S %p")
    vid_t = fmt_t(A.timeline[-1]["time_s"]) if A.timeline else "00:00:00"
    dur_t = fmt_t(info["duration"]) if info else "00:00:00"
    fname = info["name"] if info else "—"
    return (
        f'<div class="dt-bar">'
        f'<span><b>Date & Time:</b> {now_str}</span>'
        f'<span><b>Video:</b> {fname} ({vid_t} / {dur_t})</span>'
        f'</div>'
    )

def baseline_status_text(A: Analysis) -> str:
    ss = st.session_state
    total = int(ss.baseline_seconds)
    if A.baseline is None:
        done = 0
        if A.timeline and A.base_t0 is not None:
            done = max(0, min(total, int(A.timeline[-1]["time_s"] - A.base_t0)))
        return T("bl_calibrating", done=done, total=total)
    if A.baseline.get("src") == "default":
        return T("bl_default")
    return T("bl_ready", n=A.baseline.get("n", 0))

def live_metrics_html(A: Analysis, info) -> str:
    last = A.timeline[-1] if A.timeline else None
    fish_n = last["fish_count"] if last else "0"          # LIVE total detections
    act_n = last["active"] if last else "0"
    inact_n = last["inactive"] if last else "0"
    coh_txt = f'{last["cohesion"]:.0f}%' if last else "0%"
    fps_txt = f'{info["fps"]:.1f}' if info else "—"
    uid_n = len(A.tracks)

    alert_ids = [f"#{tid:02d}" for tid, _dk, _sp, lbl, _rs in A.live_fish if lbl == UNUSUAL]
    if alert_ids:
        uid_card_cls = "m-card uid-alert"
        uid_sub_html = f'<div class="sub-alert">Alert IDs: {", ".join(alert_ids)}</div>'
    else:
        uid_card_cls = "m-card"
        uid_sub_html = f'<div class="sub-ok">{T("alert_clear")}</div>'

    row1 = (
        f'<div class="m-grid4">'
        f'<div class="m-card"><div class="k">{T("k_detected")}</div><div class="v">{fish_n}</div>'
        f'<div class="sub-ok">Peak {A.peak}</div></div>'
        f'<div class="m-card"><div class="k">{T("k_active")}</div><div class="v">{act_n}</div></div>'
        f'<div class="m-card"><div class="k">{T("k_inactive")}</div><div class="v">{inact_n}</div></div>'
        f'<div class="m-card"><div class="k">{T("k_cohesion")}</div><div class="v">{coh_txt}</div></div>'
        f'</div>'
    )
    row2 = (
        f'<div class="m-grid3">'
        f'<div class="m-card"><div class="k">{T("k_fps")}</div><div class="v">{fps_txt}</div></div>'
        f'<div class="{uid_card_cls}"><div class="k">{T("k_unique_id")}</div><div class="v">{uid_n}</div>{uid_sub_html}</div>'
        f'<div class="m-card"><div class="k">CLAHE · {T("k_baseline")}</div>'
        f'<div class="v" style="font-size:1.05rem;">CLAHE ON · {baseline_status_text(A)}</div>'
        f'<div class="sub-ok">Clip {st.session_state.get("clahe_clip", 2.0):.1f} · '
        f'Grid {st.session_state.get("clahe_tile", 8)}</div></div>'
        f'</div>'
    )
    return row1 + row2

def live_banner_html(A: Analysis) -> str:
    """Live alert: ID of every fish with abnormal behavior, its swimming pattern and classification."""
    abn = [x for x in A.live_fish if x[3] == UNUSUAL]
    if abn:
        rows = []
        for tid, dkey, spd, _lbl, reason in abn:
            cat = T(REASON_KEYS[reason]) if reason in REASON_KEYS else "—"
            rows.append(
                f"<tr><td><b>#{tid:02d}</b></td><td>{T(dkey)} &middot; {spd:.2f} BL/s</td>"
                f"<td>{beh(UNUSUAL)}</td><td>{cat}</td></tr>")
        return (
            f'<div class="alert-banner">'
            f'<div class="ttl">{T("alert_live")}</div>'
            f'<div class="sub">{T("ac_pattern")}: <b>{pat(A.cur_pattern)}</b></div>'
            f'<table class="m-tbl"><thead><tr>'
            f'<th>{T("col_ids")}</th><th>{T("ac_swim")}</th>'
            f'<th>{T("ac_class")}</th><th>{T("col_reason")}</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
    if A.baseline is None and A.timeline:
        return f'<div class="calib-banner"><b>{baseline_status_text(A)}</b> — {T("calib_note")}</div>'
    return ""

def live_table_html(A: Analysis) -> str:
    if not A.live_fish:
        return (
            f'<div class="m-panel">'
            f'<div class="m-panel-title">{T("col_ids")} &middot; {T("col_pattern")} &middot; {T("col_behavior")}</div>'
            f'<div style="color:#64748b;font-size:0.82rem;">{T("no_tracks")}</div>'
            f'</div>'
        )

    rows = []
    for tid, dkey, spd, label, reason in A.live_fish:
        id_str = f"{tid:02d}"
        dir_str = T(dkey)
        beh_str = f'<span class="dot" style="background:{BEH_HEX[label]}"></span>{beh(label)}'
        spd_str = f"{spd:.2f} BL/s"
        if label == UNUSUAL:
            r_short = SHORT_REASON.get(reason, "Abnormal")
            id_cell = f'<b>{id_str}</b><div class="uid-sub-alert">Alert: {r_short}</div>'
            st_html = f'<span class="pill-bad">{r_short}</span>'
        else:
            id_cell = f'<b>{id_str}</b>'
            st_html = f'<span class="pill-ok">Normal</span>'
        rows.append(
            f"<tr><td>{id_cell}</td><td>{dir_str}</td>"
            f"<td>{beh_str}</td><td>{spd_str}</td><td>{st_html}</td></tr>"
        )

    return (
        f'<div class="m-panel">'
        f'<div class="m-panel-title">{T("ac_pattern")}: {pat(A.cur_pattern)}</div>'
        f'<div class="m-tbl-wrap">'
        f'<table class="m-tbl">'
        f'<thead><tr>'
        f'<th>{T("col_ids")}</th>'
        f'<th>{T("col_pattern")}</th>'
        f'<th>{T("col_behavior")}</th>'
        f'<th>{T("col_spd")}</th>'
        f'<th>{T("col_status")}</th>'
        f'</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody>'
        f'</table></div></div>'
    )

def alert_summary_html(A: Analysis, partial: bool = False) -> str:
    title = T("sum_title") + (f" ({T('sum_partial')})" if partial else "")
    if not A.timeline and not A.alerts:
        return (
            f'<div class="m-panel">'
            f'<div class="m-panel-title">{title}</div>'
            f'<div style="color:#64748b;font-size:0.82rem;">{T("sum_empty")}</div>'
            f'</div>'
        )

    n_c = sum(1 for a in A.alerts if a["severity"] == "Critical")
    if A.timeline:
        df = pd.DataFrame(A.timeline)
        tot = sum(A.behavior_counts[b] for b in SHOWN) or 1
        share = {b: 100.0 * A.behavior_counts[b] / tot for b in SHOWN}
        if n_c or share[UNUSUAL] >= 10:
            vk, cls = "sum_v_attn", "bad"
        elif A.alerts or share[UNUSUAL] >= 3:
            vk, cls = "sum_v_watch", "warn"
        else:
            vk, cls = "sum_v_ok", ""
        dom_b = max(SHOWN, key=lambda b: A.behavior_counts[b])
        dom_p = A.pattern_counts.most_common(1)[0][0] if A.pattern_counts else "-"
        dur = fmt_t(df["time_s"].max())
        summary_line = T("sum_text", dur=dur, beh=beh(dom_b), pct=f"{share[dom_b]:.0f}",
                         pat=pat(dom_p), alerts=len(A.alerts))
        summary_line += f" · {T('k_baseline')}: {baseline_status_text(A)}"
    else:
        vk, cls = ("sum_v_attn", "bad") if n_c else ("sum_v_watch", "warn")
        summary_line = f"Alerts: {len(A.alerts)}"

    agg = {}
    for t in A.tracks.values():
        for r in t.reason_counts:
            agg.setdefault(r, []).append(t.id)
    for a in A.alerts:
        r = a.get("reasons", "")
        if r and r not in agg:
            agg[r] = []

    rec_rows = []
    for r, ids in sorted(agg.items(), key=lambda kv: -len(kv[1])):
        r_name = T(REASON_KEYS[r]) if r in REASON_KEYS else r
        r_steps = rec_steps(r) if r in REC_KEYS else ""
        ids_txt = ", ".join(f"#{i:02d}" for i in sorted(set(ids))) if ids else "—"
        rec_rows.append(f"<tr><td><b>{r_name}</b></td><td>{ids_txt}</td><td>{r_steps}</td></tr>")

    rec_table = ""
    if rec_rows:
        rec_table = (
            f'<table class="m-tbl" style="margin-top:8px;">'
            f'<thead><tr><th>{T("col_reason")}</th><th>{T("col_ids")}</th><th>{T("rec_label")}</th></tr></thead>'
            f'<tbody>{"".join(rec_rows)}</tbody></table>'
        )

    return (
        f'<div class="m-panel">'
        f'<div class="m-panel-title">{title}</div>'
        f'<div class="verdict-strip {cls}">'
        f'<b>{T(vk)}</b>'
        f'<div class="sub">{summary_line}</div>'
        f'</div>'
        f'{rec_table}'
        f'</div>'
    )

def show_frame(ui_video, rgb):
    ui_video.image(rgb, channels="RGB", output_format="JPEG", **WIDE)

# ----------------------------------------------------------------------------
# Per-fish summary (shared by Dashboard results and Analytics)
# ----------------------------------------------------------------------------
TRACK_COLS = {"Track ID": "col_track_id", "First seen (s)": "col_first",
              "Last seen (s)": "col_last", "Samples": "col_samples",
              "Mean speed (BL/s)": "col_speed", "Max speed (BL/s)": "col_max_speed",
              "Path length (BL)": "col_path", "Mean turn (deg)": "col_turn",
              "Dominant behavior": "k_dominant", "Swimming pattern": "col_swim_pat",
              "Unusual (%)": "col_unusual_pct", "Abnormal categories": "col_abn_cats",
              "Status": "col_status"}

def fish_df(A: Analysis, loc: bool = False) -> pd.DataFrame:
    """One row per detected/tracked milkfish. loc=True -> localized text (UI); False -> English (CSV)."""
    tr = (lambda k: T(k)) if loc else (lambda k: TR[k][0])
    bh = beh if loc else (lambda b: b)
    rows = []
    for t in sorted(A.tracks.values(), key=lambda x: x.id):
        dm = top_beh(t.counts) if t.counts else "-"
        un = 100 * t.counts[UNUSUAL] / max(t.n, 1)
        dk = t.dir_counts.most_common(1)[0][0] if t.dir_counts else "dir_still"
        cats = ", ".join(tr(REASON_KEYS[r]) for r, _ in t.reason_counts.most_common()) or "—"
        rows.append({
            "Track ID": t.id, "First seen (s)": round(t.first_t, 1),
            "Last seen (s)": round(t.last_t, 1), "Samples": t.n,
            "Mean speed (BL/s)": round(t.sum_speed / max(t.n, 1), 2),
            "Max speed (BL/s)": round(t.max_speed, 2),
            "Path length (BL)": round(t.dist, 1),
            "Mean turn (deg)": round(t.turn_sum / max(t.turn_n, 1), 1),
            "Dominant behavior": bh(dm), "Swimming pattern": tr(dk),
            "Unusual (%)": round(un, 1), "Abnormal categories": cats,
            "Status": tr("st_fish_abn") if t.reason_counts else tr("st_fish_normal"),
        })
    df = pd.DataFrame(rows, columns=list(TRACK_COLS))
    if loc:
        df = df.rename(columns={k: T(v) for k, v in TRACK_COLS.items()})
    return df

def trajectory_image(A: Analysis):
    w, h = A.work_size
    if not (w and h):
        return None
    canvas = np.full((h, w, 3), 14, np.uint8)
    if A.bg is not None:
        canvas = (A.bg.astype(np.float32) * 0.35).astype(np.uint8)
    for t in A.tracks.values():
        if len(t.path) > 1:
            abn = bool(t.reason_counts)
            col = (239, 68, 68) if abn else tuple(reversed(id_color(t.id)))   # abnormal = red
            cv2.polylines(canvas, [np.array(t.path, np.int32).reshape(-1, 1, 2)],
                          False, col, 3 if abn else 2, cv2.LINE_AA)
            x, y = t.path[-1]
            cv2.putText(canvas, ("!" if abn else "") + str(t.id), (int(x) + 4, int(y) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return canvas

def final_results(A: Analysis):
    partial = not A.finished
    st.subheader("Behavior analysis" + (f" ({T('sum_partial')})" if partial else ""))
    total = sum(A.behavior_counts[b] for b in SHOWN)
    table = pd.DataFrame({
        "Behavior": [beh(b) for b in SHOWN],
        "Observations": [A.behavior_counts[b] for b in SHOWN],
        T("share_pct"): [round(100 * A.behavior_counts[b] / (total or 1), 1) for b in SHOWN],
    })
    st.dataframe(table, hide_index=True, **WIDE)
    if total:
        st.bar_chart(table.set_index("Behavior")[[T("share_pct")]], horizontal=True)

    st.subheader("Overall result")
    df = pd.DataFrame(A.timeline)
    stats = [
        (T("frames_analysed"), A.n_proc),
        (T("avg_fish_frame"), f'{df["fish_count"].mean():.1f}'),
        (T("peak_count"), A.peak),
        (T("k_dominant"), beh(top_beh(A.behavior_counts)) if total else "-"),
    ]
    cards = "".join(f'<div class="m-card"><div class="k">{k}</div><div class="v">{v}</div></div>'
                    for k, v in stats)
    st.markdown(f'<div class="m-grid4">{cards}</div>', unsafe_allow_html=True)
    st.markdown(alert_summary_html(A, partial=partial), unsafe_allow_html=True)

    # ---- overall detected milkfish ------------------------------------
    st.subheader(T("sub_overall"))
    n_ids = len(A.tracks)
    n_abn = sum(1 for t in A.tracks.values() if t.reason_counts)
    stats2 = [
        (T("k_unique_fish"), n_ids),
        (T("k_abn_fish"), n_abn),
        (T("k_norm_fish"), n_ids - n_abn),
        (T("k_total_alerts"), len(A.alerts)),
    ]
    cards2 = "".join(f'<div class="m-card{" uid-alert" if (k == T("k_abn_fish") and v) else ""}">'
                     f'<div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in stats2)
    st.markdown(f'<div class="m-grid4">{cards2}</div>', unsafe_allow_html=True)
    st.write("")
    st.dataframe(fish_df(A, loc=True), hide_index=True, **WIDE)
    img = trajectory_image(A)
    if img is not None:
        st.image(img, channels="RGB", caption=T("sub_traj"), **WIDE)
    st.download_button(T("dl_tracks"), fish_df(A).to_csv(index=False).encode("utf-8-sig"),
                       "milkfish_detected_summary.csv", "text/csv", key="dl_fish_dash", **WIDE)

def page_dashboard(cfg):
    ss = st.session_state
    A: Analysis = ss.A
    info = ss.video_info

    page_header("Dashboard")

    ui_video = st.empty()
    ui_prog = st.empty()

    ui_dt = st.empty()
    ui_dt.markdown(datetime_bar_html(A, info), unsafe_allow_html=True)

    with st.container(key="ctrl_row_1"):
        f1, f2 = st.columns(2)
        with f1:
            st.button(
                T("feed_on_btn"),
                key="btn_feed_on_active" if A.feed_mode else "btn_feed_on",
                icon=":material/restaurant:",
                on_click=set_feed_mode,
                args=(True,),
                disabled=not ss.video_path or A.feed_mode,
                **WIDE,
            )
        with f2:
            st.button(
                T("feed_off_btn"),
                key="btn_feed_off" if A.feed_mode else "btn_feed_off_active",
                icon=":material/do_not_disturb_on:",
                on_click=set_feed_mode,
                args=(False,),
                disabled=not ss.video_path or (not A.feed_mode),
                **WIDE,
            )

    with st.container(key="ctrl_row_2"):
        c_up, c_st, c_sp = st.columns(3)
        with c_up:
            with st.popover(T("upload"), icon=":material/upload:", **WIDE):
                st.file_uploader(
                    T("video_source"),
                    type=VIDEO_TYPES,
                    key="uploader",
                    on_change=handle_upload,
                )
                if ss.video_path:
                    st.button(T("reset"), icon=":material/restart_alt:",
                              on_click=on_reset, disabled=ss.running, **WIDE)
        with c_st:
            st.button(
                T("start"),
                key="btn_start",
                icon=":material/play_arrow:",
                disabled=ss.running or not ss.video_path,
                on_click=on_start,
                **WIDE,
            )
        with c_sp:
            st.button(
                T("stop"),
                key="btn_stop",
                icon=":material/stop:",
                disabled=not ss.running,
                on_click=on_stop,
                **WIDE,
            )

    model_path = resolve_path(cfg["model_path"])
    if not os.path.isfile(model_path):
        st.warning(T("model_missing", path=cfg["model_path"]))

    ui_banner = st.empty()
    ui_metrics = st.empty()
    ui_table = st.empty()

    if ss.last_frame is not None:
        show_frame(ui_video, ss.last_frame)
    elif ss.preview is not None:
        show_frame(ui_video, ss.preview)
    else:
        ui_video.markdown(f'<div class="empty-video">{T("empty_upload")}</div>',
                          unsafe_allow_html=True)

    ui_banner.markdown(live_banner_html(A), unsafe_allow_html=True)
    ui_metrics.markdown(live_metrics_html(A, info), unsafe_allow_html=True)
    ui_table.markdown(live_table_html(A), unsafe_allow_html=True)

    if A.timeline and not ss.running:
        final_results(A)

    max_sec = int(cfg.get("max_seconds") or 0)
    fps = info["fps"] if info else 25.0
    eff_total = info["frames"] if info else 0
    if info and max_sec > 0:
        eff_total = min(info["frames"], int(max_sec * fps))

    if info and eff_total:
        ui_prog.progress(min(1.0, A.pos / eff_total),
                         text=T("frame_progress", pos=A.pos, total=eff_total))

    if ss.running:
        run_loop(cfg, ui_video, ui_prog, ui_dt, ui_banner, ui_metrics, ui_table)

def fire_alert_fx(slot, sound: bool, vibrate: bool):
    js = f"/* {time.time()} */"
    if vibrate:
        js += "try { window.parent.navigator.vibrate([300, 150, 300]); } catch (e) {}"
    if sound:
        js += """try {
          const c = new (window.AudioContext || window.webkitAudioContext)();
          const o = c.createOscillator();
          o.frequency.value = 880;
          o.connect(c.destination);
          o.start();
          o.stop(c.currentTime + 0.6);
        } catch (e) {}"""
    with slot:
        components.html(f"<script>{js}</script>", height=0)

def run_loop(cfg, ui_video, ui_prog, ui_dt, ui_banner, ui_metrics, ui_table):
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
    except Exception as e:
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
    max_sec = int(cfg.get("max_seconds") or 0)
    max_frames = int(max_sec * fps) if max_sec > 0 else info["frames"]
    total = max(1, max_frames or info["frames"] or 1)
    last_ui = 0.0
    realtime = bool(cfg.get("realtime", False))
    ui_gap = 0.06 if realtime else 0.12
    wall0, t0 = time.time(), A.pos / fps

    ui_fx = st.empty()
    while ss.running:
        if max_frames and A.pos >= max_frames:
            A.finished = True
            ss.running = False
            break
        if not cap.grab():
            A.finished = True
            ss.running = False
            break
        idx = A.pos
        A.pos += 1
        analyse = (idx % stride == 0)
        show = realtime and A.overlay is not None and (time.time() - last_ui >= ui_gap)
        if not analyse and not show:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        if analyse:
            try:
                rgb, row, _alerts = analyze_frame(frame, idx, A, model, cfg, fps, dt)
                if any(a["severity"] == "Critical" for a in _alerts):
                    fire_alert_fx(ui_fx, cfg["sound"], cfg["vibrate"])
            except Exception as e:
                ss.running = False
                cap.release()
                ui_prog.error(T("err_run", idx=idx, e=f"{type(e).__name__}: {e}"))
                with st.expander(T("err_details")):
                    st.code(traceback.format_exc())
                return
        else:
            ww, wh = A.work_size
            f = frame if (not ww or frame.shape[1] == ww) else cv2.resize(
                frame, (ww, wh), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(draw_overlay(f.copy(), A.overlay, idx / fps),
                               cv2.COLOR_BGR2RGB)
        ss.last_frame = rgb
        if realtime:
            ahead = wall0 + (idx / fps - t0) - time.time()
            if ahead > 0:
                time.sleep(min(ahead, 0.25))
        now = time.time()
        if now - last_ui >= ui_gap:
            last_ui = now
            show_frame(ui_video, rgb)
            ui_prog.progress(min(1.0, A.pos / total),
                             text=T("frame_progress_t", pos=A.pos, total=total,
                                    t=fmt_t(idx / fps)))
            ui_dt.markdown(datetime_bar_html(A, info), unsafe_allow_html=True)
            if analyse:
                ui_banner.markdown(live_banner_html(A), unsafe_allow_html=True)
                ui_metrics.markdown(live_metrics_html(A, info), unsafe_allow_html=True)
                ui_table.markdown(live_table_html(A), unsafe_allow_html=True)
    cap.release()
    if A.finished:
        st.rerun()

def page_analytics(cfg):
    A: Analysis = st.session_state.A
    page_header("Analytics")
    if not A.timeline:
        st.info(T("no_results"))
        return
    df = pd.DataFrame(A.timeline)
    dom = beh(top_beh(A.behavior_counts)) if A.behavior_counts else "-"
    st.markdown(
        '<div class="m-grid4">'
        f'<div class="m-card"><div class="k">{T("frames_analysed")}</div><div class="v">{A.n_proc}</div></div>'
        f'<div class="m-card"><div class="k">{T("avg_fish_frame")}</div><div class="v">{df["fish_count"].mean():.1f}</div></div>'
        f'<div class="m-card"><div class="k">{T("peak_count")}</div><div class="v">{A.peak}</div></div>'
        f'<div class="m-card"><div class="k">{T("k_dominant")}</div><div class="v" style="font-size:1rem;">{dom}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    # ---- baseline used to judge behavior ----
    st.subheader(T("sub_baseline"))
    B = A.baseline
    if B:
        bdf = pd.DataFrame(
            {T("bl_median"): [f'{B["spd_med"]:.2f}', f'{B["turn_med"]:.1f}', f'{B["cv_med"]:.2f}',
                              f'{B["coh_med"]:.2f}', f'{B["asp_med"]:.2f}'],
             T("bl_spread"): [f'{B["spd_sig"]:.2f}', f'{B["turn_sig"]:.1f}', f'{B["cv_sig"]:.2f}',
                              "—", "—"]},
            index=[T("bl_speed"), T("bl_turn"), T("bl_cv"), T("bl_coh"), T("bl_asp")])
        st.dataframe(bdf, **WIDE)
        st.caption(baseline_status_text(A))
    else:
        st.info(f"{baseline_status_text(A)} — {T('calib_note')}")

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
                      .rename(columns={"fish_count": T("k_fish")}))
    with c4:
        st.subheader(T("sub_speed"))
        st.line_chart(df.set_index("time_s")[["mean_speed_bls", "alignment"]]
                      .rename(columns={"mean_speed_bls": T("col_speed"),
                                       "alignment": T("col_align")}))
    c5, c6 = st.columns(2)
    with c5:
        st.subheader(T("sub_depth"))
        st.line_chart(df.set_index("time_s")[["surface_pct", "bottom_pct"]]
                      .rename(columns={"surface_pct": T("col_surface"),
                                       "bottom_pct": T("col_bottom")}))
    with c6:
        st.subheader(T("sub_active"))
        st.line_chart(df.set_index("time_s")[["active", "inactive"]]
                      .rename(columns={"active": T("k_active"),
                                       "inactive": T("k_inactive")}))
    st.subheader(T("sub_cohesion"))
    st.line_chart(df.set_index("time_s")[["cohesion"]]
                  .rename(columns={"cohesion": T("col_cohesion")}))

    st.subheader(T("sub_per_fish"))
    st.dataframe(fish_df(A, loc=True), hide_index=True, **WIDE)

    st.subheader(T("sub_traj"))
    img = trajectory_image(A)
    if img is not None:
        st.image(img, channels="RGB", **WIDE)

    d1, d2 = st.columns(2)
    d1.download_button(T("dl_timeline"), df.to_csv(index=False).encode("utf-8-sig"),
                       "milkfish_timeline.csv", "text/csv", **WIDE)
    d2.download_button(T("dl_tracks"), fish_df(A).to_csv(index=False).encode("utf-8-sig"),
                       "milkfish_tracks.csv", "text/csv", **WIDE)

def page_alert(cfg):
    A: Analysis = st.session_state.A
    page_header("Alert")
    n_c = sum(1 for a in A.alerts if a["severity"] == "Critical")
    n_w = len(A.alerts) - n_c
    st.markdown(
        '<div class="m-grid4">'
        f'<div class="m-card"><div class="k">{T("al_total")}</div><div class="v">{len(A.alerts)}</div></div>'
        f'<div class="m-card"><div class="k">{T("al_critical")}</div><div class="v">{n_c}</div></div>'
        f'<div class="m-card"><div class="k">{T("al_warning")}</div><div class="v">{n_w}</div></div>'
        f'<div class="m-card"><div class="k">{T("al_last")}</div><div class="v" style="font-size:1.05rem;">{A.alerts[-1]["video_time"] if A.alerts else "—"}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        alert_summary_html(A, partial=bool(A.timeline and not A.finished)),
        unsafe_allow_html=True,
    )
    st.write("")
    if not A.alerts:
        st.info(T("al_none"))
        return
    for a in reversed(A.alerts):
        fish_rows = "".join(
            f"<tr><td><b>#{i:02d}</b></td><td>{T(d)}</td><td>{s:.2f} BL/s</td></tr>"
            for i, d, s in a.get("fish_info", []))
        fish_tbl = (
            f'<table class="m-tbl" style="margin-top:6px;"><thead><tr>'
            f'<th>{T("col_ids")}</th><th>{T("ac_swim")}</th><th>{T("col_spd")}</th>'
            f'</tr></thead><tbody>{fish_rows}</tbody></table>') if fish_rows else ""
        st.markdown(
            f'<div class="alertcard {a["severity"]}">'
            f'<span class="sev {a["severity"]}">{sev_label(a["severity"])}</span> '
            f'<span style="font-size:0.75rem;color:#64748b;margin-left:8px;">'
            f'{T("al_video")} {a["video_time"]} &middot; {T("al_fish")} {a["fish_ids"]} ({a["affected"]})</span>'
            f'<div style="font-weight:650;margin-top:6px;">{alert_title(a)}</div>'
            f'<div style="font-size:0.86rem;margin-top:3px;">{alert_text(a)}</div>'
            f'<div style="font-size:0.8rem;margin-top:6px;">'
            f'<b>{T("ac_class")}:</b> {beh(a.get("classification", UNUSUAL))} &middot; '
            f'<b>{T("ac_pattern")}:</b> {pat(a.get("pattern", "-"))}</div>'
            f'{fish_tbl}'
            f'<div style="font-size:0.78rem;color:#475569;margin-top:6px;"><b>{T("rec_label")}:</b><br>{alert_rec_text(a, html=True)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    sev = st.multiselect(T("al_filter"), ["Critical", "Warning"],
                         default=["Critical", "Warning"], format_func=sev_label)
    adf = pd.DataFrame(A.alerts)
    adf = adf[adf["severity"].isin(sev)]
    show = adf[["video_time", "severity", "title", "fish_ids", "classification", "pattern",
                "fish_detail", "affected", "message", "recommendation", "logged_at"]].copy()
    recs = adf.to_dict("records")
    show["severity"] = show["severity"].map(sev_label)
    show["title"] = [alert_title(r) for r in recs]
    show["classification"] = [beh(r["classification"]) for r in recs]
    show["pattern"] = [pat(r["pattern"]) for r in recs]
    show["fish_detail"] = ["; ".join(f"#{i:02d} {T(d)} {s:.2f} BL/s" for i, d, s in r["fish_info"])
                           for r in recs]
    show["message"] = [alert_text(r) for r in recs]
    show["recommendation"] = [alert_rec_text(r) for r in recs]
    show = show.rename(columns={"video_time": T("ac_video_time"),
                                "severity": T("ac_severity"),
                                "title": T("ac_title"),
                                "fish_ids": T("ac_fish_ids"),
                                "classification": T("ac_class"),
                                "pattern": T("ac_pattern"),
                                "fish_detail": T("ac_swim"),
                                "affected": T("ac_affected"),
                                "message": T("ac_message"),
                                "recommendation": T("rec_label"),
                                "logged_at": T("ac_logged")})
    st.dataframe(show, hide_index=True, **WIDE)
    st.download_button(T("dl_alerts"),
                       adf.drop(columns=["fish_info"]).to_csv(index=False).encode("utf-8-sig"),
                       "milkfish_alerts.csv", "text/csv")

def page_settings(cfg):
    page_header("Settings")
    t1, t2, t3 = st.tabs([T("s_tab1"), T("s_tab2"), T("s_tab3")])
    with t1:
        st.text_input(T("s_weights"), key="model_path", help=T("s_weights_help"))
        ok = os.path.isfile(resolve_path(st.session_state.model_path))
        st.caption(T("s_found") if ok else T("s_notfound"))
        st.slider(T("s_conf"), 0.05, 0.95, step=0.05, key="conf")
        st.slider(T("s_iou"), 0.10, 0.95, step=0.05, key="iou")
        st.selectbox(T("s_imgsz"), [320, 384, 480, 640, 800, 960, 1280], key="imgsz")
    with t2:
        st.toggle(T("s_fast"), key="fast_track", help=T("s_fast_help"))
        st.info(T("s_clahe_always"))
        st.slider(T("s_clip"), 1.0, 8.0, step=0.5, key="clahe_clip")
        st.slider(T("s_tile"), 2, 16, key="clahe_tile")
        st.slider(T("s_stride"), 1, 15, key="stride")
        st.number_input(T("s_max_sec"), min_value=0, max_value=7200, step=15, key="max_seconds")
        st.toggle(T("s_realtime"), key="realtime")
        st.selectbox(T("s_maxw"), [480, 640, 800, 960, 1280, 1600], key="max_width")
        st.markdown("**DeepSORT**")
        st.slider(T("s_ds_age"), 5, 90, key="ds_max_age")
        st.slider(T("s_ds_ninit"), 1, 10, key="ds_n_init")
        st.slider(T("s_ds_cos"), 0.10, 0.90, step=0.05, key="ds_max_cos")
    with t3:
        st.markdown(f"**{T('s_baseline_head')}**")
        st.slider(T("s_base_sec"), 0, 60, step=5, key="baseline_seconds",
                  help=T("s_base_sec_help"))
        st.slider(T("s_base_sens"), 1.0, 5.0, step=0.25, key="base_sens")
        st.slider(T("s_persist"), 0.0, 5.0, step=0.5, key="persist_sec")
        st.markdown(f"**{T('s_alerts_head')}**")
        st.toggle(T("vibrate"), key="vibrate")
        st.toggle(T("sound"), key="sound")
        st.slider(T("s_alert_cd"), 5, 600, step=5, key="alert_cooldown")
    st.button(T("s_restore"), on_click=restore_defaults)

inject_css()
sidebar()
_cfg = settings_snapshot()
{"Dashboard": page_dashboard, "Analytics": page_analytics,
 "Alert": page_alert, "Settings": page_settings}[st.session_state.page](_cfg)
