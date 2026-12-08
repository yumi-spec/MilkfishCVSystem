"""
Intelligent Computer Vision for Automated Monitoring and Behavioral Analysis
(Chanos chanos) - Swimming Behavior Monitoring System
Pipeline (recorded video only):
    OpenCV frame -> CLAHE -> YOLOv8 detection -> DeepSORT tracking
    -> swimming movement evaluation (general rule when feeding is OFF;
       feeding baseline when feeding is ON)
    -> behavior states:
         NORMAL SWIMMING:
           - Schooling (Cohesive Schooling)
           - Feeding-related Activity (Normal Feeding Movement)
           - Normal Swimming (Smooth, Upright, Strong, Controlled)
         ABNORMAL SWIMMING:
           General mode:
             1. Erratic or Frantic Movement
             2. Spiraling or Spinning
             3. Weak or Slow Swimming
             4. Surface-Gasping
             5. Breaking Away From the School
             6. Cornering or Clustering
             7. Jerky or Uneven Movement
           Feeding mode (when feeding is ON):
             1. Weak or Slow Response to Feed
             2. Scattered or Broken Schooling
             3. Erratic or Panicked Swimming
             4. Surface-Gasping Instead of Feeding
             5. Staying at Bottom or Corners During Feeding
             6. Tilting, Spiraling, or Loss of Orientation
    -> recommended hatchery actions shown on the UI.
Run from the project folder:
    streamlit run dashboard.py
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

# General Abnormal Swimming Behavior Categories
R_ERRATIC = "Erratic or Frantic Movement"
R_SPIRAL = "Spiraling or Spinning"
R_WEAK = "Weak or Slow Swimming"
R_GASP = "Surface-Gasping"
R_BREAK = "Breaking Away From the School"
R_CORNER = "Cornering or Clustering"
R_JERKY = "Jerky or Uneven Movement"

# Feeding Mode Abnormal Categories (when feeding is ON)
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
    "vibrate": ("Vibrate on Critical", "Mag Vibrate kon kritikal"),
    "sound": ("Alert Sound", "Tunog sang pahibalo"),
    "video_source": ("Video source (max 2GB)", "Video nga i-upload (asta sa 2GB)"),
    "spinner_prep": ("Preparing video...", "ginapreparar"),
    # status
    "st_No video": ("No video", "Wala sing video"),
    "st_Ready": ("Ready", "Handa"),
    "st_Running": ("Running", "Gaandar"),
    "st_Paused": ("Paused", "Nag-untat"),
    "st_Completed": ("Completed", "Natapos"),
    # behaviors
    "beh_normal": ("Normal Swimming", "Normal nga Paglangoy"),
    "beh_school": ("Cohesive Schooling", "Pagtililipon sa Paglangoy"),
    "beh_feed": ("Feeding-related Activity", "Pagkaon"),
    "beh_unusual": ("Abnormal Swimming Behavior", "Indi Kinaandan nga Paglangoy"),
    "beh_unsure": ("Evaluating Movement", "Gina-usisa ang Paglangoy"),
    "bdg_normal": ("SMOOTH · UPRIGHT · STRONG", "MATALUNSAY · TADLONG · MABASKOG"),
    "bdg_school": ("COHESIVE SCHOOLING", "NAGatililipon NGA GRUPO"),
    "bdg_feed": ("FEEDING MODE · NORMAL FEEDING", "NAGAPAKAON · NORMAL NGA PAGKAON"),
    "bdg_unusual": ("ABNORMAL DEVIATION", "MAY DEVIATION SA PAGLANGOY"),
    "bdg_unsure": ("OBSERVING", "GINA-OBSERBAHAN"),
    # swimming patterns
    "pat_parallel": ("Parallel (same direction)", "Pareho nga direksyon"),
    "pat_circular": ("Circular", "Nagalibot ang paglangoy"),
    "pat_converging": ("Converging", "Nagatipon sa isa ka lugar"),
    "pat_scattering": ("Scattering", "Galapta"),
    "pat_dispersed": ("Dispersed", "Nagaburulag"),
    "pat_resting": ("Resting", "Wala Gahulag"),
    "pat_mixed": ("Mixed", "Halo-halo"),

    # General Abnormal Swimming States
    "at_erratic": ("Erratic or Frantic Movement", "Makulba kag Paspas nga Paglangoy"),
    "at_spiral": ("Spiraling or Spinning", "Nagalibot ukon Nagapanguliling"),
    "at_weak": ("Weak or Slow Swimming", "Mahinay ukon Maluya nga Paglangoy"),
    "at_gasp": ("Surface-Gasping", "Pagsinghap sa Ibabaw sang Tubig"),
    "at_break": ("Breaking Away From the School", "Pagbulag sa Grupo"),
    "at_corner": ("Cornering or Clustering", "Pagtipon sa Kilid ukon Pamusod"),
    "at_jerky": ("Jerky or Uneven Movement", "Pautod-utod ukon Indi Matalunsay nga Paglangoy"),

    # Feeding Mode Abnormal States
    "at_f_weak": ("Feeding: Weak or Slow Response to Feed", "Pagpakaon: Mahinay ukon Maluya nga Sabat sa Pagkaon"),
    "at_f_broken": ("Feeding: Scattered or Broken Schooling", "Pagpakaon: Nagaburulag ukon Naguba ang Grupo"),
    "at_f_erratic": ("Feeding: Erratic or Panicked Swimming", "Pagpakaon: Makulba ukon Nagapanic nga Paglangoy"),
    "at_f_gasp": ("Feeding: Surface-Gasping Instead of Feeding", "Pagpakaon: Nagasinghap sa Ibabaw Imbes Magkaon"),
    "at_f_bc": ("Feeding: Staying at Bottom or Corners During Feeding", "Pagpakaon: Nagapabilin sa Idalom ukon Pamusod"),
    "at_f_spiral": ("Feeding: Tilting, Spiraling, or Loss of Orientation", "Pagpakaon: Nagatakilid, Nagalibot, ukon Nadula ang Postura"),

    # Alert Titles
    "ttl_erratic": ("🚨 Erratic or Frantic Movement", "🚨 Makulba kag Paspas nga Paglangoy"),
    "ttl_spiral": ("🚨 Spiraling or Spinning Detected", "🚨 Nakita ang Pagpanguliling / Paglibot"),
    "ttl_weak": ("⚠️ Weak or Slow Swimming", "⚠️ Mahinay ukon Maluya nga Paglangoy"),
    "ttl_gasp": ("🚨 Surface-Gasping / Low Oxygen Indicator", "🚨 Pagsinghap sa Ibabaw / Posible nga Kulang sang Oxygen"),
    "ttl_break": ("⚠️ Breaking Away From the School", "⚠️ May Isda nga Nagbulag sa Grupo"),
    "ttl_corner": ("⚠️ Cornering or Clustering", "⚠️ Nagatipon ang Isda sa Pamusod ukon Kilid"),
    "ttl_jerky": ("⚠️ Jerky or Uneven Movement", "⚠️ Pautod-utod ukon Kalit nga Pagbag-o sang Direksyon"),

    "ttl_f_weak": ("⚠️ Weak or Slow Response to Feed", "⚠️ Mahinay nga Sabat sa Pagkaon"),
    "ttl_f_broken": ("⚠️ Scattered or Broken Schooling While Feeding", "⚠️ Nagaburulag nga Grupo Samtang Nagapakaon"),
    "ttl_f_erratic": ("🚨 Erratic or Panicked Swimming During Feeding", "🚨 Makulba nga Paglangoy Samtang Nagapakaon"),
    "ttl_f_gasp": ("🚨 Surface-Gasping Instead of Feeding", "🚨 Nagasinghap sa Ibabaw Imbes Magkaon"),
    "ttl_f_bc": ("⚠️ Staying at Bottom or Corners During Feeding", "⚠️ Nagapabilin sa Idalom ukon Pamusod Samtang Nagapakaon"),
    "ttl_f_spiral": ("🚨 Tilting, Spiraling, or Loss of Orientation During Feeding", "🚨 Nagatakilid ukon Nagalibot Samtang Nagapakaon"),

    # Alert Messages
    "msg_erratic": ("Sudden darting, rapid bursts of movement, and disorganized swimming patterns detected.",
                    "Nakita ang kalit nga pagdalagan, paspas nga paghulag, kag indi organisado nga paglangoy."),
    "msg_spiral": ("Circular spinning, whirling, or loss of upright body orientation detected.",
                   "Nakita ang nagalibot nga paglangoy, pagpanguliling, ukon pagkadula sang tadlong nga postura."),
    "msg_weak": ("Fish are drifting or sinking with tired, sluggish movement and difficulty maintaining position.",
                 "Ang isda nagalutaw ukon nagatunod nga maluya kag mabudlay magpabilin sa posisyon."),
    "msg_gasp": ("Fish stay near the water surface repeatedly gasping for air (indicates low dissolved oxygen).",
                 "Nagapabilin ang isda sa ibabaw sang tubig kag nagasinghap sang hangin (posible nga manubo ang oxygen)."),
    "msg_break": ("Individual fish are swimming alone away from the cohesive school (early sign of stress or sickness).",
                  "May mga isda nga nagalangoy nga isahanon palayo sa grupo (una nga senyales sang stress ukon balatian)."),
    "msg_corner": ("Fish are gathering at tank corners, edges, or surface due to discomfort or poor water flow.",
                   "Nagatipon ang isda sa mga pamusod, kilid, ukon ibabaw tungod sa indi komportable ukon malain nga ilig sang tubig."),
    "msg_jerky": ("Stop-and-go swimming with sudden direction changes lacking smooth continuous glide.",
                  "Pautod-utod nga paglangoy kag kalit nga pagliko nga wala sing matalunsay nga pag-uswag."),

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

    # Recommended Actions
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
    "sum_rec_note": (
        "Behavioral classification uses the general swimming rule when feeding is OFF and the feeding baseline when feeding is ON. Confirm alerts with water-quality checks.",
        "Ang klasipikasyon nagagamit sang general rule kon OFF ang pagpakaon kag feeding baseline kon ON ang pagpakaon. Ikumpirma sa pagsukod sang tubig."),

    # status log
    "k_notes": ("Status log", "Talaan sang kahimtangan"),
    "no_notes": ("No events yet", "Wala pa sing hitabo"),
    "note_feed_start": ("Feeding activity observed.", "Nakita ang pagkaon sang isda."),
    "note_feed_end": ("Feeding finished. Duration: {d}.", "Natapos ang pagkaon. Kalawigon: {d}."),
    "note_satiation": ("✅ Cohesive normal schooling resumed.", "✅ Nagbalik ang normal kag matalunsay nga pagtililipon."),
    "feed_btn": ("Feeding: tap when feed is given", "Pagpakaon: pindota kon magpakaon"),
    "feed_stop": ("Feeding mode ON: tap to end", "Nagapakaon: pindota kon tapos na"),
    "feed_on": ("Feeding mode ON (feeding baseline active).", "Ginsugdan ang pagpakaon (aktibo ang feeding baseline)."),
    "feed_off": ("Feeding mode OFF (general swimming baseline active).", "Natapos ang pagpakaon (aktibo ang general baseline)."),

    # behavior checklist monitor
    "k_monitor": ("Swimming behavior checklist", "Listahan sang Batasan sa Paglangoy"),
    "mon_state": ("Behavior Check", "Pag-usisa sang Paglangoy"),
    "mon_live": ("Observation", "Obserbasyon"),
    "mon_status": ("Result", "Resulta"),
    "mon_ok": ("Normal", "Normal"),
    "mon_alert": ("ABNORMAL", "ABNORMAL"),
    "mon_count": ("{n} fish affected", "{n} ka isda ang apektado"),
    "mon_clear": ("Smooth & steady", "Matalunsay kag maayo"),

    # dashboard cards
    "k_fish_detected": ("Fish detected
