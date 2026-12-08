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
    "k_fish_detected": ("Fish detected", "Isda nga nakita"),
    "k_pending": ("awaiting ID", "ginahulat ang ID"),
    "k_est_fish": ("Estimated fish in tank", "Estimado nga ihap sang isda"),
    "k_unique_ids": ("Unique IDs", "Lain-lain nga mga ID"),
    "k_avg_speed": ("Avg swimming speed", "Average nga kadasig"),
    "k_dominant": ("Dominant behavior", "Pinakamadamo nga batasan"),
    "k_state": ("Overall swimming state", "Kabilugan nga Kahimtangan"),
    "k_active": ("Active fish", "Aktibo nga isda"),
    "k_inactive": ("Inactive / slow fish", "Mahinay / wala nagakilos"),
    "k_cohesion": ("School cohesion", "Pagtipon sang grupo"),
    "k_pattern": ("Swimming pattern", "Pattern sang paglangoy"),
    "k_direction": ("Direction", "Direksyon"),
    "col_id": ("ID", "ID"),
    "col_spd": ("Speed (BL/s)", "Kadasig (BL/s)"),
    "col_behavior": ("Behavior", "Batasan"),
    "col_pattern": ("Pattern", "Pattern"),
    "col_type": ("Behavior Deviation", "Klase sang Deviation"),
    "col_count": ("Alerts", "Ihap"),
    "col_reason": ("Observed abnormal behavior", "Natalupangdan nga abnormal nga paglangoy"),
    "col_fish_n": ("Fish", "Isda"),
    "col_ids": ("IDs", "Mga ID"),
    "sum_title": ("Overall observation result", "Kabilugan nga resulta sang obserbasyon"),
    "sum_partial": ("partial: analysis stopped before the end of the video",
                    "bahin lang: nahunong ang analisis antes matapos ang video"),
    "sum_est_fish": ("Estimated fish in tank", "Estimado nga ihap sang isda"),
    "sum_events": ("Abnormal events", "Abnormal nga hitabo"),
    "sum_v_ok": ("NORMAL: Swimming is smooth, upright, strong, and schooling.",
                 "NORMAL: Matalunsay, tadlong, mabaskog, kag nagatililipon ang paglangoy."),
    "sum_v_watch": ("DEVIATION OBSERVED: Mild abnormal swimming behavior detected.",
                    "MAY DEVIATION: May nakita nga indi kinaandan nga paglangoy."),
    "sum_v_attn": ("ABNORMAL: Significant deviation from healthy swimming detected.",
                   "ABNORMAL: May daku nga deviation halin sa maayo nga paglangoy."),
    "sum_text": (
        "Over {dur} of video, the group predominantly showed {beh} ({pct}%), with a {pat} pattern. {alerts} alert(s) were logged.",
        "Sa sulod sang {dur} nga video, ang grupo kadaklan nagpakita sang {beh} ({pct}%), kag ang pattern amo ang {pat}. May {alerts} ka pahibalo nga natala."),
    "sum_duration": ("Duration analysed", "Oras nga na-analisa"),
    "sum_active_pct": ("Active swimming", "Aktibo nga paglangoy"),
    "sum_alert_types": ("Abnormal behaviors by category", "Abnormal nga paglangoy suno sa klase"),
    "sum_reasons": ("Observed abnormal behavior log", "Natalupangdan nga abnormal nga batasan"),
    "sum_none": ("None (Normal swimming maintained)", "Wala (Nagpabilin nga normal ang paglangoy)"),
    "rec_label": ("Recommended action", "Girekomendar nga buhaton"),
    "k_unusual_log": ("Abnormal swimming behavior log", "Talaan sang abnormal nga paglangoy"),
    "no_unusual": ("None observed — swimming is smooth, upright, strong, and schooling",
                   "Wala natalupangdan — matalunsay, tadlong, mabaskog, kag nagatililipon"),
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
        "ang narekord nga video sa idalom sang Video source, dayon pindota ang Umpisahan."),
    "frame_progress": ("Frame {pos} / {total}", "Frame {pos} / {total}"),
    "frame_progress_t": ("Frame {pos} / {total}  |  {t}", "Frame {pos} / {total}  |  {t}"),
    "model_missing": (
        "YOLOv8 model not found at '{path}'. Put your weights beside dashboard.py "
        "or set the path in Settings.",
        "Wala makita ang YOLOv8 model sa '{path}'. Ibutang ang imo weights tupad "
        "sa dashboard.py ukon ilisan ang path sa Settings."),
    "loading": (
        "Loading YOLOv8 model and DeepSORT tracker. The first run can take a minute.",
        "Gina-load ang YOLOv8 model kag DeepSORT tracker. Mahimo magdugay sang isa ka minuto sa una."),
    "err_start": ("Could not start the pipeline: {e}", "Indi mapasugod ang pipeline: {e}"),
    "err_run": ("Analysis stopped at frame {idx}: {e}", "Nahunong ang analisis sa frame {idx}: {e}"),
    "err_details": ("Error details", "Detalye sang error"),
    # analytics
    "no_results": ("No results yet. Upload a video and press Start on the sidebar.",
                   "Wala pa sing resulta. Mag-upload sang video kag pindota ang Umpisahan sa sidebar."),
    "frames_analysed": ("Frames analysed", "Mga frame nga na-analisa"),
    "avg_fish_frame": ("Avg fish / frame", "Average nga isda kada frame"),
    "peak_count": ("Peak count", "Pinakamataas nga ihap"),
    "sub_beh_dist": ("Behavior distribution", "Pagpanghatag sang batasan"),
    "share_pct": ("Share (%)", "Bahin (%)"),
    "sub_beh_time": ("Behavior over time (fish per category)",
                     "Batasan sa paglabay sang oras (isda kada klase)"),
    "sub_fish_count": ("Fish count", "Ihap sang isda"),
    "sub_speed": ("Mean speed (BL/s) and group alignment",
                  "Average nga kadasig (BL/s) kag pag-alinyar sang grupo"),
    "sub_depth": ("Surface vs bottom layer (% of fish)",
                  "Ibabaw kontra idalom nga bahin (% sang isda)"),
    "col_surface": ("Surface layer (%)", "Ibabaw nga bahin (%)"),
    "col_bottom": ("Bottom layer (%)", "Idalom nga bahin (%)"),
    "sub_active": ("Active vs slow/inactive fish", "Aktibo kontra mahinay/wala nagakilos nga isda"),
    "sub_cohesion": ("School cohesion (%)", "Pagtipon sang grupo (%)"),
    "sub_pattern": ("Swimming pattern distribution", "Pagpanghatag sang pattern sang paglangoy"),
    "col_speed": ("Mean speed (BL/s)", "Average nga kadasig (BL/s)"),
    "col_align": ("Group alignment", "Pag-alinyar sang grupo"),
    "col_cohesion": ("Cohesion (%)", "Pagtipon (%)"),
    "sub_per_fish": ("Per-fish tracking summary", "Katingban sang pagsubay kada isda"),
    "sub_traj": ("Swimming trajectories", "Dalan sang paglangoy"),
    "dl_timeline": ("Download timeline (CSV)", "I-download ang timeline (CSV)"),
    "dl_tracks": ("Download per-fish summary (CSV)", "I-download ang katingban kada isda (CSV)"),
    "dl_alerts": ("Download alert log (CSV)", "I-download ang log sang pahibalo (CSV)"),
    "col_track_id": ("Track ID", "Track ID"),
    "col_first": ("First seen (s)", "Una nga nakita (s)"),
    "col_last": ("Last seen (s)", "Katapusan nga nakita (s)"),
    "col_samples": ("Samples", "Mga sample"),
    "col_max_speed": ("Max speed (BL/s)", "Pinakamataas nga kadasig (BL/s)"),
    "col_path": ("Path length (BL)", "Kalawigon sang dalan (BL)"),
    "col_turn": ("Mean turn (deg)", "Average nga liko (deg)"),
    "col_unusual_pct": ("Abnormal (%)", "Abnormal (%)"),
    # alerts
    "al_total": ("Total alerts", "Tanan nga pahibalo"),
    "al_critical": ("Critical", "Kritikal"),
    "al_warning": ("Warning", "Pahimangno"),
    "al_last": ("Last alert", "Katapusan nga pahibalo"),
    "al_none": ("No abnormal behavior alerts so far.", "Wala pa sing pahibalo sang abnormal nga paglangoy."),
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
    "s_tab2": ("Video and tracking", "Video kag pagsubay"),
    "s_tab3": ("Behavior rules & alerts", "Pagsulundan kag mga pahibalo"),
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
                   "Ipakita ang video nga live (kadasig sang tuod nga video)"),
    "s_maxw": ("Max working width (px)", "Pinakamataas nga kalapad sang pagtrabaho (px)"),
    "s_fast": ("Fast tracking (lightweight appearance features, much faster)",
               "Dasig nga pagsubay (gaan nga appearance features, mas dasig)"),
    "s_fast_help": (
        "Replaces the MobileNet embedder of DeepSORT with a small colour histogram. Turn off if IDs swap too often.",
        "Gina-ilisan ang MobileNet embedder sang DeepSORT sang gamay nga colour histogram. Patya kon nagaliwat ang mga ID."),
    "s_ds_age": ("Max age (frames a lost track is kept)",
                 "Max age (mga frame nga ginatago ang nawala nga track)"),
    "s_ds_ninit": ("Frames to confirm a track (n_init)",
                   "Mga frame para makumpirma ang track (n_init)"),
    "s_ds_cos": ("Max cosine distance", "Max cosine distance"),
    "s_alerts_head": ("Alerts", "Mga pahibalo"),
    "s_alert_cd": ("Cooldown between repeated alerts (video seconds)",
                   "Paghulat sa tunga sang liwat nga pahibalo (segundo sang video)"),
    "s_restore": ("Restore defaults", "Ibalik ang default"),
}

BEH_KEY = {
    NORMAL: "beh_normal",
    SCHOOL: "beh_school",
    FEED: "beh_feed",
    UNUSUAL: "beh_unusual",
    UNSURE: "beh_unsure",
}
BADGE_KEY = {
    NORMAL: "bdg_normal",
    SCHOOL: "bdg_school",
    FEED: "bdg_feed",
    UNUSUAL: "bdg_unusual",
    UNSURE: "bdg_unsure",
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
    "imgsz": 480,
    # preprocessing / tracking
    "use_clahe": False,
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "stride": 5,
    "max_width": 640,
    "fast_track": True,
    "ds_max_age": 90,
    "ds_n_init": 3,
    "ds_max_cos": 0.40,
    # playback & alerts
    "realtime": True,
    "alert_cooldown": 60,
}

# Internal fixed rule parameters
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
    st.session_state.setdefault(_k, _v0)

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


if "A" not in st.session_state:
    st.session_state.A = Analysis()


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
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
    return cv2.cvtColor(cv2.merge((cl.apply(l), a, b)), cv2.LAB2BGR)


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


# ----------------------------------------------------------------------------
# Control callbacks
# ----------------------------------------------------------------------------
def go_page(name: str):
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


def on_feed():
    A = st.session_state.A
    A.feed_mode = not A.feed_mode
    t_now = A.timeline[-1]["time_s"] if A.timeline else 0.0
    if A.feed_mode:
        A.feed_on_t = t_now
        v = [r["mean_speed_bls"] for r in A.timeline
             if t_now - r["time_s"] <= 10.0 and r["tracked"]]
        A.feed_base = sum(v) / len(v) if v else None
    else:
        A.feed_on_t = None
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
# - Feeding OFF: Smooth, Upright, Strong, Schooling -> NORMAL; deviation -> ABNORMAL
# - Feeding ON:  Feeding baseline active (rapid/coordinated surface movement,
#                intact group, smooth dip-return rhythm, upright posture -> FEED;
#                abnormal feeding response/deviation -> ABNORMAL)
# ----------------------------------------------------------------------------
def make_alert(kind, sev, t_sec, ids, affected):
    reason = KIND_REASON[kind]
    return dict(type=kind, video_time=fmt_t(t_sec), time_s=round(t_sec, 2),
                severity=sev, fish_ids=", ".join(str(i) for i in ids),
                affected=affected, reasons=reason,
                title=TR["ttl_" + kind][0], message=TR["msg_" + kind][0],
                recommendation=rec_steps(reason, html=False, english=True),
                logged_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def make_note(t_sec, key, **kw):
    return dict(time_s=round(t_sec, 2), video_time=fmt_t(t_sec), key=key, kw=kw)


def draw_overlay(out, ov, t_sec):
    h, w = out.shape[:2]
    scale = max(0.5, w / 1280.0 * 0.9)
    for yy in (SURFACE_Y_MAX, BOTTOM_Y_MIN):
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
    t_sec = idx / fps
    h0, w0 = frame.shape[:2]
    if cfg["max_width"] and w0 > cfg["max_width"]:
        s = cfg["max_width"] / w0
        frame = cv2.resize(frame, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    A.work_size = (w, h)
    proc = apply_clahe(frame, cfg["clahe_clip"], cfg["clahe_tile"]) if cfg["use_clahe"] else frame
    if A.bg is None:
        A.bg = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    res = model.predict(proc, conf=float(cfg["conf"]), iou=float(cfg["iou"]),
                        imgsz=int(cfg["imgsz"]), verbose=False)[0]
    dets = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            dets.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         float(c), "milkfish"))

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
    n_det = len(det_ltrb)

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
    grp_ref_spd = max(mean_spd, 1.0)
    school_intact_group = (not enough) or (cohesion >= 0.35 and pol >= 0.35 and ratio < SCATTER_RATIO)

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
                or (aspect < 0.65)
            )
        spiraling = bool(
            (ready and net_spin >= 270.0 and len(signed_turns) >= 3
             and all(np.sign(st_) == np.sign(signed_turns[0]) for st_ in signed_turns if st_ != 0))
            or tilted_or_sinking
        )

        frantic_burst = (
            ready and (
                (t.speed > 2.2 * grp_ref_spd and turn_rate > 45.0)
                or (turn_rate > 65.0 and cv > 0.55)
            )
        )

        jerky = bool(
            ready and not frantic_burst and not spiraling
            and ((cv > 0.45 and turn_rate > 30.0) or (turn_rate > 50.0 and cv > 0.25))
        )

        weak_now = (
            (n >= 3 and len(others) > 0 and t.speed < 0.25 * float(spd[others].mean()))
            or (t.speed < MIN_MOVE_BLS and yn > BOTTOM_Y_MIN)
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

        # --------------------------------------------------------------------
        # Branch 1: Feeding Mode is ON -> Evaluate against Feeding Baseline
        # --------------------------------------------------------------------
        if feeding_active:
            f_spiral = bool(spiraling or aspect < 0.65)
            f_gasp = bool(surface_gasp and not f_spiral)
            f_erratic = bool(
                not f_spiral and not f_gasp and (
                    frantic_burst or (ready and cv > 0.55 and turn_rate > 40.0)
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
            t.reason = reason

            # Normal feeding movement: upright, no spiraling/gasping/erratic/bottom-corner/weak response,
            # coordinated active movement with smooth rhythmic modulation
            rhythmic_ok = (not ready) or (cv <= 0.65 and turn_rate <= 45.0)
            if reason:
                raw = UNUSUAL
            elif rhythmic_ok and t.speed >= MIN_MOVE_BLS and aspect >= 0.65:
                raw = FEED
            else:
                raw = UNSURE
        else:
            # ----------------------------------------------------------------
            # Branch 2: Feeding Mode is OFF -> General Swimming Movement Rule
            # ----------------------------------------------------------------
            reason = (
                R_GASP if surface_gasp else
                R_SPIRAL if spiraling else
                R_ERRATIC if frantic_burst else
                R_WEAK if weak else
                R_CORNER if cornering else
                R_BREAK if isolated else
                R_JERKY if jerky else ""
            )
            t.reason = reason

            smooth_and_strong = (not ready or (cv <= 0.45 and turn_rate <= 30.0)) and (t.speed >= MIN_MOVE_BLS)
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

    feeding_now = feeding_active and (counts[FEED] > 0)
    n_unusual = counts[UNUSUAL]
    dominant = counts.most_common(1)[0][0] if counts else "-"
    A.peak = max(A.peak, n_det)
    A.n_proc += 1

    # Group State: Any deviation -> ABNORMAL; else Feeding (when ON) / Cohesive Schooling / Normal
    if n_unusual > 0:
        gstate = UNUSUAL
    elif feeding_now:
        gstate = FEED
    elif n and float(is_school.mean()) >= 0.5:
        gstate = SCHOOL
    else:
        gstate = NORMAL

    # Feeding episode notes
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
                                     d=f"{A.feed_ep[1] - A.feed_ep[0]:.0f}
