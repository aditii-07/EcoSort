import streamlit as st
import tensorflow as tf
import numpy as np
import json
import base64

from pathlib import Path
from PIL import Image
from io import BytesIO


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EcoSort | Smart Waste Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "waste_sorter_model_12class.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

IMG_SIZE = (224, 224)


def html(markup):
    """
    Strip indentation and blank lines from an HTML snippet.
    Streamlit's markdown treats lines indented by 4+ spaces (or HTML
    split by blank lines) as a code block, which makes raw HTML tags
    show up as text. Flattening the markup avoids that.
    """
    return "\n".join(
        line.strip()
        for line in markup.splitlines()
        if line.strip()
    )


# ============================================================
# 2. CLASS NAMES
# ============================================================

DEFAULT_CLASSES = [
    "battery",
    "biological",
    "glass",
    "cardboard",
    "clothes",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "e_waste",
    "biomedical"
]

if CLASS_NAMES_PATH.exists():

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)

else:
    CLASS_NAMES = DEFAULT_CLASSES

if (
    not isinstance(CLASS_NAMES, list)
    or len(CLASS_NAMES) != 12
    or not all(isinstance(name, str) for name in CLASS_NAMES)
):
    st.error(
        "class_names.json must contain exactly 12 class names."
    )
    st.stop()


def normalize_class_name(name):

    return (
        str(name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


CLASS_NAMES = [
    normalize_class_name(name)
    for name in CLASS_NAMES
]


# ============================================================
# 3. GREEN COLOUR THEME
# ============================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(
            circle at 5% 10%,
            rgba(176, 235, 179, 0.42),
            transparent 34%
        ),
        radial-gradient(
            circle at 95% 12%,
            rgba(222, 244, 176, 0.42),
            transparent 34%
        ),
        linear-gradient(
            135deg,
            #e0f5e2,
            #f8fced,
            #e6f6df
        );

    color: #20543d;
}

.block-container {
    max-width: 1120px;
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}

h1, h2, h3, h4 {
    color: #20543d !important;
}

h1 {
    font-size: 3.8rem !important;
    font-weight: 850 !important;
    letter-spacing: -1.5px;
}

h2 {
    font-size: 2rem !important;
    font-weight: 750 !important;
}

h3 {
    font-size: 1.5rem !important;
    font-weight: 700 !important;
}

p, label {
    color: #526d5b;
    font-size: 1.05rem;
}

[data-testid="stCaptionContainer"] {
    color: #718a75;
    font-size: 0.95rem;
}

.upload-hint {
    color: #43865d;
    font-size: 1.08rem;
    font-weight: 600;
    background: rgba(225, 243, 224, 0.75);
    border-left: 3px solid #70a77b;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 8px 0;
}

[data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.82);
    border: 1px dashed #82ad87;
    border-radius: 14px;
    padding: 8px;
}

[data-testid="stFileUploader"] section {
    background: #e6f3e3;
    border: 1px solid #c9e2c8;
    border-radius: 10px;
}

[data-testid="stFileUploader"] button {
    background: #43865d !important;
    color: white !important;
    border: 1px solid #43865d !important;
    border-radius: 8px !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(250, 255, 248, 0.88);
    border: 1px solid #d0e6cf;
    border-radius: 14px;
}

[data-testid="stMetric"] {
    background: #edf7e9;
    border: 1px solid #d2e7cf;
    border-radius: 10px;
    padding: 10px 12px;
}

[data-testid="stMetricLabel"] {
    color: #52745b !important;
    font-size: 0.95rem !important;
}

[data-testid="stMetricValue"] {
    color: #20543d !important;
    font-size: 1.8rem !important;
}

[data-testid="stProgress"] div[role="progressbar"],
[data-testid="stProgressBar"] > div {
    background: #d8ead5 !important;
    border-radius: 20px;
}

[data-testid="stProgress"] div[role="progressbar"] > div,
[data-testid="stProgressBar"] > div > div {
    background: #43865d !important;
    border-radius: 20px;
}

[data-testid="stAlert"] {
    background: #eaf5e7;
    border: 1px solid #c8e1c5;
    border-radius: 10px;
    color: #28563a;
    font-size: 1rem;
}

.stButton button {
    background: #43865d;
    color: white;
    border: 1px solid #43865d;
    border-radius: 8px;
}

.stButton button:hover {
    background: #20543d;
    color: white;
    border-color: #20543d;
}

div[data-testid="stVerticalBlock"] {
    gap: 0.55rem;
}

hr {
    margin-top: 0.5rem;
    margin-bottom: 0.5rem;
    border-color: #cfe3ce;
}

[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu,
footer {
    visibility: hidden;
}


/* ---------- Horizontal wide cards ---------- */

.wide-card {
    display: flex;
    align-items: center;
    gap: 22px;
    width: 100%;
    box-sizing: border-box;
    background: linear-gradient(
        100deg,
        rgba(255, 255, 255, 0.95),
        rgba(240, 250, 237, 0.9)
    );
    border: 1px solid #d0e6cf;
    border-left: 6px solid #43865d;
    border-radius: 18px;
    padding: 20px 26px;
    margin: 12px 0;
    box-shadow: 0 6px 18px rgba(32, 84, 61, 0.08);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.wide-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(32, 84, 61, 0.14);
}

.wide-icon {
    flex: 0 0 auto;
    width: 62px;
    height: 62px;
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
}

.wide-body {
    flex: 1 1 auto;
    min-width: 0;
}

.wide-eyebrow {
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #7a9a82;
    margin-bottom: 2px;
}

.wide-title {
    font-size: 1.2rem;
    font-weight: 800;
    color: #20543d;
    margin-bottom: 4px;
}

.wide-text {
    font-size: 1rem;
    line-height: 1.55;
    color: #4d6a57;
}

.tip-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px 14px;
    margin-top: 8px;
}

.tip-tile {
    display: flex;
    align-items: center;
    gap: 12px;
    background: rgba(226, 243, 224, 0.7);
    border: 1px solid #cfe5cf;
    border-radius: 12px;
    padding: 10px 14px;
    font-size: 0.98rem;
    color: #3f5f4a;
}

.tip-num {
    flex: 0 0 auto;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: #43865d;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}

.seg-card {
    width: 100%;
    box-sizing: border-box;
    background: linear-gradient(
        100deg,
        rgba(255, 255, 255, 0.95),
        rgba(240, 250, 237, 0.9)
    );
    border: 1px solid #d0e6cf;
    border-radius: 20px;
    padding: 22px 26px 0 26px;
    margin: 12px 0;
    box-shadow: 0 8px 22px rgba(32, 84, 61, 0.10);
    overflow: hidden;
}

.seg-head {
    font-size: 1rem;
    color: #4d6a57;
    margin-bottom: 12px;
}

.bin-row {
    display: flex;
    flex-direction: row;
    gap: 18px;
    align-items: stretch;
}

.seg-foot {
    margin: 18px -26px 0 -26px;
    padding: 15px 26px;
    font-size: 1.1rem;
    font-weight: 600;
    color: #ffffff;
    display: flex;
    align-items: center;
    gap: 10px;
}

@media (max-width: 760px) {
    .wide-card { flex-direction: column; align-items: flex-start; }
    .bin-row { flex-direction: column; }
    .tip-grid { grid-template-columns: 1fr; }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. THREE-BIN WASTE SEGREGATION SYSTEM
# ============================================================

BIN_INFO = {

    "wet": {
        "name": "Wet Waste",
        "color": "#2fa862",
        "dark": "#1a7a43",
        "light": "#7fd69f",
        "kind": "wet",
        "emoji": "🟢",
        "description": "Biodegradable and organic waste",

        "treatment": (
            "Composting, biogas production or "
            "authorised organic waste processing."
        )
    },

    "dry": {
        "name": "Dry Waste",
        "color": "#5dbf9c",
        "dark": "#2f8a6c",
        "light": "#a6e6cf",
        "kind": "dry",
        "emoji": "🔵",
        "description": "Recyclable and ordinary dry waste",

        "treatment": (
            "Segregation, reuse, material recovery "
            "and appropriate recycling or residual disposal."
        )
    },

    "special": {
        "name": "Special Care Waste",
        "color": "#1f6b47",
        "dark": "#0f3a27",
        "light": "#4f9a74",
        "kind": "special",
        "emoji": "⚫",
        "description": "Hazardous and special-handling waste",

        "treatment": (
            "Authorised collection and specialised "
            "treatment facilities."
        )
    }
}


def bin_image_uri(bin_key):
    """Return a data-URI of a detailed dustbin illustration in the bin's green shade."""

    data = BIN_INFO[bin_key]
    body = data["color"]
    dark = data["dark"]
    light = data["light"]
    kind = data["kind"]

    # Little items peeking out of the opening, different for each bin.

    if kind == "wet":
        items = (
            '<ellipse cx="46" cy="34" rx="11" ry="6" fill="#9be08c" transform="rotate(-25 46 34)"/>'
            '<circle cx="66" cy="31" r="8" fill="#f7d774"/>'
            '<ellipse cx="80" cy="35" rx="9" ry="5" fill="#c7ec9a" transform="rotate(20 80 35)"/>'
        )
    elif kind == "dry":
        items = (
            '<rect x="38" y="20" width="22" height="22" rx="3" fill="#ffffff" transform="rotate(-14 49 31)"/>'
            '<rect x="62" y="16" width="10" height="26" rx="4" fill="#e3f6ee"/>'
            '<rect x="74" y="24" width="16" height="16" rx="3" fill="#f5fbf8" transform="rotate(12 82 32)"/>'
        )
    else:
        items = (
            '<rect x="40" y="22" width="16" height="20" rx="3" fill="#d9efe2"/>'
            '<rect x="45" y="19" width="6" height="4" rx="1" fill="#9ccbb2"/>'
            '<rect x="62" y="24" width="24" height="16" rx="3" fill="#b8dcc8" transform="rotate(10 74 32)"/>'
        )

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 210" width="120" height="210">
    <defs>
    <linearGradient id="bodyGrad" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="{light}"/>
    <stop offset="0.45" stop-color="{body}"/>
    <stop offset="1" stop-color="{dark}"/>
    </linearGradient>
    <linearGradient id="lidGrad" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="{body}"/>
    <stop offset="1" stop-color="{dark}"/>
    </linearGradient>
    </defs>
    <ellipse cx="60" cy="201" rx="42" ry="6" fill="#0d2a1d" opacity="0.16"/>
    <rect x="30" y="196" width="10" height="6" rx="2" fill="{dark}"/>
    <rect x="80" y="196" width="10" height="6" rx="2" fill="{dark}"/>
    <path d="M22 62 L98 62 L92 190 Q92 197 85 197 L35 197 Q28 197 28 190 Z" fill="url(#bodyGrad)"/>
    <path d="M30 70 L38 70 L40 190 L34 190 Z" fill="#ffffff" opacity="0.22"/>
    <rect x="46" y="150" width="28" height="3" rx="1.5" fill="{dark}" opacity="0.35"/>
    <rect x="46" y="158" width="28" height="3" rx="1.5" fill="{dark}" opacity="0.35"/>
    <circle cx="60" cy="112" r="27" fill="#ffffff" opacity="0.2"/>
    <text x="60" y="126" font-size="40" text-anchor="middle" fill="#ffffff">&#9851;</text>
    <rect x="16" y="56" width="88" height="12" rx="6" fill="{dark}"/>
    <path d="M18 58 Q18 8 60 8 Q102 8 102 58 Z" fill="url(#lidGrad)"/>
    <path d="M28 40 Q32 18 52 14" stroke="#ffffff" stroke-width="3" fill="none" opacity="0.35" stroke-linecap="round"/>
    <rect x="28" y="38" width="64" height="16" rx="8" fill="#0b2418" opacity="0.75"/>
    {items}
    </svg>
    """

    encoded = base64.b64encode(
        svg.encode("utf-8")
    ).decode("utf-8")

    return f"data:image/svg+xml;base64,{encoded}"


def bin_tile_html(bin_key, active):
    """One bin tile (used inside the wide segregation card)."""

    data = BIN_INFO[bin_key]

    if active:
        style = (
            f"background: linear-gradient(180deg, #ffffff, {data['light']}44); "
            f"border: 3px solid {data['dark']}; "
            f"box-shadow: 0 10px 24px {data['color']}55;"
        )
        badge = (
            f'<div style="display:inline-block; background:{data["dark"]}; color:#fff; '
            'font-size:11px; font-weight:700; padding:3px 12px; border-radius:20px; '
            'margin-bottom:4px;">✔ RECOMMENDED</div>'
        )
    else:
        style = (
            "background: rgba(255,255,255,0.7); "
            f"border: 1px solid {data['light']}; "
            "opacity: 0.75;"
        )
        badge = '<div style="height:26px;"></div>'

    return html(f"""
    <div style="flex: 1 1 0; min-width: 0; {style} border-radius: 16px; padding: 10px 8px 14px 8px; text-align: center;">
    {badge}
    <img src="{bin_image_uri(bin_key)}" style="height: 150px; display: block; margin: 0 auto;"/>
    <div style="color: {data['dark']}; font-weight: 800; font-size: 17px; margin-top: 6px;">{data['name']}</div>
    <div style="font-size: 12px; color: #526d5b; padding: 0 6px;">{data['description']}</div>
    </div>
    """)


def segregation_card_html(selected_bin_key):
    """Wide card showing all three bins side by side with the recommended one highlighted."""

    selected_bin = BIN_INFO[selected_bin_key]

    tiles = "".join(
        bin_tile_html(key, active=(key == selected_bin_key))
        for key in BIN_INFO.keys()
    )

    return html(f"""
    <div class="seg-card">
    <div class="seg-head">Based on the AI identification, the recommended waste segregation category is:</div>
    <div class="bin-row">{tiles}</div>
    <div class="seg-foot" style="background: linear-gradient(90deg, {selected_bin['dark']}, {selected_bin['color']});">
    {icon_svg("bin", "#ffffff", 24)}
    <span>Dispose of it in the <b>{selected_bin['name']}</b> bin.</span>
    </div>
    </div>
    """)


ICON_PATHS = {
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/>',
    "sliders": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
    "checklist": '<path d="M10 6h10M10 12h10M10 18h10"/><path d="M3.5 6l1.5 1.5L7.5 5M3.5 12l1.5 1.5L7.5 11M3.5 18l1.5 1.5L7.5 17"/>',
    "alert": '<path d="M12 4L3 20h18L12 4z"/><path d="M12 10v4M12 17v.5"/>',
    "leaf": '<path d="M5 19C5 10 10 5 20 4c0 10-5 15-15 15z"/><path d="M5 19c3-5 6-8 10-10"/>',
    "recycle": '<path d="M4 12a8 8 0 0 1 14-5l2 2"/><path d="M20 4v5h-5"/><path d="M20 12a8 8 0 0 1-14 5l-2-2"/><path d="M4 20v-5h5"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3z"/>',
    "bin": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/><path d="M10 11v6M14 11v6"/>',
}


def icon_svg(name, color, size=28):
    """Minimal line icon rendered as inline SVG."""

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.7" '
        f'stroke-linecap="round" stroke-linejoin="round">{ICON_PATHS[name]}</svg>'
    )


def wide_card_html(icon, title, text, accent="#43865d", eyebrow=None):
    """Horizontally long card: icon on the left, title and text on the right."""

    return html(f"""
    <div class="wide-card" style="border-left-color: {accent};">
    <div class="wide-icon" style="background: {accent}1f;">{icon_svg(icon, accent)}</div>
    <div class="wide-body">
    <div class="wide-title">{title}</div>
    <div class="wide-text">{text}</div>
    </div>
    </div>
    """)


def tips_card_html(title, tips, accent="#43865d", icon="checklist"):
    """Wide card with the disposal tips laid out as numbered tiles."""

    tiles = "".join(
        f'<div class="tip-tile"><span class="tip-num">{i}</span><span>{tip}</span></div>'
        for i, tip in enumerate(tips, start=1)
    )

    return html(f"""
    <div class="wide-card" style="border-left-color: {accent};">
    <div class="wide-icon" style="background: {accent}1f;">{icon_svg(icon, accent)}</div>
    <div class="wide-body">
    <div class="wide-title">{title}</div>
    <div class="tip-grid">{tiles}</div>
    </div>
    </div>
    """)


def note(text, strong=False):
    """Green-themed note box used instead of Streamlit's blue/yellow alerts."""

    background = "#c3e6cd" if strong else "#d6eedc"
    border = "#2f8a56" if strong else "#7fc29a"

    st.markdown(
        html(f"""
        <div style="background: {background}; border: 1px solid {border}; border-left: 5px solid {border}; border-radius: 12px; padding: 14px 18px; color: #1f4d36; font-size: 1rem; margin: 8px 0;">{text}</div>
        """),
        unsafe_allow_html=True
    )


# ============================================================
# 5. MAP 12 AI CLASSES TO BINS
# ============================================================

CLASS_ROUTING = {

    # WET WASTE

    "biological": {
        "bin": "wet",

        "reason": (
            "Biological waste in this model represents "
            "organic and biodegradable material."
        ),

        "tips": [
            "Separate food scraps and vegetable peels.",
            "Compost suitable organic waste.",
            "Keep it separate from dry recyclables.",
            "Avoid mixing it with hazardous materials."
        ]
    },


    # DRY WASTE

    "glass": {
        "bin": "dry",

        "reason": (
            "Glass is a recyclable dry material."
        ),

        "tips": [
            "Keep glass separate from other recyclables.",
            "Rinse containers where practical.",
            "Wrap broken glass securely.",
            "Use designated glass recycling collection."
        ]
    },

    "cardboard": {
        "bin": "dry",

        "reason": (
            "Cardboard is a recyclable dry material."
        ),

        "tips": [
            "Keep cardboard clean and dry.",
            "Flatten boxes before disposal.",
            "Remove heavily contaminated sections.",
            "Send suitable cardboard for recycling."
        ]
    },

    "clothes": {
        "bin": "dry",

        "reason": (
            "Textiles can often be reused or recycled."
        ),

        "tips": [
            "Donate wearable clothes.",
            "Keep textiles clean and dry.",
            "Use textile collection services.",
            "Avoid disposing of reusable clothing."
        ]
    },

    "metal": {
        "bin": "dry",

        "reason": (
            "Metal is a recyclable dry material."
        ),

        "tips": [
            "Separate metal from wet waste.",
            "Send recyclable metal for material recovery.",
            "Handle sharp edges carefully.",
            "Use appropriate recycling collection."
        ]
    },

    "paper": {
        "bin": "dry",

        "reason": (
            "Paper is a recyclable dry material."
        ),

        "tips": [
            "Keep paper clean and dry.",
            "Separate wet or heavily soiled paper.",
            "Reuse paper whenever possible.",
            "Send suitable paper for recycling."
        ]
    },

    "plastic": {
        "bin": "dry",

        "reason": (
            "Suitable plastic materials can be recycled."
        ),

        "tips": [
            "Empty and clean containers where practical.",
            "Follow local plastic recycling guidelines.",
            "Separate recyclable plastic from other waste.",
            "Never burn plastic."
        ]
    },

    "shoes": {
        "bin": "dry",

        "reason": (
            "Footwear can often be reused or collected separately."
        ),

        "tips": [
            "Donate wearable footwear.",
            "Keep reusable footwear clean and dry.",
            "Use footwear collection services.",
            "Avoid unnecessary disposal."
        ]
    },

    "trash": {
        "bin": "dry",

        "reason": (
            "The model identifies this as general residual trash, "
            "but its actual material composition is uncertain."
        ),

        "tips": [
            "Check whether the item can be reused or recycled.",
            "Verify that it is not wet or biodegradable waste.",
            "Keep hazardous waste separate.",
            "Follow local residual waste collection instructions."
        ],

        "warning": (
            "Generic trash classification requires manual "
            "verification. Do not put hazardous "
            "or biodegradable waste in the dry bin."
        )
    },


    # SPECIAL CARE WASTE

    "battery": {
        "bin": "special",

        "reason": (
            "Batteries can contain hazardous materials "
            "and require specialised collection."
        ),

        "tips": [
            "Never mix batteries with ordinary waste.",
            "Never burn, crush or puncture batteries.",
            "Keep damaged batteries isolated where safe.",
            "Use authorised battery collection facilities."
        ]
    },

    "e_waste": {
        "bin": "special",

        "reason": (
            "Electronic waste requires specialised "
            "collection and processing."
        ),

        "tips": [
            "Do not put electronic waste in ordinary bins.",
            "Use authorised e-waste collection centres.",
            "Consider repair or refurbishment.",
            "Do not dismantle electronic components yourself."
        ]
    },

    "biomedical": {
        "bin": "special",

        "reason": (
            "Potentially contaminated biomedical waste "
            "requires specialised handling."
        ),

        "tips": [
            "Keep biomedical waste separate from ordinary waste.",
            "Avoid handling contaminated sharp items.",
            "Use authorised biomedical waste services.",
            "Follow applicable biomedical waste procedures."
        ],

        "warning": (
            "Biomedical waste from healthcare facilities "
            "must follow applicable biomedical waste regulations. "
            "This household bin recommendation is not a "
            "substitute for regulated biomedical waste segregation."
        )
    }
}


# ============================================================
# 6. LOAD MODEL ONCE
# ============================================================

@st.cache_resource(show_spinner=False)
def load_waste_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Model file not found. Place "
            "waste_sorter_model_12class.keras "
            "in the same folder as app.py."
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    dummy_input = np.zeros(
        (1, 224, 224, 3),
        dtype=np.float32
    )

    model(dummy_input, training=False)

    return model


# ============================================================
# 7. CACHE IMAGE PREDICTIONS
# ============================================================

@st.cache_data(
    show_spinner=False,
    max_entries=10
)
def cached_prediction(image_bytes):

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    image = image.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    model = load_waste_model()

    predictions = model(
        image_array,
        training=False
    ).numpy()[0]

    predictions = np.asarray(
        predictions,
        dtype=np.float32
    ).reshape(-1)

    if len(predictions) != 12:

        raise ValueError(
            "The model must return exactly 12 predictions."
        )

    if not np.all(np.isfinite(predictions)):

        raise ValueError(
            "Model returned invalid prediction values."
        )

    # Support both softmax probabilities and raw logits.

    if (
        np.any(predictions < 0)
        or not np.isclose(
            np.sum(predictions),
            1.0,
            atol=0.05
        )
    ):

        predictions = tf.nn.softmax(
            predictions
        ).numpy()

    return predictions


# ============================================================
# 8. HEADER
# ============================================================

st.title("♻ EcoSort")

st.subheader(
    "Smart Waste Classification for a Greener Tomorrow"
)

st.write(
    "Identify waste, understand how to segregate it, "
    "and take a small step towards a sustainable planet."
)

st.markdown(
    html("""
    <div class="upload-hint">
        Every waste item deserves the right destination.
        Identify it, segregate it and dispose of it responsibly.
    </div>
    """),
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 9. IMAGE UPLOAD
# ============================================================

st.subheader("Identify Your Waste")

st.caption(
    "Upload a clear image. The AI model will automatically "
    "identify its category and recommend a disposal method."
)

uploaded_file = st.file_uploader(
    "Choose a waste image",
    type=["jpg", "jpeg", "png", "webp"],
    key="waste_image"
)


# ============================================================
# 10. AUTOMATIC IMAGE CLASSIFICATION
# ============================================================

if uploaded_file is None:

    st.markdown(
        html("""
        <div class="upload-hint">
        Upload a waste image to discover:
        <ul>
        <li>Its predicted waste category.</li>
        <li>Its recommended coloured bin.</li>
        <li>The correct disposal and treatment method.</li>
        <li>Ways to reduce environmental impact.</li>
        </ul>
        </div>
        """),
        unsafe_allow_html=True
    )

else:

    try:

        image_bytes = uploaded_file.getvalue()

        # Validate and open image.

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        if image.width < 20 or image.height < 20:

            st.error(
                "Image resolution is too small. "
                "Please upload a clearer image."
            )
            st.stop()

        # Run prediction.

        with st.spinner("Analysing your waste image..."):

            predictions = cached_prediction(image_bytes)

        # Validate output.

        if len(predictions) != len(CLASS_NAMES):

            st.error(
                "Model output does not match class_names.json."
            )
            st.stop()

        predicted_index = int(
            np.argmax(predictions)
        )

        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(
            predictions[predicted_index]
        )

        guidance = CLASS_ROUTING.get(
            predicted_class
        )


        # ====================================================
        # 11. CLASSIFICATION RESULTS
        # ====================================================

        st.divider()

        image_col, result_col = st.columns(
            [0.9, 1.1],
            gap="medium"
        )

        with image_col:

            st.subheader("Your Uploaded Image")

            with st.container(border=True):

                st.image(
                    image,
                    use_container_width=True
                )

        with result_col:

            st.subheader("Recognition Result")

            with st.container(border=True):

                st.caption("TOP PREDICTED CATEGORY")

                st.markdown(
                    f"### {predicted_class.replace('_', ' ').title()}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)


        # ====================================================
        # 12. BIN RECOMMENDATION (wide cards)
        # ====================================================

        st.divider()

        st.subheader("Waste Segregation Result")

        if confidence < 0.50:

            note(
                "Automatic bin recommendation is withheld "
                "because the model confidence is below 50%. "
                "Please verify the item before disposing of it, "
                "or upload a clearer image."
            )

        elif guidance is None:

            note(
                "No segregation rule is available for this "
                "prediction. Please verify the waste category."
            )

        else:

            selected_bin_key = guidance["bin"]

            selected_bin = BIN_INFO[selected_bin_key]

            # Card 1: the three bins with the recommended one highlighted.

            st.markdown(
                segregation_card_html(selected_bin_key),
                unsafe_allow_html=True
            )

            # Card 2: why it belongs in this bin.

            st.markdown(
                wide_card_html(
                    icon="search",
                    title="Why does it belong in this bin?",
                    text=guidance["reason"],
                    accent=selected_bin["color"]
                ),
                unsafe_allow_html=True
            )

            # Card 3: treatment method.

            st.markdown(
                wide_card_html(
                    icon="sliders",
                    title="Recommended Treatment Method",
                    text=selected_bin["treatment"],
                    accent=selected_bin["dark"]
                ),
                unsafe_allow_html=True
            )

            # Card 4: disposal tips.

            st.markdown(
                tips_card_html(
                    title="How should you dispose of it?",
                    tips=guidance["tips"],
                    accent=selected_bin["color"]
                ),
                unsafe_allow_html=True
            )

            # Card 5: optional warning.

            if "warning" in guidance:

                st.markdown(
                    wide_card_html(
                        icon="alert",
                        title="Please Note",
                        text=guidance["warning"],
                        accent="#1f6b47"
                    ),
                    unsafe_allow_html=True
                )


        # ====================================================
        # 13. ENVIRONMENTAL AWARENESS (wide cards)
        # ====================================================

        st.divider()

        st.subheader("Why Proper Waste Segregation Matters")

        st.markdown(
            wide_card_html(
                icon="leaf",
                title="Compost",
                text=(
                    "Organic waste can be converted into useful compost, "
                    "improving soil health and reducing landfill waste."
                ),
                accent="#2fa862"
            ),
            unsafe_allow_html=True
        )

        st.markdown(
            wide_card_html(
                icon="recycle",
                title="Recycle",
                text=(
                    "Separating recyclable materials helps recover valuable "
                    "resources and reduces the demand for new raw materials."
                ),
                accent="#5dbf9c"
            ),
            unsafe_allow_html=True
        )

        st.markdown(
            wide_card_html(
                icon="shield",
                title="Protect",
                text=(
                    "Proper handling of hazardous and special waste helps "
                    "prevent soil, water and environmental contamination."
                ),
                accent="#1f6b47"
            ),
            unsafe_allow_html=True
        )


        # ====================================================
        # 14. FINAL DISCLAIMER
        # ====================================================

        st.divider()

        st.caption(
            "AI predictions are estimates and do not guarantee "
            "material composition or safe disposal."
            "Always verify the result and follow "
            "applicable local waste-management instructions."
        )


    except FileNotFoundError as error:

        st.error(str(error))

    except Exception as error:

        st.error(
            f"Unable to process the image: {error}"
        )


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.markdown(
    html("""
    <div style="text-align: center; padding: 12px; color: #43865d;">
    <h3>♻ EcoSort</h3>
    <p>AI-Powered Waste Classification and Bin Segregation Awareness</p>
    <p style="font-size: 14px;">Small actions. Cleaner surroundings. A greener future.</p>
    </div>
    """),
    unsafe_allow_html=True
)
