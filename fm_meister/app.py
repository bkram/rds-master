import argparse
import configparser
import logging
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone, date

import numpy as np
import sounddevice as sd
from flask import Flask, render_template_string, request, redirect, url_for, session
from flask_socketio import SocketIO
from scipy import signal as dsp_signal

# --- SETTINGS ---
DEFAULT_SAMPLE_RATE = 192000
FALLBACK_SAMPLE_RATE = 96000
BLOCKSIZE = 4096
PREBUFFER_SECONDS = 2.0
FADE_IN_SECONDS = 0.5

PILOT_FREQ = 19000
RDS_FREQ = 57000
BITRATE = 1187.5
G_POLY = 0x5B9
OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "Cp": 0x1E0, "D": 0x1B4}

# --- DAB CHANNELS (Group 12A ODA Linkage) ---
DAB_CHANNELS = {
    "5A": 0x2AC5, "5B": 0x2B40, "5C": 0x2BBB, "5D": 0x2C36,
    "6A": 0x2CB1, "6B": 0x2D2C, "6C": 0x2DA7, "6D": 0x2E22,
    "7A": 0x2E9D, "7B": 0x2F18, "7C": 0x2F93, "7D": 0x300E,
    "8A": 0x3089, "8B": 0x3104, "8C": 0x317F, "8D": 0x31FA,
    "9A": 0x3275, "9B": 0x32F0, "9C": 0x336B, "9D": 0x33E6,
    "10A": 0x3461, "10B": 0x34DC, "10C": 0x3557, "10D": 0x35D2, "10N": 0x34EC,
    "11A": 0x364D, "11B": 0x36C8, "11C": 0x3743, "11D": 0x37BE, "11N": 0x36D8,
    "12A": 0x3839, "12B": 0x38B4, "12C": 0x392F, "12D": 0x39AA, "12N": 0x38C4,
    "13A": 0x3A25, "13B": 0x3AA0, "13C": 0x3B1B, "13D": 0x3B96, "13E": 0x3C11, "13F": 0x3C8C,
}

PTY_LIST = ["None", "News", "Current Affairs", "Information", "Sport", "Education", "Drama", "Culture", "Science", "Varied", "Pop Music", "Rock Music", "Easy Music", "Light Classical", "Serious Classical", "Other Music", "Weather", "Finance", "Children's", "Social Affairs", "Religion", "Phone-In", "Travel", "Leisure", "Jazz", "Country", "National Music", "Oldies", "Folk Music", "Documentary", "Alarm Test", "Alarm"]

app = Flask(__name__)
CONFIG_FILE = "fm_meister.ini"
app.secret_key = os.environ.get("FM_MEISTER_SECRET", os.urandom(24).hex())
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fm_meister")

auth_config = {"user": "admin", "pass": "pass"}
server_config = {"port": None}

PREFERRED_HOSTAPIS = {
    "win": ["MME"],
    "darwin": ["Core Audio"],
    "linux": ["ALSA", "PulseAudio", "JACK"],
}


def resolve_hostapi_filter(apis):
    hostapi_override = os.environ.get("FM_MEISTER_HOSTAPI", "").strip()
    if hostapi_override:
        return {name.strip().lower() for name in hostapi_override.split(",") if name.strip()}
    if sys.platform.startswith("win"):
        platform_key = "win"
    elif sys.platform.startswith("linux"):
        platform_key = "linux"
    else:
        platform_key = sys.platform
    preferred = PREFERRED_HOSTAPIS.get(platform_key, [])
    available = {a["name"] for a in apis}
    matches = [name for name in preferred if name in available]
    return {name.lower() for name in matches}


def _device_supports_output(device_idx, samplerate):
    try:
        sd.check_output_settings(device=device_idx, samplerate=samplerate)
        return True
    except Exception:
        return False


def _device_supports_input(device_idx, samplerate):
    try:
        sd.check_input_settings(device=device_idx, samplerate=samplerate)
        return True
    except Exception:
        return False


device_cache = {"inputs": [], "outputs": []}

def get_valid_devices(force_refresh=False):
    valid_outputs = []
    if mpx_state.get("running") and not force_refresh:
        return device_cache["outputs"]
    valid_outputs = list(device_cache["outputs"])
    try:
        devs = sd.query_devices()
        apis = sd.query_hostapis()
        hostapi_filter = resolve_hostapi_filter(apis)

        def collect_outputs(filter_set):
            outputs = []
            for i, d in enumerate(devs):
                api_name = apis[d["hostapi"]]["name"]
                if filter_set and api_name.lower() not in filter_set:
                    continue
                try:
                    if d["max_output_channels"] > 0:
                        if _device_supports_output(i, DEFAULT_SAMPLE_RATE) or _device_supports_output(i, FALLBACK_SAMPLE_RATE):
                            outputs.append({"index": i, "name": f"{d['name']} ({api_name})"})
                except Exception:
                    continue
            return outputs

        valid_outputs = collect_outputs(hostapi_filter)
        if hostapi_filter and not valid_outputs:
            valid_outputs = collect_outputs(set())
    except Exception as exc:
        logger.warning("Device Error: %s", exc)
    device_cache["outputs"] = valid_outputs
    return valid_outputs


def get_valid_input_devices(force_refresh=False):
    valid_inputs = []
    if mpx_state.get("running") and not force_refresh:
        return device_cache["inputs"]
    valid_inputs = list(device_cache["inputs"])
    try:
        devs = sd.query_devices()
        apis = sd.query_hostapis()
        hostapi_filter = resolve_hostapi_filter(apis)

        def collect_inputs(filter_set):
            inputs = []
            for i, d in enumerate(devs):
                api_name = apis[d["hostapi"]]["name"]
                if filter_set and api_name.lower() not in filter_set:
                    continue
                try:
                    if d["max_input_channels"] > 0:
                        if _device_supports_input(i, DEFAULT_SAMPLE_RATE) or _device_supports_input(i, FALLBACK_SAMPLE_RATE):
                            inputs.append({"index": i, "name": f"{d['name']} ({api_name})"})
                except Exception:
                    continue
            return inputs

        valid_inputs = collect_inputs(hostapi_filter)
        if hostapi_filter and not valid_inputs:
            valid_inputs = collect_inputs(set())
    except Exception as exc:
        logger.warning("Device Error: %s", exc)
    device_cache["inputs"] = valid_inputs
    return valid_inputs


def select_sample_rate(device_out_idx, device_in_idx):
    for rate in (DEFAULT_SAMPLE_RATE, FALLBACK_SAMPLE_RATE):
        try:
            sd.check_output_settings(device=device_out_idx, samplerate=rate)
            if device_in_idx is not None and device_in_idx >= 0:
                sd.check_input_settings(device=device_in_idx, samplerate=rate)
            return rate
        except Exception:
            continue
    return FALLBACK_SAMPLE_RATE


# --- RDS state (full) ---

rds_default_state = {
    "running": False,
    "device_out_idx": 0,
    "device_in_idx": -1,
    "genlock": False,
    "passthrough": False,
    "pilot_level": 0.0,
    "rds_level": 4.5,
    "genlock_offset": 0.0,
    "pi": "2FFF",
    "pty": 0,
    "tp": 1,
    "ta": 0,
    "ms": 1,
    "di_stereo": 1,
    "di_head": 0,
    "di_comp": 1,
    "di_dyn": 0,
    "en_af": 1,
    "af_list": "87.6, 87.7",
    "af_method": "A",
    "ps_dynamic": "RDS PRO",
    "ps_centered": False,
    "rt_text": "RDS MASTER PRO",
    "rt_manual_buffers": False,
    "rt_cycle_ab": False,
    "rt_a": "RDS MASTER PRO",
    "rt_b": "Simple & Open Source RDS Encoder",
    "rt_cr": True,
    "rt_centered": False,
    "rt_mode": "2A",
    "rt_cycle": True,
    "rt_cycle_time": 5,
    "rt_active_buffer": 0,
    "rt_ab_cycle_count": 2,
    "rt_plus_format_a": "{artist} - {title}",
    "rt_plus_format_b": "{artist} - {title}",
    "en_rt_plus": False,
    "ecc": "E3",
    "lic": "09",
    "tz_offset": 0.0,
    "en_ct": 1,
    "en_id": 1,
    "ps_long_32": "RDS MASTER PRO v10.14",
    "en_lps": 1,
    "lps_centered": False,
    "lps_cr": False,
    "ptyn": "PYTHON",
    "en_ptyn": 1,
    "ptyn_centered": False,
    "en_dab": 0,
    "dab_channel": "12B",
    "dab_eid": "CE15",
    "dab_mode": 1,
    "dab_es_flag": 0,
    "dab_sid": "0000",
    "dab_variant": 0,
    "auto_start": True,
    "rds_freq": 57000,
    "group_sequence": "0A 0A 2A 0A",
    "scheduler_auto": True,
}

rds_state = rds_default_state.copy()
resolved_cache = {"ps_dynamic": "", "ps_long_32": "", "rt_text": "", "rt_a": "", "rt_b": "", "ptyn": ""}
monitor_data = {
    "ps": "OFF AIR",
    "rt": "",
    "lps": "",
    "ptyn": "",
    "af": "",
    "pi": "0000",
    "pty_idx": 10,
    "rt_plus_info": "",
    "heartbeat": 0,
    "pilot_generated": True,
}

# --- MPX state (StereoFool) ---

mpx_state = {
    "running": False,
    "device_out_idx": 0,
    "device_in_idx": -1,
    "pilot_level": 0.1,
    "sum_level": 0.3,
    "diff_level": 0.3,
    "test_tone_freq": 1000.0,
    "source_mode": "input",
    "stream_url": "",
    "mono_mode": False,
    "test_tone_mode": "mono",
    "normalize_input": True,
    "input_target": 0.6,
    "limit_mpx": True,
    "limit_threshold": 0.98,
    "rms_normalize": False,
    "rms_target_dbfs": -14.0,
    "rms_window_ms": 300.0,
    "lookahead_limiter": False,
    "limiter_threshold_dbfs": -1.0,
    "limiter_lookahead_ms": 3.0,
    "limiter_release_ms": 400.0,
    "audio_lpf": True,
    "audio_hpf": False,
    "audio_hpf_hz": 30.0,
    "preemphasis_us": 50,
    "mpx_deviation_khz": 75.0,
    "en_rds": True,
    "rds_only": False,
}

meter_state = {
    "input_rms": 0.0,
    "input_peak": 0.0,
    "input_vu": 0.0,
    "input_pre_rms": 0.0,
    "input_pre_peak": 0.0,
    "input_pre_vu": 0.0,
    "mpx_rms": 0.0,
    "mpx_peak": 0.0,
    "mpx_vu": 0.0,
}

meter_lock = threading.Lock()


def load_config():
    config = configparser.ConfigParser()
    if os.path.exists(CONFIG_FILE):
        config.read(CONFIG_FILE)
        if "RDS" in config:
            for k in rds_state:
                if k in config["RDS"]:
                    val = config["RDS"][k]
                    if isinstance(rds_default_state[k], bool):
                        rds_state[k] = (val == "True")
                    elif isinstance(rds_default_state[k], int) and not isinstance(rds_default_state[k], bool):
                        rds_state[k] = int(val)
                    elif isinstance(rds_default_state[k], float):
                        rds_state[k] = float(val)
                    else:
                        rds_state[k] = val
        if "MPX" in config:
            for k in mpx_state:
                if k in config["MPX"]:
                    val = config["MPX"][k]
                    if isinstance(mpx_state[k], bool):
                        mpx_state[k] = (val == "True")
                    elif isinstance(mpx_state[k], int) and not isinstance(mpx_state[k], bool):
                        mpx_state[k] = int(val)
                    elif isinstance(mpx_state[k], float):
                        mpx_state[k] = float(val)
                    else:
                        mpx_state[k] = val
        if "AUTH" in config:
            auth_config["user"] = config["AUTH"].get("user", auth_config["user"])
            auth_config["pass"] = config["AUTH"].get("pass", auth_config["pass"])
        if "SYSTEM" in config and "port" in config["SYSTEM"]:
            server_config["port"] = config["SYSTEM"].getint("port", fallback=None)
    rds_state["auto_start"] = True
    rds_state["device_out_idx"] = mpx_state["device_out_idx"]
    rds_state["device_in_idx"] = mpx_state["device_in_idx"]


def save_config():
    config = configparser.ConfigParser()
    if os.path.exists(CONFIG_FILE):
        config.read(CONFIG_FILE)
    rds_state["auto_start"] = True
    config["RDS"] = {k: str(v) for k, v in rds_state.items()}
    config["MPX"] = {k: str(v) for k, v in mpx_state.items()}
    config["AUTH"] = {"user": auth_config.get("user", "admin"), "pass": auth_config.get("pass", "admin")}
    if not config.has_section("SYSTEM"):
        config.add_section("SYSTEM")
    if server_config.get("port"):
        config["SYSTEM"]["port"] = str(server_config["port"])
    with open(CONFIG_FILE, "w") as f:
        config.write(f)


def sig_abort(sig, frame):
    rds_state["running"] = False
    mpx_state["running"] = False
    save_config()
    os._exit(0)

signal.signal(signal.SIGINT, sig_abort)


# --- RDS helpers ---

EBU_LATIN_MAP = {
    "é": "e", "è": "e", "ê": "e", "ë": "e",
    "á": "a", "à": "a", "â": "a", "ä": "a", "å": "a",
    "í": "i", "ì": "i", "î": "i", "ï": "i",
    "ó": "o", "ò": "o", "ô": "o", "ö": "o",
    "ú": "u", "ù": "u", "û": "u", "ü": "u",
    "ç": "c", "ñ": "n",
    "ß": "ss", "€": "E",
    "æ": "ae", "œ": "oe",
    "°": " ", "™": " ", "®": " ",
}


def convert_to_ebu_latin(text):
    result = []
    for char in text:
        if ord(char) > 127:
            result.append(EBU_LATIN_MAP.get(char, "?"))
        else:
            result.append(char)
    return "".join(result)


def parse_text_source(text):
    if not text:
        return ""
    try:
        if "\\" in text:
            failed = False

            def file_repl(m):
                nonlocal failed
                try:
                    with open(m.group(1), "r", encoding="utf-8-sig") as f:
                        content = f.read().strip()
                        return convert_to_ebu_latin(content)
                except Exception:
                    failed = True
                    return ""

            def url_repl(m):
                nonlocal failed
                try:
                    with urllib.request.urlopen(m.group(1), timeout=2) as r:
                        content = r.read().decode("utf-8").strip()
                        return convert_to_ebu_latin(content)
                except Exception:
                    failed = True
                    return ""

            def clean_spaces(s):
                return s.replace("\r", " ").replace("\n", " ")

            t = re.sub(r"\\R\"([^\"]+)\"", lambda m: clean_spaces(file_repl(m)).upper(), text)
            t = re.sub(r"\\r\"([^\"]+)\"", lambda m: clean_spaces(file_repl(m)), t)
            t = re.sub(r"\\w\"([^\"]+)\"", lambda m: clean_spaces(url_repl(m)), t)
            if failed:
                return None
            return t
        return text
    except Exception:
        return text


class RTPlusParser:
    @staticmethod
    def parse(text, fmt_str, centered=False, limit=64):
        tags = []
        if not text or not fmt_str:
            return tags
        offset = 0
        if centered and len(text) < limit:
            offset = (limit - len(text)) // 2
        pattern = re.escape(fmt_str)
        pattern = pattern.replace(r"\{artist\}", r"(?P<artist>.+)")
        pattern = pattern.replace(r"\{title\}", r"(?P<title>.+)")
        match = re.search(pattern, text)
        if match:
            for name, group_idx in match.groupdict().items():
                raw_start = match.start(name)
                length = len(match.group(name))
                real_start = raw_start + offset
                c_type = 1 if name == "title" else 4
                if real_start < 64 and length > 0:
                    if real_start + length > 64:
                        length = 64 - real_start
                    tags.append((c_type, real_start, length))
        return tags


class RDSHelper:
    @staticmethod
    def crc(data, offset):
        reg = int(data) << 10
        for _ in range(16):
            if (reg >> 25) & 1:
                reg ^= (G_POLY << 15)
            reg = (reg << 1) & 0x3FFFFFF
        return ((reg >> 16) & 0x3FF) ^ offset

    @staticmethod
    def get_group_bits(g_type, ver, b2_tail, b3_val, b4_val):
        try:
            pi_v = int(rds_state["pi"], 16)
        except Exception:
            pi_v = 0x0000
        b1 = (pi_v << 10) | RDSHelper.crc(pi_v, OFFSETS["A"])
        b2_v = (int(g_type) << 12) | (int(ver) << 11) | (int(rds_state["tp"]) << 10) | (int(rds_state["pty"]) << 5) | (int(b2_tail) & 0x1F)
        b2 = (b2_v << 10) | RDSHelper.crc(b2_v, OFFSETS["B"])
        b3 = (int(b3_val) << 10) | RDSHelper.crc(b3_val, OFFSETS["Cp"] if ver else OFFSETS["C"])
        b4 = (int(b4_val) << 10) | RDSHelper.crc(b4_val, OFFSETS["D"])
        bits = []
        for b in [b1, b2, b3, b4]:
            for i in range(25, -1, -1):
                bits.append((b >> i) & 1)
        return bits


class RDSScheduler:
    def __init__(self):
        self.ps_ptr, self.rt_ptr, self.ptyn_ptr, self.lps_ptr, self.af_ptr = 0, 0, 0, 0, 0
        self.start_time = time.time()
        self.ct_min_lock = -1
        self.last_rt_content = ""
        self.last_rt_text_content = ""
        self.rt_ab_flag = 0
        self.rt_ab_cycles = 0
        self.last_rt_buf = 0
        self.rt_sequence, self.rt_seq_idx = [], 0
        self.rt_seq_start_time = 0
        self.last_ps_content = ""
        self.ps_sequence, self.ps_seq_idx = [], 0
        self.ps_seq_start_time = 0
        self.burst_counter = 0
        self.last_lps_content = ""
        self.lps_sequence, self.lps_seq_idx = [], 0
        self.lps_seq_start_time = 0
        self.last_ptyn_content = ""
        self.ptyn_sequence, self.ptyn_seq_idx = [], 0
        self.ptyn_seq_start_time = 0
        self.schedule_ptr = 0
        self.rt_plus_toggle = 0
        self.rt_plus_tags = []
        self.last_rt_clean = ""
        self.dab_last_sent = time.time()
        self.group_3a_toggle = 0
        self.schedule_gen_counter = 0

    def get_text(self, key):
        val = rds_state.get(key, "")
        return resolved_cache.get(key, val) if "\\" in val else val

    def freq_code(self, f):
        try:
            return round((float(f) - 87.5) / 0.1) if 87.6 <= float(f) <= 107.9 else 205
        except Exception:
            return 205

    def split(self, text, width=8, center=False):
        pad = lambda s: s.center(width) if center else s.ljust(width)
        if width <= 8:
            if text is None:
                return [pad("")]
            if len(text) <= width:
                return [pad(text)]
            words, frames, curr = text.split(), [], ""
            for w in words:
                if len(w) > width:
                    if curr:
                        frames.append(pad(curr))
                        curr = ""
                    chunks = [w[i:i + width] for i in range(0, len(w), width)]
                    for c in chunks[:-1]:
                        frames.append(pad(c))
                    curr = chunks[-1]
                else:
                    test = (curr + " " + w).strip() if curr else w
                    if len(test) <= width:
                        curr = test
                    else:
                        frames.append(pad(curr))
                        curr = w
            if curr:
                frames.append(pad(curr))
            return frames
        words, frames, curr = text.split(), [], ""
        for w in words:
            if len(w) > width:
                if curr:
                    frames.append(pad(curr))
                    curr = ""
                chunks = [w[i:i + width] for i in range(0, len(w), width)]
                for c in chunks[:-1]:
                    frames.append(pad(c))
                curr = chunks[-1]
            else:
                test = (curr + " " + w).strip() if curr else w
                if len(test) <= width:
                    curr = test
                else:
                    frames.append(pad(curr))
                    curr = w
        if curr:
            frames.append(pad(curr))
        return frames

    def parse_smart(self, raw, width, center):
        seq = []
        if re.match(r"\s*\d+s:", raw):
            for p in re.split(r"\s*/\s*", raw):
                m = re.match(r"\s*(\d+)s:(.*)", p)
                if m:
                    for sf in self.split(m.group(2), width, center):
                        seq.append((int(m.group(1)), sf))
                else:
                    for sf in self.split(p.strip(), width, center):
                        seq.append((2.5, sf))
        else:
            if width <= 8:
                if raw == "" or raw is None:
                    return [(10, " " * width)]
                if len(raw) <= width:
                    return [(10, self.split(raw, width, center)[0])]
                for sf in self.split(raw, width, center):
                    seq.append((2.5, sf))
            else:
                if not raw.strip():
                    return [(10, " " * width)]
                if len(raw.strip()) <= width:
                    return [(10, self.split(raw, width, center)[0])]
                for sf in self.split(raw.strip(), width, center):
                    seq.append((2.5, sf))
        return seq

    def parse_schedule_string(self, seq_str):
        out = []
        tokens = seq_str.upper().replace(",", " ").split()
        for t in tokens:
            match = re.match(r"(\d+)([AB]?)", t)
            if match:
                grp = int(match.group(1))
                ver = 1 if match.group(2) == "B" else 0
                out.append((grp, ver))
        return out if out else [(0, 0)]

    def generate_auto_schedule(self):
        seq = [(0, 0), (0, 0), (2, 0), (0, 0), (2, 0), (0, 0), (0, 0), (0, 0), (2, 0), (0, 0), (2, 0), (0, 0), (2, 0), (0, 0), (2, 0), (0, 0), (2, 0), (0, 0), (2, 0), (0, 0)]
        if rds_state["en_lps"]:
            seq.append((15, 0)); seq.append((15, 0))
        if rds_state["en_ptyn"]:
            seq.append((10, 0)); seq.append((10, 0))
        if rds_state["en_id"]:
            seq.append((1, 0))
        if rds_state.get("en_dab") and (self.schedule_gen_counter % 2 == 0):
            seq.append((3, 0))
        if rds_state["en_rt_plus"]:
            if self.schedule_gen_counter % 2 == 0:
                seq.append((3, 0))
            seq.append((11, 0))
        self.schedule_gen_counter += 1
        return seq

    def next(self):
        now = datetime.now(timezone.utc)
        if rds_state["en_ct"] and now.second == 0 and now.minute != self.ct_min_lock:
            self.ct_min_lock = now.minute
            mjd = (date.today() - date(1858, 11, 17)).days
            b4 = ((now.hour & 0x0F) << 12) | (now.minute << 6) | ((1 if rds_state["tz_offset"] < 0 else 0) << 5) | int(abs(rds_state["tz_offset"]) * 2)
            return RDSHelper.get_group_bits(4, 0, (mjd >> 15) & 3, ((mjd & 0x7FFF) << 1) | ((now.hour >> 4) & 1), b4)

        schedule = self.generate_auto_schedule() if rds_state["scheduler_auto"] else self.parse_schedule_string(rds_state["group_sequence"])

        if self.burst_counter > 0:
            g_type, g_ver = 0, 0
            self.burst_counter -= 1
        else:
            if rds_state.get("en_dab") and (time.time() - self.dab_last_sent) >= 45.0:
                g_type, g_ver = 12, 0
                self.dab_last_sent = time.time()
            else:
                g_type, g_ver = schedule[self.schedule_ptr % len(schedule)]
                self.schedule_ptr += 1

        if g_type == 0:
            raw = self.get_text("ps_dynamic")
            sig = f"{raw}_{rds_state['ps_centered']}"
            if sig != self.last_ps_content:
                self.last_ps_content, self.ps_ptr = sig, 0
                if rds_state["scheduler_auto"]:
                    self.burst_counter = 16
                self.ps_sequence = self.parse_smart(raw, 8, rds_state["ps_centered"])
                self.ps_seq_idx, self.ps_seq_start_time = 0, time.time()
            if not self.ps_sequence:
                self.ps_sequence = [(10, "RDS_PRO ")]
            dur, txt = self.ps_sequence[self.ps_seq_idx % len(self.ps_sequence)]
            txt = (txt or "").ljust(8)[:8]
            monitor_data["ps"] = txt
            if (time.time() - self.ps_seq_start_time) >= dur:
                self.ps_seq_idx += 1
                self.ps_seq_start_time, self.ps_ptr = time.time(), 0
                dur, txt = self.ps_sequence[self.ps_seq_idx % len(self.ps_sequence)]
                if rds_state["scheduler_auto"] and self.ps_sequence[self.ps_seq_idx % len(self.ps_sequence)][1] != txt:
                    self.burst_counter = 12
            seg = self.ps_ptr % 4
            self.ps_ptr += 1
            tail = (rds_state["ta"] << 4) | (rds_state["ms"] << 3) | ([rds_state["di_dyn"], rds_state["di_comp"], rds_state["di_head"], rds_state["di_stereo"]][seg] << 2) | seg
            b3 = 0xE0E0
            if rds_state["en_af"] and g_ver == 0:
                afs = [x.strip() for x in rds_state["af_list"].split(",") if x.strip()]
                if afs:
                    if self.af_ptr == 0:
                        b3, self.af_ptr = (224 + len(afs)) << 8 | self.freq_code(afs[0]), 1
                    else:
                        f1 = self.freq_code(afs[self.af_ptr])
                        f2 = self.freq_code(afs[self.af_ptr + 1]) if self.af_ptr + 1 < len(afs) else 205
                        b3, self.af_ptr = (f1 << 8) | f2, (self.af_ptr + 2) if self.af_ptr + 2 < len(afs) else 0
            if g_ver == 1:
                b3 = int(rds_state["pi"], 16)
            return RDSHelper.get_group_bits(0, g_ver, tail, b3, (ord(txt[seg * 2]) << 8) | ord(txt[seg * 2 + 1]))

        if g_type == 2:
            if rds_state["rt_manual_buffers"]:
                buf = int((time.time() - self.start_time) / rds_state["rt_cycle_time"]) % 2 if rds_state["rt_cycle"] else rds_state["rt_active_buffer"]
                raw = self.get_text("rt_a" if buf == 0 else "rt_b")
            else:
                raw_input = self.get_text("rt_text")
                limit = 32 if rds_state["rt_mode"] == "2B" else 64
                if not self.rt_sequence or raw_input != self.last_rt_text_content:
                    if "/" in raw_input:
                        self.rt_sequence = self.parse_smart(raw_input, limit, False)
                    else:
                        m = re.match(r"\s*(\d+)s:(.*)", raw_input.strip())
                        if m:
                            duration = int(m.group(1))
                            text = m.group(2).strip()[:limit]
                        else:
                            duration = 10
                            text = raw_input.strip()[:limit]
                        self.rt_sequence = [(duration, text)]
                    self.rt_seq_idx = 0
                    self.rt_seq_start_time = time.time()
                    self.last_rt_text_content = raw_input
                    self.rt_ab_flag = 1 - self.rt_ab_flag
                    self.rt_ab_cycles = 0
                    self.rt_ptr = 0
                dur, txt = self.rt_sequence[self.rt_seq_idx % len(self.rt_sequence)]
                if len(self.rt_sequence) > 1 and time.time() - self.rt_seq_start_time >= dur:
                    self.rt_seq_idx += 1
                    self.rt_seq_start_time = time.time()
                    dur, txt = self.rt_sequence[self.rt_seq_idx % len(self.rt_sequence)]
                    if not rds_state["rt_cycle_ab"]:
                        self.rt_ab_flag = 1 - self.rt_ab_flag
                buf = self.rt_ab_flag
                raw = txt.strip()
            if buf != self.last_rt_buf:
                self.rt_ptr = 0
                self.last_rt_buf = buf
            sig = f"{raw}_{rds_state['rt_centered']}_{rds_state['rt_cr']}"
            limit = 32 if rds_state["rt_mode"] == "2B" else 64
            if raw != self.last_rt_clean:
                self.last_rt_clean = raw
                self.rt_plus_toggle = 1 - self.rt_plus_toggle
                fmt = rds_state["rt_plus_format_a"] if buf == 0 else rds_state["rt_plus_format_b"]
                self.rt_plus_tags = RTPlusParser.parse(raw, fmt, centered=rds_state["rt_centered"], limit=limit)
                tag_str = []
                display_clean = (raw + "\r") if rds_state["rt_cr"] else raw.center(limit) if rds_state["rt_centered"] else raw.ljust(limit)
                for t in self.rt_plus_tags:
                    t_name = "Title" if t[0] == 1 else "Artist"
                    content = display_clean[t[1]:t[1] + t[2]]
                    tag_str.append(f"{t_name}: {content}")
                monitor_data["rt_plus_info"] = " | ".join(tag_str)
            if sig != self.last_rt_content:
                self.rt_ptr, self.last_rt_content = 0, sig
            clean = (raw + "\r") if rds_state["rt_cr"] else raw.center(limit) if rds_state["rt_centered"] else raw.ljust(limit)
            monitor_data["rt"] = clean
            v = g_ver
            bpg = 2 if v == 1 else 4
            if self.rt_ptr * bpg >= len(clean) or (clean.find("\r") != -1 and self.rt_ptr * bpg > clean.find("\r")):
                if rds_state.get("rt_cycle_ab"):
                    self.rt_ab_cycles += 1
                    try:
                        cycle_target = int(rds_state.get("rt_ab_cycle_count", 2))
                    except Exception:
                        cycle_target = 2
                    if cycle_target < 1:
                        cycle_target = 1
                    if self.rt_ab_cycles >= cycle_target:
                        self.rt_ab_flag = 1 - self.rt_ab_flag
                        self.rt_ab_cycles = 0
                self.rt_ptr = 0
            pad = clean.ljust(64)
            a = self.rt_ptr % 16
            self.rt_ptr += 1
            b3_val = (ord(pad[a * 4]) << 8) | ord(pad[a * 4 + 1]) if v == 0 else 0
            b4_val = (ord(pad[a * 4 + 2]) << 8) | ord(pad[a * 4 + 3]) if v == 0 else (ord(pad[a * 2]) << 8) | ord(pad[a * 2 + 1])
            return RDSHelper.get_group_bits(2, v, (buf << 4) | a, b3_val, b4_val)

        if g_type == 3:
            if rds_state.get("en_dab") and rds_state.get("en_rt_plus"):
                self.group_3a_toggle = 1 - self.group_3a_toggle
                if self.group_3a_toggle == 0:
                    return RDSHelper.get_group_bits(3, 0, 0x18, 0x0000, 0x0093)
                if rds_state["en_rt_plus"]:
                    return RDSHelper.get_group_bits(3, 0, 22, 0x0000, 0x4BD7)
            elif rds_state.get("en_dab"):
                return RDSHelper.get_group_bits(3, 0, 0x18, 0x0000, 0x0093)
            elif rds_state["en_rt_plus"]:
                return RDSHelper.get_group_bits(3, 0, 22, 0x0000, 0x4BD7)

        if g_type == 11 and rds_state["en_rt_plus"]:
            t1_typ, t1_start, t1_len = 0, 0, 0
            t2_typ, t2_start, t2_len = 0, 0, 0
            tags_to_send = self.rt_plus_tags[:2]
            if len(tags_to_send) == 2:
                if tags_to_send[1][2] > 31 and tags_to_send[0][2] <= 31:
                    tags_to_send.reverse()
            if len(tags_to_send) > 0:
                t1_typ, t1_start, t1_len = tags_to_send[0]
                if t1_len > 0:
                    t1_len -= 1
            if len(tags_to_send) > 1:
                t2_typ, t2_start, t2_len = tags_to_send[1]
                if t2_len > 0:
                    t2_len -= 1
            b2_tail = ((self.rt_plus_toggle & 1) << 4) | 0x08 | ((t1_typ >> 3) & 0x07)
            b3_val = ((t1_typ & 0x07) << 13) | ((t1_start & 0x3F) << 7) | ((t1_len & 0x3F) << 1) | ((t2_typ >> 5) & 0x01)
            b4_val = ((t2_typ & 0x1F) << 11) | ((t2_start & 0x3F) << 5) | (t2_len & 0x1F)
            return RDSHelper.get_group_bits(11, 0, b2_tail, b3_val, b4_val)

        if g_type == 15 and rds_state["en_lps"]:
            raw = self.get_text("ps_long_32")
            if raw != self.last_lps_content:
                self.last_lps_content, self.lps_ptr = raw, 0
            if not self.lps_sequence or raw != self.lps_sequence[0][1].strip():
                self.lps_sequence = self.parse_smart(raw, 32, rds_state["lps_centered"])
            dur, txt = self.lps_sequence[self.lps_seq_idx % len(self.lps_sequence)]
            monitor_data["lps"] = txt + ("\r" if rds_state["lps_cr"] else "")
            if (time.time() - self.lps_seq_start_time) >= dur:
                self.lps_seq_idx += 1
                self.lps_seq_start_time, self.lps_ptr = time.time(), 0
                dur, txt = self.lps_sequence[self.lps_seq_idx % len(self.lps_sequence)]
            if rds_state["lps_cr"]:
                txt_stripped = txt.rstrip()
                lps_txt = (txt_stripped + "\r").encode("utf-8")
                if len(lps_txt) < 4:
                    lps_txt = lps_txt.ljust(4, b"\x00")
            else:
                lps_txt = txt.encode("utf-8").ljust(32)[:32]
            seg = self.lps_ptr % 8
            self.lps_ptr += 1
            if rds_state["lps_cr"] and (seg * 4) >= len(lps_txt):
                self.schedule_ptr += 1
                return self.next()
            while len(lps_txt) < (seg + 1) * 4:
                lps_txt += b"\x00"
            return RDSHelper.get_group_bits(15, g_ver, seg, (lps_txt[seg * 4] << 8) | lps_txt[seg * 4 + 1], (lps_txt[seg * 4 + 2] << 8) | lps_txt[seg * 4 + 3])

        if g_type == 10 and rds_state["en_ptyn"]:
            raw = self.get_text("ptyn")
            if raw != self.last_ptyn_content:
                self.last_ptyn_content, self.ptyn_ptr = raw, 0
            if not self.ptyn_sequence or raw != self.ptyn_sequence[0][1].strip():
                self.ptyn_sequence = self.parse_smart(raw, 8, rds_state["ptyn_centered"])
            dur, txt = self.ptyn_sequence[self.ptyn_seq_idx % len(self.ptyn_sequence)]
            monitor_data["ptyn"] = txt
            if (time.time() - self.ptyn_seq_start_time) >= dur:
                self.ptyn_seq_idx += 1
                self.ptyn_seq_start_time, self.ptyn_ptr = time.time(), 0
                dur, txt = self.ptyn_sequence[self.ptyn_seq_idx % len(self.ptyn_sequence)]
            txt = txt.ljust(8)
            seg = self.ptyn_ptr % 2
            self.ptyn_ptr += 1
            return RDSHelper.get_group_bits(10, g_ver, seg, (ord(txt[seg * 4]) << 8) | ord(txt[seg * 4 + 1]), (ord(txt[seg * 4 + 2]) << 8) | ord(txt[seg * 4 + 3]))

        if g_type == 1 and rds_state["en_id"]:
            vars = [0, 3]
            vnt = vars[int(time.time() / 2) % 2]
            return RDSHelper.get_group_bits(1, g_ver, 0, (vnt << 12) | (int(rds_state["ecc" if vnt == 0 else "lic"], 16) & 0xFF), 0)

        if g_type == 12 and rds_state.get("en_dab"):
            dab_ch = rds_state.get("dab_channel", "12B")
            freq_mhz = {
                "5A": 174.928, "5B": 176.640, "5C": 178.352, "5D": 180.064,
                "6A": 181.936, "6B": 183.648, "6C": 185.360, "6D": 187.072,
                "7A": 188.928, "7B": 190.640, "7C": 192.352, "7D": 194.064,
                "8A": 195.936, "8B": 197.648, "8C": 199.360, "8D": 201.072,
                "9A": 202.928, "9B": 204.640, "9C": 206.352, "9D": 208.064,
                "10A": 209.936, "10B": 211.648, "10C": 213.360, "10D": 215.072, "10N": 210.096,
                "11A": 216.928, "11B": 218.640, "11C": 220.352, "11D": 222.064, "11N": 217.088,
                "12A": 223.936, "12B": 225.648, "12C": 227.360, "12D": 229.072, "12N": 224.096,
                "13A": 230.784, "13B": 232.496, "13C": 234.208, "13D": 235.776, "13E": 237.488, "13F": 239.200,
            }.get(dab_ch, 225.648)
            freq_khz = int(freq_mhz * 1000)
            freq_code = freq_khz // 16
            mode = rds_state.get("dab_mode", 1) & 0x03
            es_flag = rds_state.get("dab_es_flag", 0) & 0x01
            if es_flag == 0:
                freq_upper_2 = (freq_code >> 16) & 0x03
                b2_tail = (freq_upper_2 << 3) | (mode << 1) | es_flag
                b3_val = freq_code & 0xFFFF
                eid_str = rds_state.get("dab_eid", "CE15")
                try:
                    eid = int(eid_str, 16) & 0xFFFF
                except Exception:
                    eid = 0xCE15
                b4_val = eid
            else:
                variant = rds_state.get("dab_variant", 0) & 0x0F
                b2_tail = (variant << 1) | es_flag
                if variant == 0:
                    eid_str = rds_state.get("dab_eid", "CE15")
                    try:
                        b3_val = int(eid_str, 16) & 0xFFFF
                    except Exception:
                        b3_val = 0xCE15
                else:
                    b3_val = 0x0000
                sid_str = rds_state.get("dab_sid", "0000")
                try:
                    b4_val = int(sid_str, 16) & 0xFFFF
                except Exception:
                    b4_val = 0x0000
            return RDSHelper.get_group_bits(12, 0, b2_tail, b3_val, b4_val)

        return RDSHelper.get_group_bits(0, 0, 0, 0xE0E0, 0xE0E0)


class RDSSubcarrier:
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.sched = RDSScheduler()
        self.p_rds = 0.0
        self.bit_clock = 0.0
        self.last_bit = 0
        self.bit_queue = []
        self.taps = dsp_signal.firwin(301, BITRATE * 1.5, fs=self.sample_rate, window=("kaiser", 8.0))
        self.zi = np.zeros(300)

    def synthesize(self, frames):
        lvl_rds = (rds_state["rds_level"] / 100.0)
        rds_freq = float(rds_state.get("rds_freq", RDS_FREQ))
        if rds_freq < 1000:
            rds_freq = 1000
        if rds_freq > 120000:
            rds_freq = 120000
        while len(self.bit_queue) < frames:
            self.bit_queue.extend(self.sched.next())
        bb = np.zeros(frames)
        for i in range(frames):
            self.bit_clock += BITRATE / self.sample_rate
            if self.bit_clock >= 1.0:
                self.bit_clock -= 1.0
                self.last_bit ^= self.bit_queue.pop(0)
            bb[i] = 1.0 if self.last_bit else -1.0
            if self.bit_clock >= 0.5:
                bb[i] *= -1.0
        shaped, self.zi = dsp_signal.lfilter(self.taps, 1.0, bb, zi=self.zi)
        t = np.arange(frames) / self.sample_rate
        rds_sig = shaped * np.sin(2 * np.pi * rds_freq * t + self.p_rds) * lvl_rds
        self.p_rds = (self.p_rds + 2 * np.pi * rds_freq * frames / self.sample_rate) % (2 * np.pi)
        return rds_sig


# --- MPX + audio input ---

class StreamReader:
    def __init__(self, url, sample_rate):
        self.url = url
        self.sample_rate = sample_rate
        self.proc = None
        self.buffer = bytearray()
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.restart_lock = threading.Lock()
        self.last_start = 0.0
        self.fade_samples = 0

    def start(self):
        if not self.url:
            return
        with self.restart_lock:
            now = time.time()
            if now - self.last_start < 2.0:
                return
            self.last_start = now
            cmd = [
                "ffmpeg",
                "-loglevel", "error",
                "-nostdin",
                "-reconnect", "1",
                "-reconnect_streamed", "1",
                "-reconnect_delay_max", "5",
                "-i", self.url,
                "-f", "f32le",
                "-ac", "2",
                "-ar", str(self.sample_rate),
                "pipe:1",
            ]
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.running = True
            self.thread = threading.Thread(target=self._reader_loop, daemon=True)
            self.thread.start()
            self.fade_samples = int(FADE_IN_SECONDS * self.sample_rate)

    def stop(self):
        self.running = False
        if self.proc:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None

    def _reader_loop(self):
        if not self.proc or not self.proc.stdout:
            return
        while self.running:
            chunk = self.proc.stdout.read(4096)
            if not chunk:
                break
            with self.lock:
                self.buffer.extend(chunk)
                max_len = self.sample_rate * 2 * 4 * 5
                if len(self.buffer) > max_len:
                    del self.buffer[:len(self.buffer) - max_len]
        if self.running:
            self.stop()
            time.sleep(1.0)
            self.start()

    def buffered_frames(self):
        with self.lock:
            return len(self.buffer) // (2 * 4)

    def read_frames(self, frames):
        needed = frames * 2 * 4
        with self.lock:
            if len(self.buffer) >= needed:
                chunk = bytes(self.buffer[:needed])
                del self.buffer[:needed]
            else:
                chunk = bytes(self.buffer)
                self.buffer.clear()
        if len(chunk) < needed:
            chunk += b"\x00" * (needed - len(chunk))
        data = np.frombuffer(chunk, dtype=np.float32).reshape(frames, 2).copy()
        return data

    def apply_fade(self, stereo):
        if self.fade_samples <= 0:
            return stereo
        frames = stereo.shape[0]
        ramp_len = min(frames, self.fade_samples)
        ramp = np.linspace(0.0, 1.0, ramp_len, endpoint=False, dtype=np.float32)
        stereo[:ramp_len, 0] *= ramp
        stereo[:ramp_len, 1] *= ramp
        self.fade_samples -= ramp_len
        return stereo


class AudioInputReader:
    def __init__(self, device_idx, sample_rate):
        self.device_idx = device_idx
        self.sample_rate = sample_rate
        self.buffer = bytearray()
        self.lock = threading.Lock()
        self.stream = None
        self.running = False

    def start(self):
        if self.device_idx is None or self.device_idx < 0:
            return
        self.running = True
        self.stream = sd.InputStream(
            device=self.device_idx,
            samplerate=self.sample_rate,
            blocksize=BLOCKSIZE,
            channels=2,
            latency="high",
            callback=self._callback,
        )
        self.stream.start()

    def stop(self):
        self.running = False
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def _callback(self, indata, frames, time_info, status):
        if not self.running:
            return
        with self.lock:
            self.buffer.extend(indata.astype(np.float32).tobytes())
            max_len = self.sample_rate * 2 * 4 * 5
            if len(self.buffer) > max_len:
                del self.buffer[:len(self.buffer) - max_len]

    def buffered_frames(self):
        with self.lock:
            return len(self.buffer) // (2 * 4)

    def read_frames(self, frames):
        needed = frames * 2 * 4
        with self.lock:
            if len(self.buffer) >= needed:
                chunk = bytes(self.buffer[:needed])
                del self.buffer[:needed]
            else:
                chunk = bytes(self.buffer)
                self.buffer.clear()
        if len(chunk) < needed:
            chunk += b"\x00" * (needed - len(chunk))
        data = np.frombuffer(chunk, dtype=np.float32).reshape(frames, 2).copy()
        return data


class FMEngine:
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.phase = 0.0
        self.tone_phase = 0.0
        self.pan_phase = 0.0
        self.stream = None
        self.audio_in = None
        self.input_gain = 1.0
        self.rms_env = 0.0
        self.rms_gain = 1.0
        self.limiter_gain = 1.0
        self.lookahead_buffer = None
        self.limiter_threshold_lin = 10 ** (float(mpx_state.get("limiter_threshold_dbfs", -1.0)) / 20.0)
        self.lookahead_ms = float(mpx_state.get("limiter_lookahead_ms", 3.0))
        self.limiter_release_ms = float(mpx_state.get("limiter_release_ms", 400.0))
        self.lpf_b, self.lpf_a = dsp_signal.butter(4, 15000, btype="low", fs=self.sample_rate)
        self.lpf_zi_l = dsp_signal.lfilter_zi(self.lpf_b, self.lpf_a) * 0
        self.lpf_zi_r = dsp_signal.lfilter_zi(self.lpf_b, self.lpf_a) * 0
        self.lpf_enabled = bool(mpx_state.get("audio_lpf", True))
        self.hpf_hz = float(mpx_state.get("audio_hpf_hz", 30.0))
        self.hpf_enabled = bool(mpx_state.get("audio_hpf", False))
        self.hpf_b, self.hpf_a = dsp_signal.butter(2, self.hpf_hz, btype="high", fs=self.sample_rate)
        self.hpf_zi_l = dsp_signal.lfilter_zi(self.hpf_b, self.hpf_a) * 0
        self.hpf_zi_r = dsp_signal.lfilter_zi(self.hpf_b, self.hpf_a) * 0
        bpf_low = 23000
        bpf_high = min(53000, (self.sample_rate / 2) - 1000)
        if bpf_high <= bpf_low:
            bpf_high = bpf_low + 1000
        self.bpf_b, self.bpf_a = dsp_signal.butter(4, [bpf_low, bpf_high], btype="bandpass", fs=self.sample_rate)
        self.bpf_zi = dsp_signal.lfilter_zi(self.bpf_b, self.bpf_a) * 0
        self.preemphasis_us = int(mpx_state.get("preemphasis_us", 50))
        self.pre_b, self.pre_a = self._preemphasis_coeffs(self.preemphasis_us)
        self.pre_zi_sum = dsp_signal.lfilter_zi(self.pre_b, self.pre_a) * 0
        self.pre_zi_diff = dsp_signal.lfilter_zi(self.pre_b, self.pre_a) * 0
        self.rds = RDSSubcarrier(self.sample_rate)
        self.logged_input_fallback = False

    def _smooth_gain(self, current, target, max_step, smoothing):
        delta = target - current
        if delta > max_step:
            delta = max_step
        elif delta < -max_step:
            delta = -max_step
        return current + delta * smoothing

    def _preemphasis_coeffs(self, tau_us):
        if not tau_us:
            return np.array([1.0]), np.array([1.0])
        tau = float(tau_us) * 1e-6
        b, a = dsp_signal.bilinear([tau, 1.0], [0.0, 1.0], fs=self.sample_rate)
        return b, a

    def _apply_lpf(self, left, right):
        left, self.lpf_zi_l = dsp_signal.lfilter(self.lpf_b, self.lpf_a, left, zi=self.lpf_zi_l)
        right, self.lpf_zi_r = dsp_signal.lfilter(self.lpf_b, self.lpf_a, right, zi=self.lpf_zi_r)
        return left, right

    def _refresh_lpf(self):
        enabled = bool(mpx_state.get("audio_lpf", True))
        if enabled != self.lpf_enabled:
            self.lpf_enabled = enabled
            self.lpf_zi_l = dsp_signal.lfilter_zi(self.lpf_b, self.lpf_a) * 0
            self.lpf_zi_r = dsp_signal.lfilter_zi(self.lpf_b, self.lpf_a) * 0

    def _apply_hpf(self, left, right):
        left, self.hpf_zi_l = dsp_signal.lfilter(self.hpf_b, self.hpf_a, left, zi=self.hpf_zi_l)
        right, self.hpf_zi_r = dsp_signal.lfilter(self.hpf_b, self.hpf_a, right, zi=self.hpf_zi_r)
        return left, right

    def _refresh_hpf(self):
        enabled = bool(mpx_state.get("audio_hpf", False))
        hpf_hz = float(mpx_state.get("audio_hpf_hz", 30.0))
        if enabled != self.hpf_enabled or abs(hpf_hz - self.hpf_hz) > 0.1:
            self.hpf_enabled = enabled
            self.hpf_hz = hpf_hz
            self.hpf_b, self.hpf_a = dsp_signal.butter(2, self.hpf_hz, btype="high", fs=self.sample_rate)
            self.hpf_zi_l = dsp_signal.lfilter_zi(self.hpf_b, self.hpf_a) * 0
            self.hpf_zi_r = dsp_signal.lfilter_zi(self.hpf_b, self.hpf_a) * 0

    def _refresh_preemphasis(self):
        try:
            current = int(mpx_state.get("preemphasis_us", 0))
        except (TypeError, ValueError):
            current = 0
        if current != self.preemphasis_us:
            self.preemphasis_us = current
            self.pre_b, self.pre_a = self._preemphasis_coeffs(self.preemphasis_us)
            self.pre_zi_sum = dsp_signal.lfilter_zi(self.pre_b, self.pre_a) * 0
            self.pre_zi_diff = dsp_signal.lfilter_zi(self.pre_b, self.pre_a) * 0

    def _apply_preemphasis(self, baseband, diff):
        baseband, self.pre_zi_sum = dsp_signal.lfilter(self.pre_b, self.pre_a, baseband, zi=self.pre_zi_sum)
        diff, self.pre_zi_diff = dsp_signal.lfilter(self.pre_b, self.pre_a, diff, zi=self.pre_zi_diff)
        return baseband, diff

    def _refresh_limiter(self):
        self.limiter_threshold_lin = 10 ** (float(mpx_state.get("limiter_threshold_dbfs", -1.0)) / 20.0)
        self.lookahead_ms = float(mpx_state.get("limiter_lookahead_ms", 3.0))
        self.limiter_release_ms = float(mpx_state.get("limiter_release_ms", 400.0))

    def _apply_rms_normalize(self, mpx, frames):
        target_db = float(mpx_state.get("rms_target_dbfs", -14.0))
        target = 10 ** (target_db / 20.0)
        window_ms = float(mpx_state.get("rms_window_ms", 300.0))
        window_samples = max(1, int(window_ms / 1000.0 * self.sample_rate))
        alpha = np.exp(-frames / window_samples)
        rms = float(np.sqrt(np.mean(mpx ** 2))) if mpx.size else 0.0
        self.rms_env = alpha * self.rms_env + (1 - alpha) * rms
        if self.rms_env > 1e-6:
            desired = min(target / self.rms_env, 8.0)
        else:
            desired = 1.0
        self.rms_gain = self._smooth_gain(self.rms_gain, desired, 0.02, 0.2)
        return mpx * self.rms_gain

    def _apply_lookahead_limiter(self, mpx, frames):
        self._refresh_limiter()
        lookahead_samples = max(0, int(self.lookahead_ms / 1000.0 * self.sample_rate))
        if lookahead_samples == 0:
            peak = float(np.max(np.abs(mpx))) if mpx.size else 0.0
            desired = min(1.0, self.limiter_threshold_lin / peak) if peak > 1e-9 else 1.0
            if desired < self.limiter_gain:
                self.limiter_gain = desired
            else:
                release_samples = max(1, int(self.limiter_release_ms / 1000.0 * self.sample_rate))
                coeff = np.exp(-frames / release_samples)
                self.limiter_gain = coeff * self.limiter_gain + (1 - coeff) * desired
            return mpx * self.limiter_gain
        if self.lookahead_buffer is None or self.lookahead_buffer.size != lookahead_samples:
            self.lookahead_buffer = np.zeros(lookahead_samples, dtype=np.float32)
        concat = np.concatenate([self.lookahead_buffer, mpx])
        out = concat[:frames]
        self.lookahead_buffer = concat[frames:]
        future_peak = float(np.max(np.abs(self.lookahead_buffer))) if self.lookahead_buffer.size else 0.0
        desired = min(1.0, self.limiter_threshold_lin / future_peak) if future_peak > 1e-9 else 1.0
        if desired < self.limiter_gain:
            self.limiter_gain = desired
        else:
            release_samples = max(1, int(self.limiter_release_ms / 1000.0 * self.sample_rate))
            coeff = np.exp(-frames / release_samples)
            self.limiter_gain = coeff * self.limiter_gain + (1 - coeff) * desired
        return out * self.limiter_gain

    def _process_frame(self, outdata, frames, indata):
        level = float(mpx_state.get("pilot_level", 0.2))
        sum_level = float(mpx_state.get("sum_level", 0.3))
        diff_level = float(mpx_state.get("diff_level", 0.3))
        tone_freq = float(mpx_state.get("test_tone_freq", 1000.0))
        t = (np.arange(frames) / self.sample_rate) + self.phase
        tone_t = (np.arange(frames) / self.sample_rate) + self.tone_phase
        pan_t = (np.arange(frames) / self.sample_rate) + self.pan_phase

        pilot = np.sin(2 * np.pi * PILOT_FREQ * t) * level
        input_rms = 0.0
        input_peak = 0.0
        input_pre_rms = 0.0
        input_pre_peak = 0.0
        indata_stereo = None
        if indata is not None and indata.shape[0] == frames:
            if indata.shape[1] >= 2:
                indata_stereo = indata[:, :2]
            elif indata.shape[1] == 1:
                indata_stereo = np.column_stack((indata[:, 0], indata[:, 0]))

        if mpx_state.get("source_mode") == "input" and mpx_state.get("device_in_idx", -1) >= 0:
            if indata_stereo is not None:
                if self.audio_in:
                    self.audio_in.stop()
                    self.audio_in = None
                stereo = np.array(indata_stereo, dtype=np.float32, copy=True)
                input_pre_rms = float(np.sqrt(np.mean(stereo ** 2))) if stereo.size else 0.0
                input_pre_peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                if mpx_state.get("normalize_input"):
                    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                    target = float(mpx_state.get("input_target", 0.6))
                    if peak > 1e-6:
                        desired = min(target / peak, 8.0)
                    else:
                        desired = 1.0
                    self.input_gain = self._smooth_gain(self.input_gain, desired, 0.02, 0.2)
                    stereo = stereo * self.input_gain
                left = stereo[:, 0]
                right = stereo[:, 1]
                self._refresh_hpf()
                if self.hpf_enabled:
                    left, right = self._apply_hpf(left, right)
                self._refresh_lpf()
                if self.lpf_enabled:
                    left, right = self._apply_lpf(left, right)
                processed = np.column_stack((left, right))
                input_rms = float(np.sqrt(np.mean(processed ** 2))) if processed.size else 0.0
                input_peak = float(np.max(np.abs(processed))) if processed.size else 0.0
                baseband = (left + right) * 0.5 * sum_level
                diff = (left - right) * 0.5 * diff_level
            else:
                if not self.audio_in or self.audio_in.device_idx != mpx_state.get("device_in_idx"):
                    if self.audio_in:
                        self.audio_in.stop()
                    self.audio_in = AudioInputReader(mpx_state["device_in_idx"], self.sample_rate)
                    self.audio_in.start()
                    if not self.logged_input_fallback:
                        logger.warning("FM-Meister: duplex input unavailable, using separate input stream")
                        self.logged_input_fallback = True
                if self.stream:
                    self.stream.stop()
                    self.stream = None
                prebuffer_frames = int(PREBUFFER_SECONDS * self.sample_rate)
                if self.audio_in.buffered_frames() < prebuffer_frames:
                    baseband = np.zeros(frames, dtype=np.float32)
                    diff = np.zeros(frames, dtype=np.float32)
                else:
                    stereo = self.audio_in.read_frames(frames)
                    input_pre_rms = float(np.sqrt(np.mean(stereo ** 2))) if stereo.size else 0.0
                    input_pre_peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                    if mpx_state.get("normalize_input"):
                        peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                        target = float(mpx_state.get("input_target", 0.6))
                        if peak > 1e-6:
                            desired = min(target / peak, 8.0)
                        else:
                            desired = 1.0
                        self.input_gain = self._smooth_gain(self.input_gain, desired, 0.02, 0.2)
                        stereo = stereo * self.input_gain
                    left = stereo[:, 0]
                    right = stereo[:, 1]
                    self._refresh_hpf()
                    if self.hpf_enabled:
                        left, right = self._apply_hpf(left, right)
                    self._refresh_lpf()
                    if self.lpf_enabled:
                        left, right = self._apply_lpf(left, right)
                    processed = np.column_stack((left, right))
                    input_rms = float(np.sqrt(np.mean(processed ** 2))) if processed.size else 0.0
                    input_peak = float(np.max(np.abs(processed))) if processed.size else 0.0
                    baseband = (left + right) * 0.5 * sum_level
                    diff = (left - right) * 0.5 * diff_level

        elif mpx_state.get("source_mode") == "stream" and mpx_state.get("stream_url"):
            if not self.stream:
                self.stream = StreamReader(mpx_state["stream_url"], self.sample_rate)
                self.stream.start()
            if self.audio_in:
                self.audio_in.stop()
                self.audio_in = None
            prebuffer_frames = int(PREBUFFER_SECONDS * self.sample_rate)
            if self.stream.buffered_frames() < prebuffer_frames:
                baseband = np.zeros(frames, dtype=np.float32)
                diff = np.zeros(frames, dtype=np.float32)
            else:
                stereo = self.stream.read_frames(frames)
                stereo = self.stream.apply_fade(stereo)
                input_pre_rms = float(np.sqrt(np.mean(stereo ** 2))) if stereo.size else 0.0
                input_pre_peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                if mpx_state.get("normalize_input"):
                    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                    target = float(mpx_state.get("input_target", 0.6))
                    if peak > 1e-6:
                        desired = min(target / peak, 8.0)
                    else:
                        desired = 1.0
                    self.input_gain = self._smooth_gain(self.input_gain, desired, 0.02, 0.2)
                    stereo = stereo * self.input_gain
                left = stereo[:, 0]
                right = stereo[:, 1]
                self._refresh_hpf()
                if self.hpf_enabled:
                    left, right = self._apply_hpf(left, right)
                self._refresh_lpf()
                if self.lpf_enabled:
                    left, right = self._apply_lpf(left, right)
                processed = np.column_stack((left, right))
                input_rms = float(np.sqrt(np.mean(processed ** 2))) if processed.size else 0.0
                input_peak = float(np.max(np.abs(processed))) if processed.size else 0.0
                baseband = (left + right) * 0.5 * sum_level
                diff = (left - right) * 0.5 * diff_level
        else:
            tone = np.sin(2 * np.pi * tone_freq * tone_t)
            mode = mpx_state.get("test_tone_mode", "mono")
            if mode == "left":
                left = tone * sum_level
                right = np.zeros(frames, dtype=np.float32)
            elif mode == "right":
                left = np.zeros(frames, dtype=np.float32)
                right = tone * sum_level
            elif mode == "stereo":
                left = tone * sum_level
                right = -tone * sum_level
            else:
                left = tone * sum_level
                right = tone * sum_level
            input_pre_rms = float(np.sqrt(np.mean(np.column_stack((left, right)) ** 2)))
            input_pre_peak = float(np.max(np.abs(np.column_stack((left, right))))) if frames else 0.0
            self._refresh_hpf()
            if self.hpf_enabled:
                left, right = self._apply_hpf(left, right)
            self._refresh_lpf()
            if self.lpf_enabled:
                left, right = self._apply_lpf(left, right)
            processed = np.column_stack((left, right))
            input_rms = float(np.sqrt(np.mean(processed ** 2))) if processed.size else 0.0
            input_peak = float(np.max(np.abs(processed))) if processed.size else 0.0
            baseband = (left + right) * 0.5
            diff = (left - right) * 0.5

        if mpx_state.get("mono_mode"):
            diff = np.zeros_like(diff)
        self._refresh_preemphasis()
        if self.preemphasis_us:
            baseband, diff = self._apply_preemphasis(baseband, diff)
        subcarrier = np.sin(2 * np.pi * (2 * PILOT_FREQ) * t)
        dsb_sc = diff * subcarrier
        dsb_sc, self.bpf_zi = dsp_signal.lfilter(self.bpf_b, self.bpf_a, dsb_sc, zi=self.bpf_zi)

        if mpx_state.get("rds_only"):
            mpx = np.zeros(frames, dtype=np.float32)
            pilot = np.zeros(frames, dtype=np.float32)
        else:
            mpx = baseband + pilot + dsb_sc

        mpx = mpx * (float(mpx_state.get("mpx_deviation_khz", 75.0)) / 75.0)

        if mpx_state.get("rms_normalize"):
            mpx = self._apply_rms_normalize(mpx, frames)
        if mpx_state.get("lookahead_limiter"):
            mpx = self._apply_lookahead_limiter(mpx, frames)
        elif mpx_state.get("limit_mpx"):
            threshold = float(mpx_state.get("limit_threshold", 0.98))
            if threshold > 0:
                mpx = threshold * np.tanh(mpx / threshold)

        if mpx_state.get("en_rds"):
            mpx = mpx + self.rds.synthesize(frames)

        mpx_rms = float(np.sqrt(np.mean(mpx ** 2))) if mpx.size else 0.0
        mpx_peak = float(np.max(np.abs(mpx))) if mpx.size else 0.0

        with meter_lock:
            meter_state["input_rms"] = meter_state["input_rms"] * 0.9 + input_rms * 0.1
            meter_state["mpx_rms"] = meter_state["mpx_rms"] * 0.9 + mpx_rms * 0.1
            meter_state["input_peak"] = max(meter_state["input_peak"] * 0.98, input_peak)
            meter_state["mpx_peak"] = max(meter_state["mpx_peak"] * 0.98, mpx_peak)
            meter_state["input_vu"] = meter_state["input_vu"] * 0.95 + input_rms * 0.05
            meter_state["mpx_vu"] = meter_state["mpx_vu"] * 0.95 + mpx_rms * 0.05
            meter_state["input_pre_rms"] = meter_state["input_pre_rms"] * 0.9 + input_pre_rms * 0.1
            meter_state["input_pre_peak"] = max(meter_state["input_pre_peak"] * 0.98, input_pre_peak)
            meter_state["input_pre_vu"] = meter_state["input_pre_vu"] * 0.95 + input_pre_rms * 0.05

        self.phase = (self.phase + (frames / self.sample_rate)) % 1.0
        self.tone_phase = (self.tone_phase + (frames / self.sample_rate)) % 1.0
        self.pan_phase = (self.pan_phase + (frames / self.sample_rate)) % 1.0
        outdata[:] = np.column_stack((mpx, mpx))

    def callback_output(self, outdata, frames, time_info, status):
        self._process_frame(outdata, frames, None)

    def callback_duplex(self, indata, outdata, frames, time_info, status):
        self._process_frame(outdata, frames, indata)


def text_updater_loop():
    while True:
        if rds_state["running"]:
            for k in ["ps_dynamic", "ps_long_32", "rt_text", "rt_a", "rt_b", "ptyn"]:
                if k in rds_state and "\\" in rds_state[k]:
                    result = parse_text_source(rds_state[k])
                    if result is not None:
                        resolved_cache[k] = result
        time.sleep(4.0)


def monitor_pusher_loop():
    while True:
        monitor_data["heartbeat"] = int(time.time() * 1000)
        if rds_state["running"]:
            monitor_data["af"] = rds_state["af_list"]
            monitor_data["pty_idx"] = rds_state["pty"]
            monitor_data["pi"] = rds_state["pi"]
            monitor_data["pilot_generated"] = True
        else:
            monitor_data.update({
                "ps": "OFF AIR",
                "rt": "Encoder Stopped",
                "lps": "",
                "ptyn": "",
                "af": "",
                "pty_idx": 0,
                "rt_plus_info": "",
                "pi": "----",
                "pilot_generated": False,
            })
        with meter_lock:
            payload = {
                "running": mpx_state["running"],
                **monitor_data,
                "input_rms": meter_state["input_rms"],
                "mpx_rms": meter_state["mpx_rms"],
                "input_peak": meter_state["input_peak"],
                "mpx_peak": meter_state["mpx_peak"],
                "input_vu": meter_state["input_vu"],
                "mpx_vu": meter_state["mpx_vu"],
                "input_pre_rms": meter_state["input_pre_rms"],
                "input_pre_peak": meter_state["input_pre_peak"],
                "input_pre_vu": meter_state["input_pre_vu"],
            }
        socketio.emit("monitor", payload)
        time.sleep(0.2)


threading.Thread(target=text_updater_loop, daemon=True).start()
threading.Thread(target=monitor_pusher_loop, daemon=True).start()


def run_audio():
    sample_rate = select_sample_rate(mpx_state["device_out_idx"], mpx_state.get("device_in_idx", -1))
    if sample_rate != DEFAULT_SAMPLE_RATE:
        logger.warning("FM-Meister: falling back to %s Hz", sample_rate)
        if sample_rate < 106000:
            logger.warning("FM-Meister: stereo subcarrier band will be truncated at this sample rate")
    engine = FMEngine(sample_rate)
    try:
        sd_out = mpx_state["device_out_idx"]
        sd_in = mpx_state.get("device_in_idx", -1)
        logger.info("FM-Meister: starting audio (out=%s, in=%s, rate=%s)", sd_out, sd_in, sample_rate)
        if mpx_state.get("source_mode") == "input" and sd_in >= 0:
            with sd.Stream(
                device=(sd_in, sd_out),
                samplerate=sample_rate,
                blocksize=BLOCKSIZE,
                channels=2,
                latency="high",
                callback=engine.callback_duplex,
            ):
                while mpx_state["running"]:
                    sd.sleep(100)
        else:
            with sd.OutputStream(
                device=sd_out,
                samplerate=sample_rate,
                blocksize=BLOCKSIZE,
                channels=2,
                latency="high",
                callback=engine.callback_output,
            ):
                while mpx_state["running"]:
                    sd.sleep(100)
    except Exception as exc:
        logger.error("Audio Error: %s", exc)
        mpx_state["running"] = False
        rds_state["running"] = False
    finally:
        logger.info("FM-Meister: audio stopped")
        if engine.stream:
            engine.stream.stop()
        if engine.audio_in:
            engine.audio_in.stop()


def auto_start_if_enabled():
    if rds_state.get("auto_start") and not mpx_state.get("running"):
        mpx_state["running"] = True
        rds_state["running"] = True
        threading.Thread(target=run_audio, daemon=True).start()


# --- UI routes ---

@app.route("/")
def index():
    if not session.get("auth"):
        return redirect(url_for("login"))
    outputs = get_valid_devices()
    inputs = get_valid_input_devices()
    rds_state["device_out_idx"] = mpx_state["device_out_idx"]
    rds_state["device_in_idx"] = mpx_state["device_in_idx"]
    return render_template_string(
        MPX_HTML,
        inputs=inputs,
        outputs=outputs,
        state=mpx_state,
        rds_state=rds_state,
        pty_list=PTY_LIST,
        auth_config=auth_config,
    )


@app.route("/rds")
def rds_ui():
    if not session.get("auth"):
        return redirect(url_for("login"))
    inputs = get_valid_input_devices()
    outputs = get_valid_devices()
    rds_state["device_out_idx"] = mpx_state["device_out_idx"]
    rds_state["device_in_idx"] = mpx_state["device_in_idx"]
    return render_template_string(RDS_HTML, inputs=inputs, outputs=outputs, state=rds_state, pty_list=PTY_LIST, auth_config=auth_config)


@app.route("/mpx")
def mpx_ui():
    return redirect(url_for("index"))


@app.route("/login", methods=["GET", "POST"])
def login():
    msg = ""
    if request.method == "POST":
        u = request.form.get("user", "")
        p = request.form.get("pass", "")
        if u == auth_config.get("user") and p == auth_config.get("pass"):
            session["auth"] = True
            return redirect(url_for("index"))
        msg = "Invalid credentials"
    return render_template_string(LOGIN_HTML, msg=msg, user=auth_config.get("user", ""))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@socketio.on("update")
def handle_update(data):
    if not session.get("auth"):
        return
    changed = False
    for key, val in data.items():
        if key in rds_state:
            try:
                if isinstance(rds_state[key], bool):
                    rds_state[key] = bool(val)
                elif isinstance(rds_state[key], float):
                    rds_state[key] = float(val)
                elif isinstance(rds_state[key], int) and not isinstance(rds_state[key], bool):
                    rds_state[key] = int(val)
                else:
                    rds_state[key] = val
                changed = True
            except Exception:
                pass
        if key in mpx_state:
            try:
                if isinstance(mpx_state[key], bool):
                    mpx_state[key] = bool(val)
                elif isinstance(mpx_state[key], float):
                    mpx_state[key] = float(val)
                elif isinstance(mpx_state[key], int) and not isinstance(mpx_state[key], bool):
                    mpx_state[key] = int(val)
                else:
                    mpx_state[key] = val
                changed = True
            except Exception:
                pass
    if "device_out_idx" in data:
        rds_state["device_out_idx"] = mpx_state["device_out_idx"]
    if "device_in_idx" in data:
        rds_state["device_in_idx"] = mpx_state["device_in_idx"]
    rds_state["auto_start"] = True
    if changed:
        save_config()


@socketio.on("control")
def handle_control(data):
    if not session.get("auth"):
        return
    if data.get("action") == "start":
        mpx_state["device_out_idx"] = int(data.get("dev_out", mpx_state["device_out_idx"]))
        if "dev_in" in data:
            mpx_state["device_in_idx"] = int(data.get("dev_in", mpx_state["device_in_idx"]))
        mpx_state["running"] = True
        rds_state["running"] = True
        save_config()
        logger.info("FM-Meister: ON AIR requested")
        threading.Thread(target=run_audio, daemon=True).start()
    else:
        mpx_state["running"] = False
        rds_state["running"] = False
        save_config()
        logger.info("FM-Meister: OFF AIR requested")


LOGIN_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>FM-Meister - Login</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body { background: #0f0f10; color: #e5e7eb; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        .glass { background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); box-shadow: 0 10px 40px rgba(0,0,0,0.35); }
    </style>
</head>
<body class="min-h-screen flex items-center justify-center px-4">
    <div class="glass rounded-md p-8 w-full max-w-sm">
        <div class="text-center mb-6">
            <div class="text-2xl font-bold text-white">FM-<span class="text-pink-400">Meister</span></div>
            <div class="text-xs text-gray-400">Composite MPX + RDS</div>
        </div>
        {% if msg %}
        <div class="mb-4 text-sm text-red-300 bg-red-900/40 border border-red-700 rounded px-3 py-2">{{ msg }}</div>
        {% endif %}
        <form method="POST" class="space-y-4">
            <div>
                <label class="block text-xs text-gray-400 mb-1">Username</label>
                <input name="user" value="{{ user }}" class="w-full bg-black/60 border border-gray-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-pink-500" autofocus>
            </div>
            <div>
                <label class="block text-xs text-gray-400 mb-1">Password</label>
                <input type="password" name="pass" class="w-full bg-black/60 border border-gray-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-pink-500">
            </div>
            <button type="submit" class="w-full bg-pink-600 hover:bg-pink-500 text-white font-semibold rounded py-2 transition">Sign In</button>
        </form>
    </div>
</body>
</html>
"""

# MPX HTML: reuse StereoFool layout with RDS controls
MPX_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>FM-Meister</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body { background: #1a1a1a; color: #e0e0e0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; font-size: 12px; overflow: hidden; }
        .app-container { display: flex; height: 100vh; flex-direction: column; }
        .header { background: #2d1b4e; border-bottom: 2px solid #d946ef; padding: 10px 15px; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3); }
        .logo { font-size: 18px; font-weight: bold; color: #fff; letter-spacing: 1px; }
        .logo span { color: #d946ef; font-style: italic; }
        .workspace { display: flex; flex: 1; overflow: hidden; }
        .top-nav { display: flex; gap: 8px; }
        .top-btn { padding: 6px 12px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; border: 1px solid transparent; color: #cbd5f5; background: transparent; cursor: pointer; border-radius: 999px; transition: 0.2s; }
        .top-btn:hover { border-color: #d946ef; color: #fff; }
        .top-btn.active { background: #d946ef; color: #0f0f10; border-color: #d946ef; box-shadow: 0 0 12px rgba(217, 70, 239, 0.35); }
        .section-page { display: none; flex: 1; overflow: hidden; }
        .section-page.active { display: flex; }
        .section-page.full { flex-direction: column; }
        .sidebar { width: 180px; background: #222; border-right: 1px solid #333; display: flex; flex-direction: column; }
        .tab-btn { padding: 12px 15px; cursor: pointer; color: #aaa; border-left: 3px solid transparent; transition: all 0.2s; text-align: left; font-weight: 600; font-size: 11px; text-transform: uppercase; }
        .tab-btn:hover { background: #2a2a2a; color: #fff; }
        .tab-btn.active { background: #2d1b4e; color: #d946ef; border-left-color: #d946ef; }
        .content { flex: 1; padding: 20px; overflow-y: auto; background: #1a1a1a; display: none; }
        .content.active { display: block; animation: fadeIn 0.3s; }
        @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
        .section { background: #252525; border: 1px solid #333; border-radius: 4px; margin-bottom: 15px; overflow: hidden; }
        .section-header { background: #333; color: #d946ef; padding: 6px 10px; font-weight: bold; font-size: 11px; text-transform: uppercase; border-bottom: 1px solid #444; display: flex; align-items: center; gap: 5px; }
        .section-body { padding: 10px; display: grid; gap: 10px; }
        select, input[type="text"], input[type="number"] { background: #111; border: 1px solid #444; color: #f0f0f0; padding: 4px 8px; font-size: 12px; width: 100%; border-radius: 2px; }
        label { color: #999; font-size: 10px; text-transform: uppercase; display: block; margin-bottom: 2px; font-weight: 600; }
        .toggle-checkbox { appearance: none; width: 30px; height: 16px; background: #444; border-radius: 10px; position: relative; cursor: pointer; outline: none; }
        .toggle-checkbox:checked { background: #d946ef; }
        .toggle-checkbox::after { content: ''; position: absolute; top: 2px; left: 2px; width: 12px; height: 12px; background: #fff; border-radius: 50%; transition: 0.2s; }
        .toggle-checkbox:checked::after { left: 16px; }
        .pwr-btn { background: #1f2937; border: 1px solid #374151; color: #9ca3af; padding: 5px 15px; border-radius: 4px; font-weight: bold; cursor: pointer; transition: 0.3s; }
        .pwr-btn.on { background: #d946ef; color: white; border-color: #c026d3; box-shadow: 0 0 10px rgba(217, 70, 239, 0.4); }
        .slider-container { display: flex; align-items: center; gap: 10px; }
        .slider-val { width: 30px; text-align: right; }
        input[type=range] { flex: 1; accent-color: #d946ef; }
        .meter { background: #111; border: 1px solid #333; height: 10px; border-radius: 2px; overflow: hidden; flex: 1; }
        .meter-fill { height: 100%; background: linear-gradient(90deg, #22c55e, #eab308, #ef4444); width: 0%; transition: width 0.1s; }
        .meter-row { display: flex; align-items: center; gap: 8px; }
        .meter-db { width: 52px; text-align: right; font-size: 10px; color: #9ca3af; }
        .meter-peak { width: 52px; text-align: right; font-size: 10px; color: #f97316; }
        .live-display { background: #000; border: 1px solid #333; color: #0f0; font-family: 'Courier New', monospace; padding: 8px; font-size: 14px; font-weight: bold; border-radius: 2px; letter-spacing: 1px; min-height: 20px; }
        .live-display.lg { font-size: 24px; color: #d946ef; text-align: center; letter-spacing: 4px; background: #110011; border-color: #550055; text-transform: uppercase; }
        .live-display.sub { color: #00ffcc; font-size: 12px; }
    </style>
</head>
<body>
    <div class="app-container">
        <div class="header">
            <div class="logo">FM-<span>Meister</span></div>
            <div class="top-nav">
                <button class="top-btn active" onclick="setSection('section-stereo', event)">Stereo</button>
                <button class="top-btn" onclick="setSection('section-rds', event)">RDS</button>
                <button class="top-btn" onclick="setSection('section-devices', event)">Devices</button>
            </div>
            <div class="flex items-center gap-4">
                <div class="text-[10px] text-gray-400 flex items-center gap-2">
                    <span id="heartbeat" class="text-xs">♥</span> Ready
                </div>
                <button id="pwrBtn" onclick="togglePower()" class="pwr-btn">OFF AIR</button>
                <a href="/logout" class="text-[11px] text-gray-300 hover:text-white underline">Logout</a>
            </div>
        </div>
        <div class="workspace">
            <div id="section-stereo" class="section-page active">
                <div class="sidebar">
                    <div class="tab-btn active" onclick="setStereoTab('stereo_audio', event)">Audio</div>
                    <div class="tab-btn" onclick="setStereoTab('stereo_processing', event)">Processing</div>
                    <div class="tab-btn" onclick="setStereoTab('stereo_monitoring', event)">Monitoring</div>
                </div>
                <div id="stereo_audio" class="content active">
                    <div class="section">
                        <div class="section-header">Output</div>
                        <div class="section-body">
                            <div class="flex items-center gap-2">
                                <label>Stereo Coder</label>
                                <input type="checkbox" class="toggle-checkbox" id="mpx_stereo_coder" {% if not state.rds_only %}checked{% endif %} onchange="updateStereoCoder(this.checked)">
                            </div>
                            <div>
                                <label>Pilot Level</label>
                                <div class="slider-container">
                                    <input type="range" min="0" max="1" step="0.01" id="mpx_pilot_level" value="{{state.pilot_level}}" oninput="updateLevel(this.value)">
                                    <div class="slider-val" id="mpx_pilot_val">{{state.pilot_level}}</div>
                                </div>
                            </div>
                            <div>
                                <label>Composite Deviation (kHz)</label>
                                <div class="slider-container">
                                    <input type="range" min="10" max="75" step="1" id="mpx_deviation_khz" value="{{state.mpx_deviation_khz}}" oninput="updateMpxDeviation(this.value)">
                                    <div class="slider-val" id="mpx_dev_val">{{state.mpx_deviation_khz}}</div>
                                </div>
                            </div>
                        </div>
                    </div>
                    <div class="section">
                        <div class="section-header">Source</div>
                        <div class="section-body">
                            <div>
                                <label>Source Mode</label>
                                <select id="mpx_source_mode" onchange="updateSourceMode(this.value)">
                                    <option value="tone" {% if state.source_mode == 'tone' %}selected{% endif %}>Test Tone</option>
                                    <option value="input" {% if state.source_mode == 'input' %}selected{% endif %}>Audio Input</option>
                                    <option value="stream" {% if state.source_mode == 'stream' %}selected{% endif %}>Network Stream</option>
                                </select>
                            </div>
                            <div id="mpx_stream_fields">
                                <label>Stream URL</label>
                                <input class="w-full" type="text" id="mpx_stream_url" value="{{state.stream_url}}" onchange="updateStreamUrl(this.value)">
                            </div>
                            <div id="mpx_tone_fields">
                                <label>Test Tone Mode</label>
                                <select id="mpx_test_tone_mode" onchange="updateTestToneMode(this.value)">
                                    <option value="mono" {% if state.test_tone_mode == 'mono' %}selected{% endif %}>Tone</option>
                                    <option value="left" {% if state.test_tone_mode == 'left' %}selected{% endif %}>Tone Left</option>
                                    <option value="right" {% if state.test_tone_mode == 'right' %}selected{% endif %}>Tone Right</option>
                                    <option value="stereo" {% if state.test_tone_mode == 'stereo' %}selected{% endif %}>Tone Stereo</option>
                                </select>
                            </div>
                            <div id="mpx_tone_freq_field">
                                <label>Test Tone Frequency (Hz)</label>
                                <input class="w-full" type="number" min="100" max="15000" step="10" id="mpx_test_tone_freq" value="{{state.test_tone_freq}}" onchange="updateToneFreq(this.value)">
                            </div>
                        </div>
                    </div>
                </div>
                <div id="stereo_processing" class="content">
                    <div class="section">
                        <div class="section-header">Processing</div>
                        <div class="section-body">
                        <div class="flex items-center gap-2">
                            <label>Audio LPF 15 kHz</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_audio_lpf" {% if state.audio_lpf %}checked{% endif %} onchange="updateAudioLpf(this.checked)">
                        </div>
                        <div class="flex items-center gap-2">
                            <label>Audio HPF</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_audio_hpf" {% if state.audio_hpf %}checked{% endif %} onchange="updateAudioHpf(this.checked)">
                        </div>
                        <div>
                            <label>HPF Cutoff (Hz) • Stereo audio band 30 Hz–15 kHz</label>
                            <input class="w-full" type="number" min="10" max="200" step="1" id="mpx_audio_hpf_hz" value="{{state.audio_hpf_hz}}" onchange="updateAudioHpfHz(this.value)">
                        </div>
                        <div>
                            <label>Pre-emphasis</label>
                            <select id="mpx_preemphasis_us" onchange="updatePreemphasis(this.value)">
                                <option value="0" {% if state.preemphasis_us == 0 %}selected{% endif %}>Off</option>
                                <option value="50" {% if state.preemphasis_us == 50 %}selected{% endif %}>50 us</option>
                                <option value="75" {% if state.preemphasis_us == 75 %}selected{% endif %}>75 us</option>
                            </select>
                        </div>
                        <div class="flex items-center gap-2">
                            <label>Normalize Input</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_normalize_input" {% if state.normalize_input %}checked{% endif %} onchange="updateNormalizeInput(this.checked)">
                        </div>
                        <div>
                            <label>Input Target</label>
                            <div class="slider-container">
                                <input type="range" min="0.1" max="2.0" step="0.01" id="mpx_input_target" value="{{state.input_target}}" oninput="updateInputTarget(this.value)">
                                <div class="slider-val" id="mpx_input_val">{{state.input_target}}</div>
                            </div>
                        </div>
                        <div class="flex items-center gap-2">
                            <label>RMS Normalize</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_rms_normalize" {% if state.rms_normalize %}checked{% endif %} onchange="updateRmsNormalize(this.checked)">
                        </div>
                        <div>
                            <label>RMS Target (dBFS)</label>
                            <input class="w-full" type="number" min="-30" max="-3" step="0.5" id="mpx_rms_target_dbfs" value="{{state.rms_target_dbfs}}" onchange="updateRmsTarget(this.value)">
                        </div>
                        <div>
                            <label>RMS Window (ms)</label>
                            <input class="w-full" type="number" min="50" max="2000" step="10" id="mpx_rms_window_ms" value="{{state.rms_window_ms}}" onchange="updateRmsWindow(this.value)">
                        </div>
                        <div class="flex items-center gap-2">
                            <label>Lookahead Limiter</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_lookahead_limiter" {% if state.lookahead_limiter %}checked{% endif %} onchange="updateLookaheadLimiter(this.checked)">
                        </div>
                        <div>
                            <label>Limiter Threshold (dBFS)</label>
                            <input class="w-full" type="number" min="-20" max="0" step="0.5" id="mpx_limiter_threshold_dbfs" value="{{state.limiter_threshold_dbfs}}" onchange="updateLimiterThreshold(this.value)">
                        </div>
                        <div>
                            <label>Limiter Lookahead (ms)</label>
                            <input class="w-full" type="number" min="0" max="20" step="1" id="mpx_limiter_lookahead_ms" value="{{state.limiter_lookahead_ms}}" onchange="updateLimiterLookahead(this.value)">
                        </div>
                        <div>
                            <label>Limiter Release (ms)</label>
                            <input class="w-full" type="number" min="20" max="2000" step="10" id="mpx_limiter_release_ms" value="{{state.limiter_release_ms}}" onchange="updateLimiterRelease(this.value)">
                        </div>
                        <div class="flex items-center gap-2">
                            <label>Limit MPX</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_limit_mpx" {% if state.limit_mpx %}checked{% endif %} onchange="updateLimitMpx(this.checked)">
                        </div>
                        <div>
                            <label>Limit Threshold</label>
                            <div class="slider-container">
                                <input type="range" min="0.5" max="1.0" step="0.01" id="mpx_limit_threshold" value="{{state.limit_threshold}}" oninput="updateLimitThreshold(this.value)">
                                <div class="slider-val" id="mpx_limit_val">{{state.limit_threshold}}</div>
                            </div>
                        </div>
                        <div class="flex items-center gap-2">
                            <label>RDS Enabled</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_en_rds" {% if state.en_rds %}checked{% endif %} onchange="updateEnRds(this.checked)">
                        </div>
                        <div class="flex items-center gap-2">
                            <label>RDS Only</label>
                            <input type="checkbox" class="toggle-checkbox" id="mpx_rds_only" {% if state.rds_only %}checked{% endif %} onchange="updateRdsOnly(this.checked)">
                        </div>
                        </div>
                    </div>
                </div>
                <div id="stereo_monitoring" class="content">
                    <div class="section">
                        <div class="section-header">Monitoring</div>
                        <div class="section-body">
                            <div>
                                <label>Input Level (Pre)</label>
                                <div class="meter-row">
                                    <div class="meter"><div class="meter-fill" id="mpx_input_pre_meter"></div></div>
                                    <div class="meter-db" id="mpx_input_pre_db">-inf dBFS</div>
                                    <div class="meter-peak" id="mpx_input_pre_peak">-inf pk</div>
                                    <div class="meter-peak" id="mpx_input_pre_vu">-inf VU</div>
                                </div>
                            </div>
                            <div>
                                <label>Input Level (Post)</label>
                                <div class="meter-row">
                                    <div class="meter"><div class="meter-fill" id="mpx_input_meter"></div></div>
                                    <div class="meter-db" id="mpx_input_db">-inf dBFS</div>
                                    <div class="meter-peak" id="mpx_input_peak">-inf pk</div>
                                    <div class="meter-peak" id="mpx_input_vu">-inf VU</div>
                                </div>
                            </div>
                            <div>
                                <label>MPX Level</label>
                                <div class="meter-row">
                                    <div class="meter"><div class="meter-fill" id="mpx_mpx_meter"></div></div>
                                    <div class="meter-db" id="mpx_mpx_db">-inf dBFS</div>
                                    <div class="meter-peak" id="mpx_mpx_peak">-inf pk</div>
                                    <div class="meter-peak" id="mpx_mpx_vu">-inf VU</div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            <div id="section-rds" class="section-page">
                <div class="sidebar">
                    <div class="tab-btn active" onclick="setRdsTab('dashboard', event)">Dashboard</div>
                    <div class="tab-btn" onclick="setRdsTab('basic', event)">Basic RDS</div>
                    <div class="tab-btn" onclick="setRdsTab('expert', event)">Expert</div>
                    <div class="tab-btn" onclick="setRdsTab('audio', event)">Audio & MPX</div>
                    <div class="tab-btn" onclick="setRdsTab('settings', event)">Settings</div>
                </div>

                <div id="dashboard" class="content active">
                    <div class="grid grid-cols-2 gap-4">
                        <div class="section col-span-2">
                            <div class="section-header">Live Output Monitor (WebSocket)</div>
                            <div class="section-body">
                                 <div>
                                     <label>Program Service (PS)</label>
                                     <div class="live-display lg" id="live_ps">OFF AIR</div>
                                 </div>
                                 
                                 <div class="grid grid-cols-4 gap-2">
                                     <div class="col-span-3">
                                         <label>RadioText (RT)</label>
                                         <div class="live-display sub" id="live_rt"></div>
                                     </div>
                                     <div>
                                         <label>PTY</label>
                                         <div class="live-display sub text-center" id="live_pty"></div>
                                     </div>
                                 </div>
                                 
                                 <div>
                                     <label class="flex justify-between"><span>RT+ Status</span> <span class="text-xs text-gray-400">AID: 4BD7 (Group 11A)</span></label>
                                     <div class="live-display sub text-orange-300" id="live_rt_plus"></div>
                                 </div>

                                 <div class="grid grid-cols-3 gap-2">
                                     <div>
                                         <label>Live PI</label>
                                         <div class="live-display sub text-center text-yellow-300" id="live_pi"></div>
                                     </div>
                                     <div>
                                         <label>Long PS (Group 15)</label>
                                         <div class="live-display sub" id="live_lps"></div>
                                     </div>
                                     <div>
                                         <label>PTY Name</label>
                                         <div class="live-display sub" id="live_ptyn"></div>
                                     </div>
                                 </div>
                            </div>
                        </div>
                    </div>
                </div>

                <div id="basic" class="content">
                    <div class="section">
                        <div class="section-header">Dynamic PS (8-Char)</div>
                        <div class="section-body">
                             <div class="flex justify-between mb-1">
                                 <label>Text Source (Supports \R, \w, 3s:)</label>
                                 <div class="flex gap-2 items-center"><label>Centre</label><input type="checkbox" class="toggle-checkbox" id="ps_centered" {% if rds_state.ps_centered %}checked{% endif %} onchange="sync()"></div>
                             </div>
                             <input type="text" id="ps_dynamic" value="{{rds_state.ps_dynamic}}" onchange="sync()">
                        </div>
                    </div>
                    
                    <div class="section">
                        <div class="section-header">Station Identification</div>
                        <div class="section-body grid-cols-2">
                            <div><label>PI Code (Hex)</label><input type="text" id="pi" value="{{rds_state.pi}}" maxlength="4" class="font-mono text-center tracking-widest" onchange="sync()"></div>
                            <div><label>Program Type (PTY)</label><select id="pty" onchange="sync()">{% for p in pty_list %}<option value="{{loop.index0}}" {% if loop.index0 == rds_state.pty %}selected{% endif %}>{{p}}</option>{% endfor %}</select></div>
                        </div>
                    </div>
                
                    <div class="section">
                        <div class="section-header">RadioText (64-Char)</div>
                        <div class="section-body">
                            <div class="flex justify-between items-center mb-2">
                                 <label>Manually specify buffers</label>
                                 <input type="checkbox" class="toggle-checkbox" id="rt_manual_buffers" {% if rds_state.rt_manual_buffers %}checked{% endif %} onchange="sync(); setTimeout(updateRTVisibility, 100)">
                            </div>
                            
                            <div id="rt_single_mode" style="display: {% if rds_state.rt_manual_buffers %}none{% else %}block{% endif %}">
                                <div class="mb-1">
                                    <label>RadioText</label>
                                    <div class="text-[9px] text-gray-500 mb-1">Supports timing: 5s:Message1/10s:Message2. A/B flag toggles on message change.</div>
                                    <input type="text" id="rt_text" value="{{rds_state.rt_text}}" onchange="sync()">
                                </div>
                                <div class="mb-2">
                                    <label class="text-orange-400">RT+ Format</label>
                                    <input type="text" id="rt_plus_format_a" value="{{rds_state.rt_plus_format_a}}" placeholder="{artist} - {title}" onchange="sync()" class="border-orange-900 bg-[#221]">
                                </div>
                                <div class="flex justify-between items-center bg-[#111] p-2 rounded mb-2">
                                    <div>
                                        <label>Cycle same message on A/B</label>
                                        <div class="text-[9px] text-gray-500">Toggle A/B at interval (ignores message-based toggle)</div>
                                    </div>
                                    <input type="checkbox" class="toggle-checkbox" id="rt_cycle_ab" {% if rds_state.rt_cycle_ab %}checked{% endif %} onchange="sync(); updateCycleControls()">
                                </div>
                            </div>
                            
                            <div id="rt_dual_mode" style="display: {% if rds_state.rt_manual_buffers %}block{% else %}none{% endif %}">
                                <div class="flex gap-2 mb-1">
                                     <div class="flex-1"><label>Buffer A</label><input type="text" id="rt_a" value="{{rds_state.rt_a}}" onchange="sync()"></div>
                                     <div class="flex-1"><label>Buffer B</label><input type="text" id="rt_b" value="{{rds_state.rt_b}}" onchange="sync()"></div>
                                </div>
                                <div class="flex gap-2 mb-2">
                                     <div class="flex-1">
                                         <label class="text-orange-400">RT+ Format A</label>
                                         <input type="text" id="rt_plus_format_a" value="{{rds_state.rt_plus_format_a}}" placeholder="{artist} - {title}" onchange="sync()" class="border-orange-900 bg-[#221]">
                                     </div>
                                     <div class="flex-1">
                                         <label class="text-orange-400">RT+ Format B</label>
                                         <input type="text" id="rt_plus_format_b" value="{{rds_state.rt_plus_format_b}}" placeholder="{artist} - {title}" onchange="sync()" class="border-orange-900 bg-[#221]">
                                     </div>
                                </div>
                            </div>
                            
                            <div class="flex justify-between items-center bg-[#111] p-2 rounded">
                                 <div class="flex gap-4 items-end">
                                     <div>
                                         <label>Mode</label>
                                         <select id="rt_mode" onchange="sync()"><option value="2A">2A (64)</option><option value="2B">2B (32)</option></select>
                                     </div>
                                     <div id="time_seconds_wrap">
                                         <label>Time (seconds)</label>
                                         <input type="number" id="rt_cycle_time" value="{{rds_state.rt_cycle_time}}" class="w-16" min="1" onchange="sync()">
                                     </div>
                                     <div id="rt_cycles_wrap" style="display:none">
                                         <label>RT cycles</label>
                                         <input type="number" id="rt_ab_cycle_count" value="{{rds_state.rt_ab_cycle_count}}" class="w-16" min="1" onchange="sync()">
                                     </div>
                                 </div>
                                 <div class="flex gap-4">
                                     <div class="flex flex-col items-center"><label>RT+ Enable</label><input type="checkbox" class="toggle-checkbox" id="en_rt_plus" {% if rds_state.en_rt_plus %}checked{% endif %} onchange="sync()"></div>
                                     <div class="flex flex-col items-center"><label>Centre</label><input type="checkbox" class="toggle-checkbox" id="rt_centered" {% if rds_state.rt_centered %}checked{% endif %} onchange="if(this.checked) document.getElementById('rt_cr').checked = false; sync()"></div>
                                     <div class="flex flex-col items-center"><label>Append CR</label><input type="checkbox" class="toggle-checkbox" id="rt_cr" {% if rds_state.rt_cr %}checked{% endif %} onchange="sync()"></div>
                                 </div>
                            </div>
                        </div>
                    </div>
                    
                    <div class="section">
                        <div class="section-header">Flags & Switches</div>
                        <div class="section-body grid-cols-4">
                            <div class="flex flex-col items-center"><label>Traffic Prog</label><input type="checkbox" class="toggle-checkbox" id="tp" {% if rds_state.tp %}checked{% endif %} onchange="sync()"></div>
                            <div class="flex flex-col items-center"><label>Traffic Ann</label><input type="checkbox" class="toggle-checkbox" id="ta" {% if rds_state.ta %}checked{% endif %} onchange="sync()"></div>
                            <div class="flex flex-col items-center"><label>Music/Speech</label><input type="checkbox" class="toggle-checkbox" id="ms" {% if rds_state.ms %}checked{% endif %} onchange="sync()"></div>
                            <div class="flex flex-col items-center"><label>Stereo</label><input type="checkbox" class="toggle-checkbox" id="di_stereo" {% if rds_state.di_stereo %}checked{% endif %} onchange="sync()"></div>
                            <div class="flex flex-col items-center"><label>Artificial Head</label><input type="checkbox" class="toggle-checkbox" id="di_head" {% if rds_state.di_head %}checked{% endif %} onchange="sync()"></div>
                            <div class="flex flex-col items-center"><label>Compressed</label><input type="checkbox" class="toggle-checkbox" id="di_comp" {% if rds_state.di_comp %}checked{% endif %} onchange="sync()"></div>
                            <div class="flex flex-col items-center"><label>Dynamic PTY</label><input type="checkbox" class="toggle-checkbox" id="di_dyn" {% if rds_state.di_dyn %}checked{% endif %} onchange="sync()"></div>
                        </div>
                    </div>
                    
                    <div class="section">
                        <div class="section-header">Alternative Frequencies</div>
                        <div class="section-body">
                             <div class="flex justify-between"><label>Enable AF Method A</label><input type="checkbox" class="toggle-checkbox" id="en_af" {% if rds_state.en_af %}checked{% endif %} onchange="sync()"></div>
                             <textarea id="af_list" rows="2" placeholder="87.5, 98.1, 104.2" onchange="sync()">{{rds_state.af_list}}</textarea>
                        </div>
                    </div>
                </div>

                <div id="expert" class="content">
                     <div class="section">
                        <div class="section-header">Scheduler Sequence</div>
                        <div class="section-body">
                             <div class="flex justify-between mb-2">
                                 <label>Sequence String (e.g. 0A 0A 2A)</label>
                                 <div class="flex items-center gap-2">
                                     <span class="text-[9px] text-gray-400">Manual / Auto</span>
                                     <input type="checkbox" class="toggle-checkbox" id="scheduler_auto" {% if rds_state.scheduler_auto %}checked{% endif %} onchange="sync()">
                                 </div>
                             </div>
                             <input type="text" id="group_sequence" value="{{rds_state.group_sequence}}" onchange="sync()" class="font-mono">
                        </div>
                    </div>
                    
                    <div class="section">
                        <div class="section-header">Extended Country Code (ECC) & Language (LIC)</div>
                        <div class="section-body grid-cols-3">
                            <div><label>ECC</label><input type="text" id="ecc" value="{{rds_state.ecc}}" onchange="sync()"></div>
                            <div><label>LIC</label><input type="text" id="lic" value="{{rds_state.lic}}" onchange="sync()"></div>
                            <div><label>Clock Offset</label><input type="number" id="tz_offset" value="{{rds_state.tz_offset}}" onchange="sync()"></div>
                            <div><label>Enable CT</label><input type="checkbox" class="toggle-checkbox" id="en_ct" {% if rds_state.en_ct %}checked{% endif %} onchange="sync()"></div>
                            <div><label>Enable ID (1A)</label><input type="checkbox" class="toggle-checkbox" id="en_id" {% if rds_state.en_id %}checked{% endif %} onchange="sync()"></div>
                        </div>
                    </div>
                    
                    <div class="section">
                        <div class="section-header">Long PS (Group 15)</div>
                        <div class="section-body">
                             <div class="flex gap-2 items-center"><label>Centre Text</label><input type="checkbox" class="toggle-checkbox" id="lps_centered" {% if rds_state.lps_centered %}checked{% endif %} onchange="sync()"></div>
                             <div class="flex gap-2 items-center"><label>Append CR</label><input type="checkbox" class="toggle-checkbox" id="lps_cr" {% if rds_state.lps_cr %}checked{% endif %} onchange="sync()"></div>
                             <input type="checkbox" class="toggle-checkbox" id="en_lps" {% if rds_state.en_lps %}checked{% endif %} onchange="sync()">
                             <input type="text" id="ps_long_32" value="{{rds_state.ps_long_32}}" onchange="sync()">
                        </div>
                    </div>
                    
                    <div class="section">
                        <div class="section-header">PTY Name (Group 10A)</div>
                        <div class="section-body">
                             <div class="flex gap-2 items-center"><label>Centre Text</label><input type="checkbox" class="toggle-checkbox" id="ptyn_centered" {% if rds_state.ptyn_centered %}checked{% endif %} onchange="sync()"></div>
                             <input type="checkbox" class="toggle-checkbox" id="en_ptyn" {% if rds_state.en_ptyn %}checked{% endif %} onchange="sync()">
                             <input type="text" id="ptyn" value="{{rds_state.ptyn}}" onchange="sync()">
                        </div>
                    </div>
                    
                    <div class="section">
                        <div class="section-header">DAB Linkage (Group 12A)</div>
                        <div class="section-body">
                             <div class="flex justify-between items-center mb-2">
                                 <div>
                                     <label class="text-orange-400">DAB Linkage Enable</label>
                                     <div class="text-[9px] text-gray-500">Broadcast associated DAB ensemble frequency</div>
                                     <div class="text-[9px] text-amber-600 font-semibold">⚠️ EXPERIMENTAL: Not fully tested</div>
                                 </div>
                                 <input type="checkbox" class="toggle-checkbox" id="en_dab" {% if rds_state.en_dab %}checked{% endif %} onchange="sync()">
                             </div>
                             <div class="mb-3">
                                 <label>DAB Channel</label>
                                 <select id="dab_channel" onchange="sync()">
                                     <option value="5A" {% if rds_state.dab_channel == '5A' %}selected{% endif %}>5A (174.928 MHz)</option>
                                     <option value="5B" {% if rds_state.dab_channel == '5B' %}selected{% endif %}>5B (176.640 MHz)</option>
                                     <option value="5C" {% if rds_state.dab_channel == '5C' %}selected{% endif %}>5C (178.352 MHz)</option>
                                     <option value="5D" {% if rds_state.dab_channel == '5D' %}selected{% endif %}>5D (180.064 MHz)</option>
                                     <option value="6A" {% if rds_state.dab_channel == '6A' %}selected{% endif %}>6A (181.936 MHz)</option>
                                     <option value="6B" {% if rds_state.dab_channel == '6B' %}selected{% endif %}>6B (183.648 MHz)</option>
                                     <option value="6C" {% if rds_state.dab_channel == '6C' %}selected{% endif %}>6C (185.360 MHz)</option>
                                     <option value="6D" {% if rds_state.dab_channel == '6D' %}selected{% endif %}>6D (187.072 MHz)</option>
                                     <option value="7A" {% if rds_state.dab_channel == '7A' %}selected{% endif %}>7A (188.928 MHz)</option>
                                     <option value="7B" {% if rds_state.dab_channel == '7B' %}selected{% endif %}>7B (190.640 MHz)</option>
                                     <option value="7C" {% if rds_state.dab_channel == '7C' %}selected{% endif %}>7C (192.352 MHz)</option>
                                     <option value="7D" {% if rds_state.dab_channel == '7D' %}selected{% endif %}>7D (194.064 MHz)</option>
                                     <option value="8A" {% if rds_state.dab_channel == '8A' %}selected{% endif %}>8A (195.936 MHz)</option>
                                     <option value="8B" {% if rds_state.dab_channel == '8B' %}selected{% endif %}>8B (197.648 MHz)</option>
                                     <option value="8C" {% if rds_state.dab_channel == '8C' %}selected{% endif %}>8C (199.360 MHz)</option>
                                     <option value="8D" {% if rds_state.dab_channel == '8D' %}selected{% endif %}>8D (201.072 MHz)</option>
                                     <option value="9A" {% if rds_state.dab_channel == '9A' %}selected{% endif %}>9A (202.928 MHz)</option>
                                     <option value="9B" {% if rds_state.dab_channel == '9B' %}selected{% endif %}>9B (204.640 MHz)</option>
                                     <option value="9C" {% if rds_state.dab_channel == '9C' %}selected{% endif %}>9C (206.352 MHz)</option>
                                     <option value="9D" {% if rds_state.dab_channel == '9D' %}selected{% endif %}>9D (208.064 MHz)</option>
                                     <option value="10A" {% if rds_state.dab_channel == '10A' %}selected{% endif %}>10A (209.936 MHz)</option>
                                     <option value="10B" {% if rds_state.dab_channel == '10B' %}selected{% endif %}>10B (211.648 MHz)</option>
                                     <option value="10C" {% if rds_state.dab_channel == '10C' %}selected{% endif %}>10C (213.360 MHz)</option>
                                     <option value="10D" {% if rds_state.dab_channel == '10D' %}selected{% endif %}>10D (215.072 MHz)</option>
                                     <option value="10N" {% if rds_state.dab_channel == '10N' %}selected{% endif %}>10N (210.096 MHz)</option>
                                     <option value="11A" {% if rds_state.dab_channel == '11A' %}selected{% endif %}>11A (216.928 MHz)</option>
                                     <option value="11B" {% if rds_state.dab_channel == '11B' %}selected{% endif %}>11B (218.640 MHz)</option>
                                     <option value="11C" {% if rds_state.dab_channel == '11C' %}selected{% endif %}>11C (220.352 MHz)</option>
                                     <option value="11D" {% if rds_state.dab_channel == '11D' %}selected{% endif %}>11D (222.064 MHz)</option>
                                     <option value="11N" {% if rds_state.dab_channel == '11N' %}selected{% endif %}>11N (217.088 MHz)</option>
                                     <option value="12A" {% if rds_state.dab_channel == '12A' %}selected{% endif %}>12A (223.936 MHz)</option>
                                     <option value="12B" {% if rds_state.dab_channel == '12B' %}selected{% endif %}>12B (225.648 MHz)</option>
                                     <option value="12C" {% if rds_state.dab_channel == '12C' %}selected{% endif %}>12C (227.360 MHz)</option>
                                     <option value="12D" {% if rds_state.dab_channel == '12D' %}selected{% endif %}>12D (229.072 MHz)</option>
                                     <option value="12N" {% if rds_state.dab_channel == '12N' %}selected{% endif %}>12N (224.096 MHz)</option>
                                     <option value="13A" {% if rds_state.dab_channel == '13A' %}selected{% endif %}>13A (230.784 MHz)</option>
                                     <option value="13B" {% if rds_state.dab_channel == '13B' %}selected{% endif %}>13B (232.496 MHz)</option>
                                     <option value="13C" {% if rds_state.dab_channel == '13C' %}selected{% endif %}>13C (234.208 MHz)</option>
                                     <option value="13D" {% if rds_state.dab_channel == '13D' %}selected{% endif %}>13D (235.776 MHz)</option>
                                     <option value="13E" {% if rds_state.dab_channel == '13E' %}selected{% endif %}>13E (237.488 MHz)</option>
                                     <option value="13F" {% if rds_state.dab_channel == '13F' %}selected{% endif %}>13F (239.200 MHz)</option>
                                 </select>
                             </div>
                             
                             <div class="grid grid-cols-2 gap-3 mb-3">
                                 <div>
                                     <label>Ensemble ID (EId)</label>
                                     <div class="text-[9px] text-gray-500 mb-1">16-bit hex (e.g., CE15)</div>
                                     <input type="text" id="dab_eid" value="{{ rds_state.dab_eid }}" maxlength="4" pattern="[0-9A-Fa-f]{4}" class="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded" onchange="sync()">
                                 </div>
                                 <div>
                                     <label>DAB Mode</label>
                                     <div class="text-[9px] text-gray-500 mb-1">Transmission mode</div>
                                     <select id="dab_mode" onchange="sync()" class="w-full">
                                         <option value="0" {% if rds_state.dab_mode == 0 %}selected{% endif %}>Unspecified</option>
                                         <option value="1" {% if rds_state.dab_mode == 1 %}selected{% endif %}>Mode I</option>
                                         <option value="2" {% if rds_state.dab_mode == 2 %}selected{% endif %}>Mode II/III</option>
                                         <option value="3" {% if rds_state.dab_mode == 3 %}selected{% endif %}>Mode IV</option>
                                     </select>
                                 </div>
                             </div>
                             
                             <div class="grid grid-cols-2 gap-3 mb-3">
                                 <div>
                                     <label>Table Type (E/S Flag)</label>
                                     <div class="text-[9px] text-gray-500 mb-1">Ensemble or Service table</div>
                                     <select id="dab_es_flag" onchange="sync()" class="w-full">
                                         <option value="0" {% if rds_state.dab_es_flag == 0 %}selected{% endif %}>Ensemble (0)</option>
                                         <option value="1" {% if rds_state.dab_es_flag == 1 %}selected{% endif %}>Service (1)</option>
                                     </select>
                                 </div>
                                 <div>
                                     <label>Service ID (SId)</label>
                                     <div class="text-[9px] text-gray-500 mb-1">16-bit hex (for service table)</div>
                                     <input type="text" id="dab_sid" value="{{ rds_state.dab_sid }}" maxlength="4" pattern="[0-9A-Fa-f]{4}" class="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded" onchange="sync()">
                                 </div>
                             </div>
                             
                             <div>
                                 <label>Variant Code</label>
                                 <div class="text-[9px] text-gray-500 mb-1">For service table format</div>
                                 <select id="dab_variant" onchange="sync()" class="w-full">
                                     <option value="0" {% if rds_state.dab_variant == 0 %}selected{% endif %}>0 - Ensemble information</option>
                                     <option value="1" {% if rds_state.dab_variant == 1 %}selected{% endif %}>1 - Linkage information</option>
                                 </select>
                             </div>
                        </div>
                     </div>
                </div>
                
                <div id="audio" class="content">
                    <div class="section border-l-4 border-l-orange-500">
                        <div class="section-header text-orange-400">Audio I/O & Genlock</div>
                        <div class="section-body">
                            <div class="grid grid-cols-2 gap-4">
                                <div>
                                    <label>Input Device (MPX or Audio)</label>
                                    <select id="dev_in">
                                        <option value="-1">None (Internal Generator Only)</option>
                                        {% for d in inputs %}<option value="{{d.index}}" {% if d.index == rds_state.device_in_idx %}selected{% endif %}>{{d.name}}</option>{% endfor %}
                                    </select>
                                </div>
                                <div>
                                    <label>Output Device (Transmitter)</label>
                                    <select id="dev_out">
                                        {% for d in outputs %}<option value="{{d.index}}" {% if d.index == rds_state.device_out_idx %}selected{% endif %}>{{d.name}}</option>{% endfor %}
                                    </select>
                                </div>
                            </div>
                            
                            <div class="grid grid-cols-2 gap-4 mt-2">
                                <div class="bg-[#111] p-2 rounded flex justify-between items-center">
                                    <div>
                                        <label class="text-orange-400">Pass-through</label>
                                        <div class="text-[9px] text-gray-500">Mix input audio to output</div>
                                    </div>
                                    <input type="checkbox" class="toggle-checkbox" id="passthrough" {% if rds_state.passthrough %}checked{% endif %} onchange="sync()">
                                </div>
                                <div class="bg-[#111] p-2 rounded flex justify-between items-center">
                                    <div>
                                        <label class="text-orange-400">Genlock (FFT Sync)</label>
                                        <div class="text-[9px] text-gray-500">Auto-lock RDS to Input 19k</div>
                                    </div>
                                    <input type="checkbox" class="toggle-checkbox" id="genlock" {% if rds_state.genlock %}checked{% endif %} onchange="sync()">
                                </div>
                            </div>
                            
                            <div class="mt-2">
                                <label>Genlock Phase Offset (Degrees)</label>
                                <div class="slider-container">
                                    <input type="range" id="genlock_offset" min="0" max="360" value="{{rds_state.genlock_offset}}" oninput="sync()">
                                    <span class="slider-val" id="val_offset">{{rds_state.genlock_offset}}</span>
                                </div>
                            </div>

                            <div class="mt-2">
                                <label>RDS Carrier Frequency (Hz)</label>
                                <div class="grid grid-cols-2 gap-4 items-center">
                                    <input type="number" id="rds_freq" value="{{rds_state.rds_freq}}" min="1000" max="120000" step="1" class="w-32" onchange="sync()">
                                    <div class="text-[11px] {{ 'text-red-400' if rds_state.rds_freq != 57000 else 'text-gray-400' }}">
                                        ⚠ Non-compliant if not 57000 Hz. Use at your own risk.
                                    </div>
                                </div>
                            </div>

                            <div class="grid grid-cols-2 gap-4 mt-2">
                                <div>
                                    <label>19kHz Pilot Level (%)</label>
                                    <div class="slider-container">
                                        <input type="range" id="pilot_level" min="0" max="20" step="0.1" value="{{rds_state.pilot_level}}" oninput="sync()">
                                        <span class="slider-val" id="val_pilot">{{rds_state.pilot_level}}</span>
                                    </div>
                                    <div class="text-[11px] text-gray-400" id="pilot_note">Pilot will be disabled when pass-through is active with an input device</div>
                                    <div class="text-[11px] text-gray-300 mt-1">Status: <span id="pilot_status">Unknown</span></div>
                                </div>
                                <div>
                                    <label>RDS Carrier Level (%)</label>
                                    <div class="slider-container">
                                        <input type="range" id="rds_level" min="0" max="20" step="0.1" value="{{rds_state.rds_level}}" oninput="sync()">
                                        <span class="slider-val" id="val_rds">{{rds_state.rds_level}}</span>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <div id="settings" class="content">
                    <div class="section">
                        <div class="section-header">Access</div>
                        <div class="section-body">
                            <div class="mb-2">
                                <label>Username</label>
                                <input type="text" id="auth_user" value="{{ auth_config.get('user','') }}" class="w-full bg-black/60 border border-gray-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-pink-500">
                            </div>
                            <div class="mb-3">
                                <label>New Password</label>
                                <input type="password" id="auth_pass" placeholder="Leave blank to keep current" class="w-full bg-black/60 border border-gray-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-pink-500">
                            </div>
                            <div class="flex gap-2 items-center">
                                <button onclick="saveSettings()" class="bg-pink-600 hover:bg-pink-500 text-white font-semibold rounded px-4 py-2 text-sm transition">Save Settings</button>
                                <a href="/logout" class="text-[12px] text-gray-300 hover:text-white underline">Logout</a>
                            </div>
                            <div id="settings_status" class="text-[11px] text-gray-400 mt-2"></div>
                        </div>
                    </div>
                </div>

            </div>
            <div id="section-devices" class="section-page full">
                <div class="content active">
                    <div class="section">
                        <div class="section-header">Devices</div>
                        <div class="section-body">
                            <div>
                                <label>Output Device</label>
                                <select id="mpx_dev_out">
                                    {% for d in outputs %}
                                    <option value="{{d.index}}" {% if d.index == state.device_out_idx %}selected{% endif %}>{{d.name}}</option>
                                    {% endfor %}
                                </select>
                            </div>
                            <div>
                                <label>Input Device</label>
                                <select id="mpx_dev_in">
                                    <option value="-1" {% if state.device_in_idx == -1 %}selected{% endif %}>None</option>
                                    {% for d in inputs %}
                                    <option value="{{d.index}}" {% if d.index == state.device_in_idx %}selected{% endif %}>{{d.name}}</option>
                                    {% endfor %}
                                </select>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

<script>
    const socket = io();
    let running = {{ 'true' if state.running else 'false' }};
    const ptyList = {{ pty_list|tojson }};

    function setSection(id, evt) {
        document.querySelectorAll('.section-page').forEach(el => el.classList.remove('active'));
        document.querySelectorAll('.top-btn').forEach(el => el.classList.remove('active'));
        document.getElementById(id).classList.add('active');
        if (evt && evt.currentTarget) {
            evt.currentTarget.classList.add('active');
        }
    }

    function setStereoTab(id, evt) {
        const container = document.getElementById('section-stereo');
        container.querySelectorAll('.content').forEach(el => el.classList.remove('active'));
        container.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
        document.getElementById(id).classList.add('active');
        if (evt && evt.currentTarget) {
            evt.currentTarget.classList.add('active');
        }
    }

    function setRdsTab(id, evt) {
        const container = document.getElementById('section-rds');
        container.querySelectorAll('.content').forEach(el => el.classList.remove('active'));
        container.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
        document.getElementById(id).classList.add('active');
        if (evt && evt.currentTarget) {
            evt.currentTarget.classList.add('active');
        }
    }

    function updateLevel(val) {
        document.getElementById('mpx_pilot_val').textContent = parseFloat(val).toFixed(2);
        socket.emit('update', { pilot_level: val });
    }
    function updateToneFreq(val) {
        socket.emit('update', { test_tone_freq: val });
    }
    function updateSourceMode(val) {
        socket.emit('update', { source_mode: val });
        updateSourceVisibility();
    }
    function updateStreamUrl(val) { socket.emit('update', { stream_url: val }); }
    function updateTestToneMode(val) { socket.emit('update', { test_tone_mode: val }); }
    function updateMpxDeviation(val) {
        document.getElementById('mpx_dev_val').textContent = parseFloat(val).toFixed(0);
        socket.emit('update', { mpx_deviation_khz: val });
    }
    function updateStereoCoder(enabled) {
        socket.emit('update', { rds_only: !enabled });
        updateRdsDeviceLock();
    }
    function updateAudioLpf(val) { socket.emit('update', { audio_lpf: val }); }
    function updateAudioHpf(val) { socket.emit('update', { audio_hpf: val }); }
    function updateAudioHpfHz(val) { socket.emit('update', { audio_hpf_hz: val }); }
    function updatePreemphasis(val) { socket.emit('update', { preemphasis_us: val }); }
    function updateNormalizeInput(val) { socket.emit('update', { normalize_input: val }); }
    function updateInputTarget(val) {
        document.getElementById('mpx_input_val').textContent = parseFloat(val).toFixed(2);
        socket.emit('update', { input_target: val });
    }
    function updateRmsNormalize(val) { socket.emit('update', { rms_normalize: val }); }
    function updateRmsTarget(val) { socket.emit('update', { rms_target_dbfs: val }); }
    function updateRmsWindow(val) { socket.emit('update', { rms_window_ms: val }); }
    function updateLookaheadLimiter(val) { socket.emit('update', { lookahead_limiter: val }); }
    function updateLimiterThreshold(val) { socket.emit('update', { limiter_threshold_dbfs: val }); }
    function updateLimiterLookahead(val) { socket.emit('update', { limiter_lookahead_ms: val }); }
    function updateLimiterRelease(val) { socket.emit('update', { limiter_release_ms: val }); }
    function updateLimitMpx(val) { socket.emit('update', { limit_mpx: val }); }
    function updateLimitThreshold(val) {
        document.getElementById('mpx_limit_val').textContent = parseFloat(val).toFixed(2);
        socket.emit('update', { limit_threshold: val });
    }
    function updateEnRds(val) { socket.emit('update', { en_rds: val }); }
    function updateRdsOnly(val) { socket.emit('update', { rds_only: val }); }

    const mpxDevIn = document.getElementById('mpx_dev_in');
    const mpxDevOut = document.getElementById('mpx_dev_out');
    const rdsDevIn = document.getElementById('dev_in');
    const rdsDevOut = document.getElementById('dev_out');

    const mirrorSelect = (src, dst) => {
        if (src && dst && dst.value !== src.value) {
            dst.value = src.value;
        }
    };

    if (mpxDevIn) {
        mpxDevIn.addEventListener('change', (e) => {
            mirrorSelect(mpxDevIn, rdsDevIn);
            socket.emit('update', { device_in_idx: e.target.value });
        });
    }
    if (mpxDevOut) {
        mpxDevOut.addEventListener('change', (e) => {
            mirrorSelect(mpxDevOut, rdsDevOut);
            socket.emit('update', { device_out_idx: e.target.value });
        });
    }
    if (rdsDevIn) {
        rdsDevIn.addEventListener('change', (e) => {
            mirrorSelect(rdsDevIn, mpxDevIn);
            socket.emit('update', { device_in_idx: e.target.value });
        });
    }
    if (rdsDevOut) {
        rdsDevOut.addEventListener('change', (e) => {
            mirrorSelect(rdsDevOut, mpxDevOut);
            socket.emit('update', { device_out_idx: e.target.value });
        });
    }

    function updateSourceVisibility() {
        const mode = document.getElementById('mpx_source_mode').value;
        const streamFields = document.getElementById('mpx_stream_fields');
        const toneFields = document.getElementById('mpx_tone_fields');
        const toneFreqField = document.getElementById('mpx_tone_freq_field');
        if (mode === 'stream') {
            streamFields.style.display = 'block';
            toneFields.style.display = 'none';
            toneFreqField.style.display = 'none';
        } else if (mode === 'tone') {
            streamFields.style.display = 'none';
            toneFields.style.display = 'block';
            toneFreqField.style.display = 'block';
        } else {
            streamFields.style.display = 'none';
            toneFields.style.display = 'none';
            toneFreqField.style.display = 'none';
        }
    }

    function updateRdsDeviceLock() {
        const coderEnabled = document.getElementById('mpx_stereo_coder');
        if (!coderEnabled) return;
        const locked = coderEnabled.checked;
        if (rdsDevIn) {
            rdsDevIn.disabled = locked;
            rdsDevIn.parentElement.classList.toggle('opacity-50', locked);
        }
        if (rdsDevOut) {
            rdsDevOut.disabled = locked;
            rdsDevOut.parentElement.classList.toggle('opacity-50', locked);
        }
    }

    function togglePower() {
        const devOut = mpxDevOut ? mpxDevOut.value : (rdsDevOut ? rdsDevOut.value : 0);
        const devIn = mpxDevIn ? mpxDevIn.value : (rdsDevIn ? rdsDevIn.value : -1);
        if (!running) {
            socket.emit('control', { action: 'start', dev_out: devOut, dev_in: devIn });
        } else {
            socket.emit('control', { action: 'stop' });
        }
    }

    socket.on('monitor', (data) => {
        const hb = document.getElementById('heartbeat');
        if (hb) hb.style.opacity = hb.style.opacity === '0.3' ? '1' : '0.3';
        running = data.running;
        const pwr = document.getElementById('pwrBtn');
        if (running) {
            pwr.classList.add('on');
            pwr.textContent = 'ON AIR';
        } else {
            pwr.classList.remove('on');
            pwr.textContent = 'OFF AIR';
        }
        const inputMeter = document.getElementById('mpx_input_meter');
        const mpxMeter = document.getElementById('mpx_mpx_meter');
        const inputDb = document.getElementById('mpx_input_db');
        const mpxDb = document.getElementById('mpx_mpx_db');
        const inputPeak = document.getElementById('mpx_input_peak');
        const mpxPeak = document.getElementById('mpx_mpx_peak');
        const inputVu = document.getElementById('mpx_input_vu');
        const mpxVu = document.getElementById('mpx_mpx_vu');
        const inputPreDb = document.getElementById('mpx_input_pre_db');
        const inputPrePeak = document.getElementById('mpx_input_pre_peak');
        const inputPreVu = document.getElementById('mpx_input_pre_vu');
        const inputPreMeter = document.getElementById('mpx_input_pre_meter');
        const inputLevel = Math.min(1.0, Math.max(0.0, data.input_rms || 0));
        const inputPreLevel = Math.min(1.0, Math.max(0.0, data.input_pre_rms || 0));
        const mpxLevel = Math.min(1.0, Math.max(0.0, data.mpx_rms || 0));
        const inputPk = Math.min(1.0, Math.max(0.0, data.input_peak || 0));
        const inputPrePk = Math.min(1.0, Math.max(0.0, data.input_pre_peak || 0));
        const mpxPk = Math.min(1.0, Math.max(0.0, data.mpx_peak || 0));
        const inputVuVal = Math.min(1.0, Math.max(0.0, data.input_vu || 0));
        const inputPreVuVal = Math.min(1.0, Math.max(0.0, data.input_pre_vu || 0));
        const mpxVuVal = Math.min(1.0, Math.max(0.0, data.mpx_vu || 0));
        if (inputMeter) inputMeter.style.width = `${Math.round(inputLevel * 100)}%`;
        if (inputPreMeter) inputPreMeter.style.width = `${Math.round(inputPreLevel * 100)}%`;
        if (mpxMeter) mpxMeter.style.width = `${Math.round(mpxLevel * 100)}%`;
        const toDb = (v) => v > 1e-6 ? (20 * Math.log10(v)).toFixed(1) : '-inf';
        if (inputDb) inputDb.textContent = `${toDb(inputLevel)} dBFS`;
        if (mpxDb) mpxDb.textContent = `${toDb(mpxLevel)} dBFS`;
        if (inputPeak) inputPeak.textContent = `${toDb(inputPk)} pk`;
        if (mpxPeak) mpxPeak.textContent = `${toDb(mpxPk)} pk`;
        if (inputVu) inputVu.textContent = `${toDb(inputVuVal)} VU`;
        if (mpxVu) mpxVu.textContent = `${toDb(mpxVuVal)} VU`;
        if (inputPreDb) inputPreDb.textContent = `${toDb(inputPreLevel)} dBFS`;
        if (inputPrePeak) inputPrePeak.textContent = `${toDb(inputPrePk)} pk`;
        if (inputPreVu) inputPreVu.textContent = `${toDb(inputPreVuVal)} VU`;

        const setText = (id, v) => {
            const el = document.getElementById(id);
            if (el) el.innerText = v;
        };
        setText('live_ps', data.ps);
        setText('live_rt', data.rt);
        setText('live_lps', data.lps);
        setText('live_ptyn', data.ptyn);
        setText('live_af', data.af);
        setText('live_rt_plus', data.rt_plus_info);
        setText('live_pi', data.pi);
        setText('live_pty', ptyList[data.pty_idx] || "None");
        if (typeof data.pilot_generated !== 'undefined') {
            setText('pilot_status', data.pilot_generated ? 'Generated' : 'Disabled (Pass-through/Genlock)');
        }
    });

    function updateRTVisibility() {
        const manual = document.getElementById('rt_manual_buffers');
        const singleMode = document.getElementById('rt_single_mode');
        const dualMode = document.getElementById('rt_dual_mode');
        if (!manual || !singleMode || !dualMode) return;
        const enabled = manual.checked;
        singleMode.style.display = enabled ? 'none' : 'block';
        dualMode.style.display = enabled ? 'block' : 'none';
    }

    function updateCycleControls() {
        const cycleEl = document.getElementById('rt_cycle_ab');
        const timeWrap = document.getElementById('time_seconds_wrap');
        const cyclesWrap = document.getElementById('rt_cycles_wrap');
        if (!cycleEl || !timeWrap || !cyclesWrap) return;
        const cycleAB = cycleEl.checked;
        timeWrap.style.display = cycleAB ? 'none' : 'block';
        cyclesWrap.style.display = cycleAB ? 'block' : 'none';
    }

    async function saveSettings() {
        const statusEl = document.getElementById('settings_status');
        if (statusEl) statusEl.innerText = 'Saving...';
        const payload = {
            user: document.getElementById('auth_user').value.trim()
        };
        const passEl = document.getElementById('auth_pass');
        if (passEl && passEl.value.trim()) payload.password = passEl.value.trim();
        try {
            const res = await fetch('/settings', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            if (res.ok) {
                if (statusEl) statusEl.innerText = 'Saved. Password updated if provided.';
                if (passEl) passEl.value = '';
            } else {
                if (statusEl) statusEl.innerText = 'Save failed (unauthorized or server error).';
            }
        } catch (e) {
            if (statusEl) statusEl.innerText = 'Save failed (network error).';
        }
    }

    function sync() {
        const getVal = (id) => {
            let el = document.getElementById(id);
            if (!el) return null;
            if (el.type === 'checkbox') return el.checked;
            if (el.type === 'number' || el.type === 'range') return parseFloat(el.value);
            return el.value;
        };

        const setValText = (valId, srcId) => {
            const valEl = document.getElementById(valId);
            const srcEl = document.getElementById(srcId);
            if (valEl && srcEl) valEl.innerText = srcEl.value;
        };
        setValText('val_rds', 'rds_level');
        setValText('val_pilot', 'pilot_level');
        const genEl = document.getElementById('genlock_offset');
        const valOffset = document.getElementById('val_offset');
        if (genEl && valOffset) valOffset.innerText = genEl.value;

        let data = {
            device_in_idx: getVal('dev_in'),
            device_out_idx: getVal('dev_out'),
            passthrough: getVal('passthrough'),
            genlock: getVal('genlock'),
            genlock_offset: getVal('genlock_offset'),
            rds_level: getVal('rds_level'),
            pilot_level: getVal('pilot_level'),
            pi: getVal('pi'), pty: getVal('pty'), tp: getVal('tp'), ta: getVal('ta'), ms: getVal('ms'),
            di_stereo: getVal('di_stereo'), di_head: getVal('di_head'), di_comp: getVal('di_comp'), di_dyn: getVal('di_dyn'), en_af: getVal('en_af'), af_list: getVal('af_list'),
            ps_dynamic: getVal('ps_dynamic'), ps_centered: getVal('ps_centered'),
            rt_text: getVal('rt_text'), rt_manual_buffers: getVal('rt_manual_buffers'), rt_cycle_ab: getVal('rt_cycle_ab'),
            rt_a: getVal('rt_a'), rt_b: getVal('rt_b'), rt_mode: getVal('rt_mode'),
            rt_cycle: getVal('rt_cycle'), rt_centered: getVal('rt_centered'), rt_cr: getVal('rt_cr'),
            rt_cycle_time: getVal('rt_cycle_time'),
            rt_ab_cycle_count: getVal('rt_ab_cycle_count'),
            rt_plus_format_a: getVal('rt_plus_format_a'),
            rt_plus_format_b: getVal('rt_plus_format_b'),
            en_rt_plus: getVal('en_rt_plus'),
            ptyn: getVal('ptyn'), en_ptyn: getVal('en_ptyn'), ptyn_centered: getVal('ptyn_centered'),
            ecc: getVal('ecc'), lic: getVal('lic'), tz_offset: getVal('tz_offset'), en_ct: getVal('en_ct'), en_id: getVal('en_id'),
            ps_long_32: getVal('ps_long_32'), en_lps: getVal('en_lps'), lps_centered: getVal('lps_centered'), lps_cr: getVal('lps_cr'),
            en_dab: getVal('en_dab'), dab_channel: getVal('dab_channel'),
            dab_eid: getVal('dab_eid'), dab_mode: getVal('dab_mode'), dab_es_flag: getVal('dab_es_flag'),
            dab_sid: getVal('dab_sid'), dab_variant: getVal('dab_variant'),
            rds_freq: getVal('rds_freq'),
            group_sequence: getVal('group_sequence'), scheduler_auto: getVal('scheduler_auto')
        };
        socket.emit('update', data);
    }

    setInterval(() => {
         let devInEl = document.getElementById('dev_in');
         let gl = document.getElementById('genlock');
         if (devInEl && gl) {
             let hasInput = devInEl.value != "-1";
             if (!hasInput) {
                 if (!gl.disabled) { gl.checked = false; gl.disabled = true; gl.parentElement.classList.add('opacity-50'); sync(); }
             } else {
                 if (gl.disabled) { gl.disabled = false; gl.parentElement.classList.remove('opacity-50'); }
             }
         }

         const pt = document.getElementById('passthrough');
         const pilotSlider = document.getElementById('pilot_level');
         const pilotStatus = document.getElementById('pilot_status');
         if (pilotSlider && pt) {
             const pilotDisabled = devInEl && devInEl.value != "-1" && pt.checked;
             if (pilotDisabled) {
                 if (!pilotSlider.disabled) { pilotSlider.disabled = true; pilotSlider.parentElement.classList.add('opacity-50'); if (pilotStatus) pilotStatus.innerText = 'Disabled (Pass-through)'; }
             } else {
                 if (pilotSlider.disabled) { pilotSlider.disabled = false; pilotSlider.parentElement.classList.remove('opacity-50'); if (pilotStatus) pilotStatus.innerText = 'Enabled'; }
             }
         }

         updateCycleControls();
         updateRdsDeviceLock();
    }, 1000);

    updateSourceVisibility();
    updateRTVisibility();
    updateCycleControls();
    updateRdsDeviceLock();
</script>
</body>
</html>
"""

# RDS_HTML placeholder: reuse existing full RDS UI from app.py as needed
RDS_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>RDS Master Pro v10.14</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body { background: #1a1a1a; color: #e0e0e0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; font-size: 12px; overflow: hidden; }
        .app-container { display: flex; height: 100vh; flex-direction: column; }
        .header { background: #2d1b4e; border-bottom: 2px solid #d946ef; padding: 10px 15px; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3); }
        .logo { font-size: 18px; font-weight: bold; color: #fff; letter-spacing: 1px; }
        .logo span { color: #d946ef; font-style: italic; }
        .workspace { display: flex; flex: 1; overflow: hidden; }
        .sidebar { width: 180px; background: #222; border-right: 1px solid #333; display: flex; flex-direction: column; }
        .tab-btn { padding: 12px 15px; cursor: pointer; color: #aaa; border-left: 3px solid transparent; transition: all 0.2s; text-align: left; font-weight: 600; font-size: 11px; text-transform: uppercase; }
        .tab-btn:hover { background: #2a2a2a; color: #fff; }
        .tab-btn.active { background: #2d1b4e; color: #d946ef; border-left-color: #d946ef; }
        .content { flex: 1; padding: 20px; overflow-y: auto; background: #1a1a1a; display: none; }
        .content.active { display: block; animation: fadeIn 0.3s; }
        @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
        .section { background: #252525; border: 1px solid #333; border-radius: 4px; margin-bottom: 15px; overflow: hidden; }
        .section-header { background: #333; color: #d946ef; padding: 6px 10px; font-weight: bold; font-size: 11px; text-transform: uppercase; border-bottom: 1px solid #444; display: flex; align-items: center; gap: 5px; }
        .section-body { padding: 10px; display: grid; gap: 10px; }
        input[type="text"], input[type="number"], select, textarea {
            background: #111; border: 1px solid #444; color: #f0f0f0; padding: 4px 8px; font-size: 12px; width: 100%; border-radius: 2px;
        }
        input:focus, select:focus, textarea:focus { border-color: #d946ef; outline: none; }
        label { color: #999; font-size: 10px; text-transform: uppercase; display: block; margin-bottom: 2px; font-weight: 600; }
        .toggle-checkbox { appearance: none; width: 30px; height: 16px; background: #444; border-radius: 10px; position: relative; cursor: pointer; outline: none; }
        .toggle-checkbox:checked { background: #d946ef; }
        .toggle-checkbox::after { content: ''; position: absolute; top: 2px; left: 2px; width: 12px; height: 12px; background: #fff; border-radius: 50%; transition: 0.2s; }
        .toggle-checkbox:checked::after { left: 16px; }
        .pwr-btn {
            background: #1f2937; border: 1px solid #374151; color: #9ca3af; padding: 5px 15px; border-radius: 4px; font-weight: bold; cursor: pointer; transition: 0.3s;
        }
        .pwr-btn.on { background: #d946ef; color: white; border-color: #c026d3; box-shadow: 0 0 10px rgba(217, 70, 239, 0.4); }
        .slider-container { display: flex; align-items: center; gap: 10px; }
        .slider-val { width: 30px; text-align: right; }
        input[type=range] { flex: 1; accent-color: #d946ef; }
        
        .live-display { background: #000; border: 1px solid #333; color: #0f0; font-family: 'Courier New', monospace; padding: 8px; font-size: 14px; font-weight: bold; border-radius: 2px; letter-spacing: 1px; min-height: 20px; }
        .live-display.lg { font-size: 24px; color: #d946ef; text-align: center; letter-spacing: 4px; background: #110011; border-color: #550055; text-transform: uppercase; }
        .live-display.sub { color: #00ffcc; font-size: 12px; }
    </style>
</head>
<body>
    <div class="app-container">
        <div class="header">
            <div class="logo">RDS <span>MASTER PRO</span> <span class="text-[9px] text-gray-500 ml-2">v10.14</span></div>
            <div class="flex items-center gap-4">
                <div class="text-[10px] text-gray-400 flex items-center gap-2">
                    <span id="heartbeat" class="text-xs">♥</span> 192kHz Ready
                </div>
                <button id="pwrBtn" onclick="togglePower()" class="pwr-btn">OFF AIR</button>
                <a href="/logout" class="text-[11px] text-gray-300 hover:text-white underline">Logout</a>
            </div>
        </div>

        <div class="workspace">
            <div class="sidebar">
                <div class="tab-btn active" onclick="setTab('dashboard')">Dashboard</div>
                <div class="tab-btn" onclick="setTab('basic')">Basic RDS</div>
                <div class="tab-btn" onclick="setTab('expert')">Expert</div>
                <div class="tab-btn" onclick="setTab('audio')">Audio & MPX</div>
                <div class="tab-btn" onclick="setTab('settings')">Settings</div>
            </div>

            <div id="dashboard" class="content active">
                <div class="grid grid-cols-2 gap-4">
                    <div class="section col-span-2">
                        <div class="section-header">Live Output Monitor (WebSocket)</div>
                        <div class="section-body">
                             <div>
                                 <label>Program Service (PS)</label>
                                 <div class="live-display lg" id="live_ps">OFF AIR</div>
                             </div>
                             
                             <div class="grid grid-cols-4 gap-2">
                                 <div class="col-span-3">
                                     <label>RadioText (RT)</label>
                                     <div class="live-display sub" id="live_rt"></div>
                                 </div>
                                 <div>
                                     <label>PTY</label>
                                     <div class="live-display sub text-center" id="live_pty"></div>
                                 </div>
                             </div>
                             
                             <div>
                                 <label class="flex justify-between"><span>RT+ Status</span> <span class="text-xs text-gray-400">AID: 4BD7 (Group 11A)</span></label>
                                 <div class="live-display sub text-orange-300" id="live_rt_plus"></div>
                             </div>

                             <div class="grid grid-cols-3 gap-2">
                                 <div>
                                     <label>Live PI</label>
                                     <div class="live-display sub text-center text-yellow-300" id="live_pi"></div>
                                 </div>
                                 <div>
                                     <label>Long PS (Group 15)</label>
                                     <div class="live-display sub" id="live_lps"></div>
                                 </div>
                                 <div>
                                     <label>PTY Name</label>
                                     <div class="live-display sub" id="live_ptyn"></div>
                                 </div>
                             </div>
                        </div>
                    </div>
                </div>
            </div>

            <div id="basic" class="content">
                <div class="section">
                    <div class="section-header">Dynamic PS (8-Char)</div>
                    <div class="section-body">
                         <div class="flex justify-between mb-1">
                             <label>Text Source (Supports \R, \w, 3s:)</label>
                             <div class="flex gap-2 items-center"><label>Centre</label><input type="checkbox" class="toggle-checkbox" id="ps_centered" {% if state.ps_centered %}checked{% endif %} onchange="sync()"></div>
                         </div>
                         <input type="text" id="ps_dynamic" value="{{state.ps_dynamic}}" onchange="sync()">
                    </div>
                </div>
                
                <div class="section">
                    <div class="section-header">Station Identification</div>
                    <div class="section-body grid-cols-2">
                        <div><label>PI Code (Hex)</label><input type="text" id="pi" value="{{state.pi}}" maxlength="4" class="font-mono text-center tracking-widest" onchange="sync()"></div>
                        <div><label>Program Type (PTY)</label><select id="pty" onchange="sync()">{% for p in pty_list %}<option value="{{loop.index0}}" {% if loop.index0 == state.pty %}selected{% endif %}>{{p}}</option>{% endfor %}</select></div>
                    </div>
                </div>
            
                <div class="section">
                    <div class="section-header">RadioText (64-Char)</div>
                    <div class="section-body">
                        <div class="flex justify-between items-center mb-2">
                             <label>Manually specify buffers</label>
                             <input type="checkbox" class="toggle-checkbox" id="rt_manual_buffers" {% if state.rt_manual_buffers %}checked{% endif %} onchange="sync(); setTimeout(updateRTVisibility, 100)">
                        </div>
                        
                        <div id="rt_single_mode" style="display: {% if state.rt_manual_buffers %}none{% else %}block{% endif %}">
                            <div class="mb-1">
                                <label>RadioText</label>
                                <div class="text-[9px] text-gray-500 mb-1">Supports timing: 5s:Message1/10s:Message2. A/B flag toggles on message change.</div>
                                <input type="text" id="rt_text" value="{{state.rt_text}}" onchange="sync()">
                            </div>
                            <div class="mb-2">
                                <label class="text-orange-400">RT+ Format</label>
                                <input type="text" id="rt_plus_format_a" value="{{state.rt_plus_format_a}}" placeholder="{artist} - {title}" onchange="sync()" class="border-orange-900 bg-[#221]">
                            </div>
                            <div class="flex justify-between items-center bg-[#111] p-2 rounded mb-2">
                                <div>
                                    <label>Cycle same message on A/B</label>
                                    <div class="text-[9px] text-gray-500">Toggle A/B at interval (ignores message-based toggle)</div>
                                </div>
                                <input type="checkbox" class="toggle-checkbox" id="rt_cycle_ab" {% if state.rt_cycle_ab %}checked{% endif %} onchange="sync(); updateCycleControls()">
                            </div>
                        </div>
                        
                        <div id="rt_dual_mode" style="display: {% if state.rt_manual_buffers %}block{% else %}none{% endif %}">
                            <div class="flex gap-2 mb-1">
                                 <div class="flex-1"><label>Buffer A</label><input type="text" id="rt_a" value="{{state.rt_a}}" onchange="sync()"></div>
                                 <div class="flex-1"><label>Buffer B</label><input type="text" id="rt_b" value="{{state.rt_b}}" onchange="sync()"></div>
                            </div>
                            <div class="flex gap-2 mb-2">
                                 <div class="flex-1">
                                     <label class="text-orange-400">RT+ Format A</label>
                                     <input type="text" id="rt_plus_format_a" value="{{state.rt_plus_format_a}}" placeholder="{artist} - {title}" onchange="sync()" class="border-orange-900 bg-[#221]">
                                 </div>
                                 <div class="flex-1">
                                     <label class="text-orange-400">RT+ Format B</label>
                                     <input type="text" id="rt_plus_format_b" value="{{state.rt_plus_format_b}}" placeholder="{artist} - {title}" onchange="sync()" class="border-orange-900 bg-[#221]">
                                 </div>
                            </div>
                        </div>
                        
                        <div class="flex justify-between items-center bg-[#111] p-2 rounded">
                             <div class="flex gap-4 items-end">
                                 <div>
                                     <label>Mode</label>
                                     <select id="rt_mode" onchange="sync()"><option value="2A">2A (64)</option><option value="2B">2B (32)</option></select>
                                 </div>
                                 <div id="time_seconds_wrap">
                                     <label>Time (seconds)</label>
                                     <input type="number" id="rt_cycle_time" value="{{state.rt_cycle_time}}" class="w-16" min="1" onchange="sync()">
                                 </div>
                                 <div id="rt_cycles_wrap" style="display:none">
                                     <label>RT cycles</label>
                                     <input type="number" id="rt_ab_cycle_count" value="{{state.rt_ab_cycle_count}}" class="w-16" min="1" onchange="sync()">
                                 </div>
                             </div>
                             <div class="flex gap-4">
                                 <div class="flex flex-col items-center"><label>RT+ Enable</label><input type="checkbox" class="toggle-checkbox" id="en_rt_plus" {% if state.en_rt_plus %}checked{% endif %} onchange="sync()"></div>
                                 <div class="flex flex-col items-center"><label>Centre</label><input type="checkbox" class="toggle-checkbox" id="rt_centered" {% if state.rt_centered %}checked{% endif %} onchange="if(this.checked) document.getElementById('rt_cr').checked = false; sync()"></div>
                                 <div class="flex flex-col items-center"><label>Append CR</label><input type="checkbox" class="toggle-checkbox" id="rt_cr" {% if state.rt_cr %}checked{% endif %} onchange="sync()"></div>
                             </div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <div class="section-header">Flags & Switches</div>
                    <div class="section-body grid-cols-4">
                        <div class="flex flex-col items-center"><label>Traffic Prog</label><input type="checkbox" class="toggle-checkbox" id="tp" {% if state.tp %}checked{% endif %} onchange="sync()"></div>
                        <div class="flex flex-col items-center"><label>Traffic Ann</label><input type="checkbox" class="toggle-checkbox" id="ta" {% if state.ta %}checked{% endif %} onchange="sync()"></div>
                        <div class="flex flex-col items-center"><label>Music/Speech</label><input type="checkbox" class="toggle-checkbox" id="ms" {% if state.ms %}checked{% endif %} onchange="sync()"></div>
                        <div class="flex flex-col items-center"><label>Stereo</label><input type="checkbox" class="toggle-checkbox" id="di_stereo" {% if state.di_stereo %}checked{% endif %} onchange="sync()"></div>
                        <div class="flex flex-col items-center"><label>Artificial Head</label><input type="checkbox" class="toggle-checkbox" id="di_head" {% if state.di_head %}checked{% endif %} onchange="sync()"></div>
                        <div class="flex flex-col items-center"><label>Compressed</label><input type="checkbox" class="toggle-checkbox" id="di_comp" {% if state.di_comp %}checked{% endif %} onchange="sync()"></div>
                        <div class="flex flex-col items-center"><label>Dynamic PTY</label><input type="checkbox" class="toggle-checkbox" id="di_dyn" {% if state.di_dyn %}checked{% endif %} onchange="sync()"></div>
                    </div>
                </div>
                
                <div class="section">
                    <div class="section-header">Alternative Frequencies</div>
                    <div class="section-body">
                         <div class="flex justify-between"><label>Enable AF Method A</label><input type="checkbox" class="toggle-checkbox" id="en_af" {% if state.en_af %}checked{% endif %} onchange="sync()"></div>
                         <textarea id="af_list" rows="2" placeholder="87.5, 98.1, 104.2" onchange="sync()">{{state.af_list}}</textarea>
                    </div>
                </div>
            </div>

            <div id="expert" class="content">
                 <div class="section">
                    <div class="section-header">Scheduler Sequence</div>
                    <div class="section-body">
                         <div class="flex justify-between mb-2">
                             <label>Sequence String (e.g. 0A 0A 2A)</label>
                             <div class="flex items-center gap-2">
                                 <span class="text-[9px] text-gray-400">Manual / Auto</span>
                                 <input type="checkbox" class="toggle-checkbox" id="scheduler_auto" {% if state.scheduler_auto %}checked{% endif %} onchange="sync()">
                             </div>
                         </div>
                         <input type="text" id="group_sequence" value="{{state.group_sequence}}" onchange="sync()" class="font-mono">
                         <div class="text-[9px] text-gray-500 mt-1">
                             Auto Mode intelligently injects active groups (LPS, PTYN, ID, RT+) alongside standard PS/RT.
                         </div>
                    </div>
                </div>

                 <div class="section">
                     <div class="section-header">System IDs</div>
                     <div class="section-body grid-cols-2">
                         <div><label>ECC</label><input type="text" id="ecc" value="{{state.ecc}}" onchange="sync()"></div>
                         <div><label>LIC</label><input type="text" id="lic" value="{{state.lic}}" onchange="sync()"></div>
                         <div><label>Clock Offset</label><input type="number" id="tz_offset" value="{{state.tz_offset}}" onchange="sync()"></div>
                         <div><label>Enable CT</label><input type="checkbox" class="toggle-checkbox" id="en_ct" {% if state.en_ct %}checked{% endif %} onchange="sync()"></div>
                         <div><label>Enable ID (1A)</label><input type="checkbox" class="toggle-checkbox" id="en_id" {% if state.en_id %}checked{% endif %} onchange="sync()"></div>
                     </div>
                 </div>
                 
                 <div class="section">
                    <div class="section-header">Dynamic PTYN</div>
                    <div class="section-body">
                         <div class="flex justify-between">
                            <label>Enable</label>
                            <div class="flex gap-2 items-center"><label>Centre Text</label><input type="checkbox" class="toggle-checkbox" id="ptyn_centered" {% if state.ptyn_centered %}checked{% endif %} onchange="sync()"></div>
                             <input type="checkbox" class="toggle-checkbox" id="en_ptyn" {% if state.en_ptyn %}checked{% endif %} onchange="sync()">
                         </div>
                         <input type="text" id="ptyn" value="{{state.ptyn}}" onchange="sync()">
                    </div>
                 </div>

                 <div class="section">
                    <div class="section-header">Long PS (Group 15)</div>
                    <div class="section-body">
                         <div class="flex justify-between">
                             <label>Enable</label>
                             <div class="flex gap-2 items-center"><label>Centre Text</label><input type="checkbox" class="toggle-checkbox" id="lps_centered" {% if state.lps_centered %}checked{% endif %} onchange="sync()"></div>
                             <div class="flex gap-2 items-center"><label>Append CR</label><input type="checkbox" class="toggle-checkbox" id="lps_cr" {% if state.lps_cr %}checked{% endif %} onchange="sync()"></div>
                             <input type="checkbox" class="toggle-checkbox" id="en_lps" {% if state.en_lps %}checked{% endif %} onchange="sync()">
                         </div>
                         <input type="text" id="ps_long_32" value="{{state.ps_long_32}}" onchange="sync()">
                    </div>
                 </div>

                 <div class="section">
                    <div class="section-header">DAB Cross-Reference (Group 12A)</div>
                    <div class="section-body">
                         <div class="flex justify-between items-center mb-2">
                             <div>
                                 <label>Enable DAB Linkage</label>
                                 <div class="text-[9px] text-gray-500">Broadcast associated DAB ensemble frequency</div>
                                 <div class="text-[9px] text-amber-600 font-semibold">⚠️ EXPERIMENTAL: Not fully tested</div>
                             </div>
                             <input type="checkbox" class="toggle-checkbox" id="en_dab" {% if state.en_dab %}checked{% endif %} onchange="sync()">
                         </div>
                         <div class="mb-3">
                             <label>DAB Channel</label>
                             <select id="dab_channel" onchange="sync()">
                                 <option value="5A" {% if state.dab_channel == '5A' %}selected{% endif %}>5A (174.928 MHz)</option>
                                 <option value="5B" {% if state.dab_channel == '5B' %}selected{% endif %}>5B (176.640 MHz)</option>
                                 <option value="5C" {% if state.dab_channel == '5C' %}selected{% endif %}>5C (178.352 MHz)</option>
                                 <option value="5D" {% if state.dab_channel == '5D' %}selected{% endif %}>5D (180.064 MHz)</option>
                                 <option value="6A" {% if state.dab_channel == '6A' %}selected{% endif %}>6A (181.936 MHz)</option>
                                 <option value="6B" {% if state.dab_channel == '6B' %}selected{% endif %}>6B (183.648 MHz)</option>
                                 <option value="6C" {% if state.dab_channel == '6C' %}selected{% endif %}>6C (185.360 MHz)</option>
                                 <option value="6D" {% if state.dab_channel == '6D' %}selected{% endif %}>6D (187.072 MHz)</option>
                                 <option value="7A" {% if state.dab_channel == '7A' %}selected{% endif %}>7A (188.928 MHz)</option>
                                 <option value="7B" {% if state.dab_channel == '7B' %}selected{% endif %}>7B (190.640 MHz)</option>
                                 <option value="7C" {% if state.dab_channel == '7C' %}selected{% endif %}>7C (192.352 MHz)</option>
                                 <option value="7D" {% if state.dab_channel == '7D' %}selected{% endif %}>7D (194.064 MHz)</option>
                                 <option value="8A" {% if state.dab_channel == '8A' %}selected{% endif %}>8A (195.936 MHz)</option>
                                 <option value="8B" {% if state.dab_channel == '8B' %}selected{% endif %}>8B (197.648 MHz)</option>
                                 <option value="8C" {% if state.dab_channel == '8C' %}selected{% endif %}>8C (199.360 MHz)</option>
                                 <option value="8D" {% if state.dab_channel == '8D' %}selected{% endif %}>8D (201.072 MHz)</option>
                                 <option value="9A" {% if state.dab_channel == '9A' %}selected{% endif %}>9A (202.928 MHz)</option>
                                 <option value="9B" {% if state.dab_channel == '9B' %}selected{% endif %}>9B (204.640 MHz)</option>
                                 <option value="9C" {% if state.dab_channel == '9C' %}selected{% endif %}>9C (206.352 MHz)</option>
                                 <option value="9D" {% if state.dab_channel == '9D' %}selected{% endif %}>9D (208.064 MHz)</option>
                                 <option value="10A" {% if state.dab_channel == '10A' %}selected{% endif %}>10A (209.936 MHz)</option>
                                 <option value="10B" {% if state.dab_channel == '10B' %}selected{% endif %}>10B (211.648 MHz)</option>
                                 <option value="10C" {% if state.dab_channel == '10C' %}selected{% endif %}>10C (213.360 MHz)</option>
                                 <option value="10D" {% if state.dab_channel == '10D' %}selected{% endif %}>10D (215.072 MHz)</option>
                                 <option value="10N" {% if state.dab_channel == '10N' %}selected{% endif %}>10N (210.096 MHz)</option>
                                 <option value="11A" {% if state.dab_channel == '11A' %}selected{% endif %}>11A (216.928 MHz)</option>
                                 <option value="11B" {% if state.dab_channel == '11B' %}selected{% endif %}>11B (218.640 MHz)</option>
                                 <option value="11C" {% if state.dab_channel == '11C' %}selected{% endif %}>11C (220.352 MHz)</option>
                                 <option value="11D" {% if state.dab_channel == '11D' %}selected{% endif %}>11D (222.064 MHz)</option>
                                 <option value="11N" {% if state.dab_channel == '11N' %}selected{% endif %}>11N (217.088 MHz)</option>
                                 <option value="12A" {% if state.dab_channel == '12A' %}selected{% endif %}>12A (223.936 MHz)</option>
                                 <option value="12B" {% if state.dab_channel == '12B' %}selected{% endif %}>12B (225.648 MHz)</option>
                                 <option value="12C" {% if state.dab_channel == '12C' %}selected{% endif %}>12C (227.360 MHz)</option>
                                 <option value="12D" {% if state.dab_channel == '12D' %}selected{% endif %}>12D (229.072 MHz)</option>
                                 <option value="12N" {% if state.dab_channel == '12N' %}selected{% endif %}>12N (224.096 MHz)</option>
                                 <option value="13A" {% if state.dab_channel == '13A' %}selected{% endif %}>13A (230.784 MHz)</option>
                                 <option value="13B" {% if state.dab_channel == '13B' %}selected{% endif %}>13B (232.496 MHz)</option>
                                 <option value="13C" {% if state.dab_channel == '13C' %}selected{% endif %}>13C (234.208 MHz)</option>
                                 <option value="13D" {% if state.dab_channel == '13D' %}selected{% endif %}>13D (235.776 MHz)</option>
                                 <option value="13E" {% if state.dab_channel == '13E' %}selected{% endif %}>13E (237.488 MHz)</option>
                                 <option value="13F" {% if state.dab_channel == '13F' %}selected{% endif %}>13F (239.200 MHz)</option>
                             </select>
                         </div>
                         
                         <div class="grid grid-cols-2 gap-3 mb-3">
                             <div>
                                 <label>Ensemble ID (EId)</label>
                                 <div class="text-[9px] text-gray-500 mb-1">16-bit hex (e.g., CE15)</div>
                                 <input type="text" id="dab_eid" value="{{ state.dab_eid }}" maxlength="4" pattern="[0-9A-Fa-f]{4}" class="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded" onchange="sync()">
                             </div>
                             <div>
                                 <label>DAB Mode</label>
                                 <div class="text-[9px] text-gray-500 mb-1">Transmission mode</div>
                                 <select id="dab_mode" onchange="sync()" class="w-full">
                                     <option value="0" {% if state.dab_mode == 0 %}selected{% endif %}>Unspecified</option>
                                     <option value="1" {% if state.dab_mode == 1 %}selected{% endif %}>Mode I</option>
                                     <option value="2" {% if state.dab_mode == 2 %}selected{% endif %}>Mode II/III</option>
                                     <option value="3" {% if state.dab_mode == 3 %}selected{% endif %}>Mode IV</option>
                                 </select>
                             </div>
                         </div>
                         
                         <div class="grid grid-cols-2 gap-3 mb-3">
                             <div>
                                 <label>Table Type (E/S Flag)</label>
                                 <div class="text-[9px] text-gray-500 mb-1">Ensemble or Service table</div>
                                 <select id="dab_es_flag" onchange="sync()" class="w-full">
                                     <option value="0" {% if state.dab_es_flag == 0 %}selected{% endif %}>Ensemble (0)</option>
                                     <option value="1" {% if state.dab_es_flag == 1 %}selected{% endif %}>Service (1)</option>
                                 </select>
                             </div>
                             <div>
                                 <label>Service ID (SId)</label>
                                 <div class="text-[9px] text-gray-500 mb-1">16-bit hex (for service table)</div>
                                 <input type="text" id="dab_sid" value="{{ state.dab_sid }}" maxlength="4" pattern="[0-9A-Fa-f]{4}" class="w-full px-2 py-1 bg-gray-800 border border-gray-600 rounded" onchange="sync()">
                             </div>
                         </div>
                         
                         <div>
                             <label>Variant Code</label>
                             <div class="text-[9px] text-gray-500 mb-1">For service table format</div>
                             <select id="dab_variant" onchange="sync()" class="w-full">
                                 <option value="0" {% if state.dab_variant == 0 %}selected{% endif %}>0 - Ensemble information</option>
                                 <option value="1" {% if state.dab_variant == 1 %}selected{% endif %}>1 - Linkage information</option>
                             </select>
                         </div>
                    </div>
                 </div>
            </div>
            
            <div id="audio" class="content">
                <div class="section border-l-4 border-l-orange-500">
                    <div class="section-header text-orange-400">Audio I/O & Genlock</div>
                    <div class="section-body">
                        <div class="grid grid-cols-2 gap-4">
                            <div>
                                <label>Input Device (MPX or Audio)</label>
                                <select id="dev_in">
                                    <option value="-1">None (Internal Generator Only)</option>
                                    {% for d in inputs %}<option value="{{d.index}}" {% if d.index == state.device_in_idx %}selected{% endif %}>{{d.name}}</option>{% endfor %}
                                </select>
                            </div>
                            <div>
                                <label>Output Device (Transmitter)</label>
                                <select id="dev_out">
                                    {% for d in outputs %}<option value="{{d.index}}" {% if d.index == state.device_out_idx %}selected{% endif %}>{{d.name}}</option>{% endfor %}
                                </select>
                            </div>
                        </div>
                        
                        <div class="grid grid-cols-2 gap-4 mt-2">
                            <div class="bg-[#111] p-2 rounded flex justify-between items-center">
                                <div>
                                    <label class="text-orange-400">Pass-through</label>
                                    <div class="text-[9px] text-gray-500">Mix input audio to output</div>
                                </div>
                                <input type="checkbox" class="toggle-checkbox" id="passthrough" {% if state.passthrough %}checked{% endif %} onchange="sync()">
                            </div>
                            <div class="bg-[#111] p-2 rounded flex justify-between items-center">
                                <div>
                                    <label class="text-orange-400">Genlock (FFT Sync)</label>
                                    <div class="text-[9px] text-gray-500">Auto-lock RDS to Input 19k</div>
                                </div>
                                <input type="checkbox" class="toggle-checkbox" id="genlock" {% if state.genlock %}checked{% endif %} onchange="sync()">
                            </div>
                        </div>
                        
                        <div class="mt-2">
                            <label>Genlock Phase Offset (Degrees)</label>
                            <div class="slider-container">
                                <input type="range" id="genlock_offset" min="0" max="360" value="{{state.genlock_offset}}" oninput="sync()">
                                <span class="slider-val" id="val_offset">{{state.genlock_offset}}</span>
                            </div>
                        </div>

                        <div class="mt-2">
                            <label>RDS Carrier Frequency (Hz)</label>
                            <div class="grid grid-cols-2 gap-4 items-center">
                                <input type="number" id="rds_freq" value="{{state.rds_freq}}" min="1000" max="120000" step="1" class="w-32" onchange="sync()">
                                <div class="text-[11px] {{ 'text-red-400' if state.rds_freq != 57000 else 'text-gray-400' }}">
                                    ⚠ Non-compliant if not 57000 Hz. Use at your own risk.
                                </div>
                            </div>
                        </div>

                        <div class="grid grid-cols-2 gap-4 mt-2">
                            <div>
                                <label>19kHz Pilot Level (%)</label>
                                <div class="slider-container">
                                    <input type="range" id="pilot_level" min="0" max="20" step="0.1" value="{{state.pilot_level}}" oninput="sync()">
                                    <span class="slider-val" id="val_pilot">{{state.pilot_level}}</span>
                                </div>
                                <div class="text-[11px] text-gray-400" id="pilot_note">Pilot will be disabled when pass-through is active with an input device</div>
                                <div class="text-[11px] text-gray-300 mt-1">Status: <span id="pilot_status">Unknown</span></div>
                            </div>
                            <div>
                                <label>RDS Carrier Level (%)</label>
                                <div class="slider-container">
                                    <input type="range" id="rds_level" min="0" max="20" step="0.1" value="{{state.rds_level}}" oninput="sync()">
                                    <span class="slider-val" id="val_rds">{{state.rds_level}}</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <div id="settings" class="content">
                <div class="section">
                    <div class="section-header">Access</div>
                    <div class="section-body">
                        <div class="mb-2">
                            <label>Username</label>
                            <input type="text" id="auth_user" value="{{ auth_config.get('user','') }}" class="w-full bg-black/60 border border-gray-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-pink-500">
                        </div>
                        <div class="mb-3">
                            <label>New Password</label>
                            <input type="password" id="auth_pass" placeholder="Leave blank to keep current" class="w-full bg-black/60 border border-gray-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-pink-500">
                        </div>
                        <div class="flex gap-2 items-center">
                            <button onclick="saveSettings()" class="bg-pink-600 hover:bg-pink-500 text-white font-semibold rounded px-4 py-2 text-sm transition">Save Settings</button>
                            <a href="/logout" class="text-[12px] text-gray-300 hover:text-white underline">Logout</a>
                        </div>
                        <div id="settings_status" class="text-[11px] text-gray-400 mt-2"></div>
                    </div>
                </div>
            </div>

        </div>
    </div>

    <script>
        var socket = io();
        var running = {{ 'true' if state.running else 'false' }};
        var pty_list = {{ pty_list|tojson }};
        
        function setTab(id, evt) {
            document.querySelectorAll('.content').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            document.getElementById(id).classList.add('active');
            const tgt = evt ? evt.target : (typeof event !== 'undefined' ? event.target : null);
            if (tgt) tgt.classList.add('active');
        }

        function updatePwr() {
            let btn = document.getElementById('pwrBtn');
            if(running) {
                btn.innerText = "ON AIR";
                btn.classList.add('on');
            } else {
                btn.innerText = "OFF AIR";
                btn.classList.remove('on');
            }
        }
        updatePwr();
        
        socket.on('monitor', function(data) {
            // Heartbeat animation
            let hb = document.getElementById('heartbeat');
            if (hb) hb.style.opacity = (hb.style.opacity == 0.2 ? 1 : 0.2);

            const setText = (id, v) => { const el = document.getElementById(id); if (el) el.innerText = v; };
            setText('live_ps', data.ps);
            setText('live_rt', data.rt);
            setText('live_lps', data.lps);
            setText('live_ptyn', data.ptyn);
            setText('live_af', data.af);
            setText('live_rt_plus', data.rt_plus_info);
            setText('live_pi', data.pi); // Show current PI
            setText('live_pty', pty_list[data.pty_idx] || "None");
            if (typeof data.pilot_generated !== 'undefined') setText('pilot_status', data.pilot_generated ? 'Generated' : 'Disabled (Pass-through/Genlock)');
        });

        function updateRTVisibility() {
            const manual = document.getElementById('rt_manual_buffers').checked;
            document.getElementById('rt_single_mode').style.display = manual ? 'none' : 'block';
            document.getElementById('rt_dual_mode').style.display = manual ? 'block' : 'none';
        }

        function updateCycleControls() {
            const cycleEl = document.getElementById('rt_cycle_ab');
            const cycleAB = cycleEl ? cycleEl.checked : false;
            const timeWrap = document.getElementById('time_seconds_wrap');
            const cyclesWrap = document.getElementById('rt_cycles_wrap');
            if (timeWrap && cyclesWrap) {
                timeWrap.style.display = cycleAB ? 'none' : 'block';
                cyclesWrap.style.display = cycleAB ? 'block' : 'none';
            }
        }

        async function saveSettings() {
            const statusEl = document.getElementById('settings_status');
            if (statusEl) statusEl.innerText = 'Saving...';
            const payload = {
                user: document.getElementById('auth_user').value.trim()
            };
            const passEl = document.getElementById('auth_pass');
            if (passEl && passEl.value.trim()) payload.password = passEl.value.trim();
            try {
                const res = await fetch('/settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                if (res.ok) {
                    if (statusEl) statusEl.innerText = 'Saved. Password updated if provided.';
                    if (passEl) passEl.value = '';
                } else {
                    if (statusEl) statusEl.innerText = 'Save failed (unauthorized or server error).';
                }
            } catch (e) {
                if (statusEl) statusEl.innerText = 'Save failed (network error).';
            }
        }

        function sync() {
            const getVal = (id) => {
                let el = document.getElementById(id);
                if(!el) return null;
                if(el.type === 'checkbox') return el.checked;
                if(el.type === 'number' || el.type === 'range') return parseFloat(el.value);
                return el.value;
            };

            // Safely update any display fields only if the source exists
            const setValText = (valId, srcId) => {
                const valEl = document.getElementById(valId);
                const srcEl = document.getElementById(srcId);
                if (valEl && srcEl) valEl.innerText = srcEl.value;
            };
            setValText('val_rds', 'rds_level');
            setValText('val_pilot', 'pilot_level');
            const genEl = document.getElementById('genlock_offset');
            const valOffset = document.getElementById('val_offset');
            if (genEl && valOffset) valOffset.innerText = genEl.value;

            let data = {
                device_in_idx: getVal('dev_in'),
                device_out_idx: getVal('dev_out'),
                passthrough: getVal('passthrough'),
                genlock: getVal('genlock'),
                genlock_offset: getVal('genlock_offset'),
                rds_level: getVal('rds_level'),
                pilot_level: getVal('pilot_level'),
                pi: getVal('pi'), pty: getVal('pty'), tp: getVal('tp'), ta: getVal('ta'), ms: getVal('ms'),
                di_stereo: getVal('di_stereo'), di_head: getVal('di_head'), di_comp: getVal('di_comp'), di_dyn: getVal('di_dyn'), en_af: getVal('en_af'), af_list: getVal('af_list'),
                ps_dynamic: getVal('ps_dynamic'), ps_centered: getVal('ps_centered'),
                rt_text: getVal('rt_text'), rt_manual_buffers: getVal('rt_manual_buffers'), rt_cycle_ab: getVal('rt_cycle_ab'),
                rt_a: getVal('rt_a'), rt_b: getVal('rt_b'), rt_mode: getVal('rt_mode'),
                rt_cycle: getVal('rt_cycle'), rt_centered: getVal('rt_centered'), rt_cr: getVal('rt_cr'),
                rt_cycle_time: getVal('rt_cycle_time'),
                rt_ab_cycle_count: getVal('rt_ab_cycle_count'),
                
                // New RT+
                rt_plus_format_a: getVal('rt_plus_format_a'),
                rt_plus_format_b: getVal('rt_plus_format_b'),
                en_rt_plus: getVal('en_rt_plus'),
                
                ptyn: getVal('ptyn'), en_ptyn: getVal('en_ptyn'), ptyn_centered: getVal('ptyn_centered'),
                ecc: getVal('ecc'), lic: getVal('lic'), tz_offset: getVal('tz_offset'), en_ct: getVal('en_ct'), en_id: getVal('en_id'),
                ps_long_32: getVal('ps_long_32'), en_lps: getVal('en_lps'), lps_centered: getVal('lps_centered'), lps_cr: getVal('lps_cr'),
                en_dab: getVal('en_dab'), dab_channel: getVal('dab_channel'),
                dab_eid: getVal('dab_eid'), dab_mode: getVal('dab_mode'), dab_es_flag: getVal('dab_es_flag'),
                dab_sid: getVal('dab_sid'), dab_variant: getVal('dab_variant'),
                rds_freq: getVal('rds_freq'),
                group_sequence: getVal('group_sequence'), scheduler_auto: getVal('scheduler_auto')
            };
            socket.emit('update', data);
        }

        function togglePower() {
            running = !running;
            updatePwr();
            if(running) {
                socket.emit('control', { 
                    action: 'start', 
                    dev_in: document.getElementById('dev_in').value, 
                    dev_out: document.getElementById('dev_out').value 
                });
            } else {
                socket.emit('control', { action: 'stop' });
            }
        }
        
        // Initialize cycle controls on load
        updateCycleControls();

        setInterval(() => {
             let hasInput = document.getElementById('dev_in').value != "-1";
             let gl = document.getElementById('genlock');
             if(!hasInput) {
                 if(!gl.disabled) { gl.checked = false; gl.disabled = true; gl.parentElement.classList.add('opacity-50'); sync(); }
             } else {
                 if(gl.disabled) { gl.disabled = false; gl.parentElement.classList.remove('opacity-50'); }
             }

             // Disable pilot slider when pass-through is active and an input device is present
             const pt = document.getElementById('passthrough');
             const pilotSlider = document.getElementById('pilot_level');
             const pilotStatus = document.getElementById('pilot_status');
             if (pilotSlider && pt) {
                 const pilotDisabled = hasInput && pt.checked;
                 if (pilotDisabled) {
                     if (!pilotSlider.disabled) { pilotSlider.disabled = true; pilotSlider.parentElement.classList.add('opacity-50'); if (pilotStatus) pilotStatus.innerText = 'Disabled (Pass-through)'; }
                 } else {
                     if (pilotSlider.disabled) { pilotSlider.disabled = false; pilotSlider.parentElement.classList.remove('opacity-50'); if (pilotStatus) pilotStatus.innerText = 'Enabled'; }
                 }
             }

               // Update cycle controls visibility regularly
               updateCycleControls();
        }, 1000);
    </script>
</body>
</html>
"""


if __name__ == "__main__":
    load_config()
    get_valid_devices(force_refresh=True)
    get_valid_input_devices(force_refresh=True)
    auto_start_if_enabled()
    parser = argparse.ArgumentParser(description="FM-Meister: composite MPX + RDS")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    if args.port:
        server_config["port"] = args.port
    default_port = 5052 if sys.platform == "darwin" else 5002
    port = server_config.get("port") or default_port
    socketio.run(app, host="0.0.0.0", port=port, debug=False)
