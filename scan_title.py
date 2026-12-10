from __future__ import annotations
import sys
import time

import argparse
import base64
import io
import json
import logging
import math
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from functools import lru_cache
from itertools import product
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

import cv2
import ezdxf
import numpy as np
import pyperclip
from rapidocr_onnxruntime import RapidOCR
from spellchecker import SpellChecker
from ezdxf.enums import TextEntityAlignment



def _resource_path(filename: str) -> Path:
    if getattr(sys, "frozen", False):
        exe_local = Path(sys.executable).resolve().parent / filename
        if exe_local.is_file():
            return exe_local
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / filename
            if bundled.is_file():
                return bundled
    return Path(__file__).resolve().with_name(filename)


try:
    from spatial_table_slicer import (
        crop_boundaries_band,
        find_missing_boundary_legs,
        slice_boundaries_table,
        splice_spatial_boundaries_into_text,
    )
except ImportError:
    crop_boundaries_band = None  # type: ignore[assignment]
    find_missing_boundary_legs = None  # type: ignore[assignment]
    slice_boundaries_table = None  # type: ignore[assignment]
    splice_spatial_boundaries_into_text = None  # type: ignore[assignment]


try:
    from full_page_tiler import tile_scan_image
except ImportError:
    tile_scan_image = None  # type: ignore[assignment]

try:
    from title_zone_cropper import extract_title_zones
except ImportError:
    extract_title_zones = None  # type: ignore[assignment]

DEFAULT_PORT = 8765
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_TEXT_BYTES = 2 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "qwen3.5:4b")
MAX_VISION_IMAGE_EDGE = 1152
_OCR_ENGINE: RapidOCR | None = None
_OCR_DEBUG = os.environ.get("TITLE_OCR_DEBUG", "").lower() in {"1", "true", "yes"}
if _OCR_DEBUG:
    logging.basicConfig(level=logging.DEBUG)
_TITLE_WORDS = frozenset(
    """
    ADJOINING ADJACENT ADJUDICATION AFFIDAVIT ALONG ANNOTATED ANNOTATION
    APPURTENANT APPROVED AREA ASSIGNMENT AUTHORITY BARANGAY BARRIO BEGINNING BLOCK
    BOUNDARIES BOUNDARY BOUNDED BUILDING CADASTRAL CANCELLED CAVEAT CERTIFICATE
    CERTIFIED CITY CLAIM COMMENCING CONDOMINIUM CONTAINING CONTRACT CONVEYANCE
    ADDRESS ABOVE ADJOINING ATTY BELOW CITIZENS CONC CONCERNED CONTINUED
    CMS CORNERS COPY CORNER CYL DECREES DECREE DEED DEGREE DEGREES DEFINED
    DEPUTY DESCRIPTION DESCRIBED DECLINATION DISTANCE DONATION DUPLICATE
    DUE EASEMENT EAST EIGHTH ENCUMBRANCE ENCUMBRANCES ENTERED ENTRY EXECUTED EXECUTORS
    EXPIRED FAVOR FIFTH FINALLY FOLLOWS FORECLOSURE FOURTH FRACTION GEODETIC
    GOVERNMENT GRANT HEIRS HECTARE HECTARES IDENTIFIED IN INSTRUMENT INTEREST
    INTERIOR INTERSECTION ISLAND ISSUED JUDGMENT LAND LASTLY LEASE LESS LIEN
    LINE LINES LOCATED LOT MARKED MEASUREMENT MEMORANDUM MERIDIAN METER METERS
    METRE METRES MINUTE MINUTES MONS MONUMENT MORE MORTGAGE MUNICIPALITY NEXT NORTH
    NORTHERN NOTARIZED NOTARY OF ON ORIGINAL OWNER OWNERSHIP PAGE PARCEL PARTY PATENT
    PERIMETER PERPENDICULAR PETITION PLAN PLOTTED POBLACION POINT PORTION
    PROPERTIES PROPERTY PROVISIONS
    PRIMARY PROVINCE PROVISION PUBLIC PUROK RECORDS REFERENCE REGISTER REGISTERED
    REGISTRAR REGISTRATION REGISTRY RELEASE RIGHT RIGHTS ROAD SALE SECOND
    SECONDARY SECTION SEGMENT SEVENTH SITIO SITUATED SIXTH SOUTH SOUTHERN
    SPOUSE SPOUSES SQUARE STATION SUBDIVISION SUBSISTING SURVEY TAX TECHNICAL
    TENANTS THENCE THEREFORE THIRD TITLE TO TOTALLY TRANSACTION TRANSFER
    TRAVERSE VIRTUE VOLUME VICINITY VILLAGE
    VOLUNTARY WAY WEST WESTERN WHEREAS WITH WITNESS ZERO ONE TWO THREE FOUR
    FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN
    HEREOF SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY THIRTY FORTY FIFTY SIXTY
    SEVENTY EIGHTY NINETY HUNDRED THOUSAND
    """.split()
)
_OCR_VALID_WORDS = _TITLE_WORDS | {
    "DEG",
    "PCS",
    "PSD",
    "PSU",
    "CAD",
    "PLS",
    "LRA",
    "TCT",
    "OCT",
    "M",
    "SQM",
    "BLK",
    "NO",
    "BLLM",
    "BBM",
    "MBM",
    "PRS",
    "DENR",
    "CENRO",
    "SUBD",
    "BRGY",
    "MUN",
    "ROW",
    "NW",
    "NE",
    "SW",
    "SE",
    "N",
    "S",
    "E",
    "W",
}
# Province names are the one place vocabulary a Philippine land title always
# carries, so they double as a repair target when a letter was scanned as a
# digit (BATANGA6 -> BATANGAS).
_PHILIPPINE_PLACES = frozenset(
    """
    ABRA AGUSAN AKLAN ALBAY ANTIQUE APAYAO AURORA BASILAN BATAAN BATANES
    BATANGAS BENGUET BILIRAN BOHOL BUKIDNON BULACAN CAGAYAN CAMARINES CAMIGUIN
    CAPIZ CATANDUANES CAVITE CEBU COTABATO DAVAO DINAGAT EASTERN GUIMARAS
    IFUGAO ILOCOS ILOILO ISABELA KALINGA LAGUNA LANAO LEYTE MAGUINDANAO
    MARINDUQUE MASBATE MINDANAO MINDORO MISAMIS MOUNTAIN NEGROS NORTHERN NUEVA
    OCCIDENTAL ORIENTAL PALAWAN PAMPANGA PANGASINAN QUEZON QUIRINO RIZAL
    ROMBLON SAMAR SARANGANI SIQUIJOR SORSOGON SULTAN SULU SURIGAO TARLAC
    ZAMBALES ZAMBOANGA
    """.split()
)
_OCR_WORD_PATTERN = re.compile(r"\b[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*\b")
_OCR_CONFUSABLES = str.maketrans(
    {
        "0": "O",
        "1": "I",
        "2": "Z",
        "3": "E",
        "4": "A",
        "5": "S",
        "6": "G",
        "7": "T",
        "8": "B",
        "9": "G",
    }
)
# Letters a scanning engine habitually swaps for one another. They are given a
# lower substitution cost so a faint or broken glyph still matches the word it
# was meant to be (MUNICIPALJTY -> MUNICIPALITY) instead of staying unreadable.
_OCR_CONFUSION_PAIRS = (
    ("A", "4"),
    ("B", "6"),
    ("B", "8"),
    ("C", "E"),
    ("C", "O"),
    ("D", "O"),
    ("E", "3"),
    ("E", "C"),
    ("F", "T"),
    ("G", "6"),
    ("G", "9"),
    ("G", "C"),
    ("H", "N"),
    ("I", "1"),
    ("I", "L"),
    ("J", "I"),
    ("L", "1"),
    ("M", "N"),
    ("N", "M"),
    ("O", "0"),
    ("O", "Q"),
    ("P", "R"),
    ("Q", "O"),
    ("R", "P"),
    ("S", "5"),
    ("T", "7"),
    ("T", "F"),
    ("U", "V"),
    ("V", "U"),
    ("Z", "2"),
)
_OCR_CONFUSION_NEIGHBOURS: dict[str, frozenset[str]] = {}
for _confused_left, _confused_right in _OCR_CONFUSION_PAIRS:
    _OCR_CONFUSION_NEIGHBOURS[_confused_left] = frozenset(
        {_confused_right}
    ) | _OCR_CONFUSION_NEIGHBOURS.get(_confused_left, frozenset())
    _OCR_CONFUSION_NEIGHBOURS[_confused_right] = frozenset(
        {_confused_left}
    ) | _OCR_CONFUSION_NEIGHBOURS.get(_confused_right, frozenset())
_SHORT_TITLE_WORDS = frozenset(
    {"A", "AN", "AND", "AS", "AT", "BY", "IN", "INTO", "IS", "NO", "OF", "ON", "ONTO", "THE", "THEM", "THEN", "TO"}
)
_MEASUREMENT_CONFUSABLES = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "Q": "0",
        "q": "0",
        "I": "1",
        "l": "1",
        "Z": "2",
        "z": "2",
        "S": "5",
        "s": "5",
        "G": "6",
        "g": "6",
        "B": "8",
        "b": "8",
    }
)
_SURVEY_PLAN_CODE_RE = re.compile(
    r"\b(?P<prefix>PSD|PCS|CAD|PLS|PSU|FLS|CSD|BSD)\s*[-\u2013\u2014]\s*"
    r"(?P<tail>\d[A-Z0-9]*(?:\s*[-\u2013\u2014]\s*[A-Z0-9]+)*)(?![A-Z0-9])",
    re.IGNORECASE,
)
_SURVEY_PLAN_IDENTIFIER_RE = re.compile(
    r"^(?:PSD|PCS|CAD|PLS|PSU|FLS|CSD|BSD|GSS|MSI|LRC)-"
    r"[A-Z0-9]+(?:-[A-Z0-9]+)*$",
    re.IGNORECASE,
)
_HYPHENATED_IDENTIFIER_RE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)+$", re.IGNORECASE)
_GLUED_IDENTIFIER_PROSE_WORDS = frozenset(
    {"LINE", "POINT", "LOT", "BLOCK", "BLK", "CORNER", "PAGE"}
)
# Letters a trailing or embedded OCR digit usually stands for.
_DIGIT_LETTER_HINTS = {
    "0": "O",
    "1": "IL",
    "2": "Z",
    "3": "E",
    "4": "A",
    "5": "S",
    "6": "SG",
    "7": "T",
    "8": "B",
    "9": "G",
}
_BEARING_PATTERN = re.compile(
    r"(?<![A-Z0-9])"
    r"(?P<ns>NORTH|SOUTH|N|S)\.?\s*"
    r"(?:"
    r"(?P<deg>[0-9IlOoQqZzSsGgBb]{1,2})\s*(?:°|º|deg(?:rees?)?\.?|d\.?|o\.?)(?![A-Za-z])\s*"
    r"(?:(?P<minutes>[0-9IlOoQqZzSsGgBb]{1,2})\s*"
    r"(?:"
    r"(?:['`´‘’′]|min(?:utes?)?\.?)\s*(?:(?P<seconds>[0-9IlOoQqZzSsGgBb]{1,2}(?:\.[0-9]+)?)\s*(?:[\"″”]|sec(?:onds?)?\.?)?\s*)?"
    r"|"
    r"(?P<sec_only_quote>[\"″”])\s*"
    r"|"
    r"(?:\s+(?P<seconds2>[0-9IlOoQqZzSsGgBb]{1,2}(?:\.[0-9]+)?)\s*(?:[\"″”]|sec(?:onds?)?\.?)?\s*)?"
    r"))?"
    r"|"
    r"(?P<hdeg>[0-9]{1,2})\s*[-:]\s*(?P<hmin>[0-9]{1,2})(?:\s*[-:]\s*(?P<hsec>[0-9]{1,2}(?:\.[0-9]+)?))?\s*"
    r"|"
    r"(?P<sdeg>[0-9]{1,2})\s+(?P<smin>[0-9]{1,2})(?:\s*['`´‘’′])?(?:\s+(?P<ssec>[0-9]{1,2}(?:\.[0-9]+)?)(?:\s*[\"″”])?)?\s+"
    r")"
    r"(?P<ew>EAST|WEST|E|W)\.?(?:[a-z](?![A-Za-z]))?(?![A-Z])",
    re.IGNORECASE,
)
_DUE_BEARING_PATTERN = re.compile(
    r"\bDUE\s+(?P<dir>NORTH|SOUTH|EAST|WEST|N|S|E|W)\b\.?",
    re.IGNORECASE,
)
_DISTANCE_PATTERN = re.compile(
    r"(?<![A-Z0-9./-])"
    r"(?=[0-9OoIlQqZzSsGgBb]*[0-9])"
    r"(?P<value>(?:[0-9OoIlQqZzSsGgBb]{1,3}(?:,[0-9OoIlQqZzSsGgBb]{3})+|[0-9OoIlQqZzSsGgBb]+)"
    r"(?:[.,][0-9OoIlQqZzSsGgBb]+)?)\s*"
    r"(?P<unit>meters?|metres?|mts?\.?|mtrs?\.?|m\.?)(?![A-Z])",
    re.IGNORECASE,
)
_SPELLCHECKER = SpellChecker(language="en", distance=2)
_PHRASE_REPAIRS = (
    (
        re.compile(r"\b(?:Tand|Iand|1and)\s+Registration\s+Authority\b", re.IGNORECASE),
        "Land Registration Authority",
    ),
    (
        re.compile(r"\bTransfer\s+Certificate\s*of\s*Title\b", re.IGNORECASE),
        "Transfer Certificate of Title",
    ),
    (
        re.compile(r"\bDepartment\s*of\s*Justice\b", re.IGNORECASE),
        "Department of Justice",
    ),
    (re.compile(r"\bITIS\s+HEREBY\b", re.IGNORECASE), "It is hereby"),
    (re.compile(r"\bmun[a-z.]*\s+of\b", re.IGNORECASE), "Municipality of"),
    (re.compile(r"\bProvince\s*of\b", re.IGNORECASE), "Province of"),
    (re.compile(r"\bAparcel\s+of\s*1and\b", re.IGNORECASE), "A parcel of land"),
    (
        re.compile(r"\b(?:mabdivislon|mabdivis[a-z]*)\s+plan\b", re.IGNORECASE),
        "subdivision plan",
    ),
    (
        re.compile(r"\b(?:conteining|contaning|containing)\s+an\s+area\s+of\b", re.IGNORECASE),
        "containing an area of",
    ),
    (
        re.compile(r"\b(?:thenoe|thoace|thcnce|thence|therence|theence|tnence|thoxco|thoxc|thonco|thonce)\b", re.IGNORECASE),
        "thence",
    ),
    (
        re.compile(
            r"\bthe\s+N(?=\s+(?:due\s+)?(?:[NS]\.?\s*\d|NORTH|SOUTH|EAST|WEST))",
            re.IGNORECASE,
        ),
        "thence",
    ),
    (
        re.compile(
            r"\b(?:thereon|thereto|therein)\b"
            r"(?=\s+(?:due\s+)?(?:N|S|NORTH|SOUTH|EAST|WEST)\b)",
            re.IGNORECASE,
        ),
        "thence",
    ),
    (
        re.compile(
            r"\b(?:Read|R0ad|Roacl)\s+(?=(?:Lot|Let|L0t|1ot)\b|\d)",
            re.IGNORECASE,
        ),
        "Road ",
    ),
    (
        re.compile(r"\b(?:Let|L0t|1ot|Lo1)\s+(?=[0-9])", re.IGNORECASE),
        "Lot ",
    ),
    (re.compile(r"([EW])\.{2,}", re.IGNORECASE), r"\1."),
    (re.compile(r"\bth\s*=\s*ce\b", re.IGNORECASE), "thence"),
    (re.compile(r"\bto\s+oint\b", re.IGNORECASE), "to point"),
    (re.compile(r"\b(?:poimts|polnts|po1nts)\b", re.IGNORECASE), "points"),
    (re.compile(r"\b(?:po1nt|polnt|pofnt)\b", re.IGNORECASE), "point"),
    (re.compile(r"\bpro\s*ert(?:ie|ee|lee)s?\s+of\b", re.IGNORECASE), "properties of"),
    (re.compile(r"\b(?:aun[d]?r?d+)\s+(?=seventy|sevny)", re.IGNORECASE), "HUNDRED "),
    (re.compile(r"\bsevny\b", re.IGNORECASE), "SEVENTY"),
    (re.compile(r"\bs[o0]t[7t]e\s+met\s*rs\b", re.IGNORECASE), "SQUARE METERS"),
    (re.compile(r"\b(?:poblaelon|poblaclon|poblclon)\b", re.IGNORECASE), "Poblacion"),
    (re.compile(r"\b(?:sltuate|sltuated|situatd)\b", re.IGNORECASE), "situated"),
    (re.compile(r"\blong\s+1ine\b", re.IGNORECASE), "along line"),
    (re.compile(r"\bdalong1inn\b", re.IGNORECASE), "along line"),
    (re.compile(r"\balong\s+(?:fine|1ine|l1ne|f1ne)\b", re.IGNORECASE), "along line"),
    (re.compile(r"\ba1ong\s*(?:1ine|line|fine)\b", re.IGNORECASE), "along line"),
    (re.compile(r"\ba1ong\b", re.IGNORECASE), "along"),
    (re.compile(r"\blin\s+(\d+)\s*by\b", re.IGNORECASE), r"line \1 by"),
    (re.compile(r"\bportion\s+ol\s+lot\b", re.IGNORECASE), "portion of Lot"),
    (
        re.compile(
            r"\b(?:thenc[ea]?|thenee|thenoe|thance|thcnce|thense)\b",
            re.IGNORECASE,
        ),
        "thence",
    ),
    (
        re.compile(
            r"\b(?:thereafte|thereafier|thereafler|therealter|thereaiter)\b",
            re.IGNORECASE,
        ),
        "thereafter",
    ),
    (
        re.compile(
            r"\b(?:beg[i1l]nn[i1l]ng|beglnning|begimin[gq]|begiming)\b",
            re.IGNORECASE,
        ),
        "beginning",
    ),
    (
        re.compile(r"\b(?:commenc[i1l]ng|commenclng|comrnencing)\b", re.IGNORECASE),
        "commencing",
    ),
    (
        re.compile(r"\b(?:conteining|containlng|contalning|containning)\b", re.IGNORECASE),
        "containing",
    ),
    (
        re.compile(r"\b(?:memorand[a-z]{0,2}m|memorandurn)\b", re.IGNORECASE),
        "memorandum",
    ),
    (
        re.compile(
            r"\b(?:mun[i1l]c[i1l]pal[i1l]ty|munieipality|municipallty)\b",
            re.IGNORECASE,
        ),
        "municipality",
    ),
    (
        re.compile(r"\b(?:certif[i1l]cate|certiflcate)\b", re.IGNORECASE),
        "certificate",
    ),
    (
        re.compile(r"\b(?:boundar[i1l]es|boundarles)\b", re.IGNORECASE),
        "boundaries",
    ),
    (
        re.compile(r"\b(?:adjoin[i1l]ng|adjolning)\b", re.IGNORECASE),
        "adjoining",
    ),
    (
        re.compile(r"\b(?:dlstance|distarce|dist ance)\b", re.IGNORECASE),
        "distance",
    ),
    (
        re.compile(r"\b(?:situatd|sltuated|situatecl)\b", re.IGNORECASE),
        "situated",
    ),
    (re.compile(r"\b1and\b", re.IGNORECASE), "land"),
    (
        re.compile(
            r"\b(thence|thereafter|next|finally|lastly|then)(?=[NS]\s*\.?\s*\d)",
            re.IGNORECASE,
        ),
        r"\1 ",
    ),
    (re.compile(r"\bto\s*point(?=\d)", re.IGNORECASE), "to point "),
    (
        re.compile(r"\bto\s*point\b", re.IGNORECASE),
        "to point",
    ),
    (
        re.compile(r"\bpoint\s*of\s*beginning\b", re.IGNORECASE),
        "point of beginning",
    ),
    (re.compile(r"\bB[t7]?LM\b"), "BLLM"),
    (re.compile(r"\bB[E8]M(?=\s+NO\.?\s*\d)", re.IGNORECASE), "BBM"),
    (re.compile(r"\b(LOT\s+)Z(?=\d)", re.IGNORECASE), r"\g<1>2"),
    (
        re.compile(
            r"\b((?:Lot|Blk\.?|Block)\s+[0-9]+)-1-([0-9]+(?:-[A-Z0-9]+)*)",
            re.IGNORECASE,
        ),
        r"\1-I-\2",
    ),
)
_PLACE_NAME_PATTERNS = (
    re.compile(
        r"\b(?:BARANGAY|BRGY\.?|BARRIO|BO\.?|DISTRICT|DIST\.?|MUNICIPALITY|CITY|PROVINCE|POBLACION|SITIO|PUROK|VILLAGE)"
        r"\s*(?:,\s*|\s+)(?:OF\s+)?([A-Z][A-Z .'-]*?)"
        r"(?=\s+\b(?:MUNICIPALITY|CITY|PROVINCE)\b|[,;.\n]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:SITUATED|LOCATED)\s+IN\s+(?:THE\s+)?([A-Z][A-Z .'-]*?)"
        r"(?=\s+\b(?:MUNICIPALITY|CITY|PROVINCE)\b|[,;.\n]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([A-Z][A-Z'-]+)\s+(?=(?:CITY|MUNICIPALITY|PROVINCE)\b)",
        re.IGNORECASE,
    ),
)
for _title_word in _TITLE_WORDS | _PHILIPPINE_PLACES:
    _SPELLCHECKER.word_frequency.add(_title_word.lower())


def _edit_distance(left: str, right: str, limit: int) -> int:
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[column - 1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _ocr_edit_cost(left: str, right: str, limit: float) -> float:
    """Edit distance where look-alike letters are cheap, everything else is not."""
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = [float(index) for index in range(len(right) + 1)]
    for row, left_char in enumerate(left, start=1):
        current = [float(row)]
        for column, right_char in enumerate(right, start=1):
            if left_char == right_char:
                substitution = 0.0
            elif right_char in _OCR_CONFUSION_NEIGHBOURS.get(left_char, frozenset()):
                substitution = 0.35
            else:
                substitution = 1.0
            current.append(
                min(
                    current[column - 1] + 1.0,
                    previous[column] + 1.0,
                    previous[column - 1] + substitution,
                )
            )
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


@lru_cache(maxsize=8192)
def _closest_title_word(word: str) -> str | None:
    if len(word) < 5:
        return None
    max_cost = 1.0 if len(word) < 12 else 2.0
    matches = sorted(
        (_ocr_edit_cost(word, candidate, max_cost), candidate)
        for candidate in _TITLE_WORDS
    )
    matches = [match for match in matches if match[0] <= max_cost]
    if not matches:
        return None
    if len(matches) > 1 and abs(matches[0][0] - matches[1][0]) < 0.01:
        return None
    return matches[0][1]


def _apply_ocr_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original.islower():
        return replacement.lower()
    if original.istitle():
        return replacement.title()
    return replacement


@lru_cache(maxsize=4096)
def _split_glued_title_words(token: str, depth: int = 0) -> str | None:
    """Split a word the scanner ran together, e.g. BEGINNINGAT into BEGINNING AT."""
    if len(token) < 4 or depth >= 10:
        return None
    # Longest first so ANAREA is read as AN AREA, not N AREA.
    for index in range(len(token) - 1, 0, -1):
        left, right = token[:index], token[index:]
        if left not in _OCR_VALID_WORDS and left not in _SHORT_TITLE_WORDS:
            continue
        if right in _OCR_VALID_WORDS or right in _SHORT_TITLE_WORDS:
            return f"{left} {right}"
        rest = _split_glued_title_words(right, depth + 1)
        if rest:
            return f"{left} {rest}"
    return None


_COMPASS_WORDS = frozenset({"N", "S", "E", "W", "NW", "NE", "SW", "SE"})
# Words a fused token must start with before a Title-case token is split; without
# this a lone surname such as INANDAN would come apart as IN AND AN.
_GLUE_CUES = frozenset(
    {
        "ALONG",
        "BARANGAY",
        "BEGINNING",
        "BEING",
        "BLLM",
        "BOUNDED",
        "COMMENCING",
        "CONTAINING",
        "FROM",
        "LINE",
        "LINES",
        "LOCATED",
        "LOT",
        "MARKED",
        "MUNICIPALITY",
        "POINT",
        "PROPERTIES",
        "PROPERTY",
        "PROVINCE",
        "SITUATED",
        "THENCE",
        "THEREAFTER",
    }
)


def _allows_glue_split(original: str) -> bool:
    """Splitting is only trusted on lower/all-caps text or after a known cue."""
    if not original.istitle():
        return True
    return any(original.upper().startswith(cue) for cue in _GLUE_CUES)


def _split_cue_prefix_and_name(original: str) -> str | None:
    """Split a cue phrase fused to a following proper name (bypropertiesofJuana)."""
    for index in range(len(original) - 3, 1, -1):
        if not original[index].isupper():
            continue
        left, right = original[:index], original[index:]
        if not right[1:].islower():
            continue
        upper_left = left.upper()
        pieces = (
            upper_left
            if len(upper_left) < 4
            and (upper_left in _OCR_VALID_WORDS or upper_left in _SHORT_TITLE_WORDS)
            else _split_glued_title_words(upper_left)
        )
        if pieces:
            return f"{_apply_split_case(left, pieces)} {right}"
    return None


def _apply_split_case(original: str, split: str) -> str:
    """Give each piece of a split word the case it had in the scanned token."""
    lowered = original.lower()
    position = 0
    rebuilt: list[str] = []
    for piece in split.split():
        index = lowered.find(piece.lower(), position)
        if index < 0:
            return split
        raw = original[index : index + len(piece)]
        position = index + len(piece)
        if piece.upper() in _COMPASS_WORDS:
            rebuilt.append(piece.upper())
        elif raw.isupper() or (raw[:1].isupper() and raw[1:].islower()):
            rebuilt.append(raw)
        elif raw.islower():
            rebuilt.append(piece.lower())
        else:
            rebuilt.append(piece)
    return " ".join(rebuilt)


def _split_glued_identifier(token: str) -> str | None:
    """Rejoin a word and an identifier the scanner fused (line1-2byLot10)."""
    if _SURVEY_PLAN_IDENTIFIER_RE.fullmatch(token):
        return None
    if (
        "-" in token
        and any(character.isdigit() for character in token)
        and _HYPHENATED_IDENTIFIER_RE.fullmatch(token)
    ):
        prefix = re.match(r"(?P<word>[A-Za-z]+)(?=\d)", token)
        word = prefix.group("word") if prefix else ""
        is_glued_prose = (
            word.upper() in _GLUED_IDENTIFIER_PROSE_WORDS
            and (word.islower() or word.istitle())
        )
        if not is_glued_prose:
            return None

    boundary = r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])"
    if not re.search(boundary, token):
        return None
    pieces = re.sub(boundary, " ", token).split()
    if len(pieces) < 2:
        return None
    return " ".join(
        _correct_unknown_word(piece) if piece.isalpha() else piece
        for piece in pieces
    )


def _correct_unknown_word(original: str) -> str:
    """Repair one scanned word using the title/MOE vocabulary and letter confusions."""
    if not any(character.isalpha() for character in original):
        return original

    upper = original.upper()
    if upper in _OCR_VALID_WORDS or upper in _SHORT_TITLE_WORDS:
        return original
    if upper.endswith("S") and upper[:-1] in _OCR_VALID_WORDS:
        return original
    if original.isalpha() and len(original) <= 5 and original.lower() in _SPELLCHECKER:
        return original

    letters = upper.translate(_OCR_CONFUSABLES)
    if letters != upper and letters in _OCR_VALID_WORDS:
        return _apply_ocr_case(original, letters)

    # A faint scan can flip the case of one inner letter (RosaRio).
    if (
        not original.startswith("Mc")
        and original[0].isupper()
        and re.search(r"[a-z][A-Z]", original)
        and sum(character.isupper() for character in original) <= 2
        and sum(character.islower() for character in original) >= 3
    ):
        return original.lower().capitalize()

    # A letter at the edge of a word can be read as a digit (BATANGA6).
    if original[-1].isdigit() and original[:-1].isalpha():
        for letter in _DIGIT_LETTER_HINTS.get(original[-1], ""):
            candidate = original[:-1] + letter
            if candidate.upper() in _OCR_VALID_WORDS:
                return _apply_ocr_case(original, candidate)
            if candidate.upper() in _PHILIPPINE_PLACES:
                return candidate.title() if original[0].isupper() else candidate.upper()

    # A space lost between a word and a number or identifier (line1-2byLot10).
    if not letters.isalpha():
        fused = _split_glued_identifier(original)
        return fused if fused else original

    if _allows_glue_split(original):
        named = _split_cue_prefix_and_name(original)
        if named:
            return named
        glued = _split_glued_title_words(letters)
        if glued:
            return _apply_split_case(original, glued)

    match = _closest_title_word(letters)
    if match:
        return _apply_ocr_case(original, match)

    if original.islower():
        suggestion = _SPELLCHECKER.correction(original)
        if (
            suggestion
            and suggestion != original
            and _edit_distance(original, suggestion, 1) <= 1
        ):
            return suggestion
    return original


def _measurement_digits(value: str) -> str:
    return value.translate(_MEASUREMENT_CONFUSABLES)


def _normalize_survey_plan_codes(text: str) -> str:
    def normalize(match: re.Match[str]) -> str:
        tail = re.sub(r"\s*[-\u2013\u2014]\s*", "-", match.group("tail"))
        return f"{match.group('prefix')}-{_measurement_digits(tail)}"

    return _SURVEY_PLAN_CODE_RE.sub(normalize, text)


def _normalize_bearing(match: re.Match[str]) -> str:
    raw_deg = match.group("deg") or match.group("hdeg") or match.group("sdeg") or ""
    raw_min = match.group("minutes") or match.group("hmin") or match.group("smin") or "00"
    raw_sec = match.group("seconds") or match.group("seconds2") or match.group("hsec") or match.group("ssec") or "00"
    degree_text = _measurement_digits(raw_deg)
    minute_text = _measurement_digits(raw_min)
    second_text = _measurement_digits(raw_sec)
    try:
        degree_value = int(degree_text)
        minute_value = int(minute_text)
        second_value = float(second_text)
    except ValueError:
        return match.group()

    if (
        degree_value > 90
        or minute_value >= 60
        or second_value >= 60
        or (degree_value == 90 and (minute_value or second_value))
    ):
        return match.group()

    ns = "N" if match.group("ns").upper().startswith("N") else "S"
    ew = "E" if match.group("ew").upper().startswith("E") else "W"
    seconds_whole, separator, seconds_fraction = second_text.partition(".")
    seconds_text = seconds_whole.zfill(2)
    if separator:
        seconds_text += separator + seconds_fraction
    return (
        f"{ns}. {degree_text.zfill(2)} deg. "
        f"{minute_text.zfill(2)}' {seconds_text}\" {ew}."
    )


def _normalize_due_bearing(match: re.Match[str]) -> str:
    direction = match.group("dir").upper()
    mapping = {
        "NORTH": "N. 00 deg. 00' 00\" E.",
        "N": "N. 00 deg. 00' 00\" E.",
        "SOUTH": "S. 00 deg. 00' 00\" W.",
        "S": "S. 00 deg. 00' 00\" W.",
        "EAST": "N. 90 deg. 00' 00\" E.",
        "E": "N. 90 deg. 00' 00\" E.",
        "WEST": "S. 90 deg. 00' 00\" W.",
        "W": "S. 90 deg. 00' 00\" W.",
    }
    return mapping.get(direction, match.group())


def _normalize_distance(match: re.Match[str]) -> str:
    value = _measurement_digits(match.group("value"))
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        value = value.replace(",", "")
    elif re.fullmatch(r"\d+[.,]\d+", value):
        value = value.replace(",", ".")
    elif not re.fullmatch(r"\d+", value):
        return match.group()
    return f"{value} m."


def _normalize_bearings_and_distances(text: str) -> str:
    text = text.translate(
        str.maketrans({
            "`": "'",
            "´": "'",
            "‘": "'",
            "’": "'",
            "′": "'",
            "″": '"',
            "”": '"',
            "“": '"',
        })
    )
    # Fix double periods after compass letters (E.. -> E., W.. -> W.)
    text = re.sub(r"([EW])\.{2,}", r"\1.", text, flags=re.IGNORECASE)
    # Fix classic OCR upside-down W -> M at the end of a bearing before a distance
    text = re.sub(
        r"(\b(?:NORTH|SOUTH|[NS])\.?\s*[0-9IlOo]{1,2}\s*)(?:doc|dor|dog|dot|deq|dcg|cleg)\.?(\s*[0-9IlOo])",
        r"\1deg.\2",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(\b[NS]\.?\s*\d{1,2}\s*(?:°|º|deg(?:rees?)?\.?|d\.?)\s*\d{1,2}\s*['!`´‘’′]?(?:\s*\d{1,2}(?:\.\d+)?\s*\"?)?\s+)[MNH]\.?(\s*,?\s*[\"'`]?\d)",
        r"\1W.\2",
        text,
        flags=re.IGNORECASE,
    )
    text = _DUE_BEARING_PATTERN.sub(_normalize_due_bearing, text)
    text = _BEARING_PATTERN.sub(_normalize_bearing, text)
    text = re.sub(r"([EW]\.)(?=[0-9OoIlSsBb])", r"\1 ", text, flags=re.IGNORECASE)
    return _DISTANCE_PATTERN.sub(_normalize_distance, text)


# Title tables print a row's bearing, its area/distance and its point number in
# separate columns joined by dot leaders. The scanner reads the leaders as a
# run of periods, so they must go before bearings and distances are matched.
_DOT_LEADER_RE = re.compile(r"[.\u00b7\u2022\u2026_](?:\s*[.\u00b7\u2022\u2026_]){2,}")
# The recognizer occasionally returns full-width punctuation and digits.
_FULLWIDTH_TRANSLATION = str.maketrans(
    {
        "\uff08": "(",
        "\uff09": ")",
        "\uff1a": ":",
        "\uff1b": ";",
        "\uff0c": ",",
        "\uff0e": ".",
        "\uff0d": "-",
        "\uff0f": "/",
        "\uff05": "%",
        "\uff02": '"',
        "\u2019": "'",
        "\u201d": '"',
        **{chr(0xFF10 + digit): str(digit) for digit in range(10)},
    }
)


def _strip_scan_artifacts(text: str) -> str:
    """Remove dot leaders and the spacing damage they leave behind."""
    text = _strip_markdown_formatting(text)
    text = text.translate(_FULLWIDTH_TRANSLATION)
    text = re.sub(
        r"\b((?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|IGPSI|AP|AS|RS|SP|CN|VS|BS|CS|TS|NR|IL|SI))\s*-\s*\r?\n\s*(?=[A-Z]?\d)",
        r"\1-",
        text,
        flags=re.IGNORECASE,
    )
    text = _rejoin_wrapped_identifiers(text)
    text = _DOT_LEADER_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\|\s*", " | ", text)
    text = re.sub(r"\s+([,;:.!?])", r"\1", text)
    return text


def _strip_markdown_formatting(text: str) -> str:
    """Remove common Markdown wrappers without changing their enclosed text."""
    text = re.sub(r"(?m)^[ \t]*```[A-Za-z0-9_-]*[ \t]*\r?$", "", text)
    text = re.sub(r"\*\*([\s\S]*?)\*\*", r"\1", text)
    text = re.sub(r"__([\s\S]*?)__", r"\1", text)
    text = re.sub(
        r"(?m)(^|[ \t([{])\*[ \t]*([^*\r\n]*?\S)[ \t]*\*(?=$|[ \t)\]},.;:!?])",
        r"\1\2",
        text,
    )
    text = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", text)
    return text


def _dedupe_ocr_lines(text: str) -> str:
    # Drop consecutive duplicates and repeated boilerplate without deleting valid repeated legs or distances.
    measure_re = re.compile(
        r"(?:\bthence\b|\b\d{1,3}\s*[-–—]\s*\d{1,3}\b|"
        r"\b[NS]\.?\s*\d{1,2}\s*(?:deg|°|º|d|[-:])|"
        r"\b\d+(?:\.\d+)?\s*(?:m\.?|mts?\.?|meters?)\b|"
        r"^\s*\d+(?:\.\d+)?\s*$)",
        re.IGNORECASE,
    )
    seen_non_measure: set[str] = set()
    kept: list[str] = []
    prev_key = ""
    for line in text.splitlines():
        key = re.sub(r"[^a-z0-9]+", " ", line.lower()).strip()
        if not key:
            continue
        if key == prev_key:
            continue
        is_measure = bool(measure_re.search(line))
        if not is_measure and key in seen_non_measure:
            continue
        if not is_measure:
            seen_non_measure.add(key)
        prev_key = key
        kept.append(line.strip())
    return "\n".join(kept)

def correct_title_ocr_text(text: str) -> str:
    text = _strip_scan_artifacts(text)
    text = re.sub(r"#\s*[o0]\.?\s*(?=\d)", "No. ", text)
    text = re.sub(r"\bNo\.(?=\d)", "No. ", text)
    text = re.sub(r"\bLOCATD(?=IN)", "LOCATED", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(LOCATED|SITUATED)IN",
        lambda match: match.group(1) + " IN ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(MUNICIPALITY|PROVINCE|CITY|BARANGAY|POBLACION|SITIO|PUROK|VILLAGE)OF",
        r"\1 OF ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(BARANGAY|POBLACION|SITIO|PUROK|VILLAGE)(?=[A-Z])",
        r"\1 ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bATTHE(?=[A-Z])", "AT THE ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bITIS(?=HEREBY)", "IT IS ", text, flags=re.IGNORECASE)
    text = re.sub(r"(TRANSFER)(?=CERTIFICATE)", r"\1 ", text, flags=re.IGNORECASE)
    text = re.sub(r"(CERTIFICATE)(?=OF)", r"\1 ", text, flags=re.IGNORECASE)
    text = re.sub(r"(DEPARTMENT)(?=OF)", r"\1 ", text, flags=re.IGNORECASE)
    text = re.sub(r"(REGISTRATION)(?=AUTHORITY)", r"\1 ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"([A-Z0-9])(?=[NS]\d{1,2}(?:DEG|D))",
        r"\1 ",
        text,
        flags=re.IGNORECASE,
    )

    def apply_repair(match: re.Match[str], value: str) -> str:
        repaired = match.expand(value)
        original = match.group()
        letters = [character for character in original if character.isalpha()]
        if not letters:
            return repaired
        if all(character.isupper() for character in letters):
            return repaired.upper()
        if all(character.islower() for character in letters):
            return repaired.lower()
        if original.istitle():
            return repaired.title()
        # Faint scans mix cases inside one word (ADJOlNING); follow the case that
        # dominates the original instead of dropping the whole word to lower case.
        if sum(character.isupper() for character in original) > sum(
            character.islower() for character in original
        ):
            return repaired.upper()
        return repaired

    for pattern, replacement in _PHRASE_REPAIRS:
        text = pattern.sub(
            lambda match, value=replacement: apply_repair(match, value),
            text,
        )
    text = re.sub(
        r"\bpoint\s+(\d+)\s*(?=thence\b)",
        lambda match: f"point {match.group(1)} ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"([,;.])(?=[A-Za-z(])", r"\1 ", text)
    text = re.sub(r"\)(?=[A-Za-z0-9])", ") ", text)
    text = re.sub(r"\s*&\s*", " & ", text)
    text = re.sub(r"(?<=[A-Za-z])\(", " (", text)
    text = re.sub(r"(?<=[A-Za-z.]),(?=\d)", ", ", text)
    text = re.sub(r'(?<=[A-Za-z])"', ' "', text)
    text = _normalize_bearings_and_distances(text)
    text = _normalize_survey_plan_codes(text)

    place_mentions = [
        match
        for pattern in _PLACE_NAME_PATTERNS
        for match in pattern.finditer(text)
    ]
    protected_name_spans = [match.span(1) for match in place_mentions]
    place_name_tokens = {
        token.group().lower()
        for mention in place_mentions
        for token in re.finditer(r"[A-Za-z]+", mention.group(1))
    }

    def correct_word(match: re.Match[str]) -> str:
        original = match.group()
        is_place_name = any(
            match.start() < end and match.end() > start
            for start, end in protected_name_spans
        )
        if is_place_name:
            if not original.isalpha():
                if original[-1].isdigit() and original[:-1].isalpha():
                    for letter in _DIGIT_LETTER_HINTS.get(original[-1], ""):
                        variant = original[:-1] + letter
                        if variant.lower() in place_name_tokens:
                            return variant.title() if original[0].isupper() else variant
                        if variant.upper() in _PHILIPPINE_PLACES:
                            return variant.title() if original[0].isupper() else variant.upper()
                return original
            if original.lower() in _SPELLCHECKER:
                return original
            suggestion = _SPELLCHECKER.correction(original.lower())
            if (
                suggestion
                and suggestion in _SPELLCHECKER
                and suggestion in place_name_tokens
                and _edit_distance(original.lower(), suggestion, 1) == 1
            ):
                if original.isupper():
                    return suggestion.upper()
                return suggestion.title()
            return original
        return _correct_unknown_word(original)

    return _dedupe_ocr_lines(_OCR_WORD_PATTERN.sub(correct_word, text))


_BOUNDING_CLAUSE_START_RE = re.compile(
    r"\b(?:bounded\s+)?on\s+the\s+"
    r"(?P<compass>NE|NW|SE|SW|NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|"
    r"NORTH|SOUTH|EAST|WEST|N|S|E|W)\.?(?=\s|[,;:]|$)",
    re.IGNORECASE,
)
_THENCE_LEG_RE = re.compile(
    r"\b(?:thence|thereafter|next|finally|lastly|then|following)\s*,?\s*"
    r"(?:along\s+[^,;]{1,40},?\s*)?"
    r"(?P<ns>NORTH|SOUTH|N|S)\.?\s*(?P<deg>\d{1,2})\s*(?:(?:deg(?:rees?)?\.?|d\.?|°|º|o(?=\s|\d))\s*|[-:]\s*)?"
    r"(?:(?P<minutes>\d{1,2}(?:\.\d+)?)\s*(?:['′`´]|min(?:utes?)?\.?)?\s*(?:[-:]\s*)?)?"
    r"(?:(?P<seconds>\d{1,2}(?:\.\d+)?)\s*(?:[\"″]|sec(?:onds?)?\.?)?\s*)?"
    r"(?P<ew>EAST|WEST|E|W)\.?\s*[,;:\"'`]*\s*"
    r"(?:(?:for\s+)?(?:a\s+)?distance\s+of\s+)?"
    r"(?P<distance>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\.?\s*"
    r"(?:(?:meters?|metres?|mts?\.?|mtrs?\.?|m\.?)(?![A-Z]))?"
    r"(?:\s*,?\s*(?:more\s+or\s+less|along\s+[^,;]{1,40})\s*,?)*"
    r"(?:\s+to\s+(?P<target>(?:the\s+)?(?:point|corner|cor\.?|pt\.?)\s*(?:marked\s*)?(?:of\s+)?(?:the\s+)?(?:beginning|[\"'\u201c\u201d]?\s*\d+[\"'\u201c\u201d]?)))?",
    re.IGNORECASE,
)


_PAGE_MARKER_RE = re.compile(r"^\s*---[^\r\n]*---\s*$", re.MULTILINE)
_DESCRIPTION_BOUNDARY_RE = re.compile(
    r"\b(?:beginning|commencing|starting)\s+at\b"
    r"|\bmemorandum\s+of\s+encumbrances?\b",
    re.IGNORECASE,
)


def _primary_description_block(cleaned: str) -> str:
    """Keep only the page group that owns the lot's technical description.

    A title package normally holds one or more title pages plus a Memorandum of
    Encumbrances, and sometimes additional annotated descriptions. The browser
    joins every page into one text, so un-grouped ``thence`` lines from an
    encumbrance page would otherwise be plotted as extra lot boundaries. Pages
    are split at their ``--- filename (Page N) ---`` markers, continuation pages
    that do not start a fresh description stay with the previous group, and the
    group carrying the most traversed legs is used for plotting.
    """
    parts = _PAGE_MARKER_RE.split(cleaned)
    if len(parts) <= 1:
        return cleaned

    groups: list[list[str]] = []
    current: list[str] = []
    for part in parts:
        if not part.strip():
            continue
        if current and _DESCRIPTION_BOUNDARY_RE.search(part):
            groups.append(current)
            current = []
        current.append(part)
    if current:
        groups.append(current)

    if len(groups) <= 1:
        return cleaned

    scored = [
        (len(_THENCE_LEG_RE.findall("\n".join(group))), index, group)
        for index, group in enumerate(groups)
    ]
    best_legs, _, best_group = max(scored, key=lambda item: (item[0], -item[1]))
    if best_legs == 0:
        return cleaned
    return "\n".join(best_group)


def _target_number(target: str) -> int | None:
    lowered = target.lower()
    if "beginning" in lowered:
        return 1
    match = re.search(r"\d+", lowered)
    return int(match.group()) if match else None


def _same_course(left: dict[str, object], right: dict[str, object]) -> bool:
    fields = ("ns", "deg", "minutes", "seconds", "ew", "distance")
    return all(left[field] == right[field] for field in fields)


def _dedupe_legs(legs: list[dict[str, object]]) -> list[dict[str, object]]:
    """Drop a leg the scanner reported twice with the same course and distance."""
    kept: list[dict[str, object]] = []
    for leg in legs:
        duplicate = False
        for earlier in kept:
            if not _same_course(earlier, leg):
                continue
            earlier_target = _target_number(str(earlier["target"]))
            target = _target_number(str(leg["target"]))
            if (
                earlier_target is None
                or target is None
                or abs(earlier_target - target) <= 1
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(leg)
    return kept


def _leg_azimuth(leg: dict[str, object]) -> float:
    angle = (
        float(leg["deg"])
        + float(leg["minutes"]) / 60.0
        + float(leg["seconds"]) / 3600.0
    )
    if leg["ns"] == "S":
        angle = 180.0 - angle
    if leg["ew"] == "W":
        angle = 360.0 - angle
    return angle % 360.0


def _traverse_closure(legs: list[dict[str, object]]) -> float:
    dx = 0.0
    dy = 0.0
    for leg in legs:
        azimuth = math.radians(_leg_azimuth(leg))
        distance = float(leg["distance"])
        dx += distance * math.sin(azimuth)
        dy += distance * math.cos(azimuth)
    return math.hypot(dx, dy)


def _traverse_area(legs: list[dict[str, object]]) -> float:
    x = 0.0
    y = 0.0
    points = [(0.0, 0.0)]
    for leg in legs:
        azimuth = math.radians(_leg_azimuth(leg))
        distance = float(leg["distance"])
        x += distance * math.sin(azimuth)
        y += distance * math.cos(azimuth)
        points.append((x, y))
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _flip_compass(value: str) -> str:
    return {"N": "S", "S": "N", "E": "W", "W": "E"}[value]


def _traverse_self_intersects(legs: list[dict[str, object]]) -> bool:
    if len(legs) < 4:
        return False
    x = 0.0
    y = 0.0
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    for leg in legs[:-1]:
        azimuth = math.radians(_leg_azimuth(leg))
        distance = float(leg["distance"])
        x += distance * math.sin(azimuth)
        y += distance * math.cos(azimuth)
        pts.append((x, y))
    n = len(pts)

    def orient(
        a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
    ) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = pts[j], pts[(j + 1) % n]
            o1, o2 = orient(a1, a2, b1), orient(a1, a2, b2)
            o3, o4 = orient(b1, b2, a1), orient(b1, b2, a2)
            if ((o1 > 1e-9 and o2 < -1e-9) or (o1 < -1e-9 and o2 > 1e-9)) and (
                (o3 > 1e-9 and o4 < -1e-9) or (o3 < -1e-9 and o4 > 1e-9)
            ):
                return True
    return False




_OCR_DIGIT_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "0": ("6", "8", "9"),
    "1": ("7", "4"),
    "2": ("7", "3"),
    "3": ("5", "8", "2"),
    "4": ("1", "9"),
    "5": ("3", "6", "8"),
    "6": ("0", "5", "8"),
    "7": ("1", "2"),
    "8": ("3", "5", "6", "0"),
    "9": ("0", "4", "8"),
}


def _has_hairpin_spike_check(legs: list[dict[str, object]]) -> bool:
    if len(legs) < 3:
        return False
    dirs: list[tuple[float, float]] = []
    for leg in legs:
        rad = math.radians(_leg_azimuth(leg))
        dirs.append((math.sin(rad), math.cos(rad)))
    n = len(dirs)
    for i in range(n):
        ax, ay = dirs[i]
        bx, by = dirs[(i + 1) % n]
        if ax * bx + ay * by < -0.985:
            return True
    return False


def _bearing_from_vector(dx: float, dy: float) -> dict[str, object] | None:
    dist = math.hypot(dx, dy)
    if not math.isfinite(dist) or dist < 1e-6:
        return None
    az = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    if az < 90.0:
        ns, ew, q = "N", "E", az
    elif az < 180.0:
        ns, ew, q = "S", "E", 180.0 - az
    elif az < 270.0:
        ns, ew, q = "S", "W", az - 180.0
    else:
        ns, ew, q = "N", "W", 360.0 - az
    total_sec = round(q * 3600.0)
    deg = total_sec // 3600
    rem = total_sec % 3600
    mins = rem // 60
    secs = rem % 60
    return {
        "ns": ns,
        "deg": int(deg),
        "minutes": f"{mins:02d}",
        "seconds": f"{secs:02d}",
        "ew": ew,
        "distance": f"{dist:.2f}",
    }


def _repair_single_leg_universal(
    legs: list[dict[str, object]],
    stated_area: float | None = None,
) -> list[dict[str, object]]:
    # Stage 1: Visual OCR digit swaps. Stage 2: Exact single-leg closing vector from the other N-1 legs.
    if len(legs) < 3 or any(leg.get("ew") is None for leg in legs):
        return legs
    perim = sum(float(leg["distance"]) for leg in legs) or 1.0
    tol = max(0.08, perim * 0.005)
    base_err = _traverse_closure(legs)
    base_area = _traverse_area(legs)
    base_area_ok = (
        stated_area is None
        or (stated_area > 0 and abs(base_area - stated_area) / stated_area <= 0.04)
    )
    if (
        base_err <= tol
        and base_area_ok
        and not _traverse_self_intersects(legs)
        and not _has_hairpin_spike_check(legs)
    ):
        return legs

    best_digit: tuple[float, list[dict[str, object]]] | None = None
    for idx, leg in enumerate(legs):
        try:
            orig_dist = float(leg["distance"])
        except (TypeError, ValueError):
            continue
        dist_str = f"{orig_dist:.2f}"
        digit_positions = [pos for pos, ch in enumerate(dist_str) if ch.isdigit()]
        dist_candidates: set[float] = set()
        for p1 in digit_positions:
            for alt1 in _OCR_DIGIT_CONFUSIONS.get(dist_str[p1], ()):
                s1 = dist_str[:p1] + alt1 + dist_str[p1 + 1 :]
                dist_candidates.add(float(s1))
                for p2 in digit_positions:
                    if p2 <= p1:
                        continue
                    for alt2 in _OCR_DIGIT_CONFUSIONS.get(dist_str[p2], ()):
                        s2 = s1[:p2] + alt2 + s1[p2 + 1 :]
                        dist_candidates.add(float(s2))

        for new_d in dist_candidates:
            if new_d <= 0 or new_d > 5000 or abs(new_d - orig_dist) < 1e-6:
                continue
            cand = [dict(item) for item in legs]
            cand[idx]["distance"] = f"{new_d:.2f}"
            if _traverse_self_intersects(cand) or _has_hairpin_spike_check(cand):
                continue
            err = _traverse_closure(cand)
            area = _traverse_area(cand)
            area_ok = (
                stated_area is None
                or (stated_area > 0 and abs(area - stated_area) / stated_area <= 0.03)
            )
            if err <= tol and err < base_err * 0.25 and area_ok:
                score = err * 100.0 + (abs(area - stated_area) if stated_area else 0.0)
                if best_digit is None or score < best_digit[0]:
                    best_digit = (score, cand)

        for field, max_val in (("deg", 90), ("minutes", 59)):
            try:
                orig_val = int(leg[field])
            except (TypeError, ValueError):
                continue
            val_str = f"{orig_val:02d}"
            for pos in (0, 1):
                for alt in _OCR_DIGIT_CONFUSIONS.get(val_str[pos], ()):
                    new_val = int(val_str[:pos] + alt + val_str[pos + 1 :])
                    if new_val > max_val or new_val == orig_val:
                        continue
                    cand = [dict(item) for item in legs]
                    cand[idx][field] = f"{new_val:02d}" if field == "minutes" else new_val
                    if _traverse_self_intersects(cand) or _has_hairpin_spike_check(cand):
                        continue
                    err = _traverse_closure(cand)
                    area = _traverse_area(cand)
                    area_ok = (
                        stated_area is None
                        or (stated_area > 0 and abs(area - stated_area) / stated_area <= 0.03)
                    )
                    if err <= tol and err < base_err * 0.25 and area_ok:
                        score = err * 100.0 + (abs(area - stated_area) if stated_area else 0.0)
                        if best_digit is None or score < best_digit[0]:
                            best_digit = (score, cand)

    if best_digit is not None:
        return best_digit[1]

    vecs = [
        (
            float(l["distance"]) * math.sin(math.radians(_leg_azimuth(l))),
            float(l["distance"]) * math.cos(math.radians(_leg_azimuth(l))),
        )
        for l in legs
    ]
    total_dx = sum(v[0] for v in vecs)
    total_dy = sum(v[1] for v in vecs)

    best_res: tuple[float, list[dict[str, object]]] | None = None
    for idx, orig in enumerate(legs):
        need_dx = vecs[idx][0] - total_dx
        need_dy = vecs[idx][1] - total_dy
        solved = _bearing_from_vector(need_dx, need_dy)
        if not solved:
            continue
        solved_dist = float(solved["distance"])
        if solved_dist < 0.1 or solved_dist > 10000:
            continue
        orig_dist = float(orig["distance"])
        orig_az = _leg_azimuth(orig)
        solved_az = _leg_azimuth(solved)
        ang_diff = abs(((solved_az - orig_az + 180.0) % 360.0) - 180.0)
        dist_rel = abs(solved_dist - orig_dist) / max(orig_dist, solved_dist, 1.0)

        variants: list[tuple[str, dict[str, object], float]] = []
        if ang_diff <= 1.5:
            v_dist = dict(orig)
            v_dist["distance"] = f"{solved_dist:.2f}"
            variants.append(("distance", v_dist, 0.0))
        if dist_rel <= 0.03 or abs(solved_dist - orig_dist) <= 0.15:
            v_bear = dict(orig)
            v_bear.update({k: solved[k] for k in ("ns", "deg", "minutes", "seconds", "ew")})
            variants.append(("bearing", v_bear, 0.5))
        v_both = dict(orig)
        v_both.update(solved)
        variants.append(("both", v_both, 1.5))

        for mode, rep_leg, penalty in variants:
            cand = [dict(item) for item in legs]
            cand[idx] = rep_leg
            if _traverse_self_intersects(cand) or _has_hairpin_spike_check(cand):
                continue
            err = _traverse_closure(cand)
            if err > max(0.15, perim * 0.008):
                continue
            area = _traverse_area(cand)
            area_pct = (
                abs(area - stated_area) / stated_area * 100.0
                if (stated_area is not None and stated_area > 0)
                else None
            )
            if area_pct is not None and area_pct > 3.5:
                continue

            dist_edits = _edit_distance(f"{orig_dist:.2f}", f"{float(rep_leg['distance']):.2f}", 4)
            deg_edits = _edit_distance(f"{int(orig['deg']):02d}", f"{int(rep_leg['deg']):02d}", 3)
            min_edits = _edit_distance(str(orig["minutes"]).zfill(2), str(rep_leg["minutes"]).zfill(2), 3)
            q_flips = int(orig["ns"] != rep_leg["ns"]) + int(orig["ew"] != rep_leg["ew"])

            plausible = False
            if mode == "distance":
                plausible = dist_edits <= 2 or (area_pct is not None and area_pct <= 1.5)
            elif mode == "bearing":
                plausible = (
                    (q_flips >= 1 and deg_edits == 0 and min_edits <= 1)
                    or (deg_edits + min_edits <= 2)
                    or (area_pct is not None and area_pct <= 1.5)
                )
            else:
                plausible = (
                    area_pct is not None
                    and area_pct <= 1.5
                    and (dist_edits <= 2 or (deg_edits + min_edits <= 2 and dist_rel <= 0.15))
                )
            if not plausible:
                continue

            score = (
                penalty
                + dist_edits * 1.2
                + deg_edits * 1.5
                + min_edits * 0.8
                + q_flips * 1.0
                + (area_pct or 0.0) * 2.0
                + err * 25.0
            )
            if best_res is None or score < best_res[0]:
                best_res = (score, cand)

    return best_res[1] if best_res is not None else legs


def _gen_single_leg_ocr_mutations(leg: dict[str, object]) -> list[dict[str, object]]:
    muts: list[dict[str, object]] = []
    ns = str(leg["ns"])
    ew = str(leg["ew"])
    for new_ns, new_ew in ((ns, "W" if ew == "E" else "E"), ("S" if ns == "N" else "N", ew)):
        c = dict(leg)
        c["ns"], c["ew"] = new_ns, new_ew
        muts.append(c)
    try:
        orig_d = float(leg["distance"])
    except (TypeError, ValueError):
        orig_d = 0.0
    if orig_d > 0:
        ds = f"{orig_d:.2f}"
        for p, ch in enumerate(ds):
            if ch.isdigit():
                for alt in _OCR_DIGIT_CONFUSIONS.get(ch, ()):
                    nd = float(ds[:p] + alt + ds[p + 1 :])
                    if 0.05 < nd <= 5000:
                        c = dict(leg)
                        c["distance"] = f"{nd:.2f}"
                        muts.append(c)
    for field, mx in (("deg", 90), ("minutes", 59)):
        try:
            ov = int(leg[field])
        except (TypeError, ValueError):
            continue
        vs = f"{ov:02d}"
        for p in (0, 1):
            for alt in _OCR_DIGIT_CONFUSIONS.get(vs[p], ()):
                nv = int(vs[:p] + alt + vs[p + 1 :])
                if nv <= mx and nv != ov:
                    c = dict(leg)
                    c[field] = f"{nv:02d}" if field == "minutes" else nv
                    muts.append(c)
    return muts


def _repair_two_leg_ocr_digits(
    legs: list[dict[str, object]],
    stated_area: float | None = None,
) -> list[dict[str, object]]:
    # Jointly heal TWO simultaneous single-slip OCR errors (e.g. 1 digit slip + 1 quadrant flip)
    # strictly guarded by tight closure AND <= 1.5% stated-area match.
    if (
        len(legs) < 4
        or len(legs) > 12
        or not stated_area
        or stated_area <= 0
        or any(leg.get("ew") is None for leg in legs)
    ):
        return legs
    perim = sum(float(l["distance"]) for l in legs) or 1.0
    tol = max(0.08, perim * 0.004)
    base_err = _traverse_closure(legs)
    base_area = _traverse_area(legs)
    if (
        base_err <= tol
        and abs(base_area - stated_area) / stated_area <= 0.03
        and not _traverse_self_intersects(legs)
        and not _has_hairpin_spike_check(legs)
    ):
        return legs

    orig_vecs = [
        (
            float(l["distance"]) * math.sin(math.radians(_leg_azimuth(l))),
            float(l["distance"]) * math.cos(math.radians(_leg_azimuth(l))),
        )
        for l in legs
    ]
    tot_dx = sum(v[0] for v in orig_vecs)
    tot_dy = sum(v[1] for v in orig_vecs)

    mut_vecs: list[list[tuple[dict[str, object], float, float]]] = []
    for i, l in enumerate(legs):
        ox, oy = orig_vecs[i]
        items: list[tuple[dict[str, object], float, float]] = []
        for m in _gen_single_leg_ocr_mutations(l):
            r = math.radians(_leg_azimuth(m))
            d = float(m["distance"])
            items.append((m, d * math.sin(r) - ox, d * math.cos(r) - oy))
        mut_vecs.append(items)

    best: tuple[float, list[dict[str, object]]] | None = None
    n = len(legs)
    for i in range(n):
        for j in range(i + 1, n):
            for mi, dix, diy in mut_vecs[i]:
                rem_x = tot_dx + dix
                rem_y = tot_dy + diy
                for mj, djx, djy in mut_vecs[j]:
                    err = math.hypot(rem_x + djx, rem_y + djy)
                    if err > tol or err >= base_err * 0.25:
                        continue
                    cand = [dict(item) for item in legs]
                    cand[i] = mi
                    cand[j] = mj
                    if _traverse_self_intersects(cand) or _has_hairpin_spike_check(cand):
                        continue
                    area = _traverse_area(cand)
                    area_pct = abs(area - stated_area) / stated_area * 100.0
                    if area_pct <= 1.5:
                        score = err * 100.0 + area_pct * 10.0
                        if best is None or score < best[0]:
                            best = (score, cand)
    return best[1] if best is not None else legs


def _repair_leg_directions(
    legs: list[dict[str, object]],
    stated_area: float | None = None,
) -> list[dict[str, object]]:
    """Correct a compass letter the scan read backwards (N for S, E for W).

    A real traverse closes on its point of beginning. If the read legs leave a
    large gap, the smallest set of single compass flips that closes the loop is
    accepted, but only when it closes tightly and the resulting area still
    matches the area printed on the title.
    """
    if len(legs) < 3:
        return legs
    error = _traverse_closure(legs)
    if error <= 0.75:
        return legs

    options = [
        (index, field)
        for index in range(len(legs))
        for field in ("ns", "ew")
    ]
    flip_sets = [(option,) for option in options] + [
        (first, second)
        for position, first in enumerate(options)
        for second in options[position + 1 :]
    ]

    best: tuple[tuple[int, float], list[dict[str, object]]] | None = None
    for flip_set in flip_sets:
        candidate = [dict(leg) for leg in legs]
        for index, field in flip_set:
            candidate[index][field] = _flip_compass(str(candidate[index][field]))
        if _traverse_self_intersects(candidate):
            continue
        # Round so numerically identical solutions keep the earliest, smallest
        # flip (the earlier leg is the one trusted when the title is symmetric).
        key = (len(flip_set), round(_traverse_closure(candidate), 2))
        if best is None or key < best[0]:
            best = (key, candidate)

    if best is None:
        return legs
    (_, candidate_error), candidate = best
    if candidate_error > 0.5 or candidate_error * 5 > error:
        return legs
    if stated_area:
        area = _traverse_area(candidate)
        if area <= 0 or abs(area - stated_area) / stated_area > 0.08:
            return legs
    return candidate


def _is_adjoining_reference(flat: str, start: int) -> bool:
    """True when a lot/plan match sits inside a ``... by <owner>`` clause."""
    prefix = flat[max(0, start - 60):start]
    return bool(re.search(r"\bby\b[^;.]{0,55}$", prefix, re.IGNORECASE))


def _deduplicate_repeated_paragraphs(text: str) -> str:
    paragraphs = re.split(r"(?:\r?\n\s*){2,}", text)
    seen: set[str] = set()
    unique: list[str] = []
    for paragraph in paragraphs:
        normalized = re.sub(r"\s+", " ", paragraph).strip().casefold()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(paragraph.strip())
    return "\n\n".join(unique)


def _is_non_plottable_tax_declaration(text: str) -> bool:
    if "TAX DECLARATION OF REAL PROPERTY" not in text.upper():
        return False
    bearing = re.compile(
        r"\b[NS]\s*\.?\s*\d{1,3}\s*(?:deg(?:rees?)?\.?|°)"
        r"\s*\d{0,2}\s*['\u2032]?\s*\d{0,2}\s*[\"\u2033]?\s*[EW]\b",
        re.IGNORECASE,
    )
    return len(bearing.findall(text)) < 3


_ETITLE_LINE_ID_RE = re.compile(
    r"^\s*\|?\s*(?:(?:LINE|CORNER|COR\.?|PT\.?)\s*)?"
    r"(?P<start>\d{1,3})\s*(?:[-–—]|to|\|)\s*(?P<end>\d{1,3})(?=\s|\||$)\s*\|?\s*(?P<body>.*)$",
    re.IGNORECASE,
)
_ETITLE_BOUNDARY_ID_RE = re.compile(
    r"^\s*\|?\s*(?:(?:LINES?|CORNERS?|COR\.?|PT\.?)\s*)?"
    r"(?P<points>\d{1,3}(?:\s*(?:[-–—]|to)\s*\d{1,3})+)(?=\s|\||$)\s*\|?\s*(?P<body>.*)$",
    re.IGNORECASE,
)
_ETITLE_DIR_TOKEN = (
    r"(?:NORTH\s*[- ]?\s*WEST|NORTH\s*[- ]?\s*EAST|SOUTH\s*[- ]?\s*WEST|SOUTH\s*[- ]?\s*EAST|"
    r"NORTHWEST|NORTHEAST|SOUTHWEST|SOUTHEAST|NORTH|SOUTH|EAST|WEST|N\.?W\.?|N\.?E\.?|S\.?W\.?|S\.?E\.?|N|S|E|W)"
)
_ETITLE_DIR_PREFIX_RE = re.compile(
    rf"^(?P<dirs>{_ETITLE_DIR_TOKEN}\.?(?:\s*(?:,|&|/|AND)\s*{_ETITLE_DIR_TOKEN}\.?)*)\s+(?P<adj>.+)$",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_TABULAR_HEADER_RE = re.compile(
    r"\b(?:LINES?|CORNERS?|COURSES?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\s*\|?\s*DISTANCES?(?:\s*\([^)]*\))?",
    re.IGNORECASE,
)


def _join_plan_number_wraps(text: str) -> str:
    return re.sub(
        r"\b((?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|IGPSI|AP|AS|RS|SP|CN|VS|BS|CS|TS|NR|IL|SI))\s*-\s*\r?\n\s*(?=[A-Z]?\d)",
        r"\1-",
        text,
        flags=re.IGNORECASE,
    )


def _clean_table_line(line: str) -> str:
    stripped = line.strip()
    if _MD_TABLE_SEP_RE.match(stripped):
        return ""
    # Strip outer Markdown table pipes while preserving internal column pipes
    if stripped.startswith("|"):
        stripped = stripped[1:].strip()
    if stripped.endswith("|"):
        stripped = stripped[:-1].strip()
    return stripped


def _split_inline_table_rows(block: str) -> str:
    """Break flattened single-line tables into separate rows before parsing."""
    text = block
    text = re.sub(
        r"(?<!\n)\s+(?=\bTO\s+(?:CORNER|COR\.?|PT\.?)\s*1\b)",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    # Break before inline "1-2 N. 72 deg...", "2-3 S. 17...", "1-2 NW LOT..."
    text = re.sub(
        r"[ \t]+(?=(?:LINES?\s+)?\d{1,3}(?:\s*[-–—]\s*\d{1,3})+\s*\|?\s*(?:NORTH|SOUTH|EAST|WEST|NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|NE|NW|SE|SW|DUE\s+[NSEW]|[NS]\.?\s*\d))",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _tabular_rows(block: str) -> list[str]:
    rows: list[str] = []
    expanded = _split_inline_table_rows(block)
    for raw_line in expanded.splitlines():
        stripped = _clean_table_line(raw_line)
        if not stripped or re.match(
            r"^(?:(?:LINES?|CORNERS?|COURSES?|FROM)\s*\|?\s*(?:TO\s*\|?\s*)?(?:BEARINGS?|DIRECTIONS?)|TO\s+(?:CORNER|COR\.?|PT\.?)\s*\d+|(?:TIE|BLLM|BBM|BEM|MBM|T\.P\.)[^|]*\|?\s*1\b)",
            stripped,
            re.IGNORECASE,
        ):
            continue
        if _ETITLE_BOUNDARY_ID_RE.match(stripped) or _ETITLE_LINE_ID_RE.match(stripped):
            rows.append(stripped)
        elif rows:
            rows[-1] += " " + stripped
    return rows


def _tabular_area_value(text: str) -> float | None:
    match = re.search(
        r"\bAREA\s*[:=]\s*([^\r\n]+)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    numbers = re.findall(r"\d[\d,]*(?:\.\d+)?", match.group(1))
    if not numbers:
        return None
    try:
        return float(numbers[-1].replace(",", ""))
    except ValueError:
        return None


def _parse_tabular_leg(row: str) -> dict[str, object] | None:
    line_match = _ETITLE_LINE_ID_RE.match(row)
    if not line_match:
        return None
    raw_body = line_match.group("body").strip()
    body = _normalize_bearings_and_distances(raw_body)
    columns = [column.strip() for column in body.split("|") if column.strip()]
    bearing_text = columns[0] if len(columns) >= 2 else body

    # Handle bare cardinal words inside a table cell (e.g. "1-2 | EAST | 20.00")
    cardinal_cell = re.fullmatch(r"(?:DUE\s+)?(NORTH|SOUTH|EAST|WEST|N|S|E|W)\.?", bearing_text.strip(), re.IGNORECASE)
    if cardinal_cell:
        bearing_text = _normalize_due_bearing(
            re.match(r"(?P<dir>.*)", cardinal_cell.group(1))  # type: ignore[arg-type]
        )

    bearing_match = _BEARING_PATTERN.search(bearing_text)
    ew: str | None = None
    if bearing_match:
        ns = "N" if bearing_match.group("ns").upper().startswith("N") else "S"
        raw_deg = bearing_match.group("deg") or bearing_match.group("hdeg") or bearing_match.group("sdeg") or "0"
        raw_min = bearing_match.group("minutes") or bearing_match.group("hmin") or bearing_match.group("smin") or "00"
        raw_sec = bearing_match.group("seconds") or bearing_match.group("seconds2") or bearing_match.group("hsec") or bearing_match.group("ssec") or "00"
        degree = _measurement_digits(raw_deg)
        minutes = _measurement_digits(raw_min)
        seconds = _measurement_digits(raw_sec)
        ew = "E" if bearing_match.group("ew").upper().startswith("E") else "W"
        bearing_end = bearing_match.end()
    else:
        incomplete = re.search(
            r"(?P<ns>NORTH|SOUTH|N|S)\.?\s*(?P<deg>\d{1,2})\s*"
            r"(?:deg(?:rees?)?\.?|d\.?|°|º)\s*"
            r"(?P<minutes>\d{1,2})\s*['`´‘’′]?(?:\s*\d{1,2}\s*\"?)?(?:\s+[A-Z]\.?)?",
            bearing_text,
            re.IGNORECASE,
        )
        if not incomplete:
            return None
        ns = incomplete.group("ns").upper()
        degree = incomplete.group("deg")
        minutes = incomplete.group("minutes")
        seconds = "00"
        bearing_end = incomplete.end()

    distance_text = columns[1] if len(columns) >= 2 else body[bearing_end:]
    distance_match = _DISTANCE_PATTERN.search(distance_text)
    if distance_match:
        distance = _measurement_digits(distance_match.group("value"))
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", distance):
            distance = distance.replace(",", "")
        elif "," in distance:
            distance = distance.replace(",", ".")
    else:
        numeric = re.search(r"(?<![\w.])(\d+(?:[.,]\d+)?)\b", distance_text)
        if not numeric:
            return None
        distance = numeric.group(1).replace(",", ".")
    try:
        if float(distance) <= 0:
            return None
    except ValueError:
        return None

    return {
        "ns": ns,
        "deg": int(degree),
        "minutes": minutes.zfill(2),
        "seconds": seconds.zfill(2),
        "ew": ew,
        "distance": distance,
        "target": line_match.group("end"),
    }


def _infer_tabular_quadrants(
    legs: list[dict[str, object]],
    area: float | None,
    issues: list[str] | None,
) -> list[dict[str, object]] | None:
    unknown = [index for index, leg in enumerate(legs) if leg["ew"] is None]
    if not unknown:
        return legs
    if len(unknown) > 6:
        if issues is not None:
            issues.append("The tabular traverse has too many unreadable quadrants to infer safely.")
        return None

    # Pass 1: Keep scanned N/S, try E/W.
    # Pass 2: If Pass 1 finds no closing solution, also test all 4 quadrants (N/S + E/W) on the unreadable leg(s).
    for allow_ns_flip in (False, True):
        if allow_ns_flip and len(unknown) > 4:
            break
        choices = (("N", "E"), ("N", "W"), ("S", "E"), ("S", "W")) if allow_ns_flip else ("E", "W")
        candidates: list[tuple[float, list[dict[str, object]]]] = []
        for combo in product(choices, repeat=len(unknown)):
            candidate = [dict(leg) for leg in legs]
            for index, choice in zip(unknown, combo):
                if allow_ns_flip:
                    candidate[index]["ns"] = choice[0]
                    candidate[index]["ew"] = choice[1]
                else:
                    candidate[index]["ew"] = choice
            if _traverse_self_intersects(candidate):
                continue
            closure = _traverse_closure(candidate)
            candidate_area = _traverse_area(candidate)
            if closure <= 0.5 and (
                area is None or (area > 0 and abs(candidate_area - area) / area <= 0.08)
            ):
                candidates.append((closure, candidate))
        candidates.sort(key=lambda result: result[0])
        if candidates and not (
            len(candidates) > 1
            and abs(candidates[0][0] - candidates[1][0]) < 0.01
            and candidates[0][1] != candidates[1][1]
        ):
            inferred = candidates[0][1]
            if issues is not None:
                for index in unknown:
                    issues.append(
                        f"Leg {index + 1} quadrant inferred as {inferred[index]['ns']}/{inferred[index]['ew']} from traverse closure and stated area."
                    )
            return inferred

    # Never throw away the entire parcel when a single leg's quadrant couldn't be proven:
    # default unknown E/W to W and flag it for manual review in the Boundary Legs table.
    fallback = [dict(leg) for leg in legs]
    for index in unknown:
        fallback[index]["ew"] = "W"
        if issues is not None:
            issues.append(
                f"Leg {index + 1} had an unreadable E/W quadrant; defaulted to W for review."
            )
    return fallback


def _strip_leaked_tie_leg(
    legs: list[dict[str, object]],
    issues: list[str] | None = None,
) -> list[dict[str, object]]:
    """Drop Leg 1 if it is a leaked tie line and the remaining legs already close."""
    if len(legs) < 4 or any(leg.get("ew") is None for leg in legs):
        return legs
    full_err = _traverse_closure(legs)
    tail = legs[1:]
    tail_err = _traverse_closure(tail)
    tail_perim = sum(float(leg["distance"]) for leg in tail)
    tail_tol = max(0.75, tail_perim * 0.015)
    first_dist = float(legs[0]["distance"])
    if (
        tail_err <= tail_tol
        and full_err > max(5.0, first_dist * 0.4)
        and full_err > tail_err * 5.0
    ):
        if issues is not None:
            issues.append(
                f"Removed a leaked tie line ({legs[0]['ns']}. {int(legs[0]['deg']):02d} deg. "
                f"{str(legs[0]['minutes']).zfill(2)}' {legs[0]['ew']}., {first_dist:.2f} m.) "
                f"from Leg 1 because the remaining {len(tail)} legs form a closed parcel "
                f"(closure {tail_err:.3f} m)."
            )
        return tail
    return legs


def _convert_tabular_etitle(
    text: str, issues: list[str] | None = None
) -> str | None:
    """Convert tabular Philippine land titles (LRA eTitles, GE tables, Markdown tables) into canonical prose."""
    normalized = _join_plan_number_wraps(text)
    normalized = normalized.translate(
        str.maketrans({"`": "'", "´": "'", "‘": "'", "’": "'", "′": "'"})
    )
    mother_text = re.split(
        r"\bMEMORANDUM\s+OF\s+ENCUMBRANCES\b",
        normalized,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    # Locate bearing table: either after a table header OR anywhere in mother_text if >= 3 line-ID rows exist
    line_header = _TABULAR_HEADER_RE.search(mother_text)
    if line_header:
        table_tail = re.split(
            r"\bAREA\s*[:=]|\bMEMORANDUM\s+OF\s+ENCUMBRANCES\b",
            mother_text[line_header.end() :],
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        leg_rows = _tabular_rows(table_tail)
    else:
        leg_rows = _tabular_rows(mother_text)

    parsed_legs: list[dict[str, object]] = []
    for row in leg_rows:
        row_id = _ETITLE_LINE_ID_RE.match(row)
        if row_id:
            start_pt = int(row_id.group("start"))
            end_pt = int(row_id.group("end"))
            if start_pt == 0 or start_pt == end_pt or (not parsed_legs and end_pt == 1):
                continue
        leg = _parse_tabular_leg(row)
        if leg is not None:
            parsed_legs.append(leg)
    # CRITICAL: Never return a header-only stub with < 3 legs; let prose/stream parser handle raw text!
    if len(parsed_legs) < 3:
        return None

    lot_match = re.search(
        r"\bLOT\s+(?:NO\.?\s*[:=]\s*(?:LOT\s+)?)?(?!NO\b)(?P<lot>[A-Z0-9][A-Z0-9-]*(?:\s*,\s*(?:Block|Blk\.?)\s+[A-Z0-9-]+)?)",
        mother_text,
        re.IGNORECASE,
    )
    plan_match = re.search(
        r"\b(?:PLAN\s*(?:NO\.?)?\s*[:=]\s*)?(?P<plan>(?:(?:\(LRA\)|LRA|\(LRC\)|LRC)\s*)?"
        r"(?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|IGPSI|AP|AS|RS|SP|CN|VS|BS|CS|TS|NR|IL|SI)\s*-\s*[A-Z]?\d+(?:\s*-\s*[A-Z0-9]+)*)",
        mother_text,
        re.IGNORECASE,
    )
    location_match = re.search(
        r"\bLOCATION\s*:\s*(?P<location>.*?)(?=\r?\n\s*(?:TCT\s+NO|LOT\s+NO|"
        r"PLAN\s+NO|AREA\s*[:=]|BOUNDARIES\s*:|TIE\s+POINT\s*:)|$)",
        mother_text,
        re.IGNORECASE | re.DOTALL,
    )
    location = location_match.group("location") if location_match else ""
    location = _PAGE_MARKER_RE.sub("", location)
    location = re.sub(r"\s+", " ", location).strip(" ,;.")
    location = re.sub(r"\bPage\s+No\.?\s*:\s*\d+\b", "", location, flags=re.IGNORECASE)
    location = re.sub(
        r"\(?continued\s+(?:on\s+next\s+page|from\s+page\s+\d+)\)?",
        "",
        location,
        flags=re.IGNORECASE,
    ).strip(" ,;.")
    header_parts: list[str] = []
    if lot_match:
        header_parts.append(f"Lot {lot_match.group('lot')}")
    if plan_match:
        plan = re.sub(r"\s*-\s*", "-", plan_match.group("plan"))
        plan = re.sub(r"\s+", " ", plan).strip()
        header_parts.append(f"Plan {plan}")
    if location:
        header_parts.append(f"Location: {location}")

    sections: list[str] = []
    tct_m = re.search(
        r"\b(?:TCT|OCT|CCT|CLOA|EP|KOT|KPT|TRANSFER\s+CERTIFICATE\s+OF\s+TITLE|ORIGINAL\s+CERTIFICATE\s+OF\s+TITLE|CONDOMINIUM\s+CERTIFICATE\s+OF\s+TITLE|CERTIFICATE\s+OF\s+LAND\s+OWNERSHIP\s+AWARD|EMANCIPATION\s+PATENT|(?:RESIDENTIAL\s+|AGRICULTURAL\s+|SPECIAL\s+|MISCELLANEOUS\s+)?(?:FREE|HOMESTEAD|SALES)\s+PATENT|KATIBAYAN\s+NG\s+(?:ORIHINAL\s+NA|PAGLILIPAT\s+NG)\s+TITULO|PATENT)\s*(?:NO\.?|BLG\.?|#)?\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{2,})",
        mother_text,
        re.IGNORECASE,
    )
    if tct_m:
        sections.append(f"TCT No.: {tct_m.group(1)}")
    owner_val = _extract_registered_owner(mother_text)
    if owner_val:
        sections.append(f"Owner: {owner_val}")
    if header_parts:
        sections.append(" | ".join(header_parts))
    boundaries_match = re.search(
        r"\bBOUNDARIES\s*:\s*(.*?)(?=\bTIE\s+POINT\s*:|"
        r"\b(?:LINES?|CORNERS?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\b|\bAREA\s*[:=]|"
        r"\bMEMORANDUM\s+OF\s+ENCUMBRANCES\b|$)",
        mother_text,
        re.IGNORECASE | re.DOTALL,
    )
    boundary_lines: list[str] = []
    if boundaries_match:
        for row in _tabular_rows(boundaries_match.group(1)):
            row_match = _ETITLE_BOUNDARY_ID_RE.match(row)
            if not row_match:
                continue
            pts_spec = re.sub(
                r"\s*(?:[-–—]|to)\s*",
                "-",
                row_match.group("points").strip(),
                flags=re.IGNORECASE,
            )
            body = row_match.group("body").strip()
            columns = [column.strip() for column in body.split("|") if column.strip()]
            if len(columns) >= 2:
                dir_raw, adjoining = columns[0], " ".join(columns[1:])
            else:
                direction_match = _ETITLE_DIR_PREFIX_RE.match(body)
                if not direction_match:
                    continue
                dir_raw, adjoining = direction_match.group("dirs"), direction_match.group("adj")
            first_dir_match = re.search(_ETITLE_DIR_TOKEN, dir_raw, re.IGNORECASE)
            if not first_dir_match:
                continue
            compass = re.sub(r"[\s-]+", "", first_dir_match.group(0).upper())
            compass = {
                "NORTHWEST": "NW",
                "NORTHEAST": "NE",
                "SOUTHWEST": "SW",
                "SOUTHEAST": "SE",
                "NORTH": "N",
                "SOUTH": "S",
                "EAST": "E",
                "WEST": "W",
            }.get(compass, compass)
            adjoining = re.sub(r"\s+", " ", adjoining).strip(" ,;.")
            if adjoining:
                prefix = "Bounded on the" if not boundary_lines else "on the"
                boundary_lines.append(
                    f"{prefix} {compass}., along line {pts_spec} by {adjoining};"
                )
    if boundary_lines:
        boundary_lines[-1] = boundary_lines[-1].rstrip(";") + "."
        sections.extend(boundary_lines)

    tie_match = re.search(
        r"\bTIE\s+POINT\s*:\s*(.*?)(?=\bBOUNDARIES\s*:|"
        r"\b(?:LINES?|CORNERS?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\b|\bAREA\s*[:=]|$)",
        mother_text,
        re.IGNORECASE | re.DOTALL,
    )
    tie_text = tie_match.group(1) if tie_match else ""
    tie_target = re.search(
        r"(?:\bTO\s+CORNER\s+1\b|\b(?:TIE|BLLM|BBM|T\.P\.)[^\r\n|]{0,25}(?:[-–]|\|)\s*1\b)",
        mother_text,
        re.IGNORECASE,
    )
    target_line = ""
    if tie_target:
        split_after_tie = _split_inline_table_rows(mother_text[tie_target.start() :])
        target_lines = [_clean_table_line(l) for l in split_after_tie.splitlines()]
        target_line = target_lines[0] if target_lines else ""
        if not _BEARING_PATTERN.search(_normalize_bearings_and_distances(target_line)) and len(target_lines) > 1:
            if target_lines[1] and not re.match(
                r"^(?:LINES?\s*(?:\||BEARING)|AREA\s*[:=])",
                target_lines[1],
                re.IGNORECASE,
            ):
                target_line += " " + target_lines[1]
    if tie_match or tie_target:
        tie_flat = re.sub(r"\s+", " ", tie_text).strip(" ,;.")
        measure_source = f"{tie_flat} {target_line}".strip() if target_line else tie_flat
        measure_norm = _normalize_bearings_and_distances(measure_source)
        tie_bearing = _BEARING_PATTERN.search(measure_norm)
        tie_distance = _DISTANCE_PATTERN.search(measure_norm)
        if not tie_distance and tie_bearing:
            after_b = measure_norm[tie_bearing.end() :]
            num_m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\b", after_b)
            if num_m:
                tie_distance_str = f"{num_m.group(1)} m."
            else:
                tie_distance_str = ""
        else:
            tie_distance_str = _normalize_distance(tie_distance) if tie_distance else ""

        monument = re.sub(
            r",?\s*TO\s+CORNER\s+1\b.*$",
            "",
            tie_flat,
            flags=re.IGNORECASE,
        ).strip(" ,;.")
        if not monument and target_line:
            mon_match = re.match(r"^(BLLM[^|]*|BBM[^|]*|MBM[^|]*)", target_line, re.IGNORECASE)
            if mon_match:
                monument = mon_match.group(1).strip(" ,;.-")
        if tie_bearing and tie_distance_str:
            bearing = _normalize_bearing(tie_bearing)
            sections.append(
                f'Beginning at a point marked "1" on plan, being {bearing}, '
                f"{tie_distance_str} from {monument or 'BLLM / MONUMENT'};"
            )
        elif monument:
            sections.append(f'Beginning at a point marked "1" on plan, being from {monument};')

    area = _tabular_area_value(mother_text)
    parsed_legs = _infer_tabular_quadrants(parsed_legs, area, issues)
    if parsed_legs is None or any(leg["ew"] is None for leg in parsed_legs):
        return None
    parsed_legs = _strip_leaked_tie_leg(parsed_legs, issues)
    parsed_legs = _repair_leg_directions(parsed_legs, area)
    parsed_legs = _repair_single_leg_universal(parsed_legs, area)
    parsed_legs = _repair_two_leg_ocr_digits(parsed_legs, area)
    for leg in parsed_legs:
        target = int(str(leg["target"]))
        destination = "the point of beginning" if target == 1 else f"point {target}"
        sections.append(
            f"thence {leg['ns']}. {int(leg['deg']):02d} deg. "
            f"{str(leg['minutes']).zfill(2)}' {str(leg['seconds']).zfill(2)}\" "
            f"{leg['ew']}., {leg['distance']} m. to {destination};"
        )

    area_match = re.search(
        r"\bAREA\s*[:=]\s*(?P<area>.*?)(?=\r?\n\s*(?:MEMORANDUM|TCT\s+NO|LOT\s+NO)|$)",
        mother_text,
        re.IGNORECASE | re.DOTALL,
    )
    if area_match:
        area_text = re.sub(r"\s+", " ", area_match.group("area")).strip(" ,;.")
        area_text = re.sub(
            r"\b(?:SQ\.?\s*M\.?|SQM|SQUARE\s+METRES?)\b",
            "SQUARE METERS",
            area_text,
            flags=re.IGNORECASE,
        )
        if not re.search(r"\bSQUARE\s+METERS?\b", area_text, re.IGNORECASE):
            area_text += " SQUARE METERS"
        sections.append(f"containing an area of {area_text}.")
    return "\n".join(section for section in sections if section.strip())



_PH_DOT_TOKEN = "\uE000"
_PH_ABBREV_DOT_RE = re.compile(
    r"\b(Sto|Sta|Brgy|Bo|Mun|Prov|Dist|St|Sr|Jr|No|Mt|Dr|Gen|Pres|Rep|Gov)\.",
    re.IGNORECASE,
)
_PH_LOC_STOP_RE = re.compile(
    r"(?:"
    r",?\s*\b(?:"
    r"bounded|bound|described|as\s+follows|beginning|commencing|starting|"
    r"thence|containing|consisting|being\s+a\s+portion|being\s+a\s+part|"
    r"known\s+as|which\s+is|with\s+an\s+area|on\s+the\s+(?:ne|nw|se|sw|north|south|east|west)|"
    r"lot\s+(?:no" + _PH_DOT_TOKEN + r"?|[0-9a-z])|block\s+(?:no" + _PH_DOT_TOKEN + r"?|[0-9a-z])|blk\.?\s*[0-9a-z]|"
    r"plan\s+no|tct\s+no|oct\s+no|area\s*[:=]|tie\s+point|boundaries\s*:|"
    r"island\s+of|philippines|it\s+is\s+hereby|is\s+registered|more\s+particularly"
    r")\b"
    r"|[;.\r\n|]"
    r")",
    re.IGNORECASE,
)
_PH_LOC_STOPWORDS = frozenset({"the", "of", "in", "at", "and", "a", "an", "to", "by", "on", "for"})


def _clean_ph_place(val: str) -> str:
    if not val:
        return ""
    s = re.sub(r"\s+", " ", val).strip(" ,;:-()")
    s = _PH_LOC_STOP_RE.split(s, maxsplit=1)[0].strip(" ,;.:-()")
    s = s.replace(_PH_DOT_TOKEN, ".")
    s = re.sub(r"^(?:of|the)\s+", "", s, flags=re.IGNORECASE).strip(" ,;.:-()")
    s = re.sub(r"\s+(?:and|of|the|in|at)$", "", s, flags=re.IGNORECASE).strip(" ,;.:-()")
    if s.lower() in _PH_LOC_STOPWORDS:
        return ""
    return s


def _extract_ph_location_from_scope(scope: str) -> dict[str, str]:
    d = _PH_DOT_TOKEN
    pm = _PH_ABBREV_DOT_RE.sub(lambda m: m.group(1) + d, scope)
    barangay = ""
    municipality = ""
    province = ""
    island = ""

    brgy_m = re.search(
        rf"\b(?:barangay|brgy{d}?|barrio|bo{d}|bo(?=\s+of\b)|district|dist{d}?)\s+(?:of\s+)?"
        rf"(?P<val>[A-Za-z0-9{d}][A-Za-z0-9{d} '-]{{0,60}}?)"
        rf"(?=,?\s*\b(?:municipality|mun{d}?|city|province|prov{d}?|island|metro\s+manila|bounded|bound|described|beginning|commencing|containing|philippines|lot|block|plan)\b|[,;.\r\n|]|$)",
        pm,
        re.IGNORECASE,
    )
    if brgy_m:
        barangay = _clean_ph_place(brgy_m.group("val"))
    elif re.search(
        r"(?:^|\b(?:situated|located)\s+in\s+(?:the\s+)?|\blocation\s*:\s*)poblacion\b",
        pm,
        re.IGNORECASE,
    ):
        barangay = "Poblacion"

    mun_m = re.search(
        rf"\b(?:municipality|mun{d}?|city)\s+of\s+"
        rf"(?P<val>[A-Za-z{d}][A-Za-z{d} '-]{{0,60}}?)"
        rf"(?=,?\s*\b(?:province|prov{d}?|island|metro\s+manila|bounded|bound|described|beginning|commencing|containing|philippines|lot|block|plan|on\s+the)\b|[,;.\r\n|]|$)",
        pm,
        re.IGNORECASE,
    )
    if mun_m:
        municipality = _clean_ph_place(mun_m.group("val"))

    if not municipality:
        city_suffix_m = re.search(
            rf"(?:^|[,:\s|])(?P<val>(?:[A-Za-z{d}][A-Za-z{d}'-]+\s+){{1,3}}City)\b",
            pm,
            re.IGNORECASE,
        )
        if city_suffix_m:
            cand = _clean_ph_place(city_suffix_m.group("val"))
            cand = re.sub(
                r"^(?:(?:situated|located|in|the|of|barangay|brgy\.?|barrio|bo\.?)\s+)+",
                "",
                cand,
                flags=re.IGNORECASE,
            ).strip()
            if cand and not re.fullmatch(r"city", cand, re.IGNORECASE):
                municipality = cand

    prov_m = re.search(
        rf"\b(?:province|prov{d}?)\s+of\s+"
        rf"(?P<val>[A-Za-z{d}][A-Za-z{d} '-]{{0,60}}?)"
        rf"(?=,?\s*\b(?:island|philippines|bounded|bound|described|as\s+follows|beginning|commencing|starting|thence|containing|being|known|which|with|on\s+the|lot|block|plan|area)\b|[,;.\r\n|]|$)",
        pm,
        re.IGNORECASE,
    )
    if prov_m:
        province = _clean_ph_place(prov_m.group("val"))

    isl_m = re.search(
        rf"\bisland\s+of\s+"
        rf"(?P<val>[A-Za-z{d}][A-Za-z{d} '-]{{0,40}}?)"
        rf"(?=,?\s*\b(?:philippines|bounded|bound|described|as\s+follows|beginning|commencing|containing|on\s+the)\b|[,;.\r\n|]|$)",
        pm,
        re.IGNORECASE,
    )
    if isl_m:
        island = _clean_ph_place(isl_m.group("val"))

    loc_block = _PH_LOC_STOP_RE.split(pm, maxsplit=1)[0].strip(" ,;.:")
    loc_block = re.sub(
        r"^(?:(?:situated|located)\s+in\s+(?:the\s+)?|location\s*:\s*)",
        "",
        loc_block,
        flags=re.IGNORECASE,
    ).strip(" ,;.:")
    if loc_block:
        parts = []
        for p in (part.strip(" ,;.") for part in loc_block.split(",")):
            if not p:
                continue
            if re.match(r"^island\s+of\b", p, re.IGNORECASE):
                if not island:
                    island = _clean_ph_place(re.sub(r"^island\s+of\s+", "", p, flags=re.IGNORECASE))
                continue
            if re.fullmatch(r"philippines", p, re.IGNORECASE):
                continue
            parts.append(p)

        def strip_label(s: str) -> str:
            cleaned = re.sub(
                rf"^(?:(?:barangay|brgy{d}?|barrio|bo{d}|district|dist{d}?|municipality|mun{d}?|city|province|prov{d}?)\s+(?:of\s+)?)+",
                "",
                s,
                flags=re.IGNORECASE,
            )
            return _clean_ph_place(cleaned)

        if len(parts) >= 3:
            if not barangay:
                barangay = strip_label(parts[0])
            if not municipality:
                municipality = strip_label(parts[1])
            if not province:
                province = strip_label(parts[2])
        elif len(parts) == 2:
            if re.match(
                rf"^(?:barangay|brgy{d}?|barrio|bo{d}|poblacion|district|dist{d}?)\b",
                parts[0],
                re.IGNORECASE,
            ):
                if not barangay:
                    barangay = strip_label(parts[0])
                if not municipality:
                    municipality = strip_label(parts[1])
            else:
                if not municipality:
                    municipality = strip_label(parts[0])
                if not province:
                    province = strip_label(parts[1])

    if not barangay:
        before_mun = re.search(
            rf"(?:^|\b(?:situated|located)\s+in\s+(?:the\s+)?)(?P<val>[A-Za-z0-9{d}][A-Za-z0-9{d} '-]{{1,45}}?)\s*,?\s*(?:\b(?:municipality|mun{d}?|city)\s+of\b|[A-Za-z{d}][A-Za-z{d}'-]+\s+City\b)",
            pm,
            re.IGNORECASE,
        )
        if before_mun:
            cand = _clean_ph_place(
                re.sub(
                    rf"^(?:barangay|brgy{d}?|barrio|bo{d}|district|dist{d}?)\s+(?:of\s+)?",
                    "",
                    before_mun.group("val"),
                    flags=re.IGNORECASE,
                )
            )
            if cand and not re.match(r"^(?:municipality|mun\.?|city|province|prov\.?)\b", cand, re.IGNORECASE):
                barangay = cand

    return {
        "barangay": barangay,
        "municipality": municipality,
        "province": province,
        "island": island,
    }


def _extract_ph_location(raw: str) -> dict[str, str]:
    text = re.sub(r"\s+", " ", raw or "").strip()
    if not text:
        return {"barangay": "", "municipality": "", "province": "", "island": ""}
    mother = re.split(
        r"\b(?:MEMORANDUM\s+OF\s+ENCUMBRANCES|thence\s+(?:due\s+)?(?:N|S|NORTH|SOUTH|EAST|WEST))\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    d = _PH_DOT_TOKEN
    pm = _PH_ABBREV_DOT_RE.sub(lambda m: m.group(1) + d, mother)

    scopes: list[str] = []
    for m in re.finditer(r"\bLOCATION\s*:\s*([^;.\r\n|]+)", pm, re.IGNORECASE):
        scopes.append(m.group(1).replace(d, "."))
    for m in re.finditer(r"\b(?:situated|located)\s+in\s+(?:the\s+)?([^;.\r\n|]+)", pm, re.IGNORECASE):
        scopes.append(m.group(1).replace(d, "."))
    for m in re.finditer(
        r"\bLot\s+[A-Z0-9-]+(?:\s*,\s*(?:Block|Blk\.?)\s*[A-Z0-9-]+)?\s*\|\s*[^|]+\|\s*(?:Location:\s*)?([^|;.\r\n]+)",
        pm,
        re.IGNORECASE,
    ):
        scopes.append(m.group(1).replace(d, "."))
    fallback = re.sub(r"\bLand\s+Registration\s+Authority[^.;\n]*", " ", mother, flags=re.IGNORECASE)
    scopes.append(fallback)

    result = {"barangay": "", "municipality": "", "province": "", "island": ""}
    for scope in scopes:
        found = _extract_ph_location_from_scope(scope)
        for key in ("barangay", "municipality", "province", "island"):
            if not result[key] and found[key]:
                result[key] = found[key]
        if result["barangay"] and result["municipality"] and result["province"]:
            break
    return result



_OWNER_STOP_RE = re.compile(
    r"(?:"
    r",?\s*\b(?:"
    r"as\s+owners?\s+thereof|"
    r"in\s+fee\s+simple|"
    r"subject\s+to\s+such|"
    r"both\s+of\s+legal\s+age|"
    r"all\s+of\s+legal\s+age|"
    r"of\s+legal\s+age|"
    r"filipino(?:s|\s+citizens?)?|"
    r"citizens?\s+of\s+the\s+philippines|"
    r"single|widow(?:er)?|separated|divorced|"
    r"(?:and\s+)?residents?\s+of|"
    r"residing\s+at|"
    r"with\s+(?:residence|postal|business|principal|office)\s+(?:and\s+postal\s+)?address|"
    r"a\s+(?:domestic|private|stock|non-stock|registered)\s+corporation|"
    r"duly\s+organized|"
    r"address\s*:|"
    r"citizenship\s*:|"
    r"civil\s+status\s*:|"
    r"tct\s+no\.?\s*:|"
    r"oct\s+no\.?\s*:|"
    r"lot\s+no\.?\s*:|"
    r"plan\s+no\.?\s*:|"
    r"location\s*:|"
    r"boundaries\s*:|"
    r"tie\s+point\s*:|"
    r"it\s+is\s+hereby|"
    r"it\s+is\s+further|"
    r"a\s+parcel\s+of\s+land|"
    r"memorandum\s+of\s+encumbrances|"
    r"this\s+certificate|"
    r"entered\s+at|"
    r"transfer\s+certificate|"
    r"original\s+certificate|"
    r"page\s+no\.?\s*:"
    r")\b"
    r"|[;\r\n|]"
    r")",
    re.IGNORECASE,
)


def _clean_owner_candidate(raw_val: str) -> str:
    if not raw_val:
        return ""
    s = re.sub(r"\s+", " ", raw_val).strip(" ,;:-")
    if re.match(r"^(?:the\s+)?republic\s+of\s+the\s+philippines\b", s, re.IGNORECASE):
        return ""
    s = re.sub(
        r"(?:,?\s*\b(?:both\s+of\s+legal\s+age|all\s+of\s+legal\s+age|of\s+legal\s+age|"
        r"filipino(?:s|\s+citizens?)?|citizens?\s+of\s+the\s+philippines)\b)+(?=,?\s*\bmarried\s+to\b)",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = _OWNER_STOP_RE.split(s, maxsplit=1)[0]
    s = re.sub(r"\s+", " ", s).strip(" ,;:-()")
    s = re.sub(r",?\s*\b(?:and|or|of|the|as|with|to|married)$", "", s, flags=re.IGNORECASE).strip(" ,;:-()")
    if not s or len(s) < 2:
        return ""
    if re.fullmatch(r"(?:land\s+owner|owner|claimant|none|n/a|not\s+stated|thereof|registered\s+owner)", s, re.IGNORECASE):
        return ""
    return s.upper()


def _extract_registered_owner(raw_text: str) -> str:
    if not raw_text:
        return ""
    mother = re.split(r"\bMEMORANDUM\s+OF\s+ENCUMBRANCES\b", raw_text, maxsplit=1, flags=re.IGNORECASE)[0]
    mother = re.sub(r"---[^\r\n]*---", "\n", mother)
    patterns = (
        r"(?<!ORIGINAL\s)\b(?:REGISTERED\s+OWNER(?:\(S\)|S)?|SURVEY\s+CLAIMANT|AS\s+SURVEYED\s+FOR|CLAIMANT|OWNER(?:\(S\))?|PATENTEE|GRANTEE|AWARDEE)\s*[:\-]\s*\r?\n?\s*"
        r"([^\r\n;]{2,220}(?:\r?\n\s*(?!(?:address|citizenship|civil\s+status|tct\s+no|oct\s+no|lot\s+no|plan\s+no|location|boundaries|tie\s+point|area|it\s+is\s+hereby|a\s+parcel|page\s+no)\b)[^\r\n;:]{2,120})?)",
        r"\bin\s+the\s+name\s+of\s*:?\s*\r?\n?\s*"
        r"([^;\r\n]{2,260}(?:\r?\n\s*(?!(?:as\s+owner|subject\s+to|it\s+is\s+|entry\s+no|address\s*:|lot\s+no|tct\s+no))[^;\r\n]{2,120})?)",
        r"\b(?:granted\s+unto|awarded\s+to)\s+([^\r\n;]{2,220})",
    )
    for pat in patterns:
        for match in re.finditer(pat, mother, re.IGNORECASE):
            candidate = _clean_owner_candidate(match.group(1))
            if candidate:
                return _format_claimant_et_al(candidate)
    return ""


_CORP_ENTITY_RE = re.compile(
    r"\b(?:CORP(?:ORATION)?|INC(?:ORPORATED)?|CO\.|COMPANY|LTD\.?|LIMITED|LLC|OPC|"
    r"BANK|HOLDINGS|REALTY|PROPERTIES|ENTERPRISES|DEVELOPMENT|ASSOCIATION|ASSOC\.?|"
    r"FOUNDATION|COOPERATIVE|COOP\.?|UNIVERSITY|COLLEGE|CHURCH|PARISH|DIOCESE|"
    r"MUNICIPALITY|PROVINCE|CITY\s+OF|REPUBLIC\s+OF)\b\.?",
    re.IGNORECASE,
)


def _format_claimant_et_al(raw_name: str) -> str:
    # Keep a single owner name as-is; collapse multiple owners to '<FIRST NAME>, ET. AL.'
    s = re.sub(r"\s+", " ", str(raw_name or "")).strip(" ,;:-")
    if not s:
        return ""
    s_up = s.upper()

    et_al_m = re.match(r"^(.*?)(?:,?\s+\bET\.?\s*AL\.?)+$", s_up)
    if et_al_m:
        base = re.sub(r"^(?:SPOUSES|SPS\.?)\s+", "", et_al_m.group(1)).strip(" ,;:-")
        return f"{base}, ET. AL." if base else ""

    if _CORP_ENTITY_RE.search(s_up) and not re.search(r"\bMARRIED\s+TO\b", s_up):
        return s_up

    s_up = re.sub(r",?\s*\b(?:REPRESENTED|REP\.?)\s+BY\b.*$", "", s_up).strip(" ,;:-")
    if not s_up:
        return ""

    has_spouses_prefix = bool(re.match(r"^(?:SPOUSES|SPS\.?)\s+", s_up))
    body = re.sub(r"^(?:SPOUSES|SPS\.?)\s+", "", s_up).strip(" ,;:-")

    protect = "\uE001"
    protected = re.sub(
        r",\s*(JR\.?|SR\.?|II|III|IV|V)\b",
        lambda m: protect + " " + m.group(1),
        body,
    )

    explicit_split = re.split(r"\s*,?\s*(?:\bMARRIED\s+TO\b|\bAND\b|&|/)\s*", protected)
    explicit_parts = [
        p.replace(protect, ",").strip(" ,;:-")
        for p in explicit_split
        if p.strip(" ,;:-")
    ]
    if len(explicit_parts) > 1:
        first_chunk = explicit_parts[0]
        first_protected = re.sub(
            r",\s*(JR\.?|SR\.?|II|III|IV|V)\b",
            lambda m: protect + " " + m.group(1),
            first_chunk,
        )
        comma_parts = [
            p.replace(protect, ",").strip(" ,;:-")
            for p in first_protected.split(",")
            if p.strip(" ,;:-")
        ]
        if (
            len(comma_parts) > 1
            and len(comma_parts[0].split()) >= 2
            and len(comma_parts[1].split()) >= 2
        ):
            first_chunk = comma_parts[0]
        return f"{first_chunk}, ET. AL."

    comma_parts = [
        p.replace(protect, ",").strip(" ,;:-")
        for p in protected.split(",")
        if p.strip(" ,;:-")
    ]
    if len(comma_parts) > 1 and all(len(p.split()) >= 2 for p in comma_parts[:2]):
        return f"{comma_parts[0]}, ET. AL."

    if has_spouses_prefix and body:
        return f"{body}, ET. AL."
    return body


_FIXED_GE_SIGNATORIES = {
    "GEODETIC": "VICTORIA N. A. OLAVE",
    "CERT.": "3468",
    "DATE2": "6-10-85",
    "LICENSE": "6859007",
    "DATE3": "1-06-26",
    "TIN.": "",
    "CHIEF": "EDITHA R. LUMAOANG",
    "HEAD_CHIEF": "Asst. Chief, Surveys & Mapping Division",
    "DIRECTOR": "EDGAR S. BARRACA",
    "HEAD_DIR": "Chief, Surveys & Mapping Division",
}
_PH_RURBAN_ROWS = [('agoncillo', 'Batangas', '041001', 'LUZON'), ('alitagtag', 'Batangas', '041002', 'LUZON'), ('balayan', 'Batangas', '041003', 'LUZON'), ('balete', 'Batangas', '041004', 'LUZON'), ('batangas', 'Batangas', '041005', 'LUZON'), ('bauan', 'Batangas', '041006', 'LUZON'), ('calaca', 'Batangas', '041007', 'LUZON'), ('calatagan', 'Batangas', '041008', 'LUZON'), ('cuenca', 'Batangas', '041009', 'LUZON'), ('ibaan', 'Batangas', '041010', 'LUZON'), ('laurel', 'Batangas', '041011', 'LUZON'), ('lemery', 'Batangas', '041012', 'LUZON'), ('lian', 'Batangas', '041013', 'LUZON'), ('lipa', 'Batangas', '041014', 'LUZON'), ('lobo', 'Batangas', '041015', 'LUZON'), ('mabini', 'Batangas', '041016', 'LUZON'), ('malvar', 'Batangas', '041017', 'LUZON'), ('mataasnakahoy', 'Batangas', '041018', 'LUZON'), ('mataas na kahoy', 'Batangas', '041018', 'LUZON'), ('nasugbu', 'Batangas', '041019', 'LUZON'), ('padre garcia', 'Batangas', '041020', 'LUZON'), ('rosario', 'Batangas', '041021', 'LUZON'), ('san jose', 'Batangas', '041022', 'LUZON'), ('san juan', 'Batangas', '041023', 'LUZON'), ('san luis', 'Batangas', '041024', 'LUZON'), ('san nicolas', 'Batangas', '041025', 'LUZON'), ('san pascual', 'Batangas', '041026', 'LUZON'), ('santa teresita', 'Batangas', '041027', 'LUZON'), ('santo tomas', 'Batangas', '041028', 'LUZON'), ('taal', 'Batangas', '041029', 'LUZON'), ('talisay', 'Batangas', '041030', 'LUZON'), ('tanauan', 'Batangas', '041031', 'LUZON'), ('taysan', 'Batangas', '041032', 'LUZON'), ('tingloy', 'Batangas', '041033', 'LUZON'), ('tuy', 'Batangas', '041034', 'LUZON'), ('alaminos', 'Laguna', '043401', 'LUZON'), ('bay', 'Laguna', '043402', 'LUZON'), ('binan', 'Laguna', '043403', 'LUZON'), ('cabuyao', 'Laguna', '043404', 'LUZON'), ('calamba', 'Laguna', '043405', 'LUZON'), ('calauan', 'Laguna', '043406', 'LUZON'), ('cavinti', 'Laguna', '043407', 'LUZON'), ('famy', 'Laguna', '043408', 'LUZON'), ('kalayaan', 'Laguna', '043409', 'LUZON'), ('liliw', 'Laguna', '043410', 'LUZON'), ('los banos', 'Laguna', '043411', 'LUZON'), ('luisiana', 'Laguna', '043412', 'LUZON'), ('lumban', 'Laguna', '043413', 'LUZON'), ('mabitac', 'Laguna', '043414', 'LUZON'), ('magdalena', 'Laguna', '043415', 'LUZON'), ('majayjay', 'Laguna', '043416', 'LUZON'), ('nagcarlan', 'Laguna', '043417', 'LUZON'), ('paete', 'Laguna', '043418', 'LUZON'), ('pagsanjan', 'Laguna', '043419', 'LUZON'), ('pakil', 'Laguna', '043420', 'LUZON'), ('pangil', 'Laguna', '043421', 'LUZON'), ('pila', 'Laguna', '043422', 'LUZON'), ('rizal', 'Laguna', '043423', 'LUZON'), ('san pablo', 'Laguna', '043424', 'LUZON'), ('san pedro', 'Laguna', '043425', 'LUZON'), ('santa cruz', 'Laguna', '043426', 'LUZON'), ('santa maria', 'Laguna', '043427', 'LUZON'), ('santa rosa', 'Laguna', '043428', 'LUZON'), ('siniloan', 'Laguna', '043429', 'LUZON'), ('victoria', 'Laguna', '043430', 'LUZON'), ('alfonso', 'Cavite', '042101', 'LUZON'), ('amadeo', 'Cavite', '042102', 'LUZON'), ('bacoor', 'Cavite', '042103', 'LUZON'), ('carmona', 'Cavite', '042104', 'LUZON'), ('cavite', 'Cavite', '042105', 'LUZON'), ('dasmarinas', 'Cavite', '042106', 'LUZON'), ('general emilio aguinaldo', 'Cavite', '042107', 'LUZON'), ('general trias', 'Cavite', '042108', 'LUZON'), ('imus', 'Cavite', '042109', 'LUZON'), ('indang', 'Cavite', '042110', 'LUZON'), ('kawit', 'Cavite', '042111', 'LUZON'), ('magallanes', 'Cavite', '042112', 'LUZON'), ('maragondon', 'Cavite', '042113', 'LUZON'), ('mendez', 'Cavite', '042114', 'LUZON'), ('naic', 'Cavite', '042115', 'LUZON'), ('noveleta', 'Cavite', '042116', 'LUZON'), ('rosario', 'Cavite', '042117', 'LUZON'), ('silang', 'Cavite', '042118', 'LUZON'), ('tagaytay', 'Cavite', '042119', 'LUZON'), ('tanza', 'Cavite', '042120', 'LUZON'), ('ternate', 'Cavite', '042121', 'LUZON'), ('trece martires', 'Cavite', '042122', 'LUZON'), ('general mariano alvarez', 'Cavite', '042123', 'LUZON'), ('angono', 'Rizal', '045801', 'LUZON'), ('antipolo', 'Rizal', '045802', 'LUZON'), ('baras', 'Rizal', '045803', 'LUZON'), ('binangonan', 'Rizal', '045804', 'LUZON'), ('cainta', 'Rizal', '045805', 'LUZON'), ('cardona', 'Rizal', '045806', 'LUZON'), ('jala-jala', 'Rizal', '045807', 'LUZON'), ('jalajala', 'Rizal', '045807', 'LUZON'), ('rodriguez', 'Rizal', '045808', 'LUZON'), ('montalban', 'Rizal', '045808', 'LUZON'), ('morong', 'Rizal', '045809', 'LUZON'), ('pililla', 'Rizal', '045810', 'LUZON'), ('san mateo', 'Rizal', '045811', 'LUZON'), ('tanay', 'Rizal', '045812', 'LUZON'), ('taytay', 'Rizal', '045813', 'LUZON'), ('teresa', 'Rizal', '045814', 'LUZON'), ('candelaria', 'Quezon', '045608', 'LUZON'), ('dolores', 'Quezon', '045615', 'LUZON'), ('gumaca', 'Quezon', '045618', 'LUZON'), ('infanta', 'Quezon', '045620', 'LUZON'), ('lopez', 'Quezon', '045622', 'LUZON'), ('lucban', 'Quezon', '045623', 'LUZON'), ('lucena', 'Quezon', '045624', 'LUZON'), ('mauban', 'Quezon', '045627', 'LUZON'), ('pagbilao', 'Quezon', '045630', 'LUZON'), ('san antonio', 'Quezon', '045641', 'LUZON'), ('sariaya', 'Quezon', '045645', 'LUZON'), ('tayabas', 'Quezon', '045647', 'LUZON'), ('tiaong', 'Quezon', '045648', 'LUZON'), ('angeles', 'Pampanga', '035401', 'LUZON'), ('apalit', 'Pampanga', '035402', 'LUZON'), ('arayat', 'Pampanga', '035403', 'LUZON'), ('bacolor', 'Pampanga', '035404', 'LUZON'), ('candaba', 'Pampanga', '035405', 'LUZON'), ('floridablanca', 'Pampanga', '035406', 'LUZON'), ('guagua', 'Pampanga', '035407', 'LUZON'), ('lubao', 'Pampanga', '035408', 'LUZON'), ('mabalacat', 'Pampanga', '035409', 'LUZON'), ('macabebe', 'Pampanga', '035410', 'LUZON'), ('magalang', 'Pampanga', '035411', 'LUZON'), ('masantol', 'Pampanga', '035412', 'LUZON'), ('mexico', 'Pampanga', '035413', 'LUZON'), ('minalin', 'Pampanga', '035414', 'LUZON'), ('porac', 'Pampanga', '035415', 'LUZON'), ('san fernando', 'Pampanga', '035416', 'LUZON'), ('san luis', 'Pampanga', '035417', 'LUZON'), ('san simon', 'Pampanga', '035418', 'LUZON'), ('santa ana', 'Pampanga', '035419', 'LUZON'), ('santa rita', 'Pampanga', '035420', 'LUZON'), ('santo tomas', 'Pampanga', '035421', 'LUZON'), ('sasmuan', 'Pampanga', '035422', 'LUZON'), ('manila', 'Metro Manila', '133900', 'LUZON'), ('mandaluyong', 'Metro Manila', '137401', 'LUZON'), ('marikina', 'Metro Manila', '137402', 'LUZON'), ('pasig', 'Metro Manila', '137403', 'LUZON'), ('quezon', 'Metro Manila', '137404', 'LUZON'), ('san juan', 'Metro Manila', '137405', 'LUZON'), ('caloocan', 'Metro Manila', '137501', 'LUZON'), ('malabon', 'Metro Manila', '137502', 'LUZON'), ('navotas', 'Metro Manila', '137503', 'LUZON'), ('valenzuela', 'Metro Manila', '137504', 'LUZON'), ('las pinas', 'Metro Manila', '137601', 'LUZON'), ('makati', 'Metro Manila', '137602', 'LUZON'), ('muntinlupa', 'Metro Manila', '137603', 'LUZON'), ('paranaque', 'Metro Manila', '137604', 'LUZON'), ('pasay', 'Metro Manila', '137605', 'LUZON'), ('pateros', 'Metro Manila', '137606', 'LUZON'), ('taguig', 'Metro Manila', '137607', 'LUZON'), ('malolos', 'Bulacan', '031410', 'LUZON'), ('meycauayan', 'Bulacan', '031412', 'LUZON'), ('san jose del monte', 'Bulacan', '031420', 'LUZON'), ('marilao', 'Bulacan', '031411', 'LUZON'), ('baliuag', 'Bulacan', '031403', 'LUZON'), ('tarlac', 'Tarlac', '036916', 'LUZON'), ('olongapo', 'Zambales', '037107', 'LUZON'), ('cabanatuan', 'Nueva Ecija', '034903', 'LUZON'), ('baguio', 'Benguet', '141102', 'LUZON'), ('dagupan', 'Pangasinan', '015518', 'LUZON'), ('naga', 'Camarines Sur', '051724', 'LUZON'), ('legazpi', 'Albay', '050506', 'LUZON'), ('calapan', 'Oriental Mindoro', '175205', 'LUZON'), ('puerto princesa', 'Palawan', '175316', 'LUZON'), ('cebu', 'Cebu', '072217', 'VISAYAS'), ('mandaue', 'Cebu', '072230', 'VISAYAS'), ('lapu-lapu', 'Cebu', '072226', 'VISAYAS'), ('iloilo', 'Iloilo', '063022', 'VISAYAS'), ('bacolod', 'Negros Occidental', '064501', 'VISAYAS'), ('tacloban', 'Leyte', '083747', 'VISAYAS'), ('davao', 'Davao del Sur', '112402', 'MINDANAO'), ('cagayan de oro', 'Misamis Oriental', '104305', 'MINDANAO'), ('zamboanga', 'Zamboanga del Sur', '097332', 'MINDANAO'), ('general santos', 'South Cotabato', '126303', 'MINDANAO'), ('butuan', 'Agusan del Norte', '160202', 'MINDANAO')]
_PH_PROVINCE_FALLBACK = {'batangas': ('0410', 'LUZON'), 'cavite': ('0421', 'LUZON'), 'laguna': ('0434', 'LUZON'), 'quezon': ('0456', 'LUZON'), 'rizal': ('0458', 'LUZON'), 'pampanga': ('0354', 'LUZON'), 'bulacan': ('0314', 'LUZON'), 'bataan': ('0308', 'LUZON'), 'nueva ecija': ('0349', 'LUZON'), 'tarlac': ('0369', 'LUZON'), 'zambales': ('0371', 'LUZON'), 'aurora': ('0377', 'LUZON'), 'metro manila': ('1339', 'LUZON'), 'ncr': ('1339', 'LUZON'), 'benguet': ('1411', 'LUZON'), 'ilocos norte': ('0128', 'LUZON'), 'ilocos sur': ('0129', 'LUZON'), 'la union': ('0133', 'LUZON'), 'pangasinan': ('0155', 'LUZON'), 'cagayan': ('0215', 'LUZON'), 'isabela': ('0231', 'LUZON'), 'nueva vizcaya': ('0250', 'LUZON'), 'albay': ('0505', 'LUZON'), 'camarines norte': ('0516', 'LUZON'), 'camarines sur': ('0517', 'LUZON'), 'sorsogon': ('0562', 'LUZON'), 'marinduque': ('1740', 'LUZON'), 'occidental mindoro': ('1751', 'LUZON'), 'oriental mindoro': ('1752', 'LUZON'), 'palawan': ('1753', 'LUZON'), 'romblon': ('1759', 'LUZON'), 'cebu': ('0722', 'VISAYAS'), 'bohol': ('0712', 'VISAYAS'), 'negros oriental': ('0746', 'VISAYAS'), 'negros occidental': ('0645', 'VISAYAS'), 'iloilo': ('0630', 'VISAYAS'), 'aklan': ('0604', 'VISAYAS'), 'capiz': ('0619', 'VISAYAS'), 'leyte': ('0837', 'VISAYAS'), 'samar': ('0860', 'VISAYAS'), 'davao del sur': ('1124', 'MINDANAO'), 'davao del norte': ('1123', 'MINDANAO'), 'misamis oriental': ('1043', 'MINDANAO'), 'zamboanga del sur': ('0973', 'MINDANAO'), 'south cotabato': ('1263', 'MINDANAO'), 'agusan del norte': ('1602', 'MINDANAO')}
_PH_BARANGAY_HINTS = {'sabang': ('Lipa City', 'Batangas'), 'balintawak': ('Lipa City', 'Batangas'), 'marawoy': ('Lipa City', 'Batangas'), 'tambo': ('Lipa City', 'Batangas'), 'mataas na lupa': ('Lipa City', 'Batangas'), 'inosloban': ('Lipa City', 'Batangas'), 'banaybanay': ('Lipa City', 'Batangas'), 'bolbok': ('Lipa City', 'Batangas'), 'dagatan': ('Lipa City', 'Batangas'), 'latag': ('Lipa City', 'Batangas'), 'lodlod': ('Lipa City', 'Batangas'), 'malagonlong': ('Lipa City', 'Batangas'), 'pangao': ('Lipa City', 'Batangas'), 'pinagkawitan': ('Lipa City', 'Batangas'), 'pinagtongulan': ('Lipa City', 'Batangas'), 'plaridel': ('Lipa City', 'Batangas'), 'pusil': ('Lipa City', 'Batangas'), 'sico': ('Lipa City', 'Batangas'), 'tangob': ('Lipa City', 'Batangas'), 'tipacan': ('Lipa City', 'Batangas'), 'alangilan': ('Batangas City', 'Batangas'), 'kumintang ibaba': ('Batangas City', 'Batangas'), 'kumintang ilaya': ('Batangas City', 'Batangas'), 'pallocan': ('Batangas City', 'Batangas'), 'calicanto': ('Batangas City', 'Batangas'), 'gulod labac': ('Batangas City', 'Batangas'), 'namunga': ('Rosario', 'Batangas'), 'namuco': ('Rosario', 'Batangas'), 'quilib': ('Rosario', 'Batangas'), 'tiquiwan': ('Rosario', 'Batangas'), 'laiya': ('San Juan', 'Batangas'), 'laiya-aplaya': ('San Juan', 'Batangas'), 'laiya aplaya': ('San Juan', 'Batangas'), 'hugom': ('San Juan', 'Batangas'), 'buhaynasapa': ('San Juan', 'Batangas'), 'darasa': ('Tanauan City', 'Batangas'), 'boot': ('Tanauan City', 'Batangas'), 'sambatan': ('Tanauan City', 'Batangas'), 'san rafael': ('Santo Tomas', 'Batangas'), 'balibago': ('Angeles City', 'Pampanga'), 'pulungbulo': ('Angeles City', 'Pampanga'), 'cutcut': ('Angeles City', 'Pampanga'), 'pampang': ('Angeles City', 'Pampanga'), 'malabanias': ('Angeles City', 'Pampanga'), 'salapungan': ('Angeles City', 'Pampanga'), 'pandan': ('Angeles City', 'Pampanga'), 'sapangbato': ('Angeles City', 'Pampanga'), 'mining': ('Angeles City', 'Pampanga'), 'margot': ('Angeles City', 'Pampanga'), 'pulung maragul': ('Angeles City', 'Pampanga'), 'pulung cacutud': ('Angeles City', 'Pampanga')}

def _norm_ph_place_key(val: str) -> str:
    s = re.sub(r"[.\uE000]", " ", str(val or "")).lower()
    s = s.replace("ñ", "n")
    s = re.sub(r"\b(?:city|municipality|mun|province|prov|barangay|brgy|barrio|bo|district|dist)\b", " ", s)
    s = re.sub(r"\bof\b", " ", s)
    s = re.sub(r"\bsta\b", "santa", s)
    s = re.sub(r"\bsto\b", "santo", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;-")
    return s


def _resolve_ph_rurban(barangay: str = "", municipality: str = "", province: str = "") -> dict[str, str]:
    b_key = _norm_ph_place_key(barangay)
    m_key = _norm_ph_place_key(municipality)
    p_key = _norm_ph_place_key(province)

    hint = _PH_BARANGAY_HINTS.get(b_key) if b_key else None
    if hint:
        if not m_key:
            municipality = hint[0]
            m_key = _norm_ph_place_key(municipality)
        if not p_key and _norm_ph_place_key(hint[0]) == m_key:
            province = hint[1]
            p_key = _norm_ph_place_key(province)

    matches = [row for row in _PH_RURBAN_ROWS if row[0] == m_key] if m_key else []
    chosen = None
    if matches:
        if p_key:
            for row in matches:
                if _norm_ph_place_key(row[1]) == p_key:
                    chosen = row
                    break
        if chosen is None:
            chosen = matches[0]

    urban_code = ""
    island = "LUZON"
    resolved_province = province.strip()
    if chosen:
        if not resolved_province:
            resolved_province = chosen[1]
        urban_code = chosen[2]
        island = chosen[3]
    elif p_key and p_key in _PH_PROVINCE_FALLBACK:
        urban_code, island = _PH_PROVINCE_FALLBACK[p_key]

    return {
        "barangay": barangay.strip(),
        "municipality": municipality.strip(),
        "province": resolved_province,
        "urbanCode": urban_code,
        "island": island,
    }


def summarize_title_for_plotting(
    raw_text: str, issues: list[str] | None = None
) -> str:
    """Reduce full-title OCR to the technical description used by the plotter."""
    if issues is not None and _is_non_plottable_tax_declaration(raw_text):
        issues.append(
            "Non-Plottable Tax Declaration — No Technical Description Found"
        )
    tabular = _convert_tabular_etitle(raw_text, issues)
    source_text = tabular if tabular is not None else raw_text
    cleaned = correct_title_ocr_text(_deduplicate_repeated_paragraphs(source_text))
    primary = _primary_description_block(cleaned)
    flat = re.sub(r"\s+", " ", primary).strip()
    if not flat:
        return ""

    sections: list[str] = []
    header_parts: list[str] = []
    # The first lot in a title is usually the subject, but every bounding
    # clause is written "by Lot ...", so an adjoining lot must never become
    # the header identity of a different parcel.
    lot_match = next(
        (
            match
            for match in re.finditer(
                r"\bLot\s+(?:No\.?\s*[:#]?\s*(?:Lot\s+)?)?"
                r"(?!NO\b)(?P<lot>[A-Z0-9][A-Z0-9-]*"
                r"(?:\s*,\s*(?:Block|Blk\.?)\s+[A-Z0-9-]+)?)",
                flat,
                re.IGNORECASE,
            )
            if not _is_adjoining_reference(flat, match.start())
        ),
        None,
    )
    plan_match = next(
        (
            match
            for match in re.finditer(
                r"\b(?:(?:\(LRA\)|LRA|\(LRC\)|LRC)\s*)?(?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|IGPSI|AP|AS|RS|SP|CN|VS|BS|CS|TS|NR|IL|SI)"
                r"(?:\s*-\s*|\s+)[A-Z]?\d{1,10}(?:(?:\s*-\s*|\s+)[A-Z0-9]{1,8})*\b",
                flat,
                re.IGNORECASE,
            )
            if not _is_adjoining_reference(flat, match.start())
        ),
        None,
    )
    raw_loc = _extract_ph_location(flat)
    resolved_loc = _resolve_ph_rurban(raw_loc["barangay"], raw_loc["municipality"], raw_loc["province"])
    loc = {
        "barangay": resolved_loc["barangay"],
        "municipality": resolved_loc["municipality"],
        "province": resolved_loc["province"],
        "island": raw_loc["island"] or resolved_loc["island"],
    }
    loc_parts: list[str] = []
    if loc["barangay"]:
        brgy = loc["barangay"]
        if not re.match(r"^(?:poblacion|brgy\.?|barangay|barrio|bo\.?|district)\b", brgy, re.IGNORECASE):
            brgy = f"Brgy. {brgy}"
        loc_parts.append(brgy)
    if loc["municipality"]:
        loc_parts.append(loc["municipality"])
    if loc["province"]:
        loc_parts.append(loc["province"])
    location = ", ".join(loc_parts)
    if lot_match:
        header_parts.append(f"Lot {lot_match.group('lot')}")
    if plan_match:
        header_parts.append(re.sub(r"[\s-]+", "-", plan_match.group().upper()))
    if location:
        header_parts.append(location)
    if issues is not None and lot_match is None and re.search(
        r"\bLot\s+[A-Z0-9-]+", flat, re.IGNORECASE
    ):
        issues.append(
            "The scan only names adjoining lots; the subject lot number was not confirmed."
        )
    # A header is only printed when both the subject lot and its plan were
    # read, so it can never substitute an adjoining lot or plan.
    if lot_match and plan_match and header_parts:
        sections.append(" | ".join(header_parts))

    boundary_starts = list(_BOUNDING_CLAUSE_START_RE.finditer(flat))
    bounding_lines: list[str] = []
    for index, start in enumerate(boundary_starts):
        end = (
            boundary_starts[index + 1].start()
            if index + 1 < len(boundary_starts)
            else len(flat)
        )
        clause = flat[start.end() : end].lstrip(" ,;:")
        clause = re.split(
            r"\b(?:beginning|commencing|starting|thence|containing|is\s+registered|it\s+is\s+further\s+certified|this\s+certificate)\b",
            clause,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" ,;.:")

        by_match = re.search(r"\bby\b", clause, re.IGNORECASE)
        if not by_match:
            continue
        before_by = clause[: by_match.start()]
        line_match = re.search(
            r"\balong\s+(?:the\s+)?(?:lines?|points?)\s+"
            r"(?P<lines>[0-9,\s-]+?)\s*$",
            before_by,
            re.IGNORECASE,
        )
        line_spec = re.sub(r"\s+", " ", line_match.group("lines")).strip() if line_match else ""
        adjoining = re.sub(r"-{2,}", "-", clause[by_match.end() :].strip(" ,;.:"))
        if not adjoining:
            continue
        compass = start.group("compass").upper()
        prefix = "Bounded on the" if not bounding_lines else "on the"
        along = f", along line {line_spec} " if line_spec else " "
        bounding_lines.append(f"{prefix} {compass}.{along}by {adjoining};")
    if bounding_lines:
        if len(bounding_lines) < len(boundary_starts):
            return primary
        bounding_lines[-1] = bounding_lines[-1].rstrip(";") + "."
        sections.append("\n".join(bounding_lines))

    beginning_match = re.search(
        r"\b(?:beginning|commencing|starting)\s+at\b",
        flat,
        re.IGNORECASE,
    )
    if beginning_match:
        tie_end = re.search(
            r"\bthence\b",
            flat[beginning_match.end() :],
            re.IGNORECASE,
        )
        tie_text = flat[
            beginning_match.start() :
            beginning_match.end() + tie_end.start() if tie_end else len(flat)
        ].strip(" ,;.")
        tie_text = re.sub(
            r"\bmarked\s+[\"']?1[\"']?(?=\s|[,.;]|$)",
            'marked "1"',
            tie_text,
            flags=re.IGNORECASE,
        )
        if tie_text:
            sections.append(tie_text[0].upper() + tie_text[1:] + ";")

    legs = list(_THENCE_LEG_RE.finditer(flat))
    if not legs:
        return primary

    # A traverse ends where it returns to the point of beginning. Anything that
    # follows belongs to another description (Memo of Encumbrances, right of way,
    # a second lot on the same title) and must never be plotted as this lot.
    closing_index = next(
        (
            index
            for index, leg in enumerate(legs)
            if "beginning" in (leg.group("target") or "").lower()
            or re.search(r"\bpoint\s+1\b", leg.group("target") or "")
        ),
        None,
    )
    if closing_index is not None and closing_index < len(legs) - 1:
        legs = legs[: closing_index + 1]

    beginning_match = re.search(
        r"\b(?:beginning|commencing|starting)\s+at\b",
        flat,
        re.IGNORECASE,
    )
    if beginning_match:
        traverse_end = legs[-1].end() if closing_index is not None else len(flat)
        section_ends = [
            match.start()
            for match in re.finditer(
                r"\b(?:containing\s+(?:an?\s+)?area|memorandum\s+of\s+encumbrances|"
                r"it\s+is\s+hereby\s+certified)\b|\barea\s*[:=]",
                flat[beginning_match.end():],
                re.IGNORECASE,
            )
        ]
        if closing_index is None and section_ends:
            traverse_end = beginning_match.end() + section_ends[0]
        traverse_text = flat[beginning_match.start():traverse_end]
        leg_cues = re.findall(
            r"\b(?:thence|thereafter|finally|lastly)\b",
            traverse_text,
            re.IGNORECASE,
        )
        if len(legs) < len(leg_cues):
            return primary

    area_number_match = re.search(
        r"\bcontaining\s+an\s+area\s+of\b.*?\(\s*(?P<value>[\d,]+(?:\.\d+)?)\s*\)",
        flat,
        re.IGNORECASE,
    )
    stated_area = (
        float(area_number_match.group("value").replace(",", ""))
        if area_number_match
        else None
    )

    parsed_legs: list[dict[str, object]] = [
        {
            "ns": leg.group("ns").upper(),
            "deg": int(leg.group("deg")),
            "minutes": leg.group("minutes") or "00",
            "seconds": leg.group("seconds") or "00",
            "ew": leg.group("ew").upper(),
            "distance": leg.group("distance"),
            "target": leg.group("target") or "",
        }
        for leg in legs
    ]
    parsed_legs = _dedupe_legs(parsed_legs)
    parsed_legs = _strip_leaked_tie_leg(parsed_legs, issues)
    parsed_legs = _repair_leg_directions(parsed_legs, stated_area)
    parsed_legs = _repair_single_leg_universal(parsed_legs, stated_area)
    parsed_legs = _repair_two_leg_ocr_digits(parsed_legs, stated_area)
    if issues is not None:
        issues.extend(_traverse_integrity_issues(parsed_legs))

    leg_lines: list[str] = []
    for index, leg in enumerate(parsed_legs):
        # Keep the point numbers the scan actually printed. Renumbering by
        # list position turns a skipped boundary leg into a traverse that
        # looks complete and closed.
        target = str(leg["target"])
        point_match = re.search(r"\d+", target)
        if "beginning" in target.lower():
            target_text = "the point of beginning"
        elif point_match:
            target_text = f"point {point_match.group()}"
        elif len(parsed_legs) >= 3:
            target_text = f"point {index + 2}"
        else:
            target_text = ""
        minutes = str(leg["minutes"])
        seconds = str(leg["seconds"])
        seconds = seconds.zfill(2) if "." not in seconds else seconds
        destination = f" to {target_text}" if target_text else ""
        leg_lines.append(
            f"thence {leg['ns']}. {int(leg['deg']):02d} deg. "
            f"{minutes.zfill(2)}' {seconds}\" {leg['ew']}., "
            f"{leg['distance']} m.{destination};"
        )
    if leg_lines:
        sections.append("\n".join(leg_lines))

    area_match = re.search(
        r"\bcontaining\s+an\s+area\s+of\s+"
        r"(?P<area>.*?\b(?:square\s+met(?:er|re)s?|sq\.?\s*(?:met(?:er|re)s?|mts?\.?|m\.?)|sqm|hectares?|has\.?|ha\.?)\b)",
        flat,
        re.IGNORECASE,
    )
    has_area_clause = re.search(
        r"\b(?:containing\s+(?:an?\s+)?area\b|area\s*[:=])",
        flat,
        re.IGNORECASE,
    )
    if has_area_clause and not area_match:
        return primary
    if area_match:
        area = re.sub(r"\s+", " ", area_match.group("area")).strip(" ,;.")
        sections.append(f"containing an area of {area}.")

    summary = "\n".join(sections)
    if tabular is not None and stated_area:
        summary += f"\nAREA = {stated_area:,.2f} SQ.M."
    return summary


def _encumbrance_entry_date_info(text: str) -> tuple[str, date | None]:
    date_val_pat = (
        r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4})|"
        r"(?:\d{4}-\d{1,2}-\d{1,2})|"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\.?\s+\d{1,2},?\s+\d{4}"
    )
    patterns = (
        rf"\b(?:date\s+of\s+inscription|date\s+registered|registered\s+on|entered\s+on|inscribed\s+on|date)\s*:\s*(?P<value>{date_val_pat})",
        rf"\b(?:dated|date\s+of\s+instrument)\s*:?\s*(?P<value>{date_val_pat})",
    )
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if not match:
            continue
        value = re.sub(r"\s+", " ", match.group("value")).replace(".", "").strip()
        for format_string in (
            "%m/%d/%Y",
            "%d/%m/%Y",
            "%m-%d-%Y",
            "%d-%m-%Y",
            "%Y-%m-%d",
            "%m/%d/%y",
            "%B %d, %Y",
            "%B %d %Y",
            "%b %d, %Y",
            "%b %d %Y",
            "%B %d,%Y",
            "%b %d,%Y",
        ):
            try:
                return value, datetime.strptime(value, format_string).date()
            except ValueError:
                continue
        return value, None
    return "", None


def _encumbrance_entry_date(text: str) -> date | None:
    return _encumbrance_entry_date_info(text)[1]


def _classify_encumbrance_kind(text: str) -> str:
    lower = text.casefold()
    if re.search(
        r"\b(?:cancellation|cancelling|release\s+of\s+(?:real\s+estate\s+)?mortgage|"
        r"discharge\s+of\s+mortgage|lifting\s+of|withdrawal\s+of)\b",
        lower,
    ):
        return "CANCELLATION / RELEASE"
    if re.search(
        r"\b(?:lis\s+pendens|adverse\s+claim|notice\s+of\s+levy|\blevy\b|"
        r"writ\s+of\s+(?:attachment|execution)|preliminary\s+injunction|"
        r"restraining\s+order|foreclosure|sheriff'?s\s+sale|certificate\s+of\s+sale|"
        r"expropriation|notice\s+of\s+coverage)\b",
        lower,
    ):
        return "LEGAL ALERT"
    if re.search(r"\b(?:rule\s*74|section\s*4\s*,?\s*rule\s*74|ra\s*26|republic\s+act\s+no\.?\s*26)\b", lower):
        return "SEC. 4 RULE 74 / RA 26"
    if re.search(r"\b(?:easement|right[\s-]+of[\s-]+way|road\s+widening|servitude)\b", lower):
        return "EASEMENT / ROW"
    if re.search(r"\b(?:real\s+estate\s+mortgage|mortgage|chattel\s+mortgage)\b", lower):
        return "MORTGAGE"
    if re.search(
        r"\b(?:extrajudicial\s+settlement|deed\s+of\s+(?:absolute\s+|partial\s+)?sale|"
        r"donation|partition|segregation|subdivision|consolidation)\b",
        lower,
    ):
        return "CONVEYANCE / SEGREGATION"
    if re.search(r"\b(?:lease|usufruct|restriction|homeowners|special\s+power\s+of\s+attorney)\b", lower):
        return "RESTRICTION / LEASE"
    return "ANNOTATION"


def extract_encumbrances(raw_text: str) -> list[dict[str, object]]:
    # Return Memo of Encumbrances entries across Judicial Form & eTitle formats without mixing geometry into the lot.
    memo = re.search(
        r"\bMEMORANDUM\s+OF\s+ENCUMBRANCES\b(?P<body>.*)$",
        raw_text,
        re.IGNORECASE | re.DOTALL,
    )
    if not memo:
        return []
    section = memo.group("body")
    entry_matches = list(
        re.finditer(
            r"^\s*(?:ENTRY|INSCRIPTION)\s+(?:NO\.?)?\s*[:#]?\s*([A-Z0-9-]+)\b",
            section,
            re.IGNORECASE | re.MULTILINE,
        )
    )
    if not entry_matches:
        entry_matches = list(
            re.finditer(
                r"\b(?:ENTRY|INSCRIPTION)\s+NO\.?\s*[:#]?\s*([A-Z0-9-]+)\b",
                section,
                re.IGNORECASE,
            )
        )
    if not entry_matches:
        return [
            {
                "entry_no": "",
                "date": _encumbrance_entry_date_info(section)[0],
                "kind": _classify_encumbrance_kind(section),
                "text": re.sub(r"\s+", " ", section).strip(),
                "status": "ACTIVE",
                "cancels": [],
                "technical_description": "",
            }
        ] if section.strip() else []

    entries: list[dict[str, object]] = []
    for index, match in enumerate(entry_matches):
        end = entry_matches[index + 1].start() if index + 1 < len(entry_matches) else len(section)
        entry_text = re.sub(r"\s+", " ", section[match.end() : end]).strip(" :;.-/")
        entry_no = match.group(1)
        cancel_matches = re.findall(
            r"\b(?:CANCELLATION\s+OF|CANCELLING|RELEASE\s+OF\s+(?:REAL\s+ESTATE\s+)?MORTGAGE[^.;\n]{0,80}?|"
            r"DISCHARGE\s+OF\s+MORTGAGE[^.;\n]{0,80}?|LIFTING\s+OF[^.;\n]{0,80}?|WITHDRAWAL\s+OF[^.;\n]{0,80}?)"
            r"\b(?:ENTRY|INSCRIPTION)\s+(?:NO\.?)?\s*[:#]?\s*([A-Z0-9-]+)\b",
            entry_text,
            re.IGNORECASE,
        )
        lower = entry_text.casefold()
        kind = _classify_encumbrance_kind(entry_text)
        date_str, entry_date = _encumbrance_entry_date_info(entry_text)
        status = "LEGAL ALERT" if kind == "LEGAL ALERT" else "ACTIVE"
        if status == "ACTIVE" and kind == "SEC. 4 RULE 74 / RA 26":
            if entry_date and (date.today() - entry_date).days > 730:
                status = "EXPIRED"
        technical_description = ""
        if re.search(
            r"\b(?:right[\s-]+of[\s-]+way|road\s+widening|technical\s+description|segregat(?:ed|ion)|subdivid(?:ed|ing)|portion\s+of)\b",
            lower,
        ) and re.search(
            r"\b(?:thence|lines?\s*\|?\s*bearings?|boundaries\s*:|beginning\s+at)\b",
            entry_text,
            re.IGNORECASE,
        ):
            technical_description = summarize_title_for_plotting(entry_text)
            if technical_description.lower().count("thence") < 3:
                technical_description = ""
        entries.append(
            {
                "entry_no": entry_no,
                "date": date_str,
                "kind": kind,
                "text": entry_text,
                "status": status,
                "cancels": list(dict.fromkeys(cancel_matches)),
                "technical_description": technical_description,
            }
        )

    cancelled_numbers = {
        str(number).casefold()
        for entry in entries
        for number in entry["cancels"]
    }
    for entry in entries:
        if str(entry["entry_no"]).casefold() in cancelled_numbers:
            entry["status"] = "CANCELLED"
    return entries

def _traverse_integrity_issues(parsed_legs: list[dict[str, object]]) -> list[str]:
    """Flag a traverse the scan did not deliver intact.

    A skipped or duplicated point is the one failure that otherwise looks
    like a valid closed description, so the point numbers the page printed
    decide here, and the caller surfaces them to the operator.
    """
    issues: list[str] = []
    if len(parsed_legs) < 3:
        return issues
    targets: list[int | None] = []
    for leg in parsed_legs:
        target = str(leg.get("target") or "")
        if "beginning" in target.lower():
            targets.append(1)
            continue
        point = re.search(r"\d+", target)
        targets.append(int(point.group()) if point else None)
    for index, target in enumerate(targets[:-1]):
        expected = index + 2
        if target is None:
            issues.append(
                f"Leg {index + 1} has no point number in the scan; check the source line."
            )
        elif target != expected:
            issues.append(
                f"Leg {index + 1} ends at point {target} but the traverse expects "
                f"point {expected}; a boundary leg may be missing or duplicated."
            )
    if targets[-1] != 1:
        issues.append(
            "The traverse does not end at the point of beginning; check the closing leg."
        )
    for index in range(1, len(parsed_legs)):
        previous, current = parsed_legs[index - 1], parsed_legs[index]
        keys = ("ns", "deg", "minutes", "seconds", "ew", "distance")
        if all(str(previous.get(key)) == str(current.get(key)) for key in keys):
            issues.append(
                f"Legs {index} and {index + 1} read the same bearing and distance "
                f"(to point {targets[index - 1]} and {targets[index]}); "
                "one may be a duplicated line."
            )
    return issues


def summarize_title_with_issues(raw_text: str) -> tuple[str, list[str]]:
    """Summarise a scan and report every reading the page did not confirm."""
    issues: list[str] = []
    text = summarize_title_for_plotting(raw_text, issues)
    if not re.search(
        r"\b(?:thence|thereon|lines?\s*\|?\s*bearings?|boundaries\s*:)\b",
        f"{raw_text}\n{text}",
        re.IGNORECASE,
    ):
        text = correct_title_ocr_text(raw_text).strip()
    return text, list(dict.fromkeys(issues))


def _has_hairpin_spike(legs: list[dict[str, object]]) -> bool:
    if len(legs) < 3:
        return False
    dirs: list[tuple[float, float]] = []
    for leg in legs:
        rad = math.radians(_leg_azimuth(leg))
        dirs.append((math.sin(rad), math.cos(rad)))
    n = len(dirs)
    for i in range(n):
        ax, ay = dirs[i]
        bx, by = dirs[(i + 1) % n]
        if ax * bx + ay * by < -0.985:
            return True
    return False


_WRITTEN_NUMBERS_PY: dict[str, int] = {
    "ZERO": 0, "ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5, "SIX": 6, "SEVEN": 7, "EIGHT": 8, "NINE": 9,
    "TEN": 10, "ELEVEN": 11, "TWELVE": 12, "THIRTEEN": 13, "FOURTEEN": 14, "FIFTEEN": 15, "SIXTEEN": 16,
    "SEVENTEEN": 17, "EIGHTEEN": 18, "NINETEEN": 19, "TWENTY": 20, "THIRTY": 30, "FORTY": 40, "FIFTY": 50,
    "SIXTY": 60, "SEVENTY": 70, "EIGHTY": 80, "NINETY": 90, "HUNDRED": 100, "THOUSAND": 1000,
}

_STREAM_BEARING_DIST_RE = re.compile(
    r"(?<![A-Z0-9])"
    r"(?P<ns>NORTH|SOUTH|N|S)\.?\s*"
    r"(?P<deg>[0-9]{1,2})\s*(?:deg(?:rees?)?\.?|d\.?|°|º|[-:])\s*"
    r"(?:(?P<minutes>[0-9]{1,2})\s*(?:['`´‘’′]|min(?:utes?)?\.?)?\s*)?"
    r"(?:(?P<seconds>[0-9]{1,2}(?:\.[0-9]+)?)\s*(?:[\"″”]|sec(?:onds?)?\.?)?\s*)?"
    r"(?P<ew>EAST|WEST|E|W)\.?\s*[,;:\"'`]*\s*"
    r"(?:(?:for\s+)?(?:a\s+)?distance\s+of\s+)?"
    r"(?P<distance>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\.?\s*"
    r"(?:meters?|metres?|mts?\.?|mtrs?\.?|m\.?)?(?![A-Za-z])"
    r"(?P<tail>[^;\n]{0,65})",
    re.IGNORECASE,
)


def _parse_written_number_py(phrase: str) -> float | None:
    tokens = re.split(r"[\s_-]+", re.sub(r"[^A-Za-z\s_-]", " ", phrase).upper())
    total = 0
    current = 0
    found = False
    for tok in tokens:
        if not tok or tok == "AND":
            continue
        if tok in _WRITTEN_NUMBERS_PY:
            val = _WRITTEN_NUMBERS_PY[tok]
            found = True
        else:
            if len(tok) < 5:
                continue
            matches: list[tuple[int, int, int, int]] = []
            for w, v in _WRITTEN_NUMBERS_PY.items():
                if abs(len(w) - len(tok)) > 1 or len(w) < 5:
                    continue
                d = _edit_distance(tok, w, 1)
                if d <= 1:
                    same_end = 0 if tok[-1] == w[-1] else 1
                    matches.append((d, same_end, -len(w), v))
            if not matches:
                continue
            matches.sort()
            val = matches[0][3]
            found = True
        if val == 100:
            current = (current or 1) * 100
        elif val == 1000:
            total += (current or 1) * 1000
            current = 0
        else:
            current += val
    return float(total + current) if found and (total + current) > 0 else None


def _extract_stated_area_from_text(text: str) -> float | None:
    m = re.search(
        r"\b(?:AREA\s*[:=]?|containing\s+(?:an?\s+)?area\s+of)\s*[^\r\n]{0,90}?"
        r"\(?\s*(?P<val>[0-9OoIl]{1,3}(?:,[0-9OoIl]{3})*(?:\.[0-9OoIl]+)?|[0-9OoIl]+(?:\.[0-9OoIl]+)?)\s*\)?\s*"
        r"(?P<unit>SQ\.?\s*(?:MET(?:ER|RE)S?|MTS?\.?|M\.?)|SQUARE\s+MET(?:ER|RE)S?|SQM|HECTARES?|HAS\.?|HA\.?)(?=\s|[.,;]|$)",
        text,
        re.IGNORECASE,
    )
    if m:
        raw_val = m.group("val").translate(str.maketrans("OoIl", "0011")).replace(",", "")
        try:
            val = float(raw_val)
            if re.match(r"^(?:HECTARES?|HAS\.?|HA\.?)$", m.group("unit"), re.IGNORECASE):
                val *= 10000.0
            if val > 0:
                return val
        except ValueError:
            pass
    words_m = re.search(
        r"\b(?:area\s+of|area\s*[:=])\s*([A-Za-z\s_-]{4,80}?)\s*(?:\(|SQ\.?\s*M|SQUARE\s+MET)",
        text,
        re.IGNORECASE,
    )
    if words_m:
        w_val = _parse_written_number_py(words_m.group(1))
        if w_val and w_val > 0:
            return w_val
    return None


def _extract_legs_from_any_text(text: str) -> tuple[list[dict[str, object]], float | None]:
    if not text or not text.strip():
        return [], None
    stated_area = _extract_stated_area_from_text(text)
    tabular = _convert_tabular_etitle(text)
    source = tabular if tabular is not None else text
    cleaned = correct_title_ocr_text(_deduplicate_repeated_paragraphs(source))
    primary = _primary_description_block(cleaned)
    flat = re.sub(r"\s+", " ", primary).strip()
    if stated_area is None:
        stated_area = _extract_stated_area_from_text(flat)
    matches = list(_THENCE_LEG_RE.finditer(flat))
    legs: list[dict[str, object]] = []
    if matches:
        closing_idx = next(
            (
                idx
                for idx, m in enumerate(matches)
                if "beginning" in (m.group("target") or "").lower()
                or re.search(r"\bpoint\s+1\b", m.group("target") or "", re.IGNORECASE)
            ),
            None,
        )
        if closing_idx is not None and closing_idx < len(matches) - 1:
            matches = matches[: closing_idx + 1]
        legs = [
            {
                "ns": "N" if m.group("ns").upper().startswith("N") else "S",
                "deg": int(m.group("deg")),
                "minutes": m.group("minutes") or "00",
                "seconds": m.group("seconds") or "00",
                "ew": "E" if m.group("ew").upper().startswith("E") else "W",
                "distance": m.group("distance").replace(",", ""),
                "target": m.group("target") or "",
            }
            for m in matches
        ]

    # Universal bearing+distance stream fallback if smudged/dropped 'thence' cues caused missed legs
    if len(legs) < 3:
        no_tie = re.sub(
            r"\b(?:beginning|commencing|starting)\s+at\b[\s\S]{0,260}?\bfrom\s+[^;\n]{1,120}(?=[;\n]|\bthence\b|$)",
            " ",
            flat,
            flags=re.IGNORECASE,
        )
        stream_legs: list[dict[str, object]] = []
        for m in _STREAM_BEARING_DIST_RE.finditer(no_tie):
            deg_v = int(m.group("deg"))
            min_v = int(m.group("minutes") or 0)
            sec_v = float(m.group("seconds") or 0)
            if deg_v > 90 or min_v >= 60 or sec_v >= 60:
                continue
            tail = m.group("tail") or ""
            t_m = re.search(
                r"\bto\s+(?:the\s+)?(?:point|corner|cor\.?|pt\.?)\s*(?:marked\s*)?(?:of\s+)?(?:the\s+)?(?:beginning|[\"'\u201c\u201d]?\s*\d+)",
                tail,
                re.IGNORECASE,
            )
            target = t_m.group(0) if t_m else ""
            stream_legs.append(
                {
                    "ns": "N" if m.group("ns").upper().startswith("N") else "S",
                    "deg": deg_v,
                    "minutes": str(min_v).zfill(2),
                    "seconds": m.group("seconds") or "00",
                    "ew": "E" if m.group("ew").upper().startswith("E") else "W",
                    "distance": m.group("distance").replace(",", ""),
                    "target": target,
                }
            )
            if "beginning" in target.lower() or re.search(r"\bpoint\s+1\b", target, re.IGNORECASE):
                break
        if len(stream_legs) > len(legs):
            legs = stream_legs

    if not legs:
        return [], stated_area
    legs = _dedupe_legs(legs)
    legs = _strip_leaked_tie_leg(legs)
    legs = _repair_leg_directions(legs, stated_area)
    legs = _repair_single_leg_universal(legs, stated_area)
    legs = _repair_two_leg_ocr_digits(legs, stated_area)
    return legs, stated_area

def _evaluate_traverse_quality(
    legs: list[dict[str, object]],
    stated_area: float | None,
) -> dict[str, object]:
    if len(legs) < 3:
        return {
            "score": -1000.0 + len(legs) * 10.0,
            "verified": False,
            "closure_error": None,
            "computed_area": None,
            "stated_area": stated_area,
            "area_diff_pct": None,
            "leg_count": len(legs),
            "self_intersects": False,
            "has_hairpin": False,
            "sequence_ok": False,
        }
    perim = sum(float(l["distance"]) for l in legs) or 1.0
    err = _traverse_closure(legs)
    area = _traverse_area(legs)
    self_x = _traverse_self_intersects(legs)
    hairpin = _has_hairpin_spike(legs)
    seq_issues = _traverse_integrity_issues(legs)
    seq_ok = len(seq_issues) == 0
    area_diff_pct = (
        abs(area - stated_area) / stated_area * 100.0
        if (stated_area is not None and stated_area > 0)
        else None
    )
    tol = max(0.5, perim * 0.02)
    area_ok = area_diff_pct is None or area_diff_pct <= 8.0
    verified = (err <= tol) and (not self_x) and (not hairpin) and area_ok

    score = 0.0
    if verified:
        score += 1000.0
    score += min(len(legs), 30) * 8.0
    if seq_ok:
        score += 80.0
    else:
        score -= len(seq_issues) * 35.0
    if self_x:
        score -= 400.0
    if hairpin:
        score -= 350.0
    score -= min(err, 200.0) * 12.0
    if area_diff_pct is not None:
        score -= min(area_diff_pct, 100.0) * 6.0
    return {
        "score": round(score, 3),
        "verified": verified,
        "closure_error": round(err, 4),
        "computed_area": round(area, 2),
        "stated_area": stated_area,
        "area_diff_pct": round(area_diff_pct, 2) if area_diff_pct is not None else None,
        "leg_count": len(legs),
        "self_intersects": self_x,
        "has_hairpin": hairpin,
        "sequence_ok": seq_ok,
    }


def _fuse_leg_lists(
    legs_a: list[dict[str, object]],
    legs_b: list[dict[str, object]],
    stated_area: float | None,
) -> list[dict[str, object]] | None:
    if not legs_a or not legs_b:
        return None

    def by_target(legs: list[dict[str, object]]) -> dict[int, dict[str, object]]:
        out: dict[int, dict[str, object]] = {}
        for idx, leg in enumerate(legs):
            t = str(leg.get("target") or "").lower()
            if "beginning" in t:
                key = 1
            else:
                m = re.search(r"\d+", t)
                key = int(m.group()) if m else (idx + 2)
            if key not in out:
                out[key] = leg
        return out

    map_a = by_target(legs_a)
    map_b = by_target(legs_b)
    all_keys = sorted(k for k in (set(map_a) | set(map_b)) if k >= 2)
    if 1 in map_a or 1 in map_b:
        all_keys.append(1)
    if len(all_keys) < 3:
        return None

    slots: list[list[dict[str, object]]] = []
    diff_count = 0
    for key in all_keys:
        la, lb = map_a.get(key), map_b.get(key)
        if la and lb:
            same = all(
                str(la.get(f)) == str(lb.get(f))
                for f in ("ns", "deg", "minutes", "seconds", "ew", "distance")
            )
            if same:
                slots.append([la])
            else:
                diff_count += 1
                slots.append([la, lb])
        elif la:
            slots.append([la])
        elif lb:
            slots.append([lb])

    if diff_count > 6:
        return None

    best: tuple[float, list[dict[str, object]]] | None = None
    for choice in product(*slots):
        cand = [dict(leg) for leg in choice]
        cand = _repair_leg_directions(cand, stated_area)
        q = _evaluate_traverse_quality(cand, stated_area)
        sc = float(q["score"])
        if best is None or sc > best[0]:
            best = (sc, cand)
    return best[1] if best else None


def _format_legs_as_prose(legs: list[dict[str, object]]) -> str:
    lines: list[str] = []
    for idx, leg in enumerate(legs):
        target = str(leg.get("target") or "")
        pt_m = re.search(r"\d+", target)
        if "beginning" in target.lower() or idx == len(legs) - 1:
            dest = "the point of beginning"
        elif pt_m:
            dest = f"point {pt_m.group()}"
        else:
            dest = f"point {idx + 2}"
        minutes = str(leg.get("minutes") or "00").zfill(2)
        seconds = str(leg.get("seconds") or "00")
        seconds = seconds.zfill(2) if "." not in seconds else seconds
        lines.append(
            f"thence {leg['ns']}. {int(leg['deg']):02d} deg. "
            f"{minutes}' {seconds}\" {leg['ew']}., "
            f"{leg['distance']} m. to {dest};"
        )
    return "\n".join(lines)


def _replace_traverse_legs_in_summary(summary_text: str, fused_legs: list[dict[str, object]]) -> str:
    leg_block = _format_legs_as_prose(fused_legs)
    start_m = re.search(
        r"\b(?:thence|thereafter|then|next|finally|lastly)\s*,?\s*(?:along\s+[^,;]{1,40},?\s*)?"
        r"(?:DUE\s+(?:NORTH|SOUTH|EAST|WEST)|(?:NORTH|SOUTH|[NS])\.?\s*\d{1,2}\s*(?:deg|°|º|d|[-:\s]\d))",
        summary_text,
        re.IGNORECASE,
    )
    if start_m:
        tail = summary_text[start_m.start() :]
        end_candidates: list[int] = []
        pob_m = re.search(
            r"\bto\s+(?:the\s+)?(?:point|place|corner|cor\.?)\s+of\s+(?:the\s+)?(?:beginning|commencement|start)\b[.;,]*",
            tail,
            re.IGNORECASE,
        )
        if pob_m:
            end_candidates.append(pob_m.end())
        area_m = re.search(
            r"\b(?:containing\s+(?:an?\s+)?area\b|AREA\s*[:=]|MEMORANDUM\s+OF\s+ENCUMBRANCES\b)",
            tail,
            re.IGNORECASE,
        )
        if area_m:
            end_candidates.append(area_m.start())
        span_end = start_m.start() + (min(end_candidates) if end_candidates else len(tail))
        before = summary_text[: start_m.start()].rstrip(" ,;.")
        after = summary_text[span_end:].lstrip(" ,;.")
        parts: list[str] = []
        if before:
            parts.append(before + ";")
        parts.append(leg_block)
        if after:
            parts.append(after)
        return "\n".join(parts).strip()

    hdr_m = re.search(
        r"\b(?:LINES?|CORNERS?|COURSES?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\s*\|?\s*DISTANCES?(?:\s*\([^)]*\))?",
        summary_text,
        re.IGNORECASE,
    )
    if hdr_m:
        tail = summary_text[hdr_m.start() :]
        area_m = re.search(
            r"\b(?:AREA\s*[:=]|containing\s+(?:an?\s+)?area\b|MEMORANDUM\s+OF\s+ENCUMBRANCES\b)",
            tail,
            re.IGNORECASE,
        )
        span_end = hdr_m.start() + (area_m.start() if area_m else len(tail))
        before = summary_text[: hdr_m.start()].rstrip()
        after = summary_text[span_end:].lstrip()
        return "\n".join(p for p in (before, leg_block, after) if p).strip()

    return (summary_text.rstrip() + "\n" + leg_block).strip()

_ETITLE_FOOTER_KEYS_RE = re.compile(
    r"^(?:AREA|DESCRIPTION\s+OF\s+CORNERS|BEARINGS|DECLINATION|"
    r"DATE\s+OF\s+(?:ORIGINAL\s+|SUBDIVISION\s+|SUBD/CONS\s+|CONSOLIDATION\s+|RELOCATION\s+)?SURVEY|"
    r"DATE\s+APPROVED|GEODETIC\s+ENGINEER|NOTES?)\s*:",
    re.IGNORECASE,
)


def _rejoin_wrapped_identifiers(text: str) -> str:
    # Rejoin plan/lot codes split mid-number across narrow columns (e.g. PSD-0\n4-280248,
    # PSD-04-2589\n66, PSD-40638\n0, (LRA)PSD-\nE2022011638) without gluing the next table row.
    text = re.sub(
        r"(\b(?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|AP|AS|RS|SP))--+",
        r"\1-",
        text,
        flags=re.IGNORECASE,
    )
    plan_wrap_re = re.compile(
        r"(\b(?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|AP|AS|RS|SP)-[A-Z0-9-]*)"
        r"[ \t]*\r?\n[ \t]*"
        r"(?!\d{1,3}(?:\s*[-–—]\s*\d{1,3})+\s*(?:\||NE|NW|SE|SW|N|S|E|W|NORTH|SOUTH|EAST|WEST|NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|[NS]\.?\s*\d)\b)"
        r"([A-Z]?\d[A-Z0-9-]*)(?=\s*[,;.\r\n]|$)",
        re.IGNORECASE,
    )
    text = plan_wrap_re.sub(r"\1\2", text)
    text = re.sub(r"(\bto\s+the\s+point\s+of)\s*\r?\n\s*(beginning\b)", r"\1 \2", text, flags=re.IGNORECASE)
    return text


def _format_etitle_leg_row(idx: int, total: int, leg: dict[str, object]) -> str:
    start_pt = idx + 1
    target_str = str(leg.get("target") or "")
    if "beginning" in target_str.lower() or idx == total - 1:
        end_pt = 1
    else:
        m = re.search(r"\d+", target_str)
        end_pt = int(m.group()) if m else (idx + 2)
    deg = int(leg["deg"])
    mins = str(leg.get("minutes") or "00").zfill(2)
    secs_raw = str(leg.get("seconds") or "00").strip()
    try:
        secs_num = float(secs_raw)
    except ValueError:
        secs_num = 0.0
    sec_part = f' {secs_raw.zfill(2)}"' if secs_num > 0 else ""
    dist_val = float(str(leg["distance"]).replace(",", ""))
    return f"{start_pt}-{end_pt} {leg['ns']}. {deg:02d}° {mins}'{sec_part} {leg['ew']} {dist_val:.2f} M."


_COMPASS_ONLY_RE = re.compile(
    r"^(?:(?:ON\s+THE\s+)?(?:NORTH(?:EAST|WEST)?(?:ERLY|WARD)?|SOUTH(?:EAST|WEST)?(?:ERLY|WARD)?|"
    r"EAST(?:ERLY|WARD)?|WEST(?:ERLY|WARD)?|N\.?\s*E\.?|N\.?\s*W\.?|S\.?\s*E\.?|S\.?\s*W\.?|"
    r"N\.?|S\.?|E\.?|W\.?|ADJ\.?|BY)(?:\s*(?:,|&|/|AND)\s*)?)+$",
    re.IGNORECASE,
)

_ETITLE_DIR_ONLY_RE = re.compile(
    r"^(?:(?:NORTHEASTERLY|NORTHWESTERLY|SOUTHEASTERLY|SOUTHWESTERLY|"
    r"NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|"
    r"NORTH\s*[- ]?\s*EAST|NORTH\s*[- ]?\s*WEST|SOUTH\s*[- ]?\s*EAST|SOUTH\s*[- ]?\s*WEST|"
    r"NORTHERLY|SOUTHERLY|EASTERLY|WESTERLY|NORTHWARD|SOUTHWARD|EASTWARD|WESTWARD|"
    r"NORTH|SOUTH|EAST|WEST|N\.?\s*E\.?|N\.?\s*W\.?|S\.?\s*E\.?|S\.?\s*W\.?|N|S|E|W|ADJ)\.?"
    r"(?:\s*(?:,|&|/|AND)\s*)?)+$",
    re.IGNORECASE,
)


def _is_bare_compass_direction(val: str) -> bool:
    s = re.sub(r"\s+", " ", str(val or "")).strip(" ,;.:|-")
    return bool(s and _COMPASS_ONLY_RE.fullmatch(s))


def _parse_etitle_boundaries_block(bnd_body: str) -> list[str]:
    # Handles inline rows, multi-line wrapped rows, and column-stacked OCR output on tilted scans.
    body = re.sub(
        r"[ \t]+(?=(?:LINES?\s+)?\d{1,3}(?:\s*[-–—]\s*\d{1,3})+\s*\|?\s*(?:NORTH|SOUTH|EAST|WEST|NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|NE|NW|SE|SW)\b)",
        "\n",
        bnd_body,
        flags=re.IGNORECASE,
    )
    cleaned_lines: list[str] = []
    for raw_ln in body.splitlines():
        ln = _clean_table_line(raw_ln)
        ln = re.sub(r"^\s*(?:[-*\u2022]+|\d+[.)])\s+(?=\d{1,3}\s*[-\u2013\u2014])", "", ln)
        if not ln or re.match(
            r"^(?:LINE|LINES|DIRECTION|DIRECTIONS|ADJOINING\s+LOT(?:\(S\)|S)?|LINES?\s+DIRECTIONS?(?:\s+ADJOINING\s+LOT(?:\(S\)|S)?)?)$",
            ln,
            re.IGNORECASE,
        ):
            continue
        cleaned_lines.append(ln)

    if not cleaned_lines:
        return []

    # 1. Detect column-stacked OCR (all LINE IDs, then DIRECTIONs, then ADJOINING LOT(S) in separate blocks)
    pt_only: list[str] = []
    dir_only: list[str] = []
    adj_only: list[str] = []
    for ln in cleaned_lines:
        rm = _ETITLE_BOUNDARY_ID_RE.match(ln)
        if rm and not rm.group("body").strip():
            pts = re.sub(r"\s*(?:[-–—]|to)\s*", "-", rm.group("points").strip(), flags=re.IGNORECASE)
            pt_only.append(pts)
        elif _ETITLE_DIR_ONLY_RE.fullmatch(ln):
            dir_only.append(re.sub(r"\s+", " ", ln.upper().replace(".", "")).strip())
        elif not rm:
            if adj_only and (
                ln.startswith("(")
                or (
                    re.match(r"^(?:RIGHT\s+OF\s+WAY|ROW|PSD|PCS|CSD|BSD|CAD|LRA|\d)", ln, re.IGNORECASE)
                    and not re.match(
                        r"^(?:LOT|ROAD|STREET|ALLEY|CREEK|CANAL|RIVER|PORTION|PROPERTY|BARANGAY|PROVINCIAL|NATIONAL|MUNICIPAL)\b",
                        ln,
                        re.IGNORECASE,
                    )
                )
            ):
                adj_only[-1] = adj_only[-1] + " " + ln
            else:
                adj_only.append(ln)

    if len(pt_only) >= 3 and len(pt_only) == len(adj_only) and (not dir_only or len(dir_only) == len(pt_only)):
        zipped: list[str] = []
        for idx, pts in enumerate(pt_only):
            d = dir_only[idx] if idx < len(dir_only) else "ADJ"
            adj = _clean_boundary_value_py(adj_only[idx])
            if adj and not _is_bare_compass_direction(adj):
                zipped.append(f"{pts} {d} {adj}")
        if zipped:
            return zipped

    # 2. Standard row-by-row parsing with wrapped continuation lines
    raw_rows: list[str] = []
    for ln in cleaned_lines:
        if _ETITLE_BOUNDARY_ID_RE.match(ln):
            raw_rows.append(ln)
        elif raw_rows:
            if _should_block_orphan_boundary_join(raw_rows[-1], ln):
                continue
            raw_rows[-1] += " " + ln

    bnd_rows: list[str] = []
    for row in raw_rows:
        rm = _ETITLE_BOUNDARY_ID_RE.match(row)
        if not rm:
            continue
        pts = re.sub(r"\s*(?:[-–—]|to)\s*", "-", rm.group("points").strip(), flags=re.IGNORECASE)
        rbody = rm.group("body").strip()
        cols = [c.strip() for c in rbody.split("|") if c.strip()]
        if len(cols) >= 2:
            dirs = re.sub(r"\s+", " ", cols[0].upper().replace(".", "")).strip()
            adj = " ".join(cols[1:])
        else:
            dm = _ETITLE_DIR_PREFIX_RE.match(rbody)
            if dm:
                dirs = re.sub(r"\s+", " ", dm.group("dirs").upper().replace(".", "")).strip()
                adj = dm.group("adj")
            elif _ETITLE_DIR_ONLY_RE.fullmatch(rbody):
                # Never emit bare compass direction (e.g. "5-1 ADJ NW") when adjoining lot column is missing
                continue
            else:
                dirs, adj = "ADJ", rbody
        adj = _clean_boundary_value_py(adj)
        if not adj or re.fullmatch(r"[0-9-]+", adj) or _is_bare_compass_direction(adj):
            continue
        bnd_rows.append(f"{pts} {dirs} {adj}")
    return bnd_rows


def _reconcile_multipage_tct_number(raw_text: str) -> str:
    # Sync faint Page 2/3 dot-matrix TCT header (e.g. 078-...) to bold Page 1 Transfer Certificate of Title No. (072-...).
    bold_m = re.search(
        r"\bTransfer\s+Certificate\s+of\s+Title[\s\S]{0,160}?\bNo\.?\s*[:#]?\s*([A-Z0-9]{2,5}-\d{6,14})\b",
        raw_text,
        re.IGNORECASE,
    )
    if not bold_m:
        return raw_text
    bold_tct = bold_m.group(1).upper()

    def _fix_hdr(m: re.Match[str]) -> str:
        hdr_val = m.group(2).upper()
        if hdr_val != bold_tct and len(hdr_val) == len(bold_tct):
            diffs = sum(1 for a, b in zip(hdr_val, bold_tct) if a != b)
            if diffs <= 2:
                return m.group(1) + bold_tct
        return m.group(0)

    return re.sub(r"(\bTCT\s+No\.?\s*[:#]?\s*)([A-Z0-9]{2,5}-\d{6,14})\b", _fix_hdr, raw_text, flags=re.IGNORECASE)


_SCANNER_KNOWLEDGE_CACHE: tuple[float, dict] = (-1.0, {})


def _load_scanner_knowledge() -> dict:
    global _SCANNER_KNOWLEDGE_CACHE
    kpath = Path(__file__).resolve().parent / "scanner_knowledge.json"
    if not kpath.is_file():
        return {}
    try:
        mtime = kpath.stat().st_mtime
        if _SCANNER_KNOWLEDGE_CACHE[0] == mtime:
            return _SCANNER_KNOWLEDGE_CACHE[1]
        data = json.loads(kpath.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            _SCANNER_KNOWLEDGE_CACHE = (mtime, data)
            return data
    except Exception:
        pass
    return {}


def _apply_learned_ocr_fixes(text: str) -> str:
    # Applies ONLY safe geodetic/LRA vocabulary fixes learned in scanner_knowledge.json.
    if not text:
        return text
    knowledge = _load_scanner_knowledge()
    fixes = knowledge.get("safe_ocr_word_fixes")
    if not isinstance(fixes, dict) or not fixes:
        return text
    out = text
    for wrong, right in fixes.items():
        if not wrong or not right or wrong == right:
            continue
        if not re.fullmatch(r"[A-Z]{4,}", str(wrong)) or not re.fullmatch(r"[A-Z]{4,}", str(right)):
            continue
        def _match_case(m: re.Match[str], repl: str = str(right)) -> str:
            tok = m.group(0)
            if tok.isupper():
                return repl.upper()
            if tok.istitle():
                return repl.title()
            if tok.islower():
                return repl.lower()
            return repl
        out = re.sub(rf"\b{re.escape(str(wrong))}\b", _match_case, out, flags=re.IGNORECASE)
    return out


_SUBD_PLAN_CODE_PFX = (
    r"(?:(?:\(LRA\)|LRA|\(LRC\)|LRC)\s*)?"
    r"(?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|IGPSI|AP|AS|RS|SP|CN|VS|BS|CS|TS|NR|IL|SI)"
)
_STRIP_SUBD_PLAN_BOILERPLATE_RE = re.compile(
    r",?\s*\b(?:OF\s+(?:THE\s+)?)?(?:(?:CONSOLIDATION[\s/-]+)?SUBDIVISION|CONSOLIDATION|RELOCATION|SURVEY|CADASTRAL)\s+PLAN(?:\s+NO\.?)?\s*[:#-]?\s*"
    + r"(?=" + _SUBD_PLAN_CODE_PFX + r"[\s-]*[A-Z]?\d)",
    re.IGNORECASE,
)
_STRIP_PLAIN_PLAN_BOILERPLATE_RE = re.compile(
    r",?\s*\b(?:OF\s+(?:THE\s+)?)?PLAN(?:\s+NO\.?)?\s*[:#-]?\s*"
    + r"(?=" + _SUBD_PLAN_CODE_PFX + r"[\s-]*[A-Z]?\d)",
    re.IGNORECASE,
)


def _strip_subdivision_plan_boilerplate(text: str) -> str:
    # Remove 'OF (THE) SUBDIVISION PLAN:' / 'SUBDIVISION PLAN' between a Lot name and its PSD/PCS/CAD code.
    if not text:
        return text
    out = _STRIP_SUBD_PLAN_BOILERPLATE_RE.sub(" ", text)
    out = _STRIP_PLAIN_PLAN_BOILERPLATE_RE.sub(" ", out)
    out = re.sub(
        r"(\bLOT\s+(?:NO\.?\s*[:#]?\s*)?[A-Z0-9-]+)\s*,\s*(?=" + _SUBD_PLAN_CODE_PFX + r"[\s-]*[A-Z]?\d)",
        r"\1 ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out


def _format_canonical_title_text(
    raw_text: str,
    verified_legs: list[dict[str, object]] | None = None,
) -> str:
    raw_text = _strip_subdivision_plan_boilerplate(_apply_learned_ocr_fixes(raw_text))
    try:
        _tmp_legs, _ = _extract_legs_from_any_text(raw_text)
        if len(_tmp_legs) >= 3:
            raw_text = _unmerge_waterway_road_in_raw_boundaries(raw_text, len(_tmp_legs))
    except Exception:
        pass
    # Produce a clean, page-ordered, human- and plotter-ready transcription matching standard PH eTitle / TCT layout.
    cleaned = _strip_markdown_formatting(str(raw_text or ""))
    cleaned = cleaned.translate(_FULLWIDTH_TRANSLATION)
    cleaned = _rejoin_wrapped_identifiers(cleaned)
    cleaned = _DOT_LEADER_RE.sub(" ", cleaned)
    cleaned = re.sub(r"---\s*(?:Page|File)\s+\d+[^-]*---", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()
    if not cleaned:
        return ""

    memo_split = re.split(
        r"\b(MEMORANDUM\s+OF\s+ENCUMBRANCES)\b",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    mother = memo_split[0].strip()
    memo_tail = (memo_split[1] + memo_split[2]).strip() if len(memo_split) >= 3 else ""

    bnd_m = re.search(r"\bBOUNDARIES\s*:", mother, re.IGNORECASE)
    tie_m = re.search(r"\bTIE\s+POINT\s*:", mother, re.IGNORECASE)
    tbl_m = _TABULAR_HEADER_RE.search(mother)
    is_tabular_etitle = bool(bnd_m or (tie_m and tbl_m) or (tbl_m and verified_legs))

    if is_tabular_etitle:
        first_table_pos = min(m.start() for m in (bnd_m, tie_m, tbl_m) if m is not None)
        prefix_block = mother[:first_table_pos].strip()
        prefix_lines = [
            re.sub(r"[ \t]+", " ", ln).strip()
            for ln in prefix_block.splitlines()
            if ln.strip()
        ]
        out_parts: list[str] = []
        if prefix_lines:
            out_parts.append("\n".join(prefix_lines))

        if bnd_m:
            bnd_end_candidates = [
                m.start()
                for m in (tie_m, tbl_m)
                if m is not None and m.start() > bnd_m.end()
            ]
            area_after_bnd = re.search(r"\bAREA\s*[:=]", mother[bnd_m.end() :], re.IGNORECASE)
            if area_after_bnd:
                bnd_end_candidates.append(bnd_m.end() + area_after_bnd.start())
            bnd_end = min(bnd_end_candidates) if bnd_end_candidates else len(mother)
            bnd_body = mother[bnd_m.end() : bnd_end]
            bnd_body = re.sub(
                r"[ \t]+(?=(?:LINES?\s+)?\d{1,3}(?:\s*[-–—]\s*\d{1,3})+\s*\|?\s*(?:NORTH|SOUTH|EAST|WEST|NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|NE|NW|SE|SW)\b)",
                "\n",
                bnd_body,
                flags=re.IGNORECASE,
            )
            bnd_rows = _parse_etitle_boundaries_block(bnd_body)
            if bnd_rows:
                out_parts.append("BOUNDARIES:\nLINE DIRECTION ADJOINING LOT(S)\n" + "\n".join(bnd_rows))
            else:
                fallback_bnd = [
                    re.sub(r"[ \t]+", " ", ln).strip()
                    for ln in bnd_body.splitlines()
                    if ln.strip()
                ]
                if fallback_bnd:
                    out_parts.append("BOUNDARIES:\n" + "\n".join(fallback_bnd))

        table_anchors = [m.start() for m in (tie_m, tbl_m) if m is not None]
        if table_anchors:
            table_start = min(table_anchors)
            footer_m = re.search(r"^\s*AREA\s*[:=]", mother[table_start:], re.IGNORECASE | re.MULTILINE)
            if not footer_m:
                footer_m = re.search(r"\bAREA\s*[:=]", mother[table_start:], re.IGNORECASE)
            table_end = table_start + footer_m.start() if footer_m else len(mother)
            table_chunk = mother[table_start:table_end]

            tie_lines: list[str] = []
            if tie_m:
                tie_val_m = re.search(r"\bTIE\s+POINT\s*:\s*([^\r\n]+)", table_chunk, re.IGNORECASE)
                if tie_val_m:
                    tie_name = re.sub(
                        r"\b(?:LINES?|CORNERS?)\s+BEARINGS?\s+DISTANCES?.*$",
                        "",
                        tie_val_m.group(1),
                        flags=re.IGNORECASE,
                    ).strip(" ,;.")
                    tie_lines.append(f"TIE POINT: {tie_name}")
            tie_lines.append("LINE BEARING DISTANCE")
            to_c1_m = re.search(
                r"(?:\bTO\s+(?:CORNER|COR\.?|PT\.?)\s*1\b[^\r\n]*)",
                _split_inline_table_rows(table_chunk),
                re.IGNORECASE,
            )
            if to_c1_m:
                c1_clean = re.split(r"\s+\b1\s*[-–—]\s*2\b", re.sub(r"[ \t|]+", " ", to_c1_m.group(0)))[0].strip()
                tie_lines.append(c1_clean)
            if verified_legs and len(verified_legs) >= 3:
                for idx, leg in enumerate(verified_legs):
                    tie_lines.append(_format_etitle_leg_row(idx, len(verified_legs), leg))
            else:
                for row in _tabular_rows(table_chunk):
                    tie_lines.append(re.sub(r"[ \t|]+", " ", row).strip())
            out_parts.append("\n".join(tie_lines))

            if footer_m:
                footer_raw = mother[table_end:].strip()
                footer_lines: list[str] = []
                for raw_ln in footer_raw.splitlines():
                    s = re.sub(r"[ \t]+", " ", raw_ln).strip()
                    if not s:
                        continue
                    if _ETITLE_FOOTER_KEYS_RE.match(s) or not footer_lines:
                        footer_lines.append(s)
                    else:
                        footer_lines[-1] = footer_lines[-1].rstrip() + " " + s
                if footer_lines:
                    out_parts.append("\n".join(footer_lines))
    else:
        # Prose Judicial Form TCT/OCT/Patent OR Page 1 metadata-only page
        out_parts = []
        if mother:
            prose_body = mother
            if verified_legs and len(verified_legs) >= 3:
                prose_body = _replace_traverse_legs_in_summary(prose_body, verified_legs)
            prose_lines = [
                re.sub(r"[ \t]+", " ", ln).strip()
                for ln in prose_body.splitlines()
                if ln.strip()
            ]
            if prose_lines:
                out_parts.append("\n".join(prose_lines))

    if memo_tail:
        memo_lines = [
            re.sub(r"[ \t]+", " ", ln).strip()
            for ln in memo_tail.splitlines()
            if ln.strip()
        ]
        if memo_lines:
            out_parts.append("\n".join(memo_lines))

    return "\n\n".join(p for p in out_parts if p.strip())


_BND_DIR_PAT = (
    r"(?:NORTHEASTERLY|NORTHWESTERLY|SOUTHEASTERLY|SOUTHWESTERLY|"
    r"NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|"
    r"NORTH\s*[- ]?\s*EAST|NORTH\s*[- ]?\s*WEST|SOUTH\s*[- ]?\s*EAST|SOUTH\s*[- ]?\s*WEST|"
    r"NORTHERLY|SOUTHERLY|EASTERLY|WESTERLY|NORTHWARD|SOUTHWARD|EASTWARD|WESTWARD|"
    r"NORTH|SOUTH|EAST|WEST|N\.?\s*E\.?|N\.?\s*W\.?|S\.?\s*E\.?|S\.?\s*W\.?|N|S|E|W|ADJ)"
)
_BND_DIR_SEP = r"(?:\s*,\s*(?:&|and|/)\s*|\s*(?:,|&|/|and)\s*)"
_BND_PROSE_START_RE = re.compile(
    rf"(?:(?:(?:bounded|bound)\s+(?:on|to)|on)\s+(?:the\s+)?(?P<compass>{_BND_DIR_PAT})\b(?:\s*(?:side|boundary))?\.?"
    rf"(?:{_BND_DIR_SEP}(?:the\s+)?{_BND_DIR_PAT}\b(?:\s*(?:side|boundary))?\.?)*"
    rf"(?:\s*,?\s*along\s+(?:the\s+)?(?:lines?|points?)\s*(?:from\s+)?(?:point\s*)?(?P<lines1>[0-9,\s\-–—toand]+?))?"
    rf"|(?:[,;]\s*(?:and\s+)?|\band\s+)along\s+(?:the\s+)?(?:lines?|points?)\s*(?:from\s+)?(?:point\s*)?(?P<lines2>[0-9,\s\-–—toand]+?))"
    rf"\s*,?\s*(?:(?:which\s+)?is\s+bounded\s+by|\bbounded\s+by\b|\bbordered\s+by\b|\badjoined\s+by\b|\badjacent\s+to\b|\badjoining\b|\babutting\b|\bby\b)",
    re.IGNORECASE,
)


_D3_PLAN_PFX = r"(?:PCS|PSD|BSD|CSD|CCS|CAD|PLS|PSU|FLS|SWO|GSS|MSI|MSA|FPA|AP|AS|RS|SP)"


def _format_drawing3_boundary_label(raw: str) -> str:
    # Format adjoining boundary text to match Drawing3.txt ADJ-LOT convention.
    s = str(raw or "").strip()
    if not s:
        return ""
    s = s.upper()
    if s in {"UNSTATED", "UNSTATED ADJOINING LOT", "UNKNOWN"}:
        return ""
    s = re.sub(r"^\s*(?:ADJOINING\s+LOT(?:\(S\)|S)?|BOUNDARIES?)\s*[:|-]?\s*", "", s)
    s = re.sub(
        r"^\s*(?:ON\s+THE\s+)?(?:NORTH(?:EAST|WEST)?(?:ERLY)?|SOUTH(?:EAST|WEST)?(?:ERLY)?|"
        r"EAST(?:ERLY)?|WEST(?:ERLY)?|N\.?E\.?|N\.?W\.?|S\.?E\.?|S\.?W\.?)\s*"
        r"(?:,\s*ALONG\s+LINES?\s+\d+(?:\s*[-–—]\s*\d+)*\s*)?(?:BY\s+)?",
        "",
        s,
    )
    s = re.sub(r"^\s*(?:ALONG\s+)?LINES?\s+\d+(?:\s*[-–—]\s*\d+)*\s*(?:BY\s+)?", "", s)
    s = re.sub(r"^\s*BY\s+", "", s)

    def _keep_or_drop_paren(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if re.search(
            r"\b(?:LRA|ROW|ROAD|RIGHT\s+OF\s+WAY|WIDE|ALLEY|CREEK|CANAL|PSD|PCS|CSD|BSD|CAD|PLS|PSU)\b",
            inner,
        ):
            return " (" + inner + ")"
        return " "

    s = re.sub(r"\s*\(([^)]+)\)", _keep_or_drop_paren, s)
    s = _strip_subdivision_plan_boilerplate(s)
    s = re.sub(r"\b(?:OF\s+(?:THE\s+)?)?(?:CONSOLIDATION[\s/-]+)?SUBDIVISION\s+PLAN(?:\s+NO\.?)?\b", " ", s)
    s = re.sub(r"[,;|]+", " ", s)
    s = re.sub(rf"\b({_D3_PLAN_PFX})\s*-\s*", r"\1-", s)
    s = re.sub(rf"([A-Z0-9])({_D3_PLAN_PFX}-[0-9A-Z])", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[.\-:,;]+$", "", s).strip()
    if not s or _is_bare_compass_direction(s):
        return ""
    return s


def _clean_boundary_value_py(val: str) -> str:
    s = re.sub(r"\bADJOINING\s+LOT(?:\(S\)|S)?\b", " ", str(val or ""), flags=re.IGNORECASE)
    s = re.sub(r"^\s*(?:LINE|DIRECTION)\b\s*[:|]?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" ,;.|")
    s = re.sub(r",\s*,+", ", ", s)
    if _is_bare_compass_direction(s):
        return ""
    return s


def _heal_boundary_chain_ocr(line_spec: str, n_legs: int) -> str:
    # Safely repair single-digit OCR slips inside monotonic boundary point chains (e.g. '4-3-6-7-8' -> '4-5-6-7-8').
    if not line_spec or n_legs < 3:
        return line_spec
    parts = re.split(r"(\s*(?:,|&|/|\band\b)\s*)", line_spec, flags=re.IGNORECASE)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        raw_nums = re.findall(r"\d+", part)
        if len(raw_nums) < 3:
            out.append(part)
            continue
        fixed = [int(x) for x in raw_nums]
        for i in range(1, len(fixed) - 1):
            prev_v, next_v = fixed[i - 1], fixed[i + 1]
            if not (1 <= prev_v <= n_legs and 1 <= next_v <= n_legs):
                continue
            exp_fwd = (prev_v % n_legs) + 1
            if next_v == (exp_fwd % n_legs) + 1 and fixed[i] != exp_fwd:
                fixed[i] = exp_fwd
                continue
            exp_bwd = ((prev_v - 2) % n_legs) + 1
            if next_v == ((exp_bwd - 2) % n_legs) + 1 and fixed[i] != exp_bwd:
                fixed[i] = exp_bwd
        if 1 <= fixed[1] <= n_legs and 1 <= fixed[2] <= n_legs:
            if fixed[2] == (fixed[1] % n_legs) + 1 and not (1 <= fixed[0] <= n_legs):
                fixed[0] = ((fixed[1] - 2) % n_legs) + 1
        if 1 <= fixed[-2] <= n_legs and 1 <= fixed[-3] <= n_legs:
            if fixed[-2] == (fixed[-3] % n_legs) + 1 and not (1 <= fixed[-1] <= n_legs):
                fixed[-1] = (fixed[-2] % n_legs) + 1
        out.append("-".join(str(x) for x in fixed))
    return "".join(out)


def _should_block_orphan_boundary_join(prev_row: str, next_line: str) -> bool:
    # Block gluing an orphaned feature (like standalone 'ROAD') onto an already-finished waterway or cadastre row,
    # while keeping legitimate wrapped lot/road lines (e.g. 'ROAD\nLOT 12540-C-9' or 'LOT 5\nROAD PSD-4A-001260').
    prev_clean = prev_row.strip()
    next_clean = next_line.strip()
    if not prev_clean or not next_clean:
        return False
    if re.search(r"\b(?:RIVER|CREEK|BROOK|ESTERO|CANAL)\s*[.,;]*$", prev_clean, re.IGNORECASE):
        if re.match(r"^(?:ROAD|STREET|ALLEY|HIGHWAY|LOT\s+[A-Z0-9-]+)\b", next_clean, re.IGNORECASE):
            return True
    if re.search(
        r"(?:\bCADASTRE|\b(?:PSD|PCS|CSD|BSD|CAD|PLS|PSU)-[A-Z0-9-]{4,})\s*[.,;]*$",
        prev_clean,
        re.IGNORECASE,
    ):
        if re.fullmatch(r"(?:ROAD|STREET|ALLEY|HIGHWAY|CREEK|RIVER|CANAL)[.,;\s]*", next_clean, re.IGNORECASE):
            return True
    return False


def _parse_boundary_line_chains(line_spec: str, n_legs: int) -> list[int]:
    if not line_spec or n_legs <= 0:
        return []
    line_spec = _heal_boundary_chain_ocr(line_spec, n_legs)
    indices: list[int] = []
    for chain in re.split(r"\s*(?:,|&|/|\band\b)\s*", line_spec, flags=re.IGNORECASE):
        nums = [int(x) for x in re.findall(r"\d+", chain) if 1 <= int(x) <= n_legs]
        if len(nums) < 2:
            continue
        for k in range(len(nums) - 1):
            a, b = nums[k], nums[k + 1]
            if a == b:
                continue
            # Forward adjacent (e.g. 1-2 -> 0, 5-1 -> 4)
            if b == (a % n_legs) + 1:
                idx = a - 1
                if idx not in indices:
                    indices.append(idx)
                continue
            # Backward adjacent (e.g. 1-5 on 5-sided lot -> 4, 2-1 -> 0) — never wrap N-1 sides
            if a == (b % n_legs) + 1:
                idx = b - 1
                if idx not in indices:
                    indices.append(idx)
                continue
            # Non-adjacent pair (e.g. 1-3): take only the shorter walk around the polygon
            fwd_steps = (b - a) % n_legs
            bwd_steps = (a - b) % n_legs
            if fwd_steps <= bwd_steps:
                cur = a - 1
                for _ in range(fwd_steps):
                    if cur not in indices:
                        indices.append(cur)
                    cur = (cur + 1) % n_legs
            else:
                cur = (a - 2) % n_legs
                for _ in range(bwd_steps):
                    if cur not in indices:
                        indices.append(cur)
                    cur = (cur - 1) % n_legs
    return indices

def _leg_outward_compass_hints(legs: list[dict[str, object]]) -> list[str]:
    if len(legs) < 3:
        return []
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    x = y = 0.0
    for leg in legs:
        r = math.radians(_leg_azimuth(leg))
        d = float(leg["distance"])
        x += d * math.sin(r)
        y += d * math.cos(r)
        pts.append((x, y))
    poly = pts[:-1]
    n = len(poly)
    signed_area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n)) / 2.0
    orient = 1.0 if signed_area >= 0 else -1.0
    sectors = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    hints: list[str] = []
    for i in range(n):
        p1, p2 = pts[i], pts[i + 1]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = orient * (dy / length), orient * (-dx / length)
        az = (math.degrees(math.atan2(nx, ny)) + 360.0) % 360.0
        primary = sectors[int(((az + 22.5) % 360.0) // 45.0)]
        quad = ("NE" if az < 90 else "SE" if az < 180 else "SW" if az < 270 else "NW")
        hints.append(primary if primary == quad else f"{quad}/{primary}")
    return hints


_COMPASS_AZ_DEG = {
    "N": 0.0, "NE": 45.0, "E": 90.0, "SE": 135.0,
    "S": 180.0, "SW": 225.0, "W": 270.0, "NW": 315.0,
}


def _deskew_image_if_tilted(image: np.ndarray) -> np.ndarray:
    # Align tilted phone photos horizontally so borderless 3-column BOUNDARIES tables
    # (LINE | DIRECTION | ADJOINING LOT(S)) never drift vertically across columns.
    if image is None or getattr(image, "size", 0) == 0:
        return image
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        skew = _estimate_skew_angle(gray)
        if 0.25 <= abs(skew) <= 6.0:
            return _rotate_bound(image, skew)
    except Exception:
        pass
    return image


def _parse_compass_tokens_py(raw_dir: str) -> list[str]:
    s = re.sub(r"[^A-Z\s,/-]", " ", str(raw_dir or "").upper())
    s = re.sub(r"\bNORTH\s*[- ]?\s*EAST(?:ERLY)?\b|\bNORTHEAST(?:ERLY)?\b", "NE", s)
    s = re.sub(r"\bNORTH\s*[- ]?\s*WEST(?:ERLY)?\b|\bNORTHWEST(?:ERLY)?\b", "NW", s)
    s = re.sub(r"\bSOUTH\s*[- ]?\s*EAST(?:ERLY)?\b|\bSOUTHEAST(?:ERLY)?\b", "SE", s)
    s = re.sub(r"\bSOUTH\s*[- ]?\s*WEST(?:ERLY)?\b|\bSOUTHWEST(?:ERLY)?\b", "SW", s)
    s = re.sub(r"\bNORTH(?:ERLY|WARD)?\b", "N", s)
    s = re.sub(r"\bSOUTH(?:ERLY|WARD)?\b", "S", s)
    s = re.sub(r"\bEAST(?:ERLY|WARD)?\b", "E", s)
    s = re.sub(r"\bWEST(?:ERLY|WARD)?\b", "W", s)
    return [t for t in re.findall(r"\b(?:NE|NW|SE|SW|N|S|E|W)\b", s) if t in _COMPASS_AZ_DEG]


def _extract_boundary_dirs_py(text: str, n_legs: int) -> dict[int, str]:
    # Extract stated compass directions per 0-based leg index to preserve them and detect row shifts.
    if not text or n_legs < 3:
        return {}
    mother = re.split(r"\bMEMORANDUM\s+OF\s+ENCUMBRANCES\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    mother = _rejoin_wrapped_identifiers(mother)
    dirs_map: dict[int, str] = {}
    bnd_m = re.search(
        r"\bBOUNDARIES\s*:\s*([\s\S]*?)(?=\bTIE\s+POINT\s*:|\b(?:LINES?|CORNERS?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\b|\b(?:BEGINNING|COMMENCING|STARTING)\s+AT\b|\bAREA\s*[:=]|$)",
        mother,
        re.IGNORECASE,
    )
    if bnd_m:
        for row in _parse_etitle_boundaries_block(bnd_m.group(1)):
            rm = _ETITLE_BOUNDARY_ID_RE.match(row)
            if not rm:
                continue
            pts_spec = re.sub(r"\s*(?:[-\u2013\u2014]|to)\s*", "-", rm.group("points").strip(), flags=re.IGNORECASE)
            rbody = rm.group("body").strip()
            dm = _ETITLE_DIR_PREFIX_RE.match(rbody)
            d_txt = re.sub(r"\s+", " ", dm.group("dirs").upper().replace(".", "")).strip() if dm else ""
            if d_txt and d_txt != "ADJ":
                for idx in _parse_boundary_line_chains(pts_spec, n_legs):
                    dirs_map[idx] = d_txt
    return dirs_map


def _boundary_compass_mismatch_count(
    text: str,
    legs: list[dict[str, object]],
) -> int:
    # Count legs whose stated boundary compass direction contradicts the parcel's true outward normal.
    # 2+ mismatches strongly indicates a row-shifted BOUNDARIES table.
    n_legs = len(legs)
    if n_legs < 3:
        return 0
    hints = _leg_outward_compass_hints(legs)
    dirs_map = _extract_boundary_dirs_py(text, n_legs)
    mismatches = 0
    for idx, stated_dir in dirs_map.items():
        if idx >= len(hints):
            continue
        stated_toks = _parse_compass_tokens_py(stated_dir)
        exp_toks = _parse_compass_tokens_py(hints[idx])
        if not stated_toks or not exp_toks:
            continue
        ok = any(
            abs(((_COMPASS_AZ_DEG[st] - _COMPASS_AZ_DEG[ex] + 180.0) % 360.0) - 180.0) <= 67.5
            for st in stated_toks
            for ex in exp_toks
        )
        if not ok:
            mismatches += 1
    return mismatches



def _boundary_map_has_corruption(bnd_map: dict[int, str], n_legs: int) -> bool:
    if len(bnd_map) < n_legs:
        return True
    header_leak_re = re.compile(r"\b(?:ADJOINING\s+LOT|DIRECTION\b|^LINE\b)", re.IGNORECASE)
    for idx in range(n_legs):
        raw_val = bnd_map.get(idx, "")
        s = raw_val.strip(" ,;.")
        if not s or len(s) < 3 or _is_bare_compass_direction(s):
            return True
        if header_leak_re.search(s):
            return True
        if re.fullmatch(r"[0-9-]+", s):
            return True
        if re.match(r"^\(?RIGHT\s+OF\s+WAY\b", s, re.IGNORECASE) and "LOT" not in s.upper():
            return True
        if re.search(r"\b(?:RIVER|CREEK|BROOK|ESTERO|CANAL)\s+ROAD\b", s, re.IGNORECASE):
            return True
    return False


_WATERWAY_WORD_PAT = r"(?:RIVER|CREEK|BROOK|ESTERO|CANAL|STREAM|SAPA|ILOG|LAKE|LAGUNA|BAY|SEA)"
_GLUED_WATERWAY_ROAD_TAIL_RE = re.compile(
    rf"^(?P<waterway>.+?\b{_WATERWAY_WORD_PAT})\s*[.,;/&-]*\s+"
    r"(?P<road>(?:(?:BARANGAY|PROVINCIAL|NATIONAL|MUNICIPAL|CITY|ACCESS|SERVICE|SUBDIVISION|EXISTING|PROPOSED)\s+)?"
    r"(?:ROAD|STREET|ALLEY|HIGHWAY|LANE|AVENUE|RIGHT\s+OF\s+WAY|R\.?O\.?W\.?)"
    r"(?:\s+LOT\s+[A-Z0-9-]+)?(?:\s*\([^)]*\))?)\s*[.,;]*$",
    re.IGNORECASE,
)
_GLUED_ROAD_WATERWAY_HEAD_RE = re.compile(
    r"^(?P<road>(?:(?:BARANGAY|PROVINCIAL|NATIONAL|MUNICIPAL|CITY|ACCESS|SERVICE|SUBDIVISION|EXISTING|PROPOSED)\s+)?"
    r"(?:ROAD|STREET|ALLEY|HIGHWAY|LANE|AVENUE|RIGHT\s+OF\s+WAY|R\.?O\.?W\.?)"
    r"(?:\s+LOT\s+[A-Z0-9-]+)?)\s*[.,;/&-]*\s+"
    rf"(?P<waterway>[A-Z][A-Z0-9 .'-]*\b{_WATERWAY_WORD_PAT})\s*[.,;]*$",
    re.IGNORECASE,
)


def _split_glued_waterway_and_road(adj_text: str) -> tuple[str, str]:
    s = re.sub(r"\s+", " ", str(adj_text or "")).strip(" ,;.")
    m = _GLUED_WATERWAY_ROAD_TAIL_RE.match(s)
    if m:
        return m.group("waterway").strip(" ,;."), m.group("road").strip(" ,;.")
    m2 = _GLUED_ROAD_WATERWAY_HEAD_RE.match(s)
    if m2:
        return m2.group("road").strip(" ,;."), m2.group("waterway").strip(" ,;.")
    return s, ""


def _unmerge_waterway_road_in_raw_boundaries(raw_text: str, n_legs: int) -> str:
    if not raw_text or n_legs < 3:
        return raw_text
    bnd_m = re.search(
        r"(\bBOUNDARIES\s*:\s*)([\s\S]*?)(?=\bTIE\s+POINT\s*:|\b(?:LINES?|CORNERS?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\b|\b(?:BEGINNING|COMMENCING|STARTING)\s+AT\b|\bAREA\s*[:=]|$)",
        raw_text,
        re.IGNORECASE,
    )
    if not bnd_m:
        return raw_text
    block = bnd_m.group(2)
    lines = block.splitlines()
    covered: set[int] = set()
    parsed_entries: list[tuple[int, list[int], str, str]] = []
    for li, ln in enumerate(lines):
        rm = _ETITLE_BOUNDARY_ID_RE.match(ln.strip())
        if not rm:
            continue
        pts_spec = re.sub(r"\s*(?:[-–—]|to)\s*", "-", rm.group("points").strip(), flags=re.IGNORECASE)
        rbody = rm.group("body").strip()
        dm = _ETITLE_DIR_PREFIX_RE.match(rbody)
        adj_raw = dm.group("adj") if dm else rbody
        idxs = _parse_boundary_line_chains(pts_spec, n_legs)
        for idx in idxs:
            covered.add(idx)
        primary, overflow = _split_glued_waterway_and_road(adj_raw)
        if overflow:
            parsed_entries.append((li, idxs, primary, overflow))
    if not parsed_entries:
        return raw_text
    new_lines = list(lines)
    extra_rows: list[str] = []
    for li, idxs, primary, overflow in parsed_entries:
        rm = _ETITLE_BOUNDARY_ID_RE.match(new_lines[li].strip())
        if rm:
            pts_clean = _heal_boundary_chain_ocr(
                re.sub(r"\s*(?:[-–—]|to)\s*", "-", rm.group("points").strip(), flags=re.IGNORECASE),
                n_legs,
            )
            rbody = rm.group("body").strip()
            dm = _ETITLE_DIR_PREFIX_RE.match(rbody)
            dirs_txt = dm.group("dirs").strip() if dm else ""
            new_lines[li] = f"{pts_clean} {dirs_txt} {primary}".strip() if dirs_txt else f"{pts_clean} {primary}".strip()
        if idxs:
            cursor = (idxs[-1] + 1) % n_legs
            missing_chain: list[int] = []
            while cursor not in covered and len(missing_chain) < n_legs:
                missing_chain.append(cursor)
                covered.add(cursor)
                cursor = (cursor + 1) % n_legs
            if missing_chain:
                corners = [str(missing_chain[0] + 1)] + [str(((c + 1) % n_legs) + 1) for c in missing_chain]
                extra_rows.append(f"{'-'.join(corners)} {overflow}")
    if extra_rows:
        new_lines.extend(extra_rows)
    rebuilt_block = "\n".join(new_lines)
    if block.endswith("\n") and not rebuilt_block.endswith("\n"):
        rebuilt_block += "\n"
    return raw_text[: bnd_m.start(2)] + rebuilt_block + raw_text[bnd_m.end(2) :]


def _extract_boundary_map_py(text: str, n_legs: int) -> tuple[dict[int, str], bool]:
    if not text or n_legs < 3:
        return {}, False
    mother = re.split(r"\bMEMORANDUM\s+OF\s+ENCUMBRANCES\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    mother = _rejoin_wrapped_identifiers(mother)
    has_bnd_section = bool(
        re.search(r"\bBOUNDARIES\s*:|\b(?:bounded|bound)\s+(?:on|to)\s+(?:the\s+)?", mother, re.IGNORECASE)
    )
    mapped: dict[int, str] = {}

    bnd_m = re.search(
        r"\bBOUNDARIES\s*:\s*([\s\S]*?)(?=\bTIE\s+POINT\s*:|\b(?:LINES?|CORNERS?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\b|\b(?:BEGINNING|COMMENCING|STARTING)\s+AT\b|\bAREA\s*[:=]|$)",
        mother,
        re.IGNORECASE,
    )
    if bnd_m:
        body = _rejoin_wrapped_identifiers(bnd_m.group(1))
        overflow_queue: list[tuple[int, str]] = []
        for row in _parse_etitle_boundaries_block(body):
            rm = _ETITLE_BOUNDARY_ID_RE.match(row)
            if not rm:
                continue
            pts_spec = re.sub(r"\s*(?:[-–—]|to)\s*", "-", rm.group("points").strip(), flags=re.IGNORECASE)
            rbody = rm.group("body").strip()
            dm = _ETITLE_DIR_PREFIX_RE.match(rbody)
            adj = _clean_boundary_value_py(dm.group("adj") if dm else rbody)
            primary, overflow = _split_glued_waterway_and_road(adj)
            idxs = _parse_boundary_line_chains(pts_spec, n_legs)
            if primary and not _is_bare_compass_direction(primary):
                for idx in idxs:
                    mapped[idx] = primary
            if overflow and idxs:
                overflow_queue.append((idxs[-1], overflow))
        for last_idx, overflow_feat in overflow_queue:
            cursor = (last_idx + 1) % n_legs
            steps = 0
            while cursor not in mapped and steps < n_legs:
                mapped[cursor] = overflow_feat
                cursor = (cursor + 1) % n_legs
                steps += 1
    if not mapped and has_bnd_section:
        flat_m = re.sub(r"\s+", " ", mother).strip()
        bnd_start = re.search(r"\b(?:bounded|bound)\s+(?:on|to)\b", flat_m, re.IGNORECASE)
        if bnd_start:
            scope = re.split(
                r"\b(?:beginning|commencing|starting)\s+at\b|\bis\s+registered\b|\bIT\s+IS\s+FURTHER\s+CERTIFIED\b|\bTIE\s+POINT\s*:|\bcontaining\s+(?:an?\s+)?area\b",
                flat_m[bnd_start.start() :],
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            matches = list(_BND_PROSE_START_RE.finditer(scope))
            for mi, m in enumerate(matches):
                end = matches[mi + 1].start() if mi + 1 < len(matches) else len(scope)
                raw_adj = re.sub(r"[\s,;.]*(?:\band\b)?[\s,;.]*$", "", scope[m.end() : end], flags=re.IGNORECASE).strip()
                adj = _clean_boundary_value_py(raw_adj)
                line_spec = (m.group("lines1") or m.group("lines2") or "").strip()
                if adj and line_spec and not _is_bare_compass_direction(adj):
                    for idx in _parse_boundary_line_chains(line_spec, n_legs):
                        if idx not in mapped:
                            mapped[idx] = adj
    return mapped, has_bnd_section


def _detect_boundaries_roi(
    image: np.ndarray,
    ocr_lines: list[dict[str, object]],
) -> np.ndarray | None:
    # Tightly crop ONLY the BOUNDARIES / 'Bounded on the...' band (stopping right at TIE POINT / BEARINGS)
    # and upscale 2x so faint short rows like ROAD fill the Vision encoder cleanly.
    if crop_boundaries_band is not None and ocr_lines:
        try:
            band_crop, _ = crop_boundaries_band(_enhance_blurry_document(image, strong=True), ocr_lines, scale=2.0)
            if band_crop is not None and getattr(band_crop, "size", 0) > 0:
                return band_crop
        except Exception:
            pass
    h, w = image.shape[:2]
    if h < 120 or w < 120:
        return None
    cue_re = re.compile(
        r"\b(?:BOUNDARIES|BOUNDED\s+ON|ADJOINING\s+LOT|DIRECTION|ALONG\s+LINES?|PARCEL\s+OF\s+LAND)\b",
        re.IGNORECASE,
    )
    stop_re = re.compile(r"\b(?:TIE\s+POINT|TO\s+CORNER\s+1|BEARINGS?|BEGINNING\s+AT)\b", re.IGNORECASE)
    ys: list[tuple[float, float]] = []
    stop_y: float | None = None
    for line in ocr_lines:
        txt = str(line.get("text") or "")
        box = line.get("box")
        if not (isinstance(box, list) and len(box) == 4):
            continue
        if cue_re.search(txt):
            ys.append((float(box[1]), float(box[3])))
        elif ys and stop_re.search(txt) and float(box[1]) > min(p[0] for p in ys):
            stop_y = float(box[1]) if stop_y is None else min(stop_y, float(box[1]))
    if ys:
        y1 = max(0.0, min(p[0] for p in ys) - 0.03)
        y2 = min(1.0, (stop_y + 0.02) if stop_y is not None else (max(p[1] for p in ys) + 0.28))
        if y2 - y1 < 0.14:
            y2 = min(1.0, y1 + 0.30)
    else:
        y1, y2 = 0.04, 0.55
    py1 = max(0, int(round(y1 * h)))
    py2 = min(h, int(round(y2 * h)))
    if py2 - py1 < 60:
        return None
    return image[py1:py2, :]


def _ai_reverify_boundaries_with_image(
    image: np.ndarray,
    ocr_lines: list[dict[str, object]],
    legs: list[dict[str, object]],
    existing_map: dict[int, str],
    model: str,
) -> dict[int, tuple[str, str]]:
    n_legs = len(legs)
    target_model = _resolve_text_llm_model(model)
    if not target_model or n_legs < 3:
        return {}
    deskewed = _deskew_image_if_tilted(image)
    roi = _detect_boundaries_roi(deskewed, ocr_lines)
    if roi is None:
        roi = deskewed
    enhanced = _enhance_blurry_document(roi, strong=True)
    h, w = enhanced.shape[:2]
    scale = min(1.0, 1440.0 / max(w, h))
    if scale < 1.0:
        enhanced = cv2.resize(
            enhanced,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, enc = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        return {}
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    outward_hints = _leg_outward_compass_hints(legs)
    missing_pairs: list[str] = []
    guide_lines: list[str] = []
    for i in range(n_legs):
        pair = f"{i + 1}-{(i + 1) % n_legs + 1}"
        hint = outward_hints[i] if i < len(outward_hints) else "?"
        cur = str(existing_map.get(i) or "").strip()
        if not cur or _is_bare_compass_direction(cur):
            missing_pairs.append(pair)
            guide_lines.append(f"  Line {pair} (faces {hint}) -> MISSING, READ CAREFULLY")
        else:
            guide_lines.append(f"  Line {pair} (faces {hint})")
    line_guide = "\n".join(guide_lines)
    missing_note = (
        f"\nCRITICAL: Legs {', '.join(missing_pairs)} are currently missing or unclear. "
        "Look closely at the top and bottom rows of the BOUNDARIES section -- never skip short 1-word "
        "entries like ROAD, ALLEY, STREET, CREEK, CANAL, or RIVER, and make sure the lines form a "
        f"complete closed loop from 1-2 all the way back to {n_legs}-1."
        if missing_pairs
        else (
            f"\nCRITICAL: Verify that every leg from 1-2 through {n_legs}-1 matches its TRUE row and "
            "outward compass direction with zero row shifts."
        )
    )
    prompt = (
        "Read ONLY the BOUNDARIES / ADJOINING LOT(S) section of this deskewed Philippine land title image.\n"
        "IMPORTANT RULES:\n"
        "1. Match each boundary LINE in top-to-bottom order to its TRUE DIRECTION and ADJOINING LOT/FEATURE.\n"
        "2. Rejoin any survey plan code or lot description wrapped across two lines onto the SAME row.\n"
        "3. After any LOT name, omit boilerplate words like 'OF SUBDIVISION PLAN' and write the PSD/PCS/CAD code directly.\n"
        "4. Never shift rows by 1 line, never include column headers inside rows, never merge a RIVER/CREEK with a ROAD, "
        "and never emit a bare compass direction without its adjoining lot/feature.\n"
        f"This parcel has {n_legs} corners (closed loop 1-2 ... {n_legs}-1):\n{line_guide}{missing_note}\n"
        "Output ONLY one clean plain-text line per boundary row using pipe separators (NO bullets, NO Markdown, NO commentary):\n"
        "<LINE_CHAIN> | <DIRECTION> | <EXACT ADJOINING LOT OR FEATURE PRINTED IN IMAGE>"
    )
    options: dict[str, object] = {
        "temperature": 0.0,
        "repeat_penalty": 1.05,
        "repeat_last_n": 64,
        "num_ctx": 4096,
        "num_predict": 700,
    }
    if os.environ.get("OLLAMA_VISION_CPU", "").strip() == "1":
        options["num_gpu"] = 0

    try:
        res = _call_ollama_vision(b64, prompt, options, model=target_model)
    except Exception as exc:
        print(f"[WARN] AI boundary re-read skipped ({target_model}): {exc}", flush=True)
        return {}
    content, thinking = _extract_ollama_message_text(res)
    if not content and thinking and not _looks_like_thinking_monologue(thinking):
        content = thinking
    raw_out = _strip_markdown_formatting(content.strip()).strip()
    if not raw_out:
        return {}

    raw_out = _rejoin_wrapped_identifiers(raw_out)
    parsed: dict[int, tuple[str, str]] = {}
    dir_pref = re.compile(
        rf"^(?P<dirs>{_BND_DIR_PAT}\.?(?:{_BND_DIR_SEP}{_BND_DIR_PAT}\.?)*)\s+(?P<adj>.+)$",
        re.IGNORECASE,
    )
    for ln in raw_out.splitlines():
        clean_ln = _clean_table_line(ln)
        clean_ln = re.sub(r"^\s*(?:[-*\u2022]+|\d+[.)])\s+(?=\d{1,3}\s*[-\u2013\u2014])", "", clean_ln)
        rm = _ETITLE_BOUNDARY_ID_RE.match(clean_ln)
        if not rm:
            continue
        pts_spec = re.sub(r"\s*(?:[-\u2013\u2014]|to)\s*", "-", rm.group("points").strip(), flags=re.IGNORECASE)
        body = rm.group("body").strip()
        cols = [c.strip() for c in body.split("|") if c.strip()]
        if len(cols) >= 2:
            dirs = re.sub(r"\s+", " ", cols[0].upper().replace(".", "")).strip()
            adj = " ".join(cols[1:])
        else:
            dm = dir_pref.match(body)
            if dm:
                dirs = re.sub(r"\s+", " ", dm.group("dirs").upper().replace(".", "")).strip()
                adj = dm.group("adj")
            else:
                dirs, adj = "", body
        adj = _clean_boundary_value_py(adj)
        if adj and not re.fullmatch(r"[0-9-]+", adj) and not _is_bare_compass_direction(adj):
            primary, overflow = _split_glued_waterway_and_road(adj)
            idxs = _parse_boundary_line_chains(pts_spec, n_legs)
            for idx in idxs:
                fallback_dir = outward_hints[idx].split("/")[0] if idx < len(outward_hints) else "ADJ"
                parsed[idx] = (dirs or fallback_dir, primary)
            if overflow and idxs:
                nxt = (idxs[-1] + 1) % n_legs
                if nxt not in parsed:
                    fb_dir = outward_hints[nxt].split("/")[0] if nxt < len(outward_hints) else "ADJ"
                    parsed[nxt] = (fb_dir, overflow)
    return parsed


def _inject_reverified_boundaries(
    doc_text: str,
    n_legs: int,
    reverified: dict[int, tuple[str, str]],
) -> str:
    if not reverified or n_legs < 3:
        return doc_text
    existing_map, _ = _extract_boundary_map_py(doc_text, n_legs)
    merged_rows: list[str] = []
    for i in range(n_legs):
        pt_pair = f"{i + 1}-{(i + 1) % n_legs + 1}"
        if i in reverified:
            d, adj = reverified[i]
            merged_rows.append(f"{pt_pair} {d} {adj}")
        elif i in existing_map:
            clean_ex = _clean_boundary_value_py(existing_map[i])
            if clean_ex:
                merged_rows.append(f"{pt_pair} ADJ {clean_ex}")
    if not merged_rows:
        return doc_text
    block = "BOUNDARIES:\nLINE DIRECTION ADJOINING LOT(S)\n" + "\n".join(merged_rows)

    bnd_re = re.compile(
        r"\bBOUNDARIES\s*:[\s\S]*?(?=\bTIE\s+POINT\s*:|\b(?:LINES?|CORNERS?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\b|\b(?:BEGINNING|COMMENCING|STARTING)\s+AT\b|\bAREA\s*[:=]|$)",
        re.IGNORECASE,
    )
    if bnd_re.search(doc_text):
        return bnd_re.sub(lambda _: block + "\n\n", doc_text, count=1).strip()

    anchor = re.search(
        r"\b(?:TIE\s+POINT\s*:|(?:BEGINNING|COMMENCING|STARTING)\s+AT\b|thence\b)",
        doc_text,
        re.IGNORECASE,
    )
    if anchor:
        return (doc_text[: anchor.start()].rstrip() + "\n\n" + block + "\n\n" + doc_text[anchor.start() :].lstrip()).strip()
    return (doc_text.rstrip() + "\n\n" + block).strip()


def _reconcile_vision_and_ocr(
    vision_raw: str,
    ocr_raw: str,
) -> tuple[str, str, list[str], dict[str, object]]:
    # Score Vision, RapidOCR, and their leg-by-leg fusion mathematically so the tightest closed parcel wins.
    v_sum, v_issues = summarize_title_with_issues(vision_raw) if vision_raw.strip() else ("", [])
    o_sum, o_issues = summarize_title_with_issues(ocr_raw) if ocr_raw.strip() else ("", [])

    v_legs, v_area = _extract_legs_from_any_text(vision_raw)
    o_legs, o_area = _extract_legs_from_any_text(ocr_raw)
    stated_area = v_area or o_area

    v_q = _evaluate_traverse_quality(v_legs, stated_area)
    o_q = _evaluate_traverse_quality(o_legs, stated_area)

    chosen_engine = "vision"
    chosen_text = v_sum or vision_raw.strip()
    chosen_raw = vision_raw.strip()
    chosen_issues = list(v_issues)
    chosen_q = v_q

    if o_legs or v_legs:
        if float(o_q["score"]) > float(v_q["score"]) + 2.0:
            chosen_engine = "rapidocr"
            chosen_text = o_sum or ocr_raw.strip()
            chosen_raw = ocr_raw.strip()
            chosen_issues = list(o_issues)
            chosen_q = o_q

        if not chosen_q["verified"] and v_legs and o_legs:
            fused_legs = _fuse_leg_lists(v_legs, o_legs, stated_area)
            if fused_legs:
                f_q = _evaluate_traverse_quality(fused_legs, stated_area)
                if float(f_q["score"]) > float(chosen_q["score"]) + 1.0:
                    base_summary = v_sum if (v_sum and len(v_sum) >= len(o_sum)) else (o_sum or v_sum)
                    chosen_engine = "fused"
                    base_full = vision_raw.strip() if len(vision_raw.strip()) >= len(ocr_raw.strip()) else ocr_raw.strip()
                    chosen_text = _replace_traverse_legs_in_summary(base_full or base_summary, fused_legs)
                    chosen_raw = chosen_text
                    chosen_issues = _traverse_integrity_issues(fused_legs)
                    chosen_q = f_q
    else:
        v_enc = extract_encumbrances(vision_raw)
        o_enc = extract_encumbrances(ocr_raw)
        if len(o_enc) > len(v_enc) or (not vision_raw.strip() and ocr_raw.strip()):
            chosen_engine = "rapidocr"
            chosen_text = o_sum or ocr_raw.strip()
            chosen_raw = ocr_raw.strip()
            chosen_issues = list(o_issues)

    other_raw = ocr_raw if chosen_raw == vision_raw.strip() else vision_raw
    if other_raw.strip():
        # Graft adjoining boundaries from the other engine if it captured more sides cleanly
        n_ref_legs = max(len(v_legs), len(o_legs))
        if n_ref_legs >= 3:
            c_bnd, _ = _extract_boundary_map_py(chosen_raw, n_ref_legs)
            o_bnd, _ = _extract_boundary_map_py(other_raw, n_ref_legs)
            _c_dirs = _extract_boundary_dirs_py(chosen_raw, n_ref_legs)
            _o_dirs = _extract_boundary_dirs_py(other_raw, n_ref_legs)
            # Per-leg union (0-based indices 0..n_ref_legs-1) preserving true compass directions
            merged_graft: dict[int, tuple[str, str]] = {}
            _c_corrupt = _boundary_map_has_corruption(c_bnd, n_ref_legs)
            _o_corrupt = _boundary_map_has_corruption(o_bnd, n_ref_legs)
            for _leg_idx in range(n_ref_legs):
                _cv = str(c_bnd.get(_leg_idx) or "").strip()
                _ov = str(o_bnd.get(_leg_idx) or "").strip()
                _cv_ok = bool(_cv) and not _is_bare_compass_direction(_cv)
                _ov_ok = bool(_ov) and not _is_bare_compass_direction(_ov)
                if _c_corrupt and not _o_corrupt and _ov_ok:
                    merged_graft[_leg_idx] = (_o_dirs.get(_leg_idx) or _c_dirs.get(_leg_idx) or "ADJ", _ov)
                elif not _cv_ok and _ov_ok:
                    merged_graft[_leg_idx] = (_o_dirs.get(_leg_idx) or _c_dirs.get(_leg_idx) or "ADJ", _ov)
                elif _cv_ok:
                    merged_graft[_leg_idx] = (_c_dirs.get(_leg_idx) or _o_dirs.get(_leg_idx) or "ADJ", _cv)
            if merged_graft and (len(merged_graft) > len(c_bnd) or (_c_corrupt and not _o_corrupt)):
                chosen_raw = _inject_reverified_boundaries(chosen_raw, n_ref_legs, merged_graft)
        if not _extract_registered_owner(chosen_raw):
            alt_owner = _extract_registered_owner(other_raw)
            if alt_owner:
                chosen_text = f"Owner: {alt_owner}\n{chosen_text}".strip()
                chosen_raw = f"Owner: {alt_owner}\n{chosen_raw}".strip()

    winning_legs = (
        fused_legs if (chosen_engine == 'fused' and 'fused_legs' in locals() and fused_legs)
        else (o_legs if chosen_engine == 'rapidocr' else v_legs)
    )
    canonical_source = chosen_raw or chosen_text
    formatted_out = _format_canonical_title_text(canonical_source, winning_legs if len(winning_legs) >= 3 else None)
    if formatted_out:
        chosen_text = formatted_out
        chosen_raw = formatted_out
    verification = {
        **chosen_q,
        "engine": chosen_engine,
        "issues": chosen_issues,
    }
    return chosen_text, chosen_raw, chosen_issues, verification


def _flatten_illumination(image: np.ndarray) -> np.ndarray:
    # Fast shadow/glare flattening (~15ms via 4x downscaled background estimation).
    try:
        cleaned = _suppress_red_stamps(image)
        lab = cv2.cvtColor(cleaned, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        h, w = l_ch.shape[:2]
        small_w = max(16, w // 4)
        small_h = max(16, h // 4)
        small_l = cv2.resize(l_ch, (small_w, small_h), interpolation=cv2.INTER_AREA)
        k = max(7, min(19, round(max(small_h, small_w) * 0.035)))
        if k % 2 == 0:
            k += 1
        bg_small = cv2.morphologyEx(
            small_l,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        )
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        flat_l = cv2.divide(l_ch, np.maximum(bg, 1), scale=255)
        flat_l = cv2.createCLAHE(clipLimit=1.7, tileGridSize=(8, 8)).apply(flat_l)
        return cv2.cvtColor(cv2.merge((flat_l, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    except Exception:
        return image

def _detect_traverse_roi(
    image: np.ndarray,
    ocr_lines: list[dict[str, object]],
) -> np.ndarray | None:
    h, w = image.shape[:2]
    if h < 120 or w < 120:
        return None
    cue_re = re.compile(
        r"(?:\b(?:TIE\s+POINT|TO\s+CORNER|BEARINGS?|DISTANCES?|THENCE|BEGINNING\s+AT|AREA\s*[:=]|CONTAINING\s+AN\s+AREA)\b|"
        r"\b\d{1,3}\s*[-–—]\s*\d{1,3}\b|\b[NS]\.?\s*\d{1,2}\s*(?:°|º|deg|d))",
        re.IGNORECASE,
    )
    ys: list[tuple[float, float]] = []
    for line in ocr_lines:
        txt = str(line.get("text") or "")
        box = line.get("box")
        if cue_re.search(txt) and isinstance(box, list) and len(box) == 4:
            ys.append((float(box[1]), float(box[3])))
    if ys:
        y1 = max(0.0, min(p[0] for p in ys) - 0.06)
        y2 = min(1.0, max(p[1] for p in ys) + 0.06)
        if y2 - y1 > 0.78 or y2 - y1 < 0.08:
            y1, y2 = 0.24, 0.88
    else:
        y1, y2 = 0.24, 0.88
    py1 = max(0, int(round(y1 * h)))
    py2 = min(h, int(round(y2 * h)))
    if py2 - py1 < 60:
        return None
    return image[py1:py2, :]


def _auto_zoom_traverse_recheck(
    image: np.ndarray,
    model: str,
    ocr_lines: list[dict[str, object]],
    vision_raw: str,
    ocr_raw: str,
    text: str,
    raw_text: str,
    issues: list[str],
    verification: dict[str, object],
) -> tuple[str, str, list[str], dict[str, object]]:
    if verification.get("verified"):
        return text, raw_text, issues, verification
    combined = f"{vision_raw}\n{ocr_raw}"
    looks_like_traverse = (
        int(verification.get("leg_count") or 0) >= 1
        or bool(
            re.search(
                r"\b(?:BEARINGS?|DISTANCES?|THENCE|BEGINNING\s+AT|TO\s+CORNER\s+1|TIE\s+POINT)\b",
                combined,
                re.IGNORECASE,
            )
        )
    )
    if not looks_like_traverse:
        return text, raw_text, issues, verification

    roi = _detect_traverse_roi(image, ocr_lines)
    if roi is None:
        return text, raw_text, issues, verification

    roi_clean = _flatten_illumination(roi)
    zoom_vision = ""
    zoom_ocr = ""
    with ThreadPoolExecutor(max_workers=2) as pool:
        v_fut = pool.submit(_deep_read_image, roi_clean, model)
        o_fut = pool.submit(scan_image_array_with_details, roi_clean, None)
        try:
            zoom_vision = v_fut.result()
        except Exception:
            zoom_vision = ""
        try:
            zoom_ocr, _ = o_fut.result()
        except Exception:
            zoom_ocr = ""

    stated_area = _extract_stated_area_from_text(combined) or _extract_stated_area_from_text(
        f"{zoom_vision}\n{zoom_ocr}"
    )
    candidate_pools: list[tuple[str, list[dict[str, object]]]] = []
    for tag, src in (
        ("zoom_vision", zoom_vision),
        ("zoom_ocr", zoom_ocr),
        ("full_vision", vision_raw),
        ("full_ocr", ocr_raw),
    ):
        legs, area_cand = _extract_legs_from_any_text(src)
        if area_cand and not stated_area:
            stated_area = area_cand
        if legs:
            repaired = _repair_single_leg_universal(legs, stated_area)
            candidate_pools.append((tag, repaired))

    best_score = float(verification.get("score") or -9999.0)
    best_legs: list[dict[str, object]] | None = None
    best_q: dict[str, object] | None = None
    best_tag = str(verification.get("engine") or "vision")

    for tag, cand_legs in candidate_pools:
        q = _evaluate_traverse_quality(cand_legs, stated_area)
        if float(q["score"]) > best_score + 1.0:
            best_score = float(q["score"])
            best_legs = cand_legs
            best_q = q
            best_tag = tag

    for i in range(len(candidate_pools)):
        for j in range(i + 1, len(candidate_pools)):
            fused = _fuse_leg_lists(candidate_pools[i][1], candidate_pools[j][1], stated_area)
            if not fused:
                continue
            fused = _repair_single_leg_universal(fused, stated_area)
            q = _evaluate_traverse_quality(fused, stated_area)
            if float(q["score"]) > best_score + 1.0:
                best_score = float(q["score"])
                best_legs = fused
                best_q = q
                best_tag = f"fused({candidate_pools[i][0]}+{candidate_pools[j][0]})"

    if best_legs is not None and best_q is not None:
        base_doc = raw_text or text or vision_raw or ocr_raw
        new_text = _format_canonical_title_text(base_doc, best_legs) or _replace_traverse_legs_in_summary(base_doc, best_legs)
        new_issues = _traverse_integrity_issues(best_legs)
        new_ver = {**best_q, "engine": best_tag, "issues": new_issues}
        return new_text, new_text, new_issues, new_ver

    return text, raw_text, issues, verification


def _ocr_mean_confidence(ocr_lines: list[dict[str, object]]) -> float:
    scores = [
        float(line["confidence"])
        for line in ocr_lines
        if isinstance(line, dict)
        and isinstance(line.get("confidence"), (int, float))
        and len(str(line.get("text") or "").strip()) >= 3
    ]
    return (sum(scores) / len(scores)) if scores else 0.0


def _looks_like_traverse_page(text: str, leg_count: int) -> bool:
    if leg_count >= 1:
        return True
    if re.search(
        r"\b(?:BEARINGS?|DISTANCES?|THENCE|BEGINNING\s+AT|TO\s+CORNER\s+1|TIE\s+POINT|"
        r"TO\s+POINT|PARCEL\s+OF|BOUNDED|SUBDIVISION\s+PLAN|SQUARE\s+MET(?:ER|RE)S?|"
        r"TH[A-Z]{2,4}C[A-Z]?)\b",
        text,
        re.IGNORECASE,
    ):
        return True
    if len(re.findall(r"\b\d{1,4}\.\d{1,2}\s*\.?\s*m\.?\b", text, re.IGNORECASE)) >= 2:
        return True
    return False


def _fast_scan_and_verify(
    image: np.ndarray,
    model: str,
    force_vision: bool = True,
) -> tuple[str, str, list[dict[str, object]], list[str], dict[str, object], list[dict[str, object]], str]:
    # Unified automatic Vision AI + RapidOCR pipeline (no manual checkbox required):
    # Pass 1 (~3-5s wall time): Vision AI (GPU) and RapidOCR (CPU) run IN PARALLEL, then reconcile mathematically.
    # Pass 2 (ONLY if Pass 1 traverse fails verification): High-res cropped bearing-block Vision re-read + 4-way leg fusion.
    # Pass 3 (ONLY if traverse STILL fails): Closed-loop math-guided visual self-correction.
    # Pass 4 (ONLY if tabular BOUNDARIES rows are shifted/corrupt/missing): Geometry-guided AI boundary re-read.
    # Pass 5 (ONLY if OCR typos remain): Automatic AI proofreader (strictly locks verified traverse geometry).
    t0 = time.perf_counter()
    requested = "" if (not model or model.lower() in {"auto", "default"}) else model
    primary_model, secondary_model = _resolve_vision_models(requested)
    active_model = primary_model

    vision_raw = ""
    vision_errors: list[str] = []
    ocr_raw = ""
    ocr_lines: list[dict[str, object]] = []

    # Pass 1: Run fast CPU-only high-res tiled RapidOCR FIRST (~0.7s) to get exact (x, y) zone boxes,
    # then run focused 3-zone Vision reading (metadata + boundaries + traverse at 2x contrast-boosted zoom)
    # so qwen3.5:4b never squishes faint dot-matrix rows like "8-1 NW ROAD".
    try:
        ocr_raw, ocr_lines = scan_image_array_with_details(image, None, run_llm_reread=False)
    except Exception:
        ocr_raw, ocr_lines = "", []

    try:
        vision_raw = _deep_read_image_zoned(image, ocr_lines, primary_model, ocr_raw=ocr_raw)
    except (RuntimeError, OSError) as exc:
        err_msg = f"Vision AI ({primary_model}) error: {exc}"
        vision_errors.append(err_msg)
        print(f"[WARN] {err_msg}", flush=True)

    # Secondary local Vision model fallback only if primary returned nothing
    if not vision_raw.strip() and secondary_model:
        try:
            vision_raw = _deep_read_image_zoned(image, ocr_lines, secondary_model, ocr_raw=ocr_raw)
            if vision_raw.strip():
                active_model = secondary_model
        except (RuntimeError, OSError) as exc:
            err_msg = f"Vision AI ({secondary_model}) error: {exc}"
            vision_errors.append(err_msg)
            print(f"[WARN] {err_msg}", flush=True)

    if not vision_raw.strip() and not ocr_raw.strip():
        if vision_errors:
            raise RuntimeError("; ".join(vision_errors))
        return "", "", ocr_lines, [], {"verified": False, "engine": "none", "elapsed_ms": 0}, [], ""

    def finish(
        text_out: str,
        raw_out: str,
        issues_out: list[str],
        ver_dict: dict[str, object],
        alt_text_for_meta: str = "",
    ) -> tuple[str, str, list[dict[str, object]], list[str], dict[str, object], list[dict[str, object]], str]:
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        ver_final = {**ver_dict, "elapsed_ms": elapsed_ms}
        meta_pool = "\n".join(p for p in (raw_out, alt_text_for_meta) if p.strip())
        enc = extract_encumbrances(raw_out) or extract_encumbrances(meta_pool)
        owner = _extract_registered_owner(raw_out) or _extract_registered_owner(meta_pool)
        return text_out, raw_out, ocr_lines, issues_out, ver_final, enc, owner

    o_legs, o_area = _extract_legs_from_any_text(ocr_raw)
    text, raw_text, issues, verification = _reconcile_vision_and_ocr(vision_raw, ocr_raw)
    if verification.get("engine") == "vision":
        verification["engine"] = active_model
    if not vision_raw.strip() and vision_errors:
        issues = list(dict.fromkeys([*vision_errors, *issues]))
        verification["vision_error"] = vision_errors[0]

    has_traverse_cues = _looks_like_traverse_page(
        f"{vision_raw}\n{ocr_raw}",
        int(verification.get("leg_count") or 0),
    )
    roi_img = _detect_traverse_roi(image, ocr_lines) if has_traverse_cues else None

    # Pass 2: High-Res Native-Crop Bearing-Block Re-Read (ONLY when Pass 1 traverse failed verification)
    zoom_vision = ""
    zoom_ocr = ""
    if has_traverse_cues and not verification.get("verified") and roi_img is not None:
        roi_clean = _flatten_illumination(roi_img)
        with ThreadPoolExecutor(max_workers=2) as pool:
            zv_fut = pool.submit(_deep_read_image, roi_img, active_model, True) if vision_raw.strip() else None
            zo_fut = pool.submit(scan_image_array_with_details, roi_clean, None)
            if zv_fut is not None:
                try:
                    zoom_vision = zv_fut.result()
                except Exception as exc:
                    print(f"[WARN] Zoom ROI Vision ({active_model}) skipped: {exc}", flush=True)
            try:
                zoom_ocr, _ = zo_fut.result()
            except Exception:
                zoom_ocr = ""

        if zoom_vision.strip() or zoom_ocr.strip():
            combined_area_src = f"{vision_raw}\n{zoom_vision}\n{ocr_raw}\n{zoom_ocr}"
            area_val = _extract_stated_area_from_text(combined_area_src)
            pools: list[tuple[str, list[dict[str, object]]]] = []
            for tag, src in (
                (f"{active_model}-zoom", zoom_vision),
                (active_model, vision_raw),
                ("zoom_ocr", zoom_ocr),
                ("rapidocr", ocr_raw),
            ):
                if not src.strip():
                    continue
                cand_legs, c_area = _extract_legs_from_any_text(src)
                if c_area and not area_val:
                    area_val = c_area
                if cand_legs:
                    pools.append((tag, cand_legs))

            best_score = float(verification.get("score") or -9999.0)
            best_legs: list[dict[str, object]] | None = None
            best_q: dict[str, object] | None = None
            best_tag = str(verification.get("engine") or active_model)

            for tag, cand_legs in pools:
                repaired = _repair_two_leg_ocr_digits(_repair_single_leg_universal(cand_legs, area_val), area_val)
                q = _evaluate_traverse_quality(repaired, area_val)
                if float(q["score"]) > best_score + 1.0:
                    best_score, best_legs, best_q, best_tag = float(q["score"]), repaired, q, tag

            for i in range(len(pools)):
                for j in range(i + 1, len(pools)):
                    fused = _fuse_leg_lists(pools[i][1], pools[j][1], area_val)
                    if not fused:
                        continue
                    fused = _repair_two_leg_ocr_digits(_repair_single_leg_universal(fused, area_val), area_val)
                    q = _evaluate_traverse_quality(fused, area_val)
                    if float(q["score"]) > best_score + 1.0:
                        best_score = float(q["score"])
                        best_legs = fused
                        best_q = q
                        best_tag = f"fused({pools[i][0]}+{pools[j][0]})"

            if best_legs is not None and best_q is not None:
                base_doc = raw_text or text or vision_raw or ocr_raw
                new_text = _format_canonical_title_text(base_doc, best_legs) or _replace_traverse_legs_in_summary(base_doc, best_legs)
                new_issues = _traverse_integrity_issues(best_legs)
                text, raw_text, issues = new_text, new_text, new_issues
                verification = {**best_q, "engine": best_tag, "issues": new_issues}

    # Pass 3: Closed-Loop Math-Guided Visual Self-Correction (ONLY if traverse STILL failed verification)
    reverify_raw = ""
    if has_traverse_cues and not verification.get("verified"):
        cur_legs, cur_area = _extract_legs_from_any_text(text or raw_text)
        target_roi = roi_img if roi_img is not None else image
        try:
            reverify_raw = _ai_reverify_traverse_with_image(target_roi, cur_legs, cur_area or o_area, active_model)
        except Exception as exc:
            print(f"[WARN] Math-guided visual self-correction skipped: {exc}", flush=True)
        if reverify_raw.strip():
            r_legs, r_area = _extract_legs_from_any_text(reverify_raw)
            area_val = cur_area or r_area or o_area
            cand_sets = [("ai-reverify", r_legs)]
            if cur_legs and r_legs:
                f_cr = _fuse_leg_lists(cur_legs, r_legs, area_val)
                if f_cr:
                    cand_sets.append(("fused(reverify+prev)", f_cr))
            for tag, c_legs in cand_sets:
                if len(c_legs) < 3:
                    continue
                c_rep = _repair_two_leg_ocr_digits(_repair_single_leg_universal(c_legs, area_val), area_val)
                rq = _evaluate_traverse_quality(c_rep, area_val)
                if float(rq["score"]) > float(verification.get("score") or -9999.0) + 1.0:
                    base_doc = raw_text or text or vision_raw or ocr_raw
                    new_text = _format_canonical_title_text(base_doc, c_rep) or _replace_traverse_legs_in_summary(base_doc, c_rep)
                    new_issues = _traverse_integrity_issues(c_rep)
                    text, raw_text, issues = new_text, new_text, new_issues
                    verification = {**rq, "engine": tag, "issues": new_issues}

    # Pass 4: Closed-Loop Geometry-Guided AI Boundary Re-Read (works on BOTH tabular & prose titles
    # whenever ANY leg 1..N -- including closing leg N-1 like ROAD -- is missing or corrupted)
    cur_doc_for_bnd = text or raw_text.strip()
    cur_legs_for_bnd, _ = _extract_legs_from_any_text(cur_doc_for_bnd)
    if len(cur_legs_for_bnd) >= 3:
        n_bnd_legs = len(cur_legs_for_bnd)
        bnd_map_now, has_bnd_now = _extract_boundary_map_py(cur_doc_for_bnd, n_bnd_legs)
        _bnd_shift_mismatches = _boundary_compass_mismatch_count(cur_doc_for_bnd, cur_legs_for_bnd)
        if has_bnd_now and (_boundary_map_has_corruption(bnd_map_now, n_bnd_legs) or _bnd_shift_mismatches >= 2):
            re_bnd = _ai_reverify_boundaries_with_image(
                image, ocr_lines, cur_legs_for_bnd, bnd_map_now, active_model
            )
            if re_bnd:
                merged_re_bnd: dict[int, tuple[str, str]] = {}
                for _bi in range(n_bnd_legs):
                    if _bi in re_bnd and re_bnd[_bi][1] and not _is_bare_compass_direction(re_bnd[_bi][1]):
                        merged_re_bnd[_bi] = re_bnd[_bi]
                    elif _bi in bnd_map_now and bnd_map_now[_bi] and not _is_bare_compass_direction(bnd_map_now[_bi]):
                        _ex_dirs = _extract_boundary_dirs_py(cur_doc_for_bnd, n_bnd_legs)
                        merged_re_bnd[_bi] = (_ex_dirs.get(_bi) or "ADJ", bnd_map_now[_bi])
                re_clean = {k: v[1] for k, v in merged_re_bnd.items()}
                if (not _boundary_map_has_corruption(re_clean, n_bnd_legs)) or len(merged_re_bnd) > len(bnd_map_now) or _bnd_shift_mismatches >= 2:
                    updated_doc = _inject_reverified_boundaries(cur_doc_for_bnd, n_bnd_legs, merged_re_bnd)
                    text = _format_canonical_title_text(updated_doc, cur_legs_for_bnd) or updated_doc
                    raw_text = text

    # Pass 5: Automatic AI Proofreader when garbled OCR words/typos remain (strictly preserves verified legs)
    out_text = text or raw_text.strip()
    if out_text and _text_needs_ai_proofread(out_text):
        ver_legs, _ = _extract_legs_from_any_text(out_text)
        locked = ver_legs if verification.get("verified") else None
        polished = _ai_proofread_title_text(out_text, locked, model=active_model)
        if polished and polished.strip():
            p_legs, p_area = _extract_legs_from_any_text(polished)
            pq = _evaluate_traverse_quality(p_legs, p_area)
            if locked or not ver_legs or float(pq["score"]) >= float(verification.get("score") or -9999.0) - 2.0:
                text = polished
                raw_text = polished
                if not locked and float(pq["score"]) > float(verification.get("score") or -9999.0) + 1.0:
                    issues = _traverse_integrity_issues(p_legs)
                    verification = {**pq, "engine": f"{verification.get('engine', active_model)}+proofread", "issues": issues}

    return finish(
        text or raw_text.strip(),
        raw_text,
        issues,
        verification,
        alt_text_for_meta=f"{vision_raw}\n{zoom_vision}\n{reverify_raw}\n{ocr_raw}\n{zoom_ocr}",
    )

_MODEL_PRIORITY = (
    "qwen3.5:4b",
    "qwen3.5:4b-q4_K_M",
    "glm-ocr:latest",
    "glm-ocr",
    "glm-ocr:q8_0",
    "qwen3-vl:4b",
    "qwen3.5:2b",
    "qwen3-vl:2b",
    "qwen2.5vl:3b",
)
_CACHED_OLLAMA_MODELS: tuple[float, list[str]] = (0.0, [])


def _list_installed_ollama_models(force: bool = False) -> list[str]:
    global _CACHED_OLLAMA_MODELS
    now = time.monotonic()
    if not force and (now - _CACHED_OLLAMA_MODELS[0]) < 20.0 and _CACHED_OLLAMA_MODELS[1]:
        return _CACHED_OLLAMA_MODELS[1]
    request = Request(OLLAMA_TAGS_URL, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=3) as response:
            body = response.read(1024 * 1024 + 1)
    except (HTTPError, URLError, OSError):
        return []
    if len(body) > 1024 * 1024:
        return []
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return []
    models = sorted(
        {
            entry["name"]
            for entry in payload["models"]
            if isinstance(entry, dict)
            and isinstance(entry.get("name"), str)
            and re.fullmatch(r"[A-Za-z0-9._:/-]{1,128}", entry["name"])
        }
    )
    _CACHED_OLLAMA_MODELS = (now, models)
    return models


def _match_installed_model(installed: list[str], prefix_or_name: str) -> str | None:
    target = prefix_or_name.lower()
    for name in installed:
        if name.lower() == target:
            return name
    base = target.split(":", 1)[0]
    if ":" not in target:
        for name in installed:
            if name.lower().startswith(base + ":"):
                return name
    return None


def _resolve_vision_models(requested: str = "") -> tuple[str, str | None]:
    installed = _list_installed_ollama_models()
    req = (requested or "").strip()
    if req and req.lower() not in {"auto", "default"} and not req.lower().startswith("gemini-"):
        primary = _match_installed_model(installed, req) or req
    else:
        env_override = os.environ.get("OLLAMA_VISION_MODEL", "").strip()
        if env_override:
            primary = _match_installed_model(installed, env_override) or env_override
        else:
            primary = ""
            for candidate in _MODEL_PRIORITY:
                hit = _match_installed_model(installed, candidate)
                if hit:
                    primary = hit
                    break
            if not primary:
                primary = VISION_MODEL

    secondary: str | None = None
    prim_low = primary.lower()
    fallback_order = (
        ("glm-ocr:latest", "glm-ocr", "glm-ocr:q8_0", "qwen3-vl:4b", "qwen2.5vl:3b")
        if prim_low.startswith("qwen3.5")
        else ("qwen3.5:4b", "glm-ocr:latest", "glm-ocr", "qwen3-vl:4b", "qwen2.5vl:3b")
    )
    for candidate in fallback_order:
        hit = _match_installed_model(installed, candidate)
        if hit and hit.lower() != prim_low:
            secondary = hit
            break
    return primary, secondary


def _call_ollama_vision(
    encoded_image_b64: str,
    prompt: str,
    options: dict[str, object],
    model: str = VISION_MODEL,
) -> dict[str, object]:
    def send_once(include_think: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": model,
            "stream": False,
            "keep_alive": "30m",
            "options": options,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [encoded_image_b64],
                }
            ],
        }
        low = model.lower()
        if include_think and low.startswith(("qwen3.5", "qwen3-vl", "qwen3:")):
            payload["think"] = False

        request = Request(
            OLLAMA_CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=180) as response:
            response_body = response.read(MAX_TEXT_BYTES + 1)
        if len(response_body) > MAX_TEXT_BYTES:
            raise RuntimeError("Local Ollama response exceeded the 2 MiB limit.")
        result = json.loads(response_body.decode("utf-8"))
        if not isinstance(result, dict):
            raise RuntimeError("Local Ollama returned an invalid JSON response.")
        return result

    try:
        return send_once(include_think=True)
    except HTTPError as exc:
        detail = exc.read(2048).decode("utf-8", errors="replace").strip()
        if exc.code == 400 and "think" in detail.lower():
            try:
                return send_once(include_think=False)
            except Exception:
                pass
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"Local Ollama ({model}) returned HTTP {exc.code}{suffix}") from exc
    except URLError as exc:
        raise RuntimeError(
            "Cannot reach local Ollama at http://127.0.0.1:11434. "
            f"Start Ollama and run: ollama pull {model}"
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Local Ollama returned an invalid JSON response.") from exc
    except OSError as exc:
        raise RuntimeError(f"Local Ollama ({model}) request failed: {exc}") from exc

def _looks_like_thinking_monologue(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return True
    return bool(
        re.match(
            r"^(?:Thinking\s+Process\s*:|"
            r"(?:Okay|Sure|Alright|First|Now|Next)[,!]?\s+(?:let'?s|I\s+(?:need|will|should))|"
            r"Let'?s\s+(?:\w+\s+){0,2}(?:analyze|examine|read|transcribe|look|extract|check)|"
            r"1\.\s*\*{0,2}(?:Understand|Analyze|Examine|Identify|Review|Task|Goal|Read)|"
            r"The\s+user\s+(?:wants|provided|is\s+asking)|"
            r"I\s+(?:need|will|should)\s+to\s+(?:transcribe|read|extract))",
            s,
            re.IGNORECASE,
        )
    )


def _extract_ollama_message_text(result: dict[str, object]) -> tuple[str, str]:
    message = result.get("message")
    if not isinstance(message, dict):
        message = {}
    content = message.get("content")
    thinking = message.get("thinking")
    content_str = content if isinstance(content, str) else ""
    thinking_str = thinking if isinstance(thinking, str) else ""
    content_str = re.sub(r"<think>[\s\S]*?</think>", "", content_str, flags=re.IGNORECASE).strip()
    if _looks_like_thinking_monologue(content_str):
        content_str = ""
    return content_str, thinking_str.strip()


def _deep_read_image(
    image: np.ndarray,
    model: str = VISION_MODEL,
    roi_mode: bool = False,
) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    skew_angle = _estimate_skew_angle(gray)
    if 0.3 <= abs(skew_angle) <= 5.0:
        image = _rotate_bound(image, skew_angle)

    requested = "" if (not model or model.lower() in {"auto", "default"}) else model
    target_model = _resolve_vision_models(requested)[0]
    low = target_model.lower()
    is_glm_ocr = low.startswith("glm-ocr")
    is_qwen3 = low.startswith(("qwen3.5", "qwen3-vl"))
    if roi_mode:
        max_edge = 1600
    else:
        max_edge = 1344 if is_glm_ocr else (1400 if is_qwen3 else MAX_VISION_IMAGE_EDGE)

    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(width, height))
    resized = image
    if scale < 1:
        resized = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    try:
        resized = _enhance_blurry_document(resized, strong=roi_mode)
    except Exception:
        pass

    encoded_ok, encoded_image = cv2.imencode(
        ".jpg",
        resized,
        [cv2.IMWRITE_JPEG_QUALITY, 94 if roi_mode else 92],
    )
    if not encoded_ok:
        raise RuntimeError("Could not encode the image for local vision reading.")
    encoded_b64 = base64.b64encode(encoded_image.tobytes()).decode("ascii")

    if is_glm_ocr:
        prompt = "Text Recognition:"
        options: dict[str, object] = {
            "temperature": 0.0,
            "repeat_penalty": 1.15,
            "repeat_last_n": 128,
            "num_ctx": 16384,
            "num_predict": 2048,
            "stop": ["<|user|>", "<|endoftext|>"],
        }
    elif roi_mode:
        prompt = (
            "Transcribe ONLY the printed technical description, tie point, bearing/distance "
            "lines (exact degrees °, minutes ', seconds \", N/S/E/W, and distances in meters), "
            "boundaries, and area from this cropped Philippine land title section verbatim as plain text. "
            "Double-check every single digit and compass letter. No Markdown, pipes, or commentary."
        )
        options = {
            "temperature": 0.0,
            "repeat_penalty": 1.04,
            "repeat_last_n": 64,
            "num_ctx": 4096,
            "num_predict": 1100,
        }
    else:
        prompt = (
            "Transcribe all printed text from this Philippine land title or survey document "
            "(LRA eTitle, vintage typewritten Judicial Form TCT/OCT/CCT, Free/Homestead/Sales Patent, "
            "CLOA/EP, or Memorandum of Encumbrances) verbatim as clean plain text.\n"
            "STRICT GENERAL RULES:\n"
            "1. TRANSCRIBE ONLY WHAT IS PRINTED IN THIS IMAGE. Never guess or invent numbers, names, or places.\n"
            "2. HEADER & IDENTIFIERS: Preserve exact title number, lot/block numbers, and survey plan codes (after any LOT name, omit boilerplate words like OF SUBDIVISION PLAN and put the PSD/PCS/CSD/CAD plan code directly, e.g. LOT 10951-C (LRA)PSD-...), "
            "(rejoin any plan code split across two lines by a column wrap, and normalize double hyphens), "
            "full location (keep diacritics such as ?), and exact owner/claimant names.\n"
            "3. TABULAR BOUNDARIES (if present): Match every row in top-to-bottom order across the 3 columns "
            "(LINE | DIRECTION | ADJOINING LOT(S)), even when the right column prints slightly lower than the left. "
            "Write ONE line per boundary row as `<LINE> <DIRECTION> <FULL ADJOINING FEATURE>`. "
            "Rejoin wrapped plan codes or parenthetical widths on the same row. Never drop a row prefix, "
            "never merge two different adjoining features onto one row, and never emit a bare compass direction without its adjoining feature.\n"
            "4. PROSE BOUNDARIES (if present): Preserve every `Bounded on the ... along line(s) ... by ...` clause verbatim.\n"
            "5. TRAVERSE BEARINGS & DISTANCES: Preserve the Tie Point, TO CORNER 1 (or Beginning clause), and EVERY leg "
            "with exact degrees, minutes, optional seconds, N/S/E/W (or DUE NORTH/SOUTH/EAST/WEST), and distance in meters. "
            "Never place boundary compass directions inside the bearing/distance table.\n"
            "6. FOOTER & ENCUMBRANCES: Preserve Area (words and digits, sq. m. or hectares), Description of Corners, "
            "Survey/Approval dates, Geodetic Engineer, Notes, and every Memorandum of Encumbrances entry.\n"
            "Output plain text only ? one table row per line separated by spaces, NO Markdown, NO pipes, NO commentary."
        )
        options = {
            "temperature": 0.0,
            "repeat_penalty": 1.05,
            "repeat_last_n": 64,
            "num_ctx": 4096,
            "num_predict": 1400 if is_qwen3 else 1100,
        }
    if os.environ.get("OLLAMA_VISION_CPU", "").strip() == "1":
        options["num_gpu"] = 0

    result = _call_ollama_vision(encoded_b64, prompt, options, model=target_model)
    raw_text, thinking_text = _extract_ollama_message_text(result)

    # Guard against Ollama qwen3.5 routing output into message.thinking while avoiding chain-of-thought dumps
    if not raw_text and thinking_text:
        if not _looks_like_thinking_monologue(thinking_text):
            raw_text = thinking_text
        else:
            print(
                f"[INFO] {target_model} emitted reasoning instead of direct transcription; retrying with /no_think...",
                flush=True,
            )
            retry_res = _call_ollama_vision(
                encoded_b64,
                "/no_think\n" + prompt,
                {**options, "num_predict": 1600},
                model=target_model,
            )
            retry_content, retry_thinking = _extract_ollama_message_text(retry_res)
            if retry_content:
                raw_text = retry_content
            elif retry_thinking and not _looks_like_thinking_monologue(retry_thinking):
                raw_text = retry_thinking

    transcription = _strip_markdown_formatting(raw_text.strip()).strip()
    if not transcription and raw_text.strip():
        transcription = raw_text.strip()
    if not transcription:
        raise RuntimeError(
            f"Local Ollama ({target_model}) returned empty transcription. "
            f"Verify it is installed with: ollama pull {target_model}"
        )
    return transcription

def _deep_read_image_zoned(
    image: np.ndarray,
    ocr_lines: list[dict[str, object]],
    model: str = VISION_MODEL,
    ocr_raw: str = "",
) -> str:
    # Smart Selective 3-Zone Vision Reader:
    # 1. If CPU tiled RapidOCR already achieved a mathematically verified closed traverse + 100% clean
    #    closed-loop boundaries (0 missing legs, no corruption), skip redundant Vision calls completely!
    # 2. If only ONE section needs help (e.g. missing ROAD in boundaries, or unverified traverse),
    #    send ONLY that cropped zone to qwen3.5:4b instead of all 3 zones.
    # 3. Cap each zone crop to 1344px max edge (still ~2x readable on a single table) so Vision
    #    tokenization runs 2x-3x faster on GPU with identical character accuracy.
    if ocr_raw.strip():
        o_legs, o_area = _extract_legs_from_any_text(ocr_raw)
        o_q = _evaluate_traverse_quality(o_legs, o_area) if o_legs else {"verified": False}
        o_trav_ok = bool(o_q.get("verified")) and len(o_legs) >= 3
        o_bnd_ok = False
        if o_trav_ok:
            o_bnd_map, has_bnd = _extract_boundary_map_py(ocr_raw, len(o_legs))
            o_bnd_ok = (
                (not has_bnd)
                or (
                    not _boundary_map_has_corruption(o_bnd_map, len(o_legs))
                    and _boundary_compass_mismatch_count(ocr_raw, o_legs) < 2
                )
            )
        o_meta_ok = bool(
            re.search(r"\b(?:LOT|TCT|OCT|TRANSFER\s+CERTIFICATE|MEMORANDUM)\b", ocr_raw, re.IGNORECASE)
        ) and _known_word_ratio(ocr_raw) >= 0.80

        # Fast-path A: Traverse page already 100% verified by tiled RapidOCR + spatial slicer
        if o_trav_ok and o_bnd_ok and o_meta_ok:
            return ""

        # Fast-path B: Crisp Page 1 / Encumbrance page (no traverse) already read with very high confidence
        if (
            not _looks_like_traverse_page(ocr_raw, len(o_legs))
            and _ocr_mean_confidence(ocr_lines) >= 0.88
            and _known_word_ratio(ocr_raw) >= 0.86
            and len(ocr_raw.strip()) >= 120
        ):
            return ""
    else:
        o_trav_ok = False
        o_bnd_ok = False
        o_meta_ok = False

    if extract_title_zones is None or not ocr_lines:
        return _deep_read_image(image, model)

    enhanced = _enhance_blurry_document(_deskew_image_if_tilted(image), strong=True)
    zones = extract_title_zones(enhanced, ocr_lines, scale=1.5)
    zone_kinds = {k for k, _ in zones}
    if not (zone_kinds & {"boundaries", "traverse"}):
        return _deep_read_image(image, model)

    parts: list[str] = []
    for z_kind, z_crop in zones:
        # Skip zones that tiled RapidOCR already verified cleanly
        if z_kind == "metadata" and o_meta_ok:
            continue
        if z_kind == "boundaries" and o_bnd_ok:
            continue
        if z_kind == "traverse" and o_trav_ok:
            continue

        # Cap zone crop to 1344px max edge to cut Vision patch tokens by ~60% without losing clarity
        zh, zw = z_crop.shape[:2]
        if max(zh, zw) > 1344:
            z_sc = 1344.0 / float(max(zh, zw))
            z_crop = cv2.resize(
                z_crop,
                (max(1, round(zw * z_sc)), max(1, round(zh * z_sc))),
                interpolation=cv2.INTER_AREA,
            )

        z_txt = _reread_title_zone(z_crop, z_kind, model=model)
        if not z_txt:
            continue
        if z_kind == "boundaries" and "BOUNDARIES" not in z_txt.upper() and not re.search(r"\bBOUNDED\s+ON\b", z_txt, re.IGNORECASE):
            z_txt = "BOUNDARIES:\nLINE DIRECTION ADJOINING LOT(S)\n" + z_txt
        parts.append(z_txt.strip())

    combined = "\n\n".join(p for p in parts if p).strip()
    if not combined:
        return "" if (o_trav_ok or o_bnd_ok) else _deep_read_image(image, model)
    return combined


_TEXT_LLM_PRIORITY = (
    "qwen3.5:4b",
    "qwen3.5:4b-q4_K_M",
    "qwen3-vl:4b",
    "qwen3.5:2b",
    "qwen3-vl:2b",
    "qwen2.5vl:3b",
)


def _resolve_text_llm_model(requested: str = "") -> str | None:
    installed = _list_installed_ollama_models()
    req = (requested or "").strip()
    if req and req.lower() not in {"auto", "default"} and not req.lower().startswith(("glm-ocr", "gemini-")):
        return _match_installed_model(installed, req) or req
    for candidate in _TEXT_LLM_PRIORITY:
        hit = _match_installed_model(installed, candidate)
        if hit:
            return hit
    for name in installed:
        if not name.lower().startswith("glm-ocr"):
            return name
    return None


def _call_ollama_text(
    prompt: str,
    model: str,
    num_predict: int = 1400,
) -> str:
    def send_once(include_think: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": model,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.0,
                "repeat_penalty": 1.05,
                "repeat_last_n": 64,
                "num_ctx": 4096,
                "num_predict": num_predict,
            },
            "messages": [{"role": "user", "content": prompt}],
        }
        low = model.lower()
        if include_think and low.startswith(("qwen3.5", "qwen3-vl", "qwen3:")):
            payload["think"] = False
        request = Request(
            OLLAMA_CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=120) as response:
            body = response.read(MAX_TEXT_BYTES + 1)
        if len(body) > MAX_TEXT_BYTES:
            raise RuntimeError("Local Ollama text response exceeded limit.")
        data = json.loads(body.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    try:
        res = send_once(include_think=True)
    except HTTPError as exc:
        detail = exc.read(1024).decode("utf-8", errors="replace").strip()
        if exc.code == 400 and "think" in detail.lower():
            res = send_once(include_think=False)
        else:
            raise RuntimeError(f"Ollama text model ({model}) HTTP {exc.code}: {detail}") from exc
    except (URLError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Ollama text model ({model}) failed: {exc}") from exc

    content, thinking = _extract_ollama_message_text(res)
    if not content and thinking and not _looks_like_thinking_monologue(thinking):
        content = thinking
    return _strip_markdown_formatting(content.strip()).strip()


def _text_needs_ai_proofread(text: str) -> bool:
    s = str(text or "").strip()
    if len(s) < 60:
        return False
    if "[illegible]" in s.lower():
        return True
    if _known_word_ratio(s) < 0.82:
        return True
    if re.search(
        r"\b(?:thoxc[oa]?|thonco|bogirniag|coatalning|prwvico|munieipality|sltuated|"
        r"al0ng|a1ong|lino\s+\d|doc\.\s*\d|dor\.\s*\d|dog\.\s*\d)\b",
        s,
        re.IGNORECASE,
    ):
        return True
    return False


def _ai_reverify_traverse_with_image(
    roi_image: np.ndarray,
    current_legs: list[dict[str, object]],
    stated_area: float | None,
    model: str,
) -> str:
    # Closed-loop Math-Guided Visual Re-Inspection:
    # Show the sharpened cropped bearing block + exact closure error so the VLM re-checks blurry/inked digits.
    target_model = _resolve_text_llm_model(model)
    if not target_model:
        return ""

    enhanced = _enhance_blurry_document(roi_image, strong=True)
    h, w = enhanced.shape[:2]
    scale = min(1.0, 1600.0 / max(w, h))
    if scale < 1.0:
        enhanced = cv2.resize(
            enhanced,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, enc = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        return ""
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    dx = sum(float(l["distance"]) * math.sin(math.radians(_leg_azimuth(l))) for l in current_legs) if current_legs else 0.0
    dy = sum(float(l["distance"]) * math.cos(math.radians(_leg_azimuth(l))) for l in current_legs) if current_legs else 0.0
    err = math.hypot(dx, dy) if current_legs else 0.0
    comp_area = _traverse_area(current_legs) if len(current_legs) >= 3 else 0.0
    draft_lines = "\n".join(
        f"  Leg {i + 1}: {l['ns']}. {int(l['deg']):02d} deg. {str(l['minutes']).zfill(2)}' "
        f"{str(l['seconds']).zfill(2)}\" {l['ew']}., {l['distance']} m. to {l.get('target') or f'point {i + 2}'}"
        for i, l in enumerate(current_legs)
    ) or "  (previous pass could not extract all legs)"
    area_hint = (
        f"Stated area is {stated_area:.2f} sq.m., but the draft legs compute {comp_area:.2f} sq.m."
        if stated_area
        else ""
    )

    prompt = (
        "Carefully re-read this cropped Philippine land title technical description image. "
        "The previous OCR read failed survey closure verification:\n"
        f"{draft_lines}\n"
        f"Closure error: {err:.3f} m (departure error {dx:+.3f} m, latitude error {dy:+.3f} m). {area_hint}\n"
        "Inspect every blurred, faded, or ink-stamped digit (especially 3/5/8, 1/7/4, 0/6/9, N/S, E/W) "
        "directly from the image. Do NOT invent fake numbers — read the true printed bearings and distances.\n"
        "Output ONLY the corrected plain-text lines in this exact format (one leg per line, plus AREA line):\n"
        "thence N. 00 deg. 00' 00\" E., 00.00 m. to point 2;\n"
        "...\n"
        "containing an area of ... SQUARE METERS."
    )
    options: dict[str, object] = {
        "temperature": 0.0,
        "repeat_penalty": 1.04,
        "repeat_last_n": 64,
        "num_ctx": 4096,
        "num_predict": 1100,
    }
    if os.environ.get("OLLAMA_VISION_CPU", "").strip() == "1":
        options["num_gpu"] = 0

    result = _call_ollama_vision(b64, prompt, options, model=target_model)
    content, thinking = _extract_ollama_message_text(result)
    if not content and thinking and not _looks_like_thinking_monologue(thinking):
        content = thinking
    return _strip_markdown_formatting(content.strip()).strip()


def _ai_proofread_title_text(
    raw_text: str,
    verified_legs: list[dict[str, object]] | None = None,
    model: str = "",
) -> str:
    # Fix OCR typos, garbled words, misspelled Philippine places, adjoining lot names, and dates,
    # then strictly re-inject verified_legs so math-verified bearings/distances are NEVER altered.
    target_model = _resolve_text_llm_model(model)
    if not target_model or not raw_text.strip():
        return raw_text
    clipped = raw_text.strip()[:5500]
    prompt = (
        "You are an expert Philippine Land Registration Authority (LRA) and Geodetic Engineering proofreader. "
        "Fix ONLY obvious OCR character/spelling errors in legal prose, Philippine place names, and broken punctuation "
        "in the transcribed land title below.\n"
        "STRICT RULES:\n"
        "1. Preserve EVERY number, title/TCT/OCT/Patent/plan/lot/block code, owner name, tie point, bearing, "
        "distance, area, survey date, and encumbrance entry verbatim ? NEVER invent, alter, or delete boundary legs.\n"
        "2. For tabular BOUNDARIES, keep every boundary row on its own line (`<LINE> <DIRECTION> <ADJOINING>`), "
        "remove leaked column headers inside rows, and rejoin plan numbers split mid-code across a line break.\n"
        "3. Keep the document's original structure (tabular or prose).\n"
        "4. Output ONLY the cleaned plain text ? NO commentary, NO explanations, NO Markdown formatting.\n\n"
        "OCR TEXT TO CLEAN:\n"
        f"{clipped}"
    )
    try:
        cleaned = _call_ollama_text(prompt, model=target_model, num_predict=1500)
    except Exception as exc:
        print(f"[WARN] AI proofread skipped ({target_model}): {exc}", flush=True)
        return raw_text
    if not cleaned or len(cleaned) < max(40, int(len(clipped) * 0.45)):
        return raw_text
    if _looks_like_thinking_monologue(cleaned):
        return raw_text

    if verified_legs and len(verified_legs) >= 3:
        rebuilt = _format_canonical_title_text(cleaned, verified_legs)
        return rebuilt or cleaned
    return _format_canonical_title_text(cleaned, None) or cleaned

def _dxf_point(value: object) -> tuple[float, float]:
    if isinstance(value, dict):
        x, y = value.get("x"), value.get("y")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[0], value[1]
    else:
        raise ValueError("Each DXF point must contain finite x and y coordinates.")
    try:
        point = float(x), float(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("Each DXF point must contain finite x and y coordinates.") from exc
    if not all(math.isfinite(coordinate) for coordinate in point):
        raise ValueError("Each DXF point must contain finite x and y coordinates.")
    return point


def _build_ge_dxf_document(
    payload: dict[str, object],
) -> tuple[object, int, tuple[float, float]]:
    """Populate the official template_lmb.dxf with the parcel, table, and attributes."""
    drawing = payload.get("drawing")
    metadata = payload.get("metadata")
    if not isinstance(drawing, dict) or not isinstance(metadata, dict):
        raise ValueError("DXF export requires drawing and metadata objects.")
    raw_vertices = drawing.get("vertices")
    if not isinstance(raw_vertices, list) or not 3 <= len(raw_vertices) <= 500:
        raise ValueError("DXF export requires between 3 and 500 lot vertices.")
    vertices = [_dxf_point(point) for point in raw_vertices]
    labels = drawing.get("labels", [])
    adjacent_segments = drawing.get("adjacentSegments", [])
    road_segments = drawing.get("roadSegments", [])
    center_segments = drawing.get("centerSegments", [])
    legs = payload.get("legs", [])
    if not isinstance(labels, list) or not isinstance(legs, list):
        raise ValueError("DXF labels and legs must be arrays.")
    if not isinstance(adjacent_segments, list) or not isinstance(road_segments, list):
        raise ValueError("DXF adjacent and road segments must be arrays.")
    if not isinstance(center_segments, list):
        raise ValueError("DXF center segments must be an array.")

    scale_options = (100, 200, 300, 400, 500, 1000, 1500, 2000, 4000, 5000, 10000)
    try:
        requested_scale = int(payload.get("scale", 100))
    except (TypeError, ValueError, OverflowError):
        requested_scale = 100
    min_x = min(point[0] for point in vertices)
    max_x = max(point[0] for point in vertices)
    min_y = min(point[1] for point in vertices)
    max_y = max(point[1] for point in vertices)
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    half_width = (max_x - min_x) / 2
    half_height = (max_y - min_y) / 2

    def scale_fits(denominator: int) -> bool:
        scale = denominator / 1000.0
        # Reserve the upper-left 60 scale units for the technical-description table.
        return (
            half_width <= 130 * scale
            and half_height <= 122 * scale
        )

    if requested_scale in scale_options and scale_fits(requested_scale):
        scale_denominator = requested_scale
    else:
        fitting_scales = [value for value in scale_options if scale_fits(value)]
        if not fitting_scales:
            raise ValueError(
                "The lot does not fit the C-1A drawing window at the largest supported scale."
            )
        scale_denominator = fitting_scales[0]
    scale = scale_denominator / 1000.0
    requested_scale = requested_scale if requested_scale in scale_options else scale_denominator
    label_height_factor = scale / (requested_scale / 1000.0)

    template_path = _resource_path("template_lmb.dxf")
    if not template_path.is_file():
        raise RuntimeError(f"Required GE LMB drawing template is missing: {template_path}")
    try:
        doc = ezdxf.readfile(template_path)
    except (OSError, ezdxf.DXFError) as exc:
        raise RuntimeError(f"Could not read the GE LMB drawing template: {exc}") from exc

    replace_layers = {
        "LOT", "ADJ-LOT", "LotCorner", "Corners", "Mons", "$LotPrep",
        "$LOTNO", "ERYA", "lot-area", "lot-claim", "lot-class", "Txt-Tab",
    }
    replace_blocks = {"BL-FORM-NEW", "Logo-Pvt-00", "TdHead", "ge-tdesc"}
    modelspace = doc.modelspace()
    for entity in list(modelspace):
        if entity.dxf.layer in replace_layers or (
            entity.dxftype() == "INSERT"
            and entity.dxf.name.casefold() in {name.casefold() for name in replace_blocks}
        ):
            modelspace.delete_entity(entity)

    layer_specs = {
        "LOT": (5, "Continuous"),
        "ADJ-LOT": (3, "Continuous"),
        "LotCorner": (1, "Continuous"),
        "Corners": (9, "Continuous"),
        "Mons": (2, "Continuous"),
        "$LotPrep": (3, "Continuous"),
        "$LOTNO": (3, "Continuous"),
        "ERYA": (2, "Continuous"),
        "lot-area": (2, "Continuous"),
        "lot-claim": (7, "Continuous"),
        "lot-class": (7, "Continuous"),
        "Txt-Tab": (1, "Continuous"),
    }
    for name, (color, linetype) in layer_specs.items():
        try:
            layer = doc.layers.get(name)
        except KeyError:
            layer = doc.layers.new(name)
        layer.dxf.color = color
        layer.dxf.linetype = linetype
        if name == "LOT":
            layer.dxf.lineweight = 35
        elif name == "Txt-Tab":
            layer.dxf.lineweight = 25

    doc.header["$AUNITS"] = 4
    doc.header["$AUPREC"] = 4
    doc.header["$LUNITS"] = 2
    doc.header["$LUPREC"] = 4
    if "romans" not in doc.styles:
        doc.styles.new("romans", dxfattribs={"font": "romans.shx"})

    points = [(point[0], point[1]) for point in vertices]
    modelspace.add_lwpolyline(
        points, format="xy", close=True, dxfattribs={"layer": "LOT"}
    )

    def add_line(
        start: tuple[float, float],
        end: tuple[float, float],
        layer: str,
        color: int | None = None,
    ) -> None:
        attribs: dict[str, object] = {"layer": layer}
        if layer == "ADJ-LOT":
            attribs["linetype"] = "HIDDEN"
        if color is not None:
            attribs["color"] = color
        modelspace.add_line(start, end, dxfattribs=attribs)

    for point in vertices:
        modelspace.add_circle(
            point, radius=0.75 * scale, dxfattribs={"layer": "Mons", "color": 2}
        )
    for segment_list in (adjacent_segments, road_segments):
        for segment in segment_list:
            if not isinstance(segment, (list, tuple)) or len(segment) != 2:
                raise ValueError("Each adjacent or road segment must have two endpoints.")
            add_line(_dxf_point(segment[0]), _dxf_point(segment[1]), "ADJ-LOT", 8)
    for segment in center_segments:
        if not isinstance(segment, (list, tuple)) or len(segment) != 2:
            raise ValueError("Each center segment must have two endpoints.")
        add_line(_dxf_point(segment[0]), _dxf_point(segment[1]), "Corners", 1)

    def add_text(
        text: object,
        position: tuple[float, float],
        height: float,
        layer: str,
        color: int,
        rotation: float = 0,
    ) -> None:
        value = str(text or "").strip()
        if not value:
            return
        if len(value) > 500:
            raise ValueError("DXF text fields cannot exceed 500 characters.")
        if not math.isfinite(height) or height <= 0 or not math.isfinite(rotation):
            raise ValueError("DXF text height and rotation must be finite and positive.")
        entity = modelspace.add_text(
            value,
            dxfattribs={
                "layer": layer,
                "color": color,
                "height": height,
                "rotation": rotation,
                "style": "romans",
            },
        )
        entity.set_placement(position, align=TextEntityAlignment.MIDDLE_CENTER)

    lot_title = str(payload.get("lotTitle") or "LOT_1").strip()[:200]
    plan_ref = str(payload.get("planRef") or "").strip()[:200]
    area_label = str(payload.get("areaLabel") or "").strip()[:200]
    for label in labels:
        if not isinstance(label, dict) or not isinstance(label.get("text"), str):
            continue
        position = _dxf_point(label)
        angle = float(label.get("angle", 0) or 0)
        if label.get("isPoint"):
            add_text(
                label["text"],
                position,
                float(label.get("height") or 1.45 * scale) * label_height_factor,
                "LotCorner",
                1,
                angle,
            )
        elif label.get("isAdjoining"):
            adj_clean = _format_drawing3_boundary_label(label["text"])
            if adj_clean:
                add_text(
                    adj_clean,
                    position,
                    float(label.get("height") or 2.0 * scale) * label_height_factor,
                    "ADJ-LOT",
                    3,
                    angle,
                )
        elif label.get("isInside"):
            is_area = label["text"].strip().upper().startswith("AREA")
            add_text(
                label["text"],
                position,
                float(label.get("height") or 2 * scale) * label_height_factor,
                "lot-area" if is_area else "$LOTNO",
                2 if is_area else 3,
                angle,
            )

    area_value = payload.get("computedArea")
    try:
        computed_area = float(area_value)
    except (TypeError, ValueError):
        computed_area = 0.0
    if not math.isfinite(computed_area) or computed_area < 0:
        computed_area = 0.0

    # Keep the sheet title block centered on the same origin as the parcel.
    bx, by = center_x, center_y - 16.0 * scale
    title_no = str(payload.get("titleNo") or metadata.get("titleNo") or "").strip()
    area_clean = re.sub(
        r"^AREA\s*=\s*", "", str(area_label or f"{computed_area:.2f} SQ.M.").strip(), flags=re.IGNORECASE
    ).strip()
    _addr = _resolve_ph_rurban(
        str(metadata.get("barangay") or ""),
        str(metadata.get("municipality") or ""),
        str(metadata.get("province") or ""),
    )
    _raw_urban = str(metadata.get("urbanCode") or "").strip()
    _urban_code = _raw_urban if (_raw_urban and _raw_urban.upper() != "RURBAN") else (_addr["urbanCode"] or _raw_urban)
    attrs = {
        "TITLE": str(metadata.get("planType") or "SUBDIVISION"),
        "SUBJECT": "",
        "LOT_NO": lot_title,
        "LOTNO": lot_title,
        "CAD_NO": plan_ref,
        "PLAN_NO": plan_ref,
        "TCT_NO": title_no,
        "TCT": title_no,
        "CLAIMANT": _format_claimant_et_al(str(metadata.get("claimant") or "")),
        "RURBAN": _urban_code,
        "BARANGAY": _addr["barangay"],
        "MUNICIPALITY": _addr["municipality"],
        "PROVINCE": _addr["province"],
        "ISLAND": str(metadata.get("island") or _addr["island"] or "LUZON"),
        "AREA": area_clean,
        "ZONE": str(metadata.get("zone") or ""),
        "BEARING": str(metadata.get("bearing") or "TRUE"),
        "SCALE": str(scale_denominator),
        "DATE1": str(metadata.get("surveyDate") or ""),
        "GEODETIC": _FIXED_GE_SIGNATORIES["GEODETIC"],
        "CERT.": _FIXED_GE_SIGNATORIES["CERT."],
        "DATE2": _FIXED_GE_SIGNATORIES["DATE2"],
        "LICENSE": _FIXED_GE_SIGNATORIES["LICENSE"],
        "DATE3": _FIXED_GE_SIGNATORIES["DATE3"],
        "TIN.": _FIXED_GE_SIGNATORIES["TIN."],
        "REGION": str(metadata.get("denrRegion") or "CALABARZON REGION"),
        "OFFICE": str(metadata.get("office") or "Calamba City"),
        "CHIEF": _FIXED_GE_SIGNATORIES["CHIEF"],
        "HEAD_CHIEF": _FIXED_GE_SIGNATORIES["HEAD_CHIEF"],
        "DIRECTOR": _FIXED_GE_SIGNATORIES["DIRECTOR"],
        "HEAD_DIR": _FIXED_GE_SIGNATORIES["HEAD_DIR"],
        "LAND_OWNER": "",
        "NOTE1": str(metadata.get("note1") or 'All corners marked "P.S." are cyl. conc. mons. 15x40 cms.'),
        "NOTE2": str(metadata.get("note2") or "All corners not otherwise described are Old P.S. cyl. conc. mons. 15x40 cms."),
        "NORTHING": f"{center_y:,.0f} N",
        "EASTING": f"{bx:,.0f} E",
        "NOTE:": "NOTE:",
    }
    for tick in (0, 10, 20, 30, 40, 50, 75, 100):
        attrs[f"S{tick}"] = f"{tick * scale:g}"

    form = modelspace.add_blockref(
        "BL-FORM-NEW",
        (bx, by),
        dxfattribs={
            "layer": "ERYA",
            "xscale": scale,
            "yscale": scale,
            "zscale": scale,
        },
    )
    form.add_auto_attribs(attrs)
    _attrib_max_chars = {
        "CLAIMANT": 26,
        "LOT_NO": 20,
        "LOTNO": 20,
        "CAD_NO": 22,
        "PLAN_NO": 22,
        "TCT_NO": 20,
        "TCT": 20,
        "BARANGAY": 22,
        "MUNICIPALITY": 22,
        "PROVINCE": 22,
        "AREA": 22,
    }
    for _att in getattr(form, "attribs", ()):
        _tag = str(_att.dxf.get("tag", "") or "").upper()
        _txt = str(_att.dxf.get("text", "") or "")
        _limit = _attrib_max_chars.get(_tag)
        if _limit and len(_txt) > _limit:
            _cur_w = float(_att.dxf.get("width", 1.0) or 1.0)
            _att.dxf.width = max(0.55, round(_cur_w * (_limit / len(_txt)), 3))
    modelspace.add_blockref(
        "Logo-Pvt-00",
        (bx - 191.5 * scale, by - 191.5 * scale),
        dxfattribs={"layer": "ERYA", "xscale": scale, "yscale": scale, "zscale": scale},
    )


    return doc, scale_denominator, (bx, by)


def export_ge_dxf(payload: dict[str, object]) -> bytes:
    """Clone the supplied C-1A template and replace its sample lot geometry."""
    doc, _, _ = _build_ge_dxf_document(payload)
    output = io.StringIO()
    try:
        doc.write(output)
    except (OSError, ezdxf.DXFError) as exc:
        raise RuntimeError(f"Could not write GE LMB DXF: {exc}") from exc
    return output.getvalue().encode("utf-8")


def _clean_dxf_mtext(raw: str) -> str:
    text = str(raw or "")
    text = text.replace("\\P", "\n").replace("\\p", "\n")
    text = re.sub(r"\\[A-Za-z][^;\\{}]*;", "", text)
    text = re.sub(r"[{}]", "", text)
    text = text.replace("\\~", " ").replace("\\\\", "\\")
    return text


def _text_align_code(halign: int, valign: int) -> str:
    if halign == 3:
        return "ALIGN"
    if halign == 5:
        return "FIT"
    if halign == 4 and valign == 0:
        return "M"
    if valign == 0:
        return {0: "L", 1: "C", 2: "R"}.get(halign, "L")
    h_map = {0: "L", 1: "C", 2: "R", 4: "C"}
    v_map = {1: "B", 2: "M", 3: "T"}
    return v_map.get(valign, "B") + h_map.get(halign, "L")


def _xy(value: object) -> tuple[float, float] | None:
    if value is None:
        return None
    if hasattr(value, "x") and hasattr(value, "y"):
        return float(value.x), float(value.y)
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    return None


def extract_ge_sheet_geometry(payload: dict[str, object]) -> dict[str, object]:
    """Explode the populated official template_lmb.dxf into exact preview/SCR vector entities."""
    doc, scale_denominator, (cx, cy) = _build_ge_dxf_document(payload)
    scale = scale_denominator / 1000.0

    layer_info: dict[str, tuple[str, int, bool, str, int]] = {}
    for layer in doc.layers:
        lname = str(layer.dxf.name)
        raw_color_val = layer.dxf.get("color", 7)
        raw_color = 7 if raw_color_val is None else int(raw_color_val)
        flags = int(layer.dxf.get("flags", 0) or 0)
        visible = raw_color >= 0 and not (flags & 1)
        aci = abs(raw_color) if raw_color != 0 else 7
        ltype = str(layer.dxf.get("linetype", "CONTINUOUS") or "CONTINUOUS").upper()
        lw = int(layer.dxf.get("lineweight", -3) or -3)
        layer_info[lname.casefold()] = (lname, aci, visible, ltype, lw)

    style_info: dict[str, dict[str, object]] = {}
    for style in doc.styles:
        sname = str(style.dxf.name)
        font_file = str(style.dxf.get("font", "") or "")
        style_width = float(style.dxf.get("width", 1.0) or 1.0)
        if not math.isfinite(style_width) or style_width <= 0:
            style_width = 1.0
        family = ""
        is_italic = False
        is_bold = False
        try:
            ext = style.get_extended_font_data()
            if ext:
                family, is_italic, is_bold = str(ext[0] or ""), bool(ext[1]), bool(ext[2])
        except Exception:
            pass
        font_lower = font_file.lower()
        is_shx = font_lower.endswith(".shx") or (
            not family and not font_lower.endswith((".ttf", ".otf", ".ttc"))
        )
        if not is_bold and any(tok in font_lower for tok in ("bd", "bold", "blk")):
            is_bold = True
        if not family and font_file and not is_shx:
            family = Path(font_file).stem
        style_info[sname.casefold()] = {
            "font": family or font_file,
            "isShx": is_shx,
            "bold": is_bold,
            "italic": is_italic,
            "width": style_width,
        }

    entities: list[dict[str, object]] = []
    used_layers: dict[str, int] = {}

    def resolve_style(
        entity: object,
        parent_color: int,
        parent_layer: str,
        parent_lw: int = -3,
    ) -> tuple[str, int, bool, bool, int]:
        dxf = entity.dxf
        raw_layer = str(dxf.get("layer", "0") or "0")
        lname = parent_layer if raw_layer == "0" and parent_layer else raw_layer
        canon_name, layer_aci, visible, layer_lt, layer_lw = layer_info.get(
            lname.casefold(), (lname, 7, True, "CONTINUOUS", -3)
        )
        raw_color_val = dxf.get("color", 256)
        raw_color = 256 if raw_color_val is None else int(raw_color_val)
        if raw_color == 256:
            color = layer_aci
        elif raw_color == 0:
            color = parent_color
        else:
            color = abs(raw_color)
        raw_lt = str(dxf.get("linetype", "BYLAYER") or "BYLAYER").upper()
        eff_lt = layer_lt if raw_lt in {"BYLAYER", "BYBLOCK"} else raw_lt
        dashed = any(tok in eff_lt for tok in ("HIDDEN", "DASH", "DOT", "PHANTOM", "CENTER"))
        raw_lw_val = dxf.get("lineweight", -1)
        raw_lw = -1 if raw_lw_val is None else int(raw_lw_val)
        if raw_lw == -1:
            lw = layer_lw
        elif raw_lw == -2:
            lw = parent_lw
        else:
            lw = raw_lw
        return canon_name, color, visible, dashed, lw

    def record_layer(lname: str, color: int) -> None:
        if lname not in used_layers:
            _, layer_aci, _, _, _ = layer_info.get(lname.casefold(), (lname, color, True, "CONTINUOUS", -3))
            used_layers[lname] = layer_aci

    def resolve_text_font(dxf: object) -> dict[str, object]:
        sname = str(dxf.get("style", "STANDARD") or "STANDARD")
        return style_info.get(
            sname.casefold(),
            {"font": "romans.shx", "isShx": True, "bold": False, "italic": False, "width": 1.0},
        )

    def emit_text_like(entity: object, parent_color: int, parent_layer: str, parent_lw: int = -3) -> None:
        dxf = entity.dxf
        if entity.dxftype() == "ATTRIB":
            if getattr(entity, "is_invisible", False) or (int(dxf.get("flags", 0) or 0) & 1):
                return
        raw_text = str(dxf.get("text", "") or "").rstrip()
        if not raw_text.strip():
            return
        lname, color, visible, _, lw = resolve_style(entity, parent_color, parent_layer, parent_lw)
        if not visible:
            return
        font_meta = resolve_text_font(dxf)
        halign = int(dxf.get("halign", 0) or 0)
        valign = int(dxf.get("valign", 0) or 0)
        ins = _xy(dxf.get("insert", None))
        aln = _xy(dxf.get("align_point", None)) if dxf.hasattr("align_point") else None
        height = float(dxf.get("height", 2.0 * scale) or (2.0 * scale))
        if not math.isfinite(height) or height <= 0:
            return
        width_factor = float(dxf.get("width", font_meta["width"]) or font_meta["width"])
        if not math.isfinite(width_factor) or width_factor <= 0:
            width_factor = 1.0
        extra_font = {
            "font": font_meta["font"],
            "isShx": bool(font_meta["isShx"]),
            "bold": bool(font_meta["bold"]),
            "italic": bool(font_meta["italic"]),
            "lineweight": lw,
        }

        if halign in {3, 5}:
            if ins is not None and aln is not None:
                dx = aln[0] - ins[0]
                dy = aln[1] - ins[1]
                span = math.hypot(dx, dy)
                if span > 1e-6:
                    record_layer(lname, color)
                    entities.append(
                        {
                            "type": "TEXT",
                            "x": round((ins[0] + aln[0]) / 2.0, 4),
                            "y": round((ins[1] + aln[1]) / 2.0, 4),
                            "text": raw_text,
                            "height": round(height, 4),
                            "angle": round(math.degrees(math.atan2(dy, dx)), 2),
                            "align": "ALIGN" if halign == 3 else "FIT",
                            "fitStart": {"x": round(ins[0], 4), "y": round(ins[1], 4)},
                            "fitEnd": {"x": round(aln[0], 4), "y": round(aln[1], 4)},
                            "fitWidth": round(span, 4),
                            "widthFactor": round(width_factor, 4),
                            "layer": lname,
                            "color": color,
                            **extra_font,
                        }
                    )
                    return
            pos = ins if ins is not None else aln
            if pos is None:
                return
            rotation = float(dxf.get("rotation", 0.0) or 0.0)
            record_layer(lname, color)
            entities.append(
                {
                    "type": "TEXT",
                    "x": round(pos[0], 4),
                    "y": round(pos[1], 4),
                    "text": raw_text,
                    "height": round(height, 4),
                    "angle": round(rotation, 2),
                    "align": "L",
                    "widthFactor": round(width_factor, 4),
                    "layer": lname,
                    "color": color,
                    **extra_font,
                }
            )
            return

        if (halign != 0 or valign != 0) and aln is not None:
            pos = aln if (abs(aln[0]) > 1e-9 or abs(aln[1]) > 1e-9 or ins is None) else ins
        else:
            pos = ins
        if pos is None:
            return
        rotation = float(dxf.get("rotation", 0.0) or 0.0)
        record_layer(lname, color)
        entities.append(
            {
                "type": "TEXT",
                "x": round(pos[0], 4),
                "y": round(pos[1], 4),
                "text": raw_text,
                "height": round(height, 4),
                "angle": round(rotation, 2),
                "align": _text_align_code(halign, valign),
                "widthFactor": round(width_factor, 4),
                "layer": lname,
                "color": color,
                **extra_font,
            }
        )

    def emit_entity(
        entity: object,
        parent_color: int = 7,
        parent_layer: str = "",
        depth: int = 0,
        parent_lw: int = -3,
        parent_width: float = 0.0,
    ) -> None:
        if depth > 8:
            return
        etype = entity.dxftype()
        if etype == "ATTDEF":
            return
        if etype == "INSERT":
            lname, color, visible, _, lw = resolve_style(entity, parent_color, parent_layer, parent_lw)
            if not visible:
                return
            for attrib in getattr(entity, "attribs", ()):
                try:
                    emit_text_like(attrib, color, lname, lw)
                except Exception:
                    continue
            try:
                sub_entities = list(entity.virtual_entities())
            except Exception:
                sub_entities = []
            for sub in sub_entities:
                try:
                    emit_entity(sub, color, lname, depth + 1, lw, parent_width)
                except Exception:
                    continue
            return

        if etype in {"TEXT", "ATTRIB"}:
            emit_text_like(entity, parent_color, parent_layer, parent_lw)
            return

        lname, color, visible, dashed, lw = resolve_style(entity, parent_color, parent_layer, parent_lw)
        if not visible:
            return

        if etype == "MTEXT":
            plain = ""
            if callable(getattr(entity, "plain_text", None)):
                try:
                    plain = str(entity.plain_text() or "")
                except Exception:
                    plain = ""
            if not plain:
                plain = _clean_dxf_mtext(getattr(entity, "text", "") or entity.dxf.get("text", ""))
            lines = [ln.rstrip() for ln in plain.splitlines() if ln.strip()]
            if not lines:
                return
            ins = _xy(entity.dxf.get("insert", None))
            if ins is None:
                return
            height = float(entity.dxf.get("char_height", 2.0 * scale) or (2.0 * scale))
            if not math.isfinite(height) or height <= 0:
                return
            font_meta = resolve_text_font(entity.dxf)
            rotation = (
                float(entity.get_rotation())
                if callable(getattr(entity, "get_rotation", None))
                else float(entity.dxf.get("rotation", 0.0) or 0.0)
            )
            ap = int(entity.dxf.get("attachment_point", 1) or 1)
            ap_map = {
                1: "TL", 2: "TC", 3: "TR",
                4: "ML", 5: "MC", 6: "MR",
                7: "BL", 8: "BC", 9: "BR",
            }
            align = ap_map.get(ap, "TL")
            rad = math.radians(rotation)
            down_x, down_y = math.sin(rad), -math.cos(rad)
            step = height * 1.45
            record_layer(lname, color)
            for idx, ln in enumerate(lines):
                offset_mult = (
                    idx if align.startswith("T")
                    else idx - (len(lines) - 1) / 2.0 if align.startswith("M")
                    else idx - (len(lines) - 1)
                )
                entities.append(
                    {
                        "type": "TEXT",
                        "x": round(ins[0] + down_x * step * offset_mult, 4),
                        "y": round(ins[1] + down_y * step * offset_mult, 4),
                        "text": ln,
                        "height": round(height, 4),
                        "angle": round(rotation, 2),
                        "align": align,
                        "font": font_meta["font"],
                        "isShx": bool(font_meta["isShx"]),
                        "bold": bool(font_meta["bold"]),
                        "italic": bool(font_meta["italic"]),
                        "lineweight": lw,
                        "layer": lname,
                        "color": color,
                    }
                )
            return

        if etype == "LINE":
            s_pt, e_pt = _xy(entity.dxf.start), _xy(entity.dxf.end)
            if s_pt is None or e_pt is None:
                return
            record_layer(lname, color)
            ent_out: dict[str, object] = {
                "type": "LINE",
                "a": {"x": round(s_pt[0], 4), "y": round(s_pt[1], 4)},
                "b": {"x": round(e_pt[0], 4), "y": round(e_pt[1], 4)},
                "layer": lname,
                "color": color,
                "dashed": dashed,
                "lineweight": lw,
            }
            if parent_width > 0:
                ent_out["strokeWidth"] = round(parent_width, 4)
            entities.append(ent_out)
            return

        if etype == "CIRCLE":
            c_pt = _xy(entity.dxf.center)
            r = float(entity.dxf.radius)
            if c_pt is not None and r > 0 and math.isfinite(r):
                record_layer(lname, color)
                entities.append(
                    {
                        "type": "CIRCLE",
                        "x": round(c_pt[0], 4),
                        "y": round(c_pt[1], 4),
                        "radius": round(r, 4),
                        "layer": lname,
                        "color": color,
                        "lineweight": lw,
                    }
                )
            return

        if etype == "ARC":
            c_pt = _xy(entity.dxf.center)
            r = float(entity.dxf.radius)
            if c_pt is not None and r > 0 and math.isfinite(r):
                record_layer(lname, color)
                ent_out = {
                    "type": "ARC",
                    "x": round(c_pt[0], 4),
                    "y": round(c_pt[1], 4),
                    "radius": round(r, 4),
                    "startAngle": round(float(entity.dxf.start_angle), 3),
                    "endAngle": round(float(entity.dxf.end_angle), 3),
                    "layer": lname,
                    "color": color,
                    "lineweight": lw,
                }
                if parent_width > 0:
                    ent_out["strokeWidth"] = round(parent_width, 4)
                entities.append(ent_out)
            return

        if etype in {"LWPOLYLINE", "POLYLINE"}:
            poly_width = parent_width
            try:
                cw = float(entity.dxf.get("const_width", 0.0) or 0.0)
                if cw > 0:
                    poly_width = max(poly_width, cw)
                elif etype == "LWPOLYLINE" and callable(getattr(entity, "get_points", None)):
                    widths = [max(float(p[2] or 0.0), float(p[3] or 0.0)) for p in entity.get_points("xyseb")]
                    if widths and max(widths) > 0:
                        poly_width = max(poly_width, max(widths))
            except Exception:
                pass
            if callable(getattr(entity, "virtual_entities", None)):
                try:
                    segs = list(entity.virtual_entities())
                    if segs:
                        for seg in segs:
                            emit_entity(seg, color, lname, depth + 1, lw, poly_width)
                        return
                except Exception:
                    pass
            pts_raw = (
                list(entity.get_points("xy"))
                if etype == "LWPOLYLINE" and callable(getattr(entity, "get_points", None))
                else [(float(p[0]), float(p[1])) for p in entity.points()]
                if callable(getattr(entity, "points", None))
                else []
            )
            if len(pts_raw) >= 2:
                record_layer(lname, color)
                ent_out = {
                    "type": "POLYLINE",
                    "points": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for p in pts_raw],
                    "closed": bool(getattr(entity, "closed", False) or getattr(entity, "is_closed", False)),
                    "layer": lname,
                    "color": color,
                    "lineweight": lw,
                }
                if poly_width > 0:
                    ent_out["strokeWidth"] = round(poly_width, 4)
                entities.append(ent_out)
            return

        if etype in {"SOLID", "TRACE", "3DFACE"}:
            dxf = entity.dxf
            v0 = _xy(dxf.get("vtx0", None))
            v1 = _xy(dxf.get("vtx1", None))
            v2 = _xy(dxf.get("vtx2", None))
            v3 = _xy(dxf.get("vtx3", None)) or v2
            if v0 is not None and v1 is not None and v2 is not None and v3 is not None:
                ordered = [v0, v1, v3, v2] if etype in {"SOLID", "TRACE"} else [v0, v1, v2, v3]
                record_layer(lname, color)
                entities.append(
                    {
                        "type": "SOLID",
                        "points": [{"x": round(v[0], 4), "y": round(v[1], 4)} for v in ordered],
                        "layer": lname,
                        "color": color,
                    }
                )
            return

        if etype in {"SPLINE", "ELLIPSE"} and callable(getattr(entity, "flattening", None)):
            try:
                pts = list(entity.flattening(max(0.05, scale * 0.4)))
                if len(pts) >= 2:
                    record_layer(lname, color)
                    entities.append(
                        {
                            "type": "POLYLINE",
                            "points": [{"x": round(float(p.x), 4), "y": round(float(p.y), 4)} for p in pts],
                            "closed": etype == "ELLIPSE" and abs(float(entity.dxf.get("end_param", 0)) - float(entity.dxf.get("start_param", 0)) - 2 * math.pi) < 1e-3,
                            "layer": lname,
                            "color": color,
                            "lineweight": lw,
                        }
                    )
            except Exception:
                pass
            return

        if etype == "HATCH" and getattr(entity, "paths", None):
            is_solid = bool(entity.dxf.get("solid_fill", 0))
            for path in entity.paths:
                verts = getattr(path, "vertices", None)
                if verts and len(verts) >= 3:
                    pts = [{"x": round(float(v[0]), 4), "y": round(float(v[1]), 4)} for v in verts]
                    record_layer(lname, color)
                    if is_solid and len(pts) <= 8:
                        entities.append({"type": "SOLID", "points": pts, "layer": lname, "color": color})
                    else:
                        entities.append({"type": "POLYLINE", "points": pts, "closed": True, "layer": lname, "color": color, "lineweight": lw})

    for ent in doc.modelspace():
        try:
            emit_entity(ent)
        except Exception:
            continue

    return {
        "ok": True,
        "source": "template_lmb.dxf",
        "mode": "ge_sheet",
        "scale": scale_denominator,
        "center": {"x": round(cx, 4), "y": round(cy, 4)},
        "entities": entities,
        "layers": [[name, color] for name, color in used_layers.items()],
    }

def _ollama_model_catalog() -> dict[str, object]:
    models = _list_installed_ollama_models(force=True)
    if not models:
        request = Request(OLLAMA_TAGS_URL, headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=3) as response:
                response.read(1024)
        except (HTTPError, URLError, OSError):
            return {"connected": False, "models": [], "active_model": VISION_MODEL}
    primary, secondary = _resolve_vision_models("")
    return {
        "connected": True,
        "models": models,
        "active_model": primary,
        "fallback_model": secondary or "",
    }

# The packaged RapidOCR defaults shrink every page to a 2000 px long side and
# squeeze each line of text into a 320 px recognition input. Both destroy small
# typewritten words, so the engine is built with full-resolution page input and
# a wider recognition canvas (fewer characters per pixel).
_OCR_ENGINE_OPTIONS = {
    "max_side_len": 3200,
    "min_side_len": 40,
    "det_limit_side_len": 960,
    "det_limit_type": "min",
    "rec_img_shape": [3, 48, 640],
    "rec_batch_num": 8,
    "text_score": 0.35,
}


def get_ocr() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR(**_OCR_ENGINE_OPTIONS)
    return _OCR_ENGINE


_LEG_CUE_RE = re.compile(
    r"\b(?:thence|thereafter|finally|lastly)\b",
    re.IGNORECASE,
)
_UNFINISHED_TARGET_RE = re.compile(
    r"\bto\s+(?:the\s+)?(?:point(?:\s+of)?\s*)?$",
    re.IGNORECASE,
)
_SPLIT_LEG_SCAN_AHEAD = 3


def _stitch_split_legs(
    rows: list[tuple[str, float, float, float, float, float]],
) -> list[tuple[str, float, float, float, float, float]]:
    """Rejoin a boundary leg whose bearing and distance landed on different rows.

    Narrow columns, curved pages and faint scans often split a leg in two, for
    example ``THENCE N. 78 DEG. 00' 00" E.,`` followed by ``10.11 M. TO POINT
    2``. Each half alone is unusable, so a cue row without a complete leg is
    fused with the next row when the combination forms a full leg.
    """
    stitched: list[tuple[str, float, float, float, float, float]] = []
    index = 0
    while index < len(rows):
        text, confidence, x1, y1, x2, y2 = rows[index]
        joined_at: int | None = None
        cue_without_leg = _LEG_CUE_RE.search(text) and not _THENCE_LEG_RE.search(text)
        if cue_without_leg or _UNFINISHED_TARGET_RE.search(text):
            limit = min(index + _SPLIT_LEG_SCAN_AHEAD + 1, len(rows))
            for look_ahead in range(index + 1, limit):
                neighbour = rows[look_ahead]
                if _LEG_CUE_RE.search(neighbour[0]):
                    break
                combined = f"{text} {neighbour[0]}".strip()
                if not _THENCE_LEG_RE.search(combined):
                    continue
                stitched.append(
                    (
                        combined,
                        min(confidence, neighbour[1]),
                        min(x1, neighbour[2]),
                        min(y1, neighbour[3]),
                        max(x2, neighbour[4]),
                        max(y2, neighbour[5]),
                    )
                )
                joined_at = look_ahead
                break
        if joined_at is None:
            stitched.append(rows[index])
            index += 1
        else:
            index = joined_at + 1
    return stitched


def _detections_to_rows(
    detections: list,
) -> list[tuple[str, float, float, float, float, float]]:
    lines: list[tuple[float, float, float, str, float, float, float, float, float]] = []
    for box, text, score in detections:
        if not text or not text.strip():
            continue
        points = [(float(point[0]), float(point[1])) for point in box]
        center_y = sum(y for _, y in points) / len(points)
        left_x = min(x for x, _ in points)
        box_height = max(y for _, y in points) - min(y for _, y in points)
        lines.append(
            (
                center_y,
                left_x,
                box_height,
                text.strip(),
                float(score),
                min(x for x, _ in points),
                min(y for _, y in points),
                max(x for x, _ in points),
                max(y for _, y in points),
            )
        )

    if not lines:
        return []

    lines.sort(key=lambda item: item[0])
    row_tolerance = max(3.0, median(item[2] for item in lines) * 0.45)
    rows: list[
        list[tuple[float, float, float, str, float, float, float, float, float]]
    ] = []
    for line in lines:
        if not rows:
            rows.append([line])
            continue
        row_center = sum(item[0] for item in rows[-1]) / len(rows[-1])
        if abs(line[0] - row_center) <= row_tolerance:
            rows[-1].append(line)
        else:
            rows.append([line])

    merged = [
        (
            " ".join(line[3] for line in sorted(row, key=lambda item: item[1])),
            sum(line[4] for line in row) / len(row),
            min(line[5] for line in row),
            min(line[6] for line in row),
            max(line[7] for line in row),
            max(line[8] for line in row),
        )
        for row in rows
    ]
    return _stitch_split_legs(merged)


def _detections_to_text(detections: list) -> tuple[str, float]:
    rows = _detections_to_rows(detections)
    if not rows:
        return "", 0.0
    return "\n".join(row[0] for row in rows), sum(row[1] for row in rows) / len(rows)


def _merge_best_thence_lines(
    best_text: str,
    candidates: list[tuple[list[tuple[str, float]], float]],
) -> str:
    selected_lines: dict[str, tuple[float, float, str, tuple[int, int]]] = {}
    for rows, candidate_score in candidates:
        sequence = 0
        for row_index, row in enumerate(rows):
            row_text, confidence = row
            corrected_row = correct_title_ocr_text(row_text)
            for match in _THENCE_LEG_RE.finditer(corrected_row):
                target = match.group("target") or ""
                if "beginning" in target.lower():
                    key = "beginning"
                else:
                    point = re.search(r"\d+", target)
                    key = f"point:{point.group()}" if point else f"sequence:{sequence}"
                sequence += 1
                choice = (
                    confidence,
                    candidate_score,
                    match.group(),
                    (row_index, match.start()),
                )
                current = selected_lines.get(key)
                if current is None or choice[:2] > current[:2]:
                    selected_lines[key] = choice

    if not selected_lines:
        return best_text

    ordered_legs = [
        line
        for _, _, line, _ in sorted(
            selected_lines.values(), key=lambda item: item[3]
        )
    ]
    # One variant may read only "... 38.48 m." while another also reads
    # "to the point of beginning". Keep the fuller reading, never both.
    leg_lines = [
        line
        for line in ordered_legs
        if not any(
            other is not line
            and len(other.rstrip(" ;.")) > len(line.rstrip(" ;."))
            and other.rstrip(" ;.").startswith(line.rstrip(" ;."))
            for other in ordered_legs
        )
    ]
    best_lines = best_text.splitlines()
    leg_line_indices = [
        index
        for index, line in enumerate(best_lines)
        if re.search(r"\bthence\b", line, re.IGNORECASE)
    ]
    if not leg_line_indices:
        return best_text

    first_leg_line = leg_line_indices[0]
    non_leg_lines = [
        line
        for index, line in enumerate(best_lines)
        if index < first_leg_line
        or (
            index > first_leg_line
            and not re.search(r"\bthence\b", line, re.IGNORECASE)
        )
    ]
    # A line can carry a leg and then the area statement or a following clause.
    # Only the leg itself is replaced, so the remainder must be kept.
    tails: list[str] = []
    for line in best_lines:
        if not re.search(r"\bthence\b", line, re.IGNORECASE):
            continue
        line_legs = list(_THENCE_LEG_RE.finditer(line))
        if not line_legs:
            continue
        tail = line[line_legs[-1].end() :].strip(" ,;.:")
        if len(tail.split()) >= 2 and not re.match(
            r"^(?:to|of|the|point)\b", tail, re.IGNORECASE
        ):
            tails.append(tail)
    merged = non_leg_lines[:first_leg_line] + leg_lines + non_leg_lines[first_leg_line:]
    for tail in tails:
        if tail not in merged:
            merged.append(tail)
    return "\n".join(merged)


def _ocr_candidate_score(text: str, confidence: float, max_word_count: int) -> float:
    words = list(re.finditer(r"[A-Za-z]+", text))
    protected_spans = [
        match.span(1)
        for pattern in _PLACE_NAME_PATTERNS
        for match in pattern.finditer(text)
    ]
    eligible = [
        match.group().upper()
        for match in words
        if len(match.group()) >= 4
        and not any(
            match.start() < end and match.end() > start
            for start, end in protected_spans
        )
    ]
    known_ratio = (
        sum(word in _OCR_VALID_WORDS or word.lower() in _SPELLCHECKER for word in eligible)
        / len(eligible)
        if eligible
        else 0.0
    )
    word_coverage = min(len(words) / max_word_count, 1.0) if max_word_count else 0.0
    traverse_terms = len(
        re.findall(r"\b(?:thence|beginning|point|area|lot|plan|line)\b", text, re.IGNORECASE)
    )
    leg_count = sum(1 for _ in _THENCE_LEG_RE.finditer(text))
    return (
        confidence * 0.6
        + known_ratio * 0.3
        + word_coverage * 0.05
        + min(traverse_terms, 5) * 0.01
        + min(leg_count, 12) * 0.015
    )


def _rotate_bound(
    image: np.ndarray,
    angle: float,
    border_value: int | tuple[int, int, int] = 255,
) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    output_width = int(height * sine + width * cosine)
    output_height = int(height * cosine + width * sine)
    matrix[0, 2] += output_width / 2.0 - center[0]
    matrix[1, 2] += output_height / 2.0 - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _estimate_skew_angle(gray: np.ndarray) -> float:
    height, width = gray.shape[:2]
    scale = min(1.0, 1000.0 / max(height, width))
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )

    height, width = ink.shape[:2]
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(25, width // 16), 1),
    )
    horizontal_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horizontal_kernel)
    ink = cv2.subtract(ink, horizontal_rules)
    if cv2.countNonZero(ink) < max(100, ink.size * 0.0005):
        return 0.0

    margin_y = max(2, height // 25)
    margin_x = max(2, width // 25)
    best_angle = 0.0
    best_score = -1.0
    base_score = 0.0
    for angle_step in range(-20, 21):
        angle = angle_step * 0.5
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        rotated = cv2.warpAffine(
            ink,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        central = rotated[margin_y : height - margin_y, margin_x : width - margin_x]
        projection = np.count_nonzero(central, axis=1).astype(np.float64)
        score = float(np.dot(projection, projection))
        if angle == 0:
            base_score = score
        if score > best_score:
            best_score = score
            best_angle = angle

    if abs(best_angle) < 0.5 or best_score < base_score * 1.01:
        return 0.0
    return best_angle


def _prepare_ocr_variants(image: np.ndarray) -> list[np.ndarray]:
    height, width = image.shape[:2]
    longest = max(height, width)
    scale = 2000 / longest if longest < 1800 else min(1.0, 2200 / longest)
    if scale != 1.0:
        image = cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    skew_angle = _estimate_skew_angle(gray)
    if abs(skew_angle) >= 0.5:
        image = _rotate_bound(image, skew_angle)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    enhanced = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    crisp = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)

    kernel_size = max(15, min(51, round(max(gray.shape) * 0.025)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    background_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, background_kernel)
    flattened = cv2.divide(gray, np.maximum(background, 1), scale=255)
    adaptive = cv2.adaptiveThreshold(
        flattened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )

    return [
        cv2.cvtColor(variant, cv2.COLOR_GRAY2BGR)
        for variant in (crisp, adaptive)
    ]

def _suppress_red_stamps(image: np.ndarray) -> np.ndarray:
    # Remove saturated red, blue, and purple/violet Registry ink stamps while keeping black/gray printed text.
    if image is None or image.size == 0 or image.ndim != 3:
        return image
    b, g, r = cv2.split(image.astype(np.int16))
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    chroma = cmax - cmin

    red_mask = (r > 85) & ((r - np.maximum(g, b)) > 25) & (chroma > 50)
    blue_mask = (b > 75) & ((b - np.maximum(r, g)) > 22) & (chroma > 42)
    purple_mask = (np.minimum(r, b) - g > 22) & (chroma > 42) & (cmax > 75)
    dark_printed_ink = (cmax < 75) & (chroma < 35)
    stamp_mask = ((red_mask | blue_mask | purple_mask) & (~dark_printed_ink)).astype(np.uint8) * 255
    if not np.any(stamp_mask):
        return image
    stamp_mask = cv2.dilate(stamp_mask, np.ones((3, 3), np.uint8), iterations=1)
    stamp_ratio = float(np.count_nonzero(stamp_mask)) / float(stamp_mask.size)
    if stamp_ratio < 0.25:
        return cv2.inpaint(image, stamp_mask, 3, cv2.INPAINT_TELEA)
    out = image.copy()
    bg_val = int(min(255, max(180, np.percentile(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 88))))
    out[stamp_mask > 0] = bg_val
    return out


def _enhance_blurry_document(image: np.ndarray, strong: bool = False) -> np.ndarray:
    # Adaptive contrast & sharpening tuned for ALL Philippine land title paper stocks:
    # pale green LRA eTitle paper with faint dot-matrix ink, tilted phone photos,
    # red-bordered vintage Judicial Forms, and B&W photocopies.
    try:
        cleaned = _suppress_red_stamps(image)
        gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        is_blurry = blur_score < 140.0
        p5, p95 = np.percentile(gray, [5, 95])
        _k_prof = _load_scanner_knowledge().get("paper_profiles", {}).get("pale_green_etitle", {})
        _lc_cut = float(_k_prof.get("low_contrast_threshold", 95.0))
        is_low_contrast = (float(p95) - float(p5)) < _lc_cut

        lab = cv2.cvtColor(cleaned, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        h, w = l_ch.shape[:2]
        if h >= 64 and w >= 64:
            sw, sh = max(16, w // 4), max(16, h // 4)
            small_l = cv2.resize(l_ch, (sw, sh), interpolation=cv2.INTER_AREA)
            k = max(7, min(19, round(max(sh, sw) * 0.035)))
            if k % 2 == 0:
                k += 1
            bg_small = cv2.morphologyEx(
                small_l,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
            )
            bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
            flat_l = cv2.divide(l_ch, np.maximum(bg, 1), scale=255)
            blend = 0.85 if is_low_contrast else 0.72
            l_ch = cv2.addWeighted(flat_l, blend, l_ch, 1.0 - blend, 0)

        if is_low_contrast:
            lo, hi = np.percentile(l_ch, [2, 96])
            if hi - lo > 12:
                l_ch = np.clip((l_ch.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)

        if is_blurry or strong or is_low_contrast:
            l_ch = cv2.bilateralFilter(l_ch, 5, 22, 22)
            clip = 2.2 if (is_low_contrast or strong) else 1.7
            l_ch = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l_ch)
            blur1 = cv2.GaussianBlur(l_ch, (0, 0), 1.15)
            amount = 1.65 if (is_blurry and strong) else (1.55 if (is_blurry or is_low_contrast) else 1.35)
            l_ch = cv2.addWeighted(l_ch, amount, blur1, -(amount - 1.0), 0)
        else:
            l_ch = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    except Exception:
        return image

def parse_crop_box(crop_str: str | None) -> tuple[float, float, float, float] | None:
    if crop_str is None or not crop_str.strip():
        return None
    parts = [part.strip() for part in crop_str.split(",")]
    if len(parts) != 4:
        raise ValueError("Crop box must be 'x,y,w,h' as normalized ratios between 0 and 1.")
    try:
        x, y, width, height = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("Crop box must contain four numeric ratios.") from exc
    if not (
        0.0 <= x < 1.0
        and 0.0 <= y < 1.0
        and 0.0 < width <= 1.0
        and 0.0 < height <= 1.0
    ):
        raise ValueError("Crop box ratios must stay within [0, 1] with positive width and height.")
    if x + width > 1.0001 or y + height > 1.0001:
        raise ValueError("Crop box x+w and y+h must not exceed 1.0.")
    return (x, y, min(width, 1.0 - x), min(height, 1.0 - y))


def _crop_image(
    image: np.ndarray,
    crop_box: tuple[float, float, float, float] | None,
) -> np.ndarray:
    if crop_box is None:
        return image
    x_ratio, y_ratio, width_ratio, height_ratio = crop_box
    if not (
        0.0 <= x_ratio < 1.0
        and 0.0 <= y_ratio < 1.0
        and 0.0 < width_ratio <= 1.0
        and 0.0 < height_ratio <= 1.0
        and x_ratio + width_ratio <= 1.0001
        and y_ratio + height_ratio <= 1.0001
    ):
        raise ValueError("Crop box ratios must stay within the image with positive width and height.")

    image_height, image_width = image.shape[:2]
    x1 = max(0, min(image_width - 1, round(x_ratio * image_width)))
    y1 = max(0, min(image_height - 1, round(y_ratio * image_height)))
    x2 = max(x1 + 1, min(image_width, round((x_ratio + width_ratio) * image_width)))
    y2 = max(y1 + 1, min(image_height, round((y_ratio + height_ratio) * image_height)))
    return image[y1:y2, x1:x2]


def _dedupe_line_details(
    lines: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Return one box per OCR row, keeping the most confident reading.

    Every preprocessing variant reports the same rows, so the browser would
    otherwise receive three or four copies of each line with slightly different
    boxes. Near-identical boxes are collapsed (2% tolerance) and the survivors
    are ordered top-to-bottom, left-to-right for display.
    """
    best: dict[tuple[object, ...], dict[str, object]] = {}
    for line in lines:
        text = re.sub(r"\s+", " ", str(line.get("text") or "")).strip()
        box = line.get("box")
        if not text or not isinstance(box, list) or len(box) != 4:
            continue
        values = [float(value) for value in box]
        confidence = float(line.get("confidence") or 0.0)
        key = (text.lower(),) + tuple(round(value * 50) for value in values)
        current = best.get(key)
        if current is None or confidence > float(current["confidence"]):
            best[key] = {
                "text": text,
                "confidence": round(confidence, 4),
                "box": [round(value, 4) for value in values],
            }
    return sorted(
        best.values(),
        key=lambda item: (float(item["box"][1]), float(item["box"][0])),
    )


_FAST_ACCEPT_MIN_CONFIDENCE = 0.55


def _known_word_ratio(text: str) -> float:
    words = [match.group().upper() for match in re.finditer(r"[A-Za-z]{4,}", text)]
    if not words:
        return 0.0
    known = sum(1 for word in words if word in _OCR_VALID_WORDS or word.lower() in _SPELLCHECKER)
    return known / len(words)


def _is_fast_ready(text: str, confidence: float, variant_index: int) -> bool:
    if confidence < _FAST_ACCEPT_MIN_CONFIDENCE:
        return False
    legs = list(_THENCE_LEG_RE.finditer(text))
    if len(legs) >= 3:
        closing = (legs[-1].group("target") or "").lower()
        if "beginning" in closing or re.search(r"\bpoint\s+1\b", closing):
            return _known_word_ratio(text) >= 0.55
        return variant_index >= 1 and len(legs) >= 4 and _known_word_ratio(text) >= 0.7
    tabular_legs = re.findall(
        r"^\s*\d{1,3}\s*[-–—]\s*\d{1,3}\s+[NS]\.?\s*\d{1,2}",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if len(tabular_legs) >= 3:
        return True
    if confidence >= 0.72 and re.search(
        r"\b(?:TRANSFER\s+CERTIFICATE\s+OF\s+TITLE|ORIGINAL\s+CERTIFICATE\s+OF\s+TITLE|CONDOMINIUM\s+CERTIFICATE\s+OF\s+TITLE|CERTIFICATE\s+OF\s+LAND\s+OWNERSHIP\s+AWARD|FREE\s+PATENT|HOMESTEAD\s+PATENT|EMANCIPATION\s+PATENT|MEMORANDUM\s+OF\s+ENCUMBRANCES)\b",
        text,
        re.IGNORECASE,
    ) and not re.search(r"\b(?:BEARINGS?\s+DISTANCES?|THENCE)\b", text, re.IGNORECASE):
        return True
    return False

def _reread_low_conf_boundary_cell(
    cell_crop: np.ndarray,
    draft_text: str = "",
    model: str = "",
) -> str:
    # Targeted 2.5x zoom Vision AI re-read for a single low-confidence BOUNDARIES cell.
    # Always returns "" on failure or invalid output so RapidOCR text is preserved safely.
    if cell_crop is None or getattr(cell_crop, "size", 0) == 0:
        return ""
    try:
        target_model, _ = _resolve_vision_models(model)
    except Exception:
        target_model = VISION_MODEL
    if not target_model:
        return ""

    try:
        enhanced = _enhance_blurry_document(cell_crop, strong=True)
        ok, enc = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return ""
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    except Exception:
        return ""

    prompt = (
        "Read ONLY the exact printed text inside this cropped cell from a Philippine land title "
        "BOUNDARIES / ADJOINING LOT(S) table (for example a lot number, survey plan code, road, "
        "creek, river, or owner name).\n"
        "Rejoin any survey plan code split across two lines inside this crop. "
        "Output ONLY the transcribed cell text on ONE single line -- no labels, no quotes, "
        "no Markdown, and no commentary."
    )
    options: dict[str, object] = {
        "temperature": 0.0,
        "repeat_penalty": 1.05,
        "repeat_last_n": 32,
        "num_ctx": 2048,
        "num_predict": 120,
    }
    if os.environ.get("OLLAMA_VISION_CPU", "").strip() == "1":
        options["num_gpu"] = 0

    try:
        res = _call_ollama_vision(b64, prompt, options, model=target_model)
    except Exception as exc:
        if _OCR_DEBUG:
            logging.getLogger(__name__).debug("2.5x zoom cell re-read skipped: %s", exc)
        return ""

    content, thinking = _extract_ollama_message_text(res)
    if not content and thinking and not _looks_like_thinking_monologue(thinking):
        content = thinking
    cleaned = _strip_markdown_formatting(content).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'`,;.|")
    if not cleaned or len(cleaned) > 220:
        return ""
    if _looks_like_thinking_monologue(cleaned) or _is_bare_compass_direction(cleaned):
        return ""
    return cleaned


def _infer_expected_leg_count(text: str) -> int:
    # Infer total parcel corners N from the traverse so missing closing legs (N-1) are always caught.
    if not text:
        return 0
    m = re.search(r"\bBEARINGS?\b[\s\S]*", text, re.IGNORECASE)
    scope = m.group(0) if m else text
    max_pt = 0
    for a_s, b_s in re.findall(r"(?m)^\s*(?:LINE\s*)?(\d{1,2})\s*[-\u2013\u2014]\s*(\d{1,2})\b", scope):
        a, b = int(a_s), int(b_s)
        if a > 0 and b > 0 and a != b:
            max_pt = max(max_pt, a, b)
    if max_pt >= 3:
        return max_pt
    pts = [int(p) for p in re.findall(r"\bto\s+(?:the\s+)?(?:point|corner)\s+(\d{1,2})\b", text, re.IGNORECASE)]
    return max(pts) if pts else 0


def _reread_boundaries_band(
    band_crop: np.ndarray,
    mode: str = "tabular",
    model: str = "",
    missing_leg_labels: list[str] | None = None,
    total_legs: int = 0,
) -> str:
    # Dedicated 2x zoom Vision AI pass reading ONLY the BOUNDARIES table or prose block,
    # enforcing closed-loop coverage from 1-2 all the way back to N-1.
    if band_crop is None or getattr(band_crop, "size", 0) == 0:
        return ""
    try:
        target_model, _ = _resolve_vision_models(model)
    except Exception:
        target_model = VISION_MODEL
    if not target_model:
        return ""

    try:
        ok, enc = cv2.imencode(".jpg", band_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return ""
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    except Exception:
        return ""

    loop_hint = ""
    if total_legs >= 3:
        loop_hint += (
            f"\nCLOSED-LOOP CHECK: This parcel has {total_legs} corners. "
            f"The boundary lines MUST cover every leg from 1-2 up to {total_legs}-1 (looping back to point 1)."
        )
    if missing_leg_labels:
        loop_hint += (
            f"\nMISSING LEGS TO RECOVER: {', '.join(missing_leg_labels)}. "
            "Look carefully for those exact line numbers and NEVER skip short 1-word entries like ROAD, ALLEY, STREET, or CREEK."
        )

    if mode == "prose":
        prompt = (
            "Transcribe ONLY the complete 'Bounded on the ...' paragraph shown in this cropped image "
            "from a Philippine land title.\n"
            "Include EVERY single direction, line range, adjoining lot, road, alley, creek, or river "
            "verbatim -- never omit short entries like ROAD, ALLEY, or CREEK."
            + loop_hint
            + "\nOutput plain text only with no Markdown, no bullets, and no commentary."
        )
    else:
        prompt = (
            "Transcribe ONLY the BOUNDARIES table shown in this cropped image from a Philippine land title.\n"
            "Format strictly as plain text:\n"
            "BOUNDARIES:\n"
            "LINE DIRECTION ADJOINING LOT(S)\n"
            "<line> <direction> <full adjoining feature>\n"
            "CRITICAL RULES:\n"
            "1. Output EVERY single row -- NEVER skip short 1-word rows such as ROAD, ALLEY, STREET, CREEK, or RIVER.\n"
            "2. Put each row on ONE line and rejoin any survey plan number wrapped across two lines.\n"
            "3. Never merge two separate rows together.\n"
            "4. Output plain text only with no Markdown tables, no quotes, and no commentary."
            + loop_hint
        )

    options: dict[str, object] = {
        "temperature": 0.0,
        "repeat_penalty": 1.05,
        "repeat_last_n": 32,
        "num_ctx": 2048,
        "num_predict": 420,
    }
    if os.environ.get("OLLAMA_VISION_CPU", "").strip() == "1":
        options["num_gpu"] = 0

    try:
        res = _call_ollama_vision(b64, prompt, options, model=target_model)
    except Exception as exc:
        if _OCR_DEBUG:
            logging.getLogger(__name__).debug("2x boundaries band re-read skipped: %s", exc)
        return ""

    content, thinking = _extract_ollama_message_text(res)
    if not content and thinking and not _looks_like_thinking_monologue(thinking):
        content = thinking
    cleaned = _strip_markdown_formatting(content).strip()
    if not cleaned or _looks_like_thinking_monologue(cleaned):
        return ""
    return cleaned


def _reread_title_zone(
    zone_crop: np.ndarray,
    zone_kind: str,
    model: str = "",
) -> str:
    # Read a single focused zone crop (metadata, boundaries, or traverse) at high resolution
    # so the local Vision model focuses on one section at a time without dropping short rows.
    if zone_crop is None or getattr(zone_crop, "size", 0) == 0:
        return ""
    try:
        target_model, _ = _resolve_vision_models(model)
    except Exception:
        target_model = VISION_MODEL
    if not target_model:
        return ""

    try:
        ok, enc = cv2.imencode(".jpg", zone_crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return ""
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    except Exception:
        return ""

    if zone_kind == "metadata":
        prompt = (
            "Transcribe ONLY the title, lot, survey plan, location, owner, and technical description header "
            "printed in this cropped image from a Philippine land title.\n"
            "After any LOT name, omit boilerplate like OF SUBDIVISION PLAN and write the PSD/PCS/CAD plan code directly. Rejoin any survey plan number split across a hyphen or line break. "
            "Output plain text only with no Markdown and no commentary."
        )
        max_tok = 220
    elif zone_kind == "boundaries":
        prompt = (
            "Transcribe ONLY the BOUNDARIES / adjoining lots block shown in this cropped image from a Philippine land title.\n"
            "If tabular, format each row on ONE line as:\n"
            "<line> <direction> <full adjoining feature>\n"
            "CRITICAL: Output EVERY row -- NEVER skip short 1-word entries like ROAD, ALLEY, STREET, CREEK, or RIVER, "
            "and NEVER drop the closing leg back to point 1. Rejoin any survey plan code split across lines.\n"
            "Output plain text only with no Markdown tables and no commentary."
        )
        max_tok = 340
    else:
        prompt = (
            "Transcribe ONLY the TIE POINT, traverse bearings/distances, AREA, and survey notes shown in this "
            "cropped image from a Philippine land title.\n"
            "Output EVERY single row in exact order from TO CORNER 1 through the final leg back to point 1, "
            "preserving exact N/S/E/W quadrants, degrees, minutes, seconds, and meter distances.\n"
            "Output plain text only with no Markdown tables and no commentary."
        )
        max_tok = 460

    options: dict[str, object] = {
        "temperature": 0.0,
        "repeat_penalty": 1.05,
        "repeat_last_n": 32,
        "num_ctx": 2048,
        "num_predict": max_tok,
    }
    if os.environ.get("OLLAMA_VISION_CPU", "").strip() == "1":
        options["num_gpu"] = 0

    try:
        res = _call_ollama_vision(b64, prompt, options, model=target_model)
    except Exception as exc:
        if _OCR_DEBUG:
            logging.getLogger(__name__).debug("Zone crop Vision pass (%s) skipped: %s", zone_kind, exc)
        return ""

    content, thinking = _extract_ollama_message_text(res)
    if not content and thinking and not _looks_like_thinking_monologue(thinking):
        content = thinking
    cleaned = _strip_markdown_formatting(content).strip()
    if not cleaned or _looks_like_thinking_monologue(cleaned):
        return ""
    return cleaned


def scan_image_array_with_details(
    image: np.ndarray,
    crop_box: tuple[float, float, float, float] | None = None,
    run_llm_reread: bool = True,
) -> tuple[str, list[dict[str, object]]]:
    if image is None or image.size == 0:
        raise ValueError("Could not decode image array.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Unsupported image format.")

    image = _crop_image(image, crop_box)
    h_in, w_in = image.shape[:2]
    if max(h_in, w_in) > 2200:
        sc_in = 2200.0 / max(h_in, w_in)
        image = cv2.resize(image, (round(w_in * sc_in), round(h_in * sc_in)), interpolation=cv2.INTER_AREA)
    image = _suppress_red_stamps(image)
    candidates: list[
        tuple[str, float, int, list[tuple[str, float]], list[dict[str, object]]]
    ] = []
    spatial_bnd: dict[str, object] | None = None
    spatial_src: tuple[list, np.ndarray] | None = None
    for variant_index, variant in enumerate(_prepare_ocr_variants(image), start=1):
        detections, _ = get_ocr()(variant)
        if slice_boundaries_table is not None and detections:
            try:
                _sb = slice_boundaries_table(detections, image=variant)
                if _sb.get("found") and len(_sb.get("rows") or []) >= 2:
                    _prev_n = len((spatial_bnd or {}).get("rows") or [])
                    if spatial_bnd is None or len(_sb.get("rows") or []) > _prev_n:
                        spatial_bnd = _sb
                        spatial_src = (detections, variant)
            except Exception:
                pass
        if _OCR_DEBUG:
            logging.getLogger(__name__).debug(
                "OCR variant %d raw detections: %s",
                variant_index,
                [
                    {
                        "text": text,
                        "score": float(score),
                        "box": [
                            (float(point[0]), float(point[1]))
                            for point in box
                        ],
                    }
                    for box, text, score in (detections or [])
                ],
            )
        rows = _detections_to_rows(detections or [])
        text = "\n".join(row[0] for row in rows)
        confidence = sum(row[1] for row in rows) / len(rows) if rows else 0.0
        if text.strip():
            corrected_rows = [
                (correct_title_ocr_text(row_text), row_confidence)
                for row_text, row_confidence, *_ in rows
            ]
            corrected = "\n".join(row_text for row_text, _ in corrected_rows)
            word_count = len(re.findall(r"[A-Za-z]+", corrected))
            variant_height, variant_width = variant.shape[:2]
            line_details = [
                {
                    "text": corrected_row,
                    "confidence": row_confidence,
                    "box": [
                        x1 / variant_width,
                        y1 / variant_height,
                        x2 / variant_width,
                        y2 / variant_height,
                    ],
                }
                for corrected_row, row_confidence, x1, y1, x2, y2 in rows
            ]
            if _OCR_DEBUG:
                logging.getLogger(__name__).debug(
                    "OCR variant %d grouped text (%d legs): %s",
                    variant_index,
                    sum(1 for _ in _THENCE_LEG_RE.finditer(corrected)),
                    corrected,
                )
            candidates.append(
                (corrected, confidence, word_count, corrected_rows, line_details)
            )
            if _is_fast_ready(corrected, confidence, variant_index):
                break

    if not candidates:
        return "", []
    max_word_count = max(candidate[2] for candidate in candidates)
    scored_candidates = [
        (
            _ocr_candidate_score(candidate[0], candidate[1], max_word_count),
            candidate,
        )
        for candidate in candidates
    ]
    _, best_candidate = max(scored_candidates, key=lambda item: item[0])
    best_text = _merge_best_thence_lines(
        best_candidate[0],
        [(candidate[3], score) for score, candidate in scored_candidates],
    )
    line_details = [
        line
        for candidate in candidates
        for line in candidate[4]
    ]
    _needs_tiler = (
        bool(re.search(r"\b(?:BOUNDARIES|BOUNDED\s+ON|TIE\s+POINT|BEARINGS?|THENCE)\b", best_text, re.IGNORECASE))
        or (candidates and max(c[1] for c in candidates) < 0.84)
        or (spatial_bnd is None and len(best_text) < 250)
    )
    if tile_scan_image is not None and _needs_tiler:
        try:
            _tile_img = _enhance_blurry_document(image, strong=True)
            _t_dets, _t_text = tile_scan_image(_tile_img, get_ocr())
            if _t_dets and slice_boundaries_table is not None:
                _t_sb = slice_boundaries_table(_t_dets, image=_tile_img)
                if _t_sb.get("found") and len(_t_sb.get("rows") or []) >= len((spatial_bnd or {}).get("rows") or []):
                    spatial_bnd = _t_sb
                    spatial_src = (_t_dets, _tile_img)
            if _t_text and len(_t_text) > len(best_text) * 0.85:
                best_text = _t_text
        except Exception:
            pass
    final_ocr_text = _dedupe_ocr_lines(best_text)
    if spatial_bnd is not None and splice_spatial_boundaries_into_text is not None:
        if run_llm_reread and spatial_src is not None and spatial_bnd.get("low_conf_cells") and slice_boundaries_table is not None:
            _zoom_budget = [6]
            _zoom_offline = [False]
            def _zoom_cell_cb(crop_img: np.ndarray, draft: str) -> str:
                if _zoom_offline[0] or _zoom_budget[0] <= 0:
                    return ""
                _zoom_budget[0] -= 1
                out = _reread_low_conf_boundary_cell(crop_img, draft)
                if not out:
                    if not _list_installed_ollama_models():
                        _zoom_offline[0] = True
                return out
            try:
                _refined = slice_boundaries_table(
                    spatial_src[0],
                    image=spatial_src[1],
                    low_conf_threshold=0.78,
                    cell_reread_fn=_zoom_cell_cb,
                )
                if _refined.get("found"):
                    spatial_bnd = _refined
            except Exception:
                pass
        final_ocr_text = splice_spatial_boundaries_into_text(final_ocr_text, spatial_bnd)
        # Missing-leg audit: if any leg 1..N is still missing a boundary label, run a dedicated 2x zoom band pass
        if (
            find_missing_boundary_legs is not None
            and crop_boundaries_band is not None
            and spatial_src is not None
        ):
            _exp_legs = _infer_expected_leg_count(final_ocr_text)
            _missing_legs = find_missing_boundary_legs(spatial_bnd.get("rows") or [], expected_legs=_exp_legs)
            if run_llm_reread and _missing_legs and _list_installed_ollama_models():
                try:
                    _band_crop, _band_mode = crop_boundaries_band(spatial_src[1], spatial_src[0])
                    if _band_crop is not None:
                        _n_loop = _exp_legs if _exp_legs >= 3 else max(_missing_legs)
                        _miss_labels = [f"{i}-{(i % _n_loop) + 1}" for i in _missing_legs]
                        _band_txt = _reread_boundaries_band(
                            _band_crop,
                            mode=_band_mode or "tabular",
                            missing_leg_labels=_miss_labels,
                            total_legs=_n_loop,
                        )
                        if _band_txt and "BOUNDARIES" in _band_txt.upper():
                            final_ocr_text = splice_spatial_boundaries_into_text(
                                final_ocr_text, {"found": True, "formatted_block": _band_txt}
                            )
                except Exception:
                    pass
    if run_llm_reread and extract_title_zones is not None and spatial_src is not None and _list_installed_ollama_models():
        try:
            _cur_rows = (spatial_bnd or {}).get("rows") or []
            _exp_z = _infer_expected_leg_count(final_ocr_text) if '_infer_expected_leg_count' in globals() else 0
            _miss_z = find_missing_boundary_legs(_cur_rows, expected_legs=_exp_z) if find_missing_boundary_legs is not None else []
            _has_trav = bool(re.search(r"\bthence\b|\bTO\s+CORNER\s+1\b", final_ocr_text, re.IGNORECASE))
            if _miss_z or not _has_trav:
                for _z_kind, _z_crop in extract_title_zones(spatial_src[1], spatial_src[0]):
                    if _z_kind == "boundaries" and not _miss_z and _cur_rows:
                        continue
                    if _z_kind == "traverse" and _has_trav:
                        continue
                    if _z_kind == "metadata" and ("LOT " in final_ocr_text.upper() or "TCT" in final_ocr_text.upper()):
                        continue
                    _z_txt = _reread_title_zone(_z_crop, _z_kind)
                    if not _z_txt:
                        continue
                    if _z_kind == "boundaries" and splice_spatial_boundaries_into_text is not None:
                        final_ocr_text = splice_spatial_boundaries_into_text(
                            final_ocr_text, {"found": True, "formatted_block": _z_txt}
                        )
                    else:
                        final_ocr_text = _dedupe_ocr_lines(final_ocr_text + "\n" + _z_txt)
        except Exception:
            pass
    return final_ocr_text, _dedupe_line_details(line_details)


def scan_image_array(
    image: np.ndarray,
    crop_box: tuple[float, float, float, float] | None = None,
) -> str:
    return scan_image_array_with_details(image, crop_box=crop_box)[0]


def scan_image(
    image_path: str | Path,
    crop_box: tuple[float, float, float, float] | None = None,
) -> str:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Could not find image: {path}")
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return scan_image_array(image, crop_box=crop_box)


class ScanHandler(BaseHTTPRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(180)

    def _allowed_origin(self) -> str | None:
        origin = self.headers.get("Origin")
        if origin is None or origin == "null":
            return origin
        parsed = urlsplit(origin)
        if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
            return origin
        return None

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        origin = self._allowed_origin()
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _send_dxf(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/dxf")
        self.send_header("Content-Disposition", 'attachment; filename="lmb_c1a.dxf"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        origin = self._allowed_origin()
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _reject_unread_body(self, status: int, message: str) -> None:
        self.close_connection = True
        self._send_json(status, {"error": message})

    def do_OPTIONS(self) -> None:
        if self.path not in {"/scan", "/correct", "/deep-read", "/ai-proofread", "/export-ge-dxf", "/ge-sheet-geometry"}:
            self._send_json(404, {"error": "Not found"})
            return
        origin = self._allowed_origin()
        if self.headers.get("Origin") is not None and origin is None:
            self._send_json(403, {"error": "Origin not allowed."})
            return

        self.send_response(204)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, X-Crop-Box, X-Ollama-Model, X-Force-Vision",
        )
        self.send_header("Access-Control-Max-Age", "600")
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self) -> None:
        path_only = urlsplit(self.path).path
        if self.headers.get("Origin") is not None and self._allowed_origin() is None:
            self._send_json(403, {"error": "Origin not allowed."})
        elif path_only in {"", "/", "/index.html"}:
            html_path = _resource_path("index.html")
            if not html_path.is_file():
                self._send_json(404, {"error": "index.html not found"})
                return
            body = html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path_only == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        elif path_only == "/health":
            self._send_json(200, {"ok": True})
        elif path_only == "/ollama/models":
            self._send_json(200, _ollama_model_catalog())
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path not in {"/scan", "/correct", "/deep-read", "/ai-proofread", "/export-ge-dxf", "/ge-sheet-geometry"}:
            self._reject_unread_body(
                404, "Use POST /scan, /correct, /deep-read, /export-ge-dxf, or /ge-sheet-geometry."
            )
            return
        if self.headers.get("Origin") is not None and self._allowed_origin() is None:
            self._reject_unread_body(403, "Origin not allowed.")
            return

        if self.path == "/correct":
            self._handle_correction_request()
            return
        if self.path == "/ai-proofread":
            self._handle_ai_proofread_request()
            return
        if self.path == "/deep-read":
            self._handle_deep_read_request()
            return
        if self.path == "/export-ge-dxf":
            self._handle_ge_dxf_export()
            return
        if self.path == "/ge-sheet-geometry":
            self._handle_ge_sheet_geometry()
            return

        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type not in ALLOWED_IMAGE_TYPES:
            self._reject_unread_body(415, "Send a JPEG, PNG, or WebP image.")
            return

        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reject_unread_body(411, "A valid Content-Length header is required.")
            return
        if length <= 0:
            self._reject_unread_body(400, "Empty request body.")
            return
        if length > MAX_IMAGE_BYTES:
            self._reject_unread_body(413, "Image is too large; maximum size is 20 MiB.")
            return

        body = self.rfile.read(length)
        if len(body) != length:
            self._send_json(400, {"error": "Incomplete request body."})
            return

        image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self._send_json(400, {"error": "Unsupported or corrupted image bytes."})
            return

        try:
            crop_box = parse_crop_box(self.headers.get("X-Crop-Box"))
            raw_text, lines = scan_image_array_with_details(image, crop_box=crop_box)
            text, issues = summarize_title_with_issues(raw_text)
        except (ValueError, cv2.error) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except (RuntimeError, OSError) as exc:
            self.log_error("RapidOCR failed: %s", exc)
            self._send_json(500, {"error": "RapidOCR failed: " + str(exc)})
            return

        self._send_json(
            200,
            {
                "text": text,
                "raw_text": raw_text,
                "lines": lines,
                "warnings": issues,
                "encumbrances": extract_encumbrances(raw_text),
                "owner": _extract_registered_owner(raw_text),
            },
        )

    def _handle_ge_dxf_export(self) -> None:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._reject_unread_body(415, "Send application/json with drawing and metadata.")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reject_unread_body(411, "A valid Content-Length header is required.")
            return
        if length <= 0:
            self._reject_unread_body(400, "Empty request body.")
            return
        if length > MAX_TEXT_BYTES:
            self._reject_unread_body(413, "DXF export request exceeds the 2 MiB limit.")
            return
        body = self.rfile.read(length)
        if len(body) != length:
            self._send_json(400, {"error": "Incomplete request body."})
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "Request body must be a JSON object."})
            return
        try:
            dxf = export_ge_dxf(payload)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except (OSError, ezdxf.DXFError, RuntimeError) as exc:
            self.log_error("GE DXF export failed: %s", exc)
            self._send_json(500, {"error": "GE DXF export failed: " + str(exc)})
            return
        self._send_dxf(dxf)

    def _handle_ge_sheet_geometry(self) -> None:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._reject_unread_body(415, "Send application/json with drawing and metadata.")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reject_unread_body(411, "A valid Content-Length header is required.")
            return
        if length <= 0:
            self._reject_unread_body(400, "Empty request body.")
            return
        if length > MAX_TEXT_BYTES:
            self._reject_unread_body(413, "Request exceeds the 2 MiB limit.")
            return
        body = self.rfile.read(length)
        if len(body) != length:
            self._send_json(400, {"error": "Incomplete request body."})
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "Request body must be a JSON object."})
            return
        try:
            geometry = extract_ge_sheet_geometry(payload)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except (OSError, ezdxf.DXFError, RuntimeError) as exc:
            self.log_error("GE sheet geometry extraction failed: %s", exc)
            self._send_json(500, {"error": "GE sheet geometry failed: " + str(exc)})
            return
        self._send_json(200, geometry)

    def _handle_deep_read_request(self) -> None:
        model = self.headers.get("X-Ollama-Model", VISION_MODEL).strip() or VISION_MODEL
        if not re.fullmatch(r"[A-Za-z0-9._:/-]{1,128}", model):
            self._reject_unread_body(400, "X-Ollama-Model contains an invalid model name.")
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type not in ALLOWED_IMAGE_TYPES:
            self._reject_unread_body(415, "Send a JPEG, PNG, or WebP image.")
            return

        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reject_unread_body(411, "A valid Content-Length header is required.")
            return
        if length <= 0:
            self._reject_unread_body(400, "Empty request body.")
            return
        if length > MAX_IMAGE_BYTES:
            self._reject_unread_body(413, "Image is too large; maximum size is 20 MiB.")
            return

        image_bytes = self.rfile.read(length)
        if len(image_bytes) != length:
            self._send_json(400, {"error": "Incomplete request body."})
            return
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self._send_json(400, {"error": "Unsupported or corrupted image bytes."})
            return

        try:
            force_vision = True
            text, raw_text, ocr_lines, issues, verification, encumbrances, owner = _fast_scan_and_verify(
                image, model, force_vision=force_vision
            )
        except (RuntimeError, OSError) as exc:
            self.log_error("Deep Read failed: %s", exc)
            self._send_json(502, {"error": str(exc)})
            return
        if not text and not raw_text.strip():
            self._send_json(
                422,
                {"error": "Scanner returned no plotting text. Try a clearer crop."},
            )
            return
        self._send_json(
            200,
            {
                "text": text or raw_text.strip(),
                "raw_text": raw_text,
                "lines": ocr_lines,
                "warnings": issues,
                "encumbrances": encumbrances,
                "owner": owner,
                "verification": verification,
            },
        )

    def _handle_ai_proofread_request(self) -> None:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._reject_unread_body(415, "Send application/json with a text field.")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reject_unread_body(411, "A valid Content-Length header is required.")
            return
        if length <= 0 or length > MAX_TEXT_BYTES:
            self._reject_unread_body(400, "Invalid text payload size.")
            return
        body = self.rfile.read(length)
        if len(body) != length:
            self._send_json(400, {"error": "Incomplete request body."})
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            self._send_json(400, {"error": "Request JSON must contain a string text field."})
            return

        raw_in = payload["text"]
        req_model = str(payload.get("model") or self.headers.get("X-Ollama-Model") or "").strip()
        try:
            in_legs, in_area = _extract_legs_from_any_text(raw_in)
            in_q = _evaluate_traverse_quality(in_legs, in_area)
            locked_legs = in_legs if in_q.get("verified") else None

            polished = _ai_proofread_title_text(raw_in, locked_legs, model=req_model)
            out_legs, out_area = _extract_legs_from_any_text(polished)
            area_val = out_area or in_area
            if out_legs:
                out_legs = _repair_single_leg_universal(out_legs, area_val)
                out_legs = _repair_two_leg_ocr_digits(out_legs, area_val)
            out_q = _evaluate_traverse_quality(out_legs, area_val)

            if in_legs and float(in_q["score"]) > float(out_q["score"]) + 2.0:
                best_legs = in_legs
                best_q = in_q
            else:
                best_legs = out_legs
                best_q = out_q

            final_text = _format_canonical_title_text(
                polished,
                best_legs if len(best_legs) >= 3 else None,
            ) or polished
            issues = _traverse_integrity_issues(best_legs)
            self._send_json(
                200,
                {
                    "text": final_text,
                    "warnings": issues,
                    "encumbrances": extract_encumbrances(final_text),
                    "owner": _extract_registered_owner(final_text),
                    "verification": {**best_q, "engine": "ai-proofread", "issues": issues},
                },
            )
        except Exception as exc:
            self.log_error("AI proofread failed: %s", exc)
            self._send_json(502, {"error": str(exc)})

    def _handle_correction_request(self) -> None:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._reject_unread_body(415, "Send application/json with a text field.")
            return

        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._reject_unread_body(411, "A valid Content-Length header is required.")
            return
        if length <= 0:
            self._reject_unread_body(400, "Empty request body.")
            return
        if length > MAX_TEXT_BYTES:
            self._reject_unread_body(413, "Text is too large; maximum size is 2 MiB.")
            return

        body = self.rfile.read(length)
        if len(body) != length:
            self._send_json(400, {"error": "Incomplete request body."})
            return
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            self._send_json(400, {"error": "Request JSON must contain a string text field."})
            return

        raw_payload_text = _reconcile_multipage_tct_number(payload["text"])
        _, warnings = summarize_title_with_issues(raw_payload_text)
        corr_legs, corr_area = _extract_legs_from_any_text(raw_payload_text)
        if corr_legs:
            corr_legs = _repair_single_leg_universal(corr_legs, corr_area)
            corr_legs = _repair_two_leg_ocr_digits(corr_legs, corr_area)
        canonical = _format_canonical_title_text(raw_payload_text, corr_legs if len(corr_legs) >= 3 else None)
        self._send_json(
            200,
            {
                "text": canonical or raw_payload_text.strip(),
                "warnings": warnings,
                "encumbrances": extract_encumbrances(raw_payload_text),
                "owner": _extract_registered_owner(raw_payload_text),
            },
        )


def serve(port: int = DEFAULT_PORT) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    server = ThreadingHTTPServer(("127.0.0.1", port), ScanHandler)
    print(
        f"Title scanner service listening at http://127.0.0.1:{port} "
        "(endpoints: /scan, /correct, /deep-read, /ollama/models, "
        "/export-ge-dxf, /ge-sheet-geometry; Ctrl+C to stop)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan an image or run the local title scanning service."
    )
    parser.add_argument(
        "--serve",
        nargs="?",
        const=DEFAULT_PORT,
        type=int,
        metavar="PORT",
        help="run the local scan service (default port: 8765)",
    )
    parser.add_argument(
        "--crop",
        metavar="X,Y,W,H",
        help="crop an image using normalized x,y,width,height ratios between 0 and 1",
    )
    parser.add_argument("image_path", nargs="?", type=Path, help="image to scan from the command line")
    args = parser.parse_args()

    if args.serve is not None and args.image_path is not None:
        parser.error("Choose either --serve or an image path.")
    if args.crop is not None and (args.serve is not None or args.image_path is None):
        parser.error("--crop requires an image path and cannot be used with --serve.")
    try:
        crop_box = parse_crop_box(args.crop)
    except ValueError as exc:
        parser.error(str(exc))
    if args.serve is not None or args.image_path is None:
        serve(args.serve if args.serve is not None else DEFAULT_PORT)
        return 0

    extracted = scan_image(args.image_path, crop_box=crop_box)
    print("\n--- EXTRACTED TEXT ---\n")
    print(extracted)
    try:
        pyperclip.copy(extracted)
    except pyperclip.PyperclipException as exc:
        print(f"\n[Could not auto-copy: {exc}; select and copy the text above]")
    else:
        print("\n[Copied to clipboard]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
