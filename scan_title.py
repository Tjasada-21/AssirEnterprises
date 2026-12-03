from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import math
import os
import re
import uuid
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

DEFAULT_PORT = 8765
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_TEXT_BYTES = 2 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
VISION_MODEL = "qwen2.5vl:3b"
MAX_VISION_IMAGE_EDGE = 1600
_OCR_ENGINE: RapidOCR | None = None
_OCR_DEBUG = os.environ.get("TITLE_OCR_DEBUG", "").lower() in {"1", "true", "yes"}
if _OCR_DEBUG:
    logging.basicConfig(level=logging.DEBUG)
_TITLE_WORDS = frozenset(
    """
    ADJOINING ADJACENT ADJUDICATION AFFIDAVIT ALONG ANNOTATED ANNOTATION
    APPURTENANT APPROVED AREA ASSIGNMENT AUTHORITY BARANGAY BEGINNING BLOCK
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
    r"(?:(?P<minutes>[0-9IlOoQqZzSsGgBb]{1,2})\s*(?:['`´‘’′]|min(?:utes?)?\.?)?\s*)?"
    r"(?:(?P<seconds>[0-9IlOoQqZzSsGgBb]{1,2}(?:\.[0-9]+)?)\s*(?:[\"″”]|sec(?:onds?)?\.?)?\s*)?"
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
        re.compile(r"\b(?:thenoe|thoace|thcnce|thence|therence|theence|tnence)\b", re.IGNORECASE),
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
        r"\b(?:BARANGAY|BRGY\.?|MUNICIPALITY|CITY|PROVINCE|POBLACION|SITIO|PUROK|VILLAGE)"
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
    raw_sec = match.group("seconds") or match.group("hsec") or match.group("ssec") or "00"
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
        r"(\b[NS]\.?\s*\d{1,2}\s*(?:°|º|deg(?:rees?)?\.?|d\.?)\s*\d{1,2}\s*'?(?:\s*\d{1,2}(?:\.\d+)?\s*\"?)?\s+)M\.?(\s+\d)",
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
        r"\b((?:PCS|PSD|CAD|PLS|PSU|FLS))\s*-\s*\r?\n\s*(?=\d)",
        r"\1-",
        text,
        flags=re.IGNORECASE,
    )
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
    """Keep one copy of a line the scanner (or two variants) reported twice."""
    seen: set[str] = set()
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        key = re.sub(r"[^a-z0-9]+", " ", stripped.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(stripped)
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
    r"\b(?:thence|thereafter|next|finally|lastly|then|following)\s+"
    r"(?P<ns>[NS])\.?\s*(?P<deg>\d{1,2})\s*(?:(?:deg(?:rees?)?\.?|d\.?|°|º)\s*)?"
    r"(?:(?P<minutes>\d{1,2}(?:\.\d+)?)\s*(?:['′]|min(?:utes?)?\.?)?\s*)?"
    r"(?:(?P<seconds>\d{1,2}(?:\.\d+)?)\s*(?:[\"″]|sec(?:onds?)?\.?)?\s*)?"
    r"(?P<ew>[EW])\.?\s*,?\s*"
    r"(?:(?:for\s+)?(?:a\s+)?distance\s+of\s+)?"
    r"(?P<distance>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?:meters?|metres?|mts?\.?|mtrs?\.?|m\.?)(?![A-Z])"
    r"(?:\s*,?\s*more\s+or\s+less\s*,?)?"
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
    r"(?P<start>\d{1,3})\s*(?:[-–—]|to|\|)\s*(?P<end>\d{1,3})\s*\|?\s*(?P<body>.*)$",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_TABULAR_HEADER_RE = re.compile(
    r"\b(?:LINES?|CORNERS?|COURSES?|FROM\s*\|?\s*TO)\s*\|?\s*BEARINGS?\s*\|?\s*DISTANCES?(?:\s*\([^)]*\))?",
    re.IGNORECASE,
)


def _join_plan_number_wraps(text: str) -> str:
    return re.sub(
        r"\b((?:PCS|PSD|BSD|CAD|PLS|PSU|FLS))\s*-\s*\r?\n\s*(?=\d)",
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
        r"[ \t]+(?=(?:LINE\s+)?\d{1,3}\s*[-–—]\s*\d{1,3}\s*\|?\s*(?:NORTH|SOUTH|EAST|WEST|NORTHEAST|NORTHWEST|SOUTHEAST|SOUTHWEST|NE|NW|SE|SW|DUE\s+[NSEW]|[NS]\.?\s*\d))",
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
        if _ETITLE_LINE_ID_RE.match(stripped):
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
        raw_sec = bearing_match.group("seconds") or bearing_match.group("hsec") or bearing_match.group("ssec") or "00"
        degree = _measurement_digits(raw_deg)
        minutes = _measurement_digits(raw_min)
        seconds = _measurement_digits(raw_sec)
        ew = "E" if bearing_match.group("ew").upper().startswith("E") else "W"
        bearing_end = bearing_match.end()
    else:
        incomplete = re.search(
            r"(?P<ns>[NS])\.?\s*(?P<deg>\d{1,2})\s*"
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
        r"\b(?:PLAN\s+NO\.?\s*[:=]\s*)?(?P<plan>(?:(?:\(LRA\)|LRA)\s*)?"
        r"(?:PCS|PSD|BSD|CAD|PLS|PSU|FLS)\s*-\s*\d+(?:\s*-\s*\d+)?)",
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

    sections = [" | ".join(header_parts)] if header_parts else []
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
            row_match = _ETITLE_LINE_ID_RE.match(row)
            if not row_match:
                continue
            body = row_match.group("body").strip()
            columns = [column.strip() for column in body.split("|") if column.strip()]
            if len(columns) >= 2:
                direction, adjoining = columns[0], " ".join(columns[1:])
            else:
                direction_match = re.match(
                    r"(NORTHWEST|NORTHEAST|SOUTHWEST|SOUTHEAST|NORTH|SOUTH|EAST|WEST|NW|NE|SW|SE|N|S|E|W)\.?\s*(.*)",
                    body,
                    re.IGNORECASE,
                )
                if not direction_match:
                    continue
                direction, adjoining = direction_match.groups()
            compass = re.sub(r"[\s-]+", "", direction.upper())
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
                    f"{prefix} {compass}., along line "
                    f"{row_match.group('start')}-{row_match.group('end')} by {adjoining};"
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
                r"(?P<lot>[A-Z0-9][A-Z0-9-]*"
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
                r"\b(?:(?:LRA)\s*)?(?:PCS|PSD|BSD|CAD|PLS|PSU|FLS)"
                r"(?:\s*-\s*|\s+)\d{1,6}(?:(?:\s*-\s*|\s+)\d{2,6})?\b",
                flat,
                re.IGNORECASE,
            )
            if not _is_adjoining_reference(flat, match.start())
        ),
        None,
    )
    location_match = re.search(
        r"\bLocation:\s*(?P<explicit>.*?)(?=\||\bBounded\s+on\b|"
        r"\bBeginning\s+at\b|\bthence\b|\bcontaining\s+an?\s+area\b|$)",
        flat,
        re.IGNORECASE,
    )
    if location_match is None:
        location_match = re.search(
            r"\b(?:Municipality|Mun\.?|City)\s+of\s+"
            r"(?P<municipality>[A-Z][A-Z .'-]*?)"
            r"(?:,\s*(?:(?:Province|Prov\.?)\s+of\s+)?"
            r"(?P<province>[A-Z][A-Z .'-]*?))?"
            r"(?=[,;.]|$)",
            flat,
            re.IGNORECASE,
        )
    if lot_match:
            header_parts.append(f"Lot {lot_match.group('lot')}")
    if plan_match:
        header_parts.append(re.sub(r"[\s-]+", "-", plan_match.group().upper()))
    if location_match:
        if location_match.groupdict().get("explicit") is not None:
            location = location_match.group("explicit").strip(" ,.")
        else:
            municipality = location_match.group("municipality").strip(" ,.")
            province = (location_match.group("province") or "").strip(" ,.")
            location = f"{municipality}, {province}" if province else municipality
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
            r"\b(?:thence|thereafter|next|finally|lastly|then)\b",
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
        r"(?P<area>.*?\b(?:square\s+meters?|sq\.?\s*m\.?|sqm)\b)",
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


def _encumbrance_entry_date(text: str) -> date | None:
    match = re.search(
        r"\b(?:dated|date|registered\s+on|entered\s+on)\s*:?\s*"
        r"(?P<value>(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4})|"
        r"(?:\d{4}-\d{1,2}-\d{1,2})|"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    value = match.group("value")
    for format_string in (
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%m-%d-%Y",
        "%Y-%m-%d",
        "%B %d, %Y",
        "%B %d %Y",
        "%b %d, %Y",
        "%b %d %Y",
    ):
        try:
            return datetime.strptime(value, format_string).date()
        except ValueError:
            continue
    return None


def extract_encumbrances(raw_text: str) -> list[dict[str, object]]:
    """Return Memo of Encumbrances entries without mixing their geometry into the lot."""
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
            r"^\s*ENTRY\s+NO\.?\s*[:#]?\s*([A-Z0-9-]+)\b",
            section,
            re.IGNORECASE | re.MULTILINE,
        )
    )
    if not entry_matches:
        entry_matches = list(
            re.finditer(
                r"\bENTRY\s+NO\.?\s*[:#]?\s*([A-Z0-9-]+)\b",
                section,
                re.IGNORECASE,
            )
        )
    if not entry_matches:
        return [
            {
                "entry_no": "",
                "text": re.sub(r"\s+", " ", section).strip(),
                "status": "ACTIVE",
                "cancels": [],
                "technical_description": "",
            }
        ] if section.strip() else []

    entries: list[dict[str, object]] = []
    for index, match in enumerate(entry_matches):
        end = entry_matches[index + 1].start() if index + 1 < len(entry_matches) else len(section)
        entry_text = re.sub(r"\s+", " ", section[match.end() : end]).strip(" :;.")
        entry_no = match.group(1)
        cancellation = re.search(
            r"\bCANCELLATION\s+OF\s+ENTRY\s+NO\.?\s*([A-Z0-9-]+)\b",
            entry_text,
            re.IGNORECASE,
        )
        lower = entry_text.casefold()
        status = "ACTIVE"
        if re.search(r"\blis\s+pendens\b|\badverse\s+claim\b|\blevy\b", lower):
            status = "LEGAL ALERT"
        elif re.search(r"\brule\s*74\b|\bra\s*26\b|\brepublic\s+act\s+no\.?\s*26\b", lower):
            entry_date = _encumbrance_entry_date(entry_text)
            if entry_date and (date.today() - entry_date).days > 730:
                status = "EXPIRED"
        technical_description = ""
        if re.search(
            r"\b(?:right[\s-]+of[\s-]+way|road\s+widening|technical\s+description|segregat(?:ed|ion))\b",
            lower,
        ) and re.search(r"\b(?:thence|line\s*\|?\s*bearing|boundaries\s*:)\b", entry_text, re.IGNORECASE):
            technical_description = summarize_title_for_plotting(entry_text)
            if technical_description.lower().count("thence") < 3:
                technical_description = ""
        entries.append(
            {
                "entry_no": entry_no,
                "text": entry_text,
                "status": status,
                "cancels": [cancellation.group(1)] if cancellation else [],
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


def _call_ollama_vision(
    encoded_image_b64: str,
    prompt: str,
    options: dict[str, object],
    model: str = VISION_MODEL,
) -> dict[str, object]:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": options,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [encoded_image_b64],
            }
        ],
    }
    request = Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            response_body = response.read(MAX_TEXT_BYTES + 1)
    except HTTPError as exc:
        detail = exc.read(2048).decode("utf-8", errors="replace").strip()
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"Local Ollama returned HTTP {exc.code}{suffix}") from exc
    except URLError as exc:
        raise RuntimeError(
            "Cannot reach local Ollama at http://127.0.0.1:11434. "
            f"Start Ollama and ensure model {VISION_MODEL} is available."
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Local Ollama request failed: {exc}") from exc
    if len(response_body) > MAX_TEXT_BYTES:
        raise RuntimeError("Local Ollama response exceeded the 2 MiB limit.")
    try:
        result = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Local Ollama returned an invalid JSON response.") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Local Ollama returned an invalid JSON response.")
    return result


def _deep_read_image(image: np.ndarray, model: str = VISION_MODEL) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    skew_angle = _estimate_skew_angle(gray)
    if 0.3 <= abs(skew_angle) <= 5.0:
        image = _rotate_bound(image, skew_angle)

    def encode_image(max_edge: int) -> str:
        height, width = image.shape[:2]
        scale = min(1.0, max_edge / max(width, height))
        resized = image
        if scale < 1:
            resized = cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        encoded_ok, encoded_image = cv2.imencode(
            ".jpg",
            resized,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        if not encoded_ok:
            raise RuntimeError("Could not encode the image for local vision reading.")
        return base64.b64encode(encoded_image.tobytes()).decode("ascii")

    prompt = (
        "Transcribe this single page of a Philippine land title or survey plan "
        "accurately as plain text. It may be a classic Judicial Form TCT/OCT "
        "narrative (Bounded on the..., Beginning at..., thence...), a modern LRA "
        "eTitle (Page 1 metadata with TCT No., LOT NO., PLAN NO., LOCATION; or "
        "Page 2 with BOUNDARIES and LINE/BEARING/DISTANCE tables), a Free Patent, "
        "Homestead Patent, CLOA, Condominium Certificate of Title, GE Technical "
        "Description table, or a MEMORANDUM OF ENCUMBRANCES page. Preserve every "
        "bearing (including DUE NORTH/SOUTH/EAST/WEST), distance, tie point, "
        "TO CORNER 1 row, line and point number, adjoining lot/plan reference, "
        "area, and Entry No. exactly as printed. Keep each table row on its own "
        "single line separated by spaces (do NOT use Markdown tables, pipes |, "
        "**bold**, *italics*, # headings, or code fences). Do not infer uncertain "
        "values; mark unreadable text [illegible]. Ignore vertical serial barcodes, "
        "QR codes, stamps, and desk/background content. Omit dot leaders and blank "
        "form borders."
    )
    default_options: dict[str, object] = {
        "temperature": 0.1,
        "repeat_penalty": 1.08,
        "repeat_last_n": 64,
        "num_ctx": 16384,
        "num_predict": 2048,
    }
    attempt_one_options = dict(default_options)
    if os.environ.get("OLLAMA_VISION_CPU", "").strip() == "1":
        attempt_one_options["num_gpu"] = 0

    def read_response(
        encoded_image_b64: str,
        request_prompt: str,
        options: dict[str, object],
    ) -> tuple[str, str, dict[str, object]]:
        result = _call_ollama_vision(
            encoded_image_b64, request_prompt, options, model=model
        )
        message = result.get("message")
        if not isinstance(message, dict):
            message = {}
        raw_content = message.get("content")
        thinking = message.get("thinking")
        raw_text = raw_content if isinstance(raw_content, str) else ""
        thinking_text = thinking if isinstance(thinking, str) else ""
        stripped_content = raw_text.strip()
        transcription = _strip_markdown_formatting(stripped_content).strip()
        if not transcription and stripped_content:
            transcription = stripped_content
        return transcription, thinking_text, result

    def is_repeat_limit_error(exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return "http 500" in message and "token repeat limit reached" in message

    try:
        response_data = read_response(
            encode_image(MAX_VISION_IMAGE_EDGE), prompt, attempt_one_options
        )
    except RuntimeError as exc:
        if not is_repeat_limit_error(exc):
            raise
        attempt_two_options = dict(default_options)
        attempt_two_options.update({"temperature": 0.2, "repeat_penalty": 1.22})
        if "num_gpu" in attempt_one_options:
            attempt_two_options["num_gpu"] = 0
        attempt_three_options = dict(attempt_two_options)
        try:
            response_data = read_response(
                encode_image(1280),
                f"{prompt}\nRequest ID: {uuid.uuid4().hex}",
                attempt_two_options,
            )
        except RuntimeError as retry_exc:
            if not is_repeat_limit_error(retry_exc):
                raise
            attempt_three_options["num_gpu"] = 0
            response_data = read_response(
                encode_image(1280),
                f"{prompt}\nRequest ID: {uuid.uuid4().hex}",
                attempt_three_options,
            )

    transcription, thinking, result = response_data
    if transcription:
        return transcription

    empty_retry_options = dict(default_options)
    empty_retry_options["repeat_penalty"] = 1.05
    if "num_gpu" in attempt_one_options:
        empty_retry_options["num_gpu"] = 0
    retry_prompt = (
        "Transcribe all printed text in this land title image verbatim as plain text."
    )
    transcription, thinking, result = read_response(
        encode_image(1280), retry_prompt, empty_retry_options
    )
    if transcription:
        return transcription
    if thinking.strip():
        return thinking.strip()

    done_reason = result.get("done_reason")
    prompt_eval_count = result.get("prompt_eval_count")
    eval_count = result.get("eval_count")
    raise RuntimeError(
        f"Local Ollama ({model}) returned empty transcription "
        f"(done_reason={done_reason!r}, prompt_eval_count={prompt_eval_count}, "
        f"eval_count={eval_count}, thinking_chars={len(thinking)})."
    )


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

    scale_options = (100, 200, 300, 400, 500, 1000, 1500, 2000, 4000)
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
            and half_height <= 190 * scale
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

    template_path = Path(__file__).resolve().with_name("template_lmb.dxf")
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
        "ADJ-LOT": (8, "HIDDEN"),
        "LotCorner": (1, "Continuous"),
        "Corners": (9, "Continuous"),
        "Mons": (2, "Continuous"),
        "$LotPrep": (3, "Continuous"),
        "$LOTNO": (3, "Continuous"),
        "ERYA": (2, "Continuous"),
        "lot-area": (7, "Continuous"),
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
            add_text(label["text"], position, 1.6 * scale, "LotCorner", 1, angle)
        elif label.get("isAdjoining"):
            add_text(
                label["text"],
                position,
                float(label.get("height") or 2 * scale) * label_height_factor,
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
                7 if is_area else 3,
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
    bx, by = center_x, center_y
    title_no = str(payload.get("titleNo") or metadata.get("titleNo") or "").strip()
    area_clean = str(area_label or f"{computed_area:.2f} SQ.M.").strip()
    attrs = {
        "TITLE": str(metadata.get("planType") or "SUBDIVISION"),
        "SUBJECT": f"{lot_title}, {plan_ref}".strip(", "),
        "LOT_NO": lot_title,
        "LOTNO": lot_title,
        "CAD_NO": plan_ref,
        "PLAN_NO": plan_ref,
        "TCT_NO": title_no,
        "TCT": title_no,
        "CLAIMANT": str(metadata.get("claimant") or ""),
        "RURBAN": str(metadata.get("urbanCode") or "RURBAN"),
        "BARANGAY": str(metadata.get("barangay") or ""),
        "MUNICIPALITY": str(metadata.get("municipality") or ""),
        "PROVINCE": str(metadata.get("province") or ""),
        "ISLAND": str(metadata.get("island") or "LUZON"),
        "AREA": area_clean,
        "ZONE": str(metadata.get("zone") or ""),
        "BEARING": str(metadata.get("bearing") or "TRUE"),
        "SCALE": str(scale_denominator),
        "DATE1": str(metadata.get("surveyDate") or ""),
        "GEODETIC": str(metadata.get("geName") or ""),
        "CERT.": str(metadata.get("prcId") or ""),
        "DATE2": str(metadata.get("prcDate") or ""),
        "LICENSE": str(metadata.get("ptrNo") or ""),
        "DATE3": str(metadata.get("ptrDate") or ""),
        "TIN.": str(metadata.get("tin") or ""),
        "REGION": str(metadata.get("denrRegion") or "CALABARZON REGION"),
        "OFFICE": str(metadata.get("office") or "Calamba City"),
        "CHIEF": str(metadata.get("chiefName") or ""),
        "HEAD_CHIEF": str(metadata.get("assistantChief") or ""),
        "DIRECTOR": str(metadata.get("director") or ""),
        "HEAD_DIR": str(metadata.get("assistantDirector") or ""),
        "LAND_OWNER": str(metadata.get("landOwner") or metadata.get("claimant") or ""),
        "NOTE1": str(metadata.get("note1") or 'All corners marked "P.S." are cyl. conc. mons. 15x40 cms.'),
        "NOTE2": str(metadata.get("note2") or "All corners not otherwise described are Old P.S. cyl. conc. mons. 15x40 cms."),
        "NORTHING": f"{by:,.0f} N",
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
    modelspace.add_blockref(
        "Logo-Pvt-00",
        (bx - 191.5 * scale, by - 191.5 * scale),
        dxfattribs={"layer": "ERYA", "xscale": scale, "yscale": scale, "zscale": scale},
    )

    table_x = bx - 190.0 * scale
    table_y = by + 190.0 * scale
    include_table = payload.get("includeTechnicalTable", True) is not False
    tie = payload.get("tie")
    tie = tie if isinstance(tie, dict) else {}
    tie_monument = str(tie.get("monument") or metadata.get("tieMonument") or "")
    tie_bearing = tie.get("bearing")
    tie_bearing_text = (
        str(tie_bearing.get("cad") or "") if isinstance(tie_bearing, dict) else ""
    )
    tie_distance = tie.get("dist")
    try:
        tie_distance_text = f"{float(tie_distance):.2f} m."
    except (TypeError, ValueError):
        tie_distance_text = ""
    row_width = 60.0 * scale
    table_top = table_y - 12.0 * scale
    row_height = 5.4 * scale
    table_rows = []
    for index, leg in enumerate(legs[:100]):
        if not isinstance(leg, dict):
            continue
        line_label = f"{index + 1}-{index + 2 if index + 1 < len(vertices) else 1}"
        bearing = str(leg.get("cad") or leg.get("bearing") or "")
        bearing = re.sub(
            r"\bdeg(?:rees?)?\.?|°|(?<=\d)d(?=\d)",
            "%%d",
            bearing,
            flags=re.IGNORECASE,
        )
        distance = leg.get("dist", leg.get("distance", ""))
        try:
            distance_text = f"{float(distance):.2f} m."
        except (TypeError, ValueError):
            distance_text = str(distance)
        table_rows.append((line_label, bearing, distance_text))
    if include_table:
        modelspace.add_blockref(
            "TdHead",
            (table_x, table_y),
            dxfattribs={"layer": "Txt-Tab", "xscale": scale, "yscale": scale, "zscale": scale},
        )
    if include_table and table_rows:
        add_text(
            "BOUNDARY",
            (table_x + row_width / 2, table_top - row_height / 2),
            2 * scale,
            "Txt-Tab",
            3,
        )
        for index, row in enumerate(table_rows):
            y_top = table_top - row_height * (index + 1)
            y_bottom = y_top - row_height
            for x1, x2 in ((table_x, table_x + row_width),):
                add_line((x1, y_top), (x2, y_top), "Txt-Tab", 1)
                add_line((x1, y_bottom), (x2, y_bottom), "Txt-Tab", 1)
            add_text(row[0], (table_x + 8 * scale, (y_top + y_bottom) / 2), 2 * scale, "Txt-Tab", 2)
            add_text(row[1], (table_x + 28 * scale, (y_top + y_bottom) / 2), 2 * scale, "Txt-Tab", 2)
            add_text(row[2], (table_x + 50 * scale, (y_top + y_bottom) / 2), 2 * scale, "Txt-Tab", 2)
        add_line((table_x, table_top), (table_x, table_top - row_height * (len(table_rows) + 1)), "Txt-Tab", 1)
        add_line((table_x + row_width, table_top), (table_x + row_width, table_top - row_height * (len(table_rows) + 1)), "Txt-Tab", 1)
        for column_x in (table_x + 16 * scale, table_x + 39 * scale):
            add_line(
                (column_x, table_top),
                (column_x, table_top - row_height * (len(table_rows) + 1)),
                "Txt-Tab",
                1,
            )
        if tie_monument:
            add_text(
                f"Tie lines from {tie_monument}",
                (table_x + row_width / 2, table_top - row_height * (len(table_rows) + 1.5)),
                2 * scale,
                "Txt-Tab",
                3,
            )

    tie_top = table_top - row_height * (len(table_rows) + 1) - 5 * scale
    if include_table:
        modelspace.add_blockref(
            "ge-tdesc",
            (table_x, tie_top),
            dxfattribs={"layer": "Txt-Tab", "xscale": scale, "yscale": scale, "zscale": scale},
        )
    if include_table and (tie_bearing_text or tie_distance_text or tie_monument):
        add_text(
            "BDRY",
            (table_x + 8 * scale, tie_top - 8 * scale),
            2 * scale,
            "Txt-Tab",
            2,
        )
        add_text(tie_bearing_text, (table_x + 28 * scale, tie_top - 8 * scale), 2 * scale, "Txt-Tab", 2)
        add_text(tie_distance_text, (table_x + 50 * scale, tie_top - 8 * scale), 2 * scale, "Txt-Tab", 2)

    summary = f"{lot_title} {plan_ref}".strip()
    add_text(summary, (bx - 210 * scale, by), 2 * scale, "$LotPrep", 3)
    add_text(
        f"AREA = {area_label or f'{computed_area:.2f} SQ.M.'}",
        (bx - 210 * scale, by - 4 * scale),
        2 * scale,
        "ERYA",
        2,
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
    if halign == 4 and valign == 0:
        return "MC"
    h_map = {0: "L", 1: "C", 2: "R", 3: "L", 4: "C", 5: "C"}
    v_map = {0: "B", 1: "B", 2: "M", 3: "T"}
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

    layer_info: dict[str, tuple[str, int, bool, str]] = {}
    for layer in doc.layers:
        lname = str(layer.dxf.name)
        raw_color_val = layer.dxf.get("color", 7)
        raw_color = 7 if raw_color_val is None else int(raw_color_val)
        flags = int(layer.dxf.get("flags", 0) or 0)
        visible = raw_color >= 0 and not (flags & 1)
        aci = abs(raw_color) if raw_color != 0 else 7
        ltype = str(layer.dxf.get("linetype", "CONTINUOUS") or "CONTINUOUS").upper()
        layer_info[lname.casefold()] = (lname, aci, visible, ltype)

    entities: list[dict[str, object]] = []
    used_layers: dict[str, int] = {}

    def resolve_style(entity: object, parent_color: int, parent_layer: str) -> tuple[str, int, bool, bool]:
        dxf = entity.dxf
        raw_layer = str(dxf.get("layer", "0") or "0")
        lname = parent_layer if raw_layer == "0" and parent_layer else raw_layer
        canon_name, layer_aci, visible, layer_lt = layer_info.get(
            lname.casefold(), (lname, 7, True, "CONTINUOUS")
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
        return canon_name, color, visible, dashed

    def record_layer(lname: str, color: int) -> None:
        if lname not in used_layers:
            _, layer_aci, _, _ = layer_info.get(lname.casefold(), (lname, color, True, "CONTINUOUS"))
            used_layers[lname] = layer_aci

    def emit_text_like(entity: object, parent_color: int, parent_layer: str) -> None:
        dxf = entity.dxf
        if entity.dxftype() == "ATTRIB":
            if getattr(entity, "is_invisible", False) or (int(dxf.get("flags", 0) or 0) & 1):
                return
        raw_text = str(dxf.get("text", "") or "").strip()
        if not raw_text:
            return
        lname, color, visible, _ = resolve_style(entity, parent_color, parent_layer)
        if not visible:
            return
        halign = int(dxf.get("halign", 0) or 0)
        valign = int(dxf.get("valign", 0) or 0)
        ins = _xy(dxf.get("insert", None))
        aln = _xy(dxf.get("align_point", None))
        if (halign != 0 or valign != 0) and aln is not None:
            pos = aln if (abs(aln[0]) > 1e-9 or abs(aln[1]) > 1e-9 or ins is None) else ins
        else:
            pos = ins
        if pos is None:
            return
        height = float(dxf.get("height", 2.0 * scale) or (2.0 * scale))
        if not math.isfinite(height) or height <= 0:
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
                "layer": lname,
                "color": color,
            }
        )

    def emit_entity(entity: object, parent_color: int = 7, parent_layer: str = "", depth: int = 0) -> None:
        if depth > 8:
            return
        etype = entity.dxftype()
        if etype == "ATTDEF":
            return
        if etype == "INSERT":
            lname, color, visible, _ = resolve_style(entity, parent_color, parent_layer)
            if not visible:
                return
            for attrib in getattr(entity, "attribs", ()):
                try:
                    emit_text_like(attrib, color, lname)
                except Exception:
                    continue
            try:
                sub_entities = list(entity.virtual_entities())
            except Exception:
                sub_entities = []
            for sub in sub_entities:
                try:
                    emit_entity(sub, color, lname, depth + 1)
                except Exception:
                    continue
            return

        if etype in {"TEXT", "ATTRIB"}:
            emit_text_like(entity, parent_color, parent_layer)
            return

        lname, color, visible, dashed = resolve_style(entity, parent_color, parent_layer)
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
            lines = [ln.strip() for ln in plain.splitlines() if ln.strip()]
            if not lines:
                return
            ins = _xy(entity.dxf.get("insert", None))
            if ins is None:
                return
            height = float(entity.dxf.get("char_height", 2.0 * scale) or (2.0 * scale))
            if not math.isfinite(height) or height <= 0:
                return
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
            entities.append(
                {
                    "type": "LINE",
                    "a": {"x": round(s_pt[0], 4), "y": round(s_pt[1], 4)},
                    "b": {"x": round(e_pt[0], 4), "y": round(e_pt[1], 4)},
                    "layer": lname,
                    "color": color,
                    "dashed": dashed,
                }
            )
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
                    }
                )
            return

        if etype == "ARC":
            c_pt = _xy(entity.dxf.center)
            r = float(entity.dxf.radius)
            if c_pt is not None and r > 0 and math.isfinite(r):
                record_layer(lname, color)
                entities.append(
                    {
                        "type": "ARC",
                        "x": round(c_pt[0], 4),
                        "y": round(c_pt[1], 4),
                        "radius": round(r, 4),
                        "startAngle": round(float(entity.dxf.start_angle), 3),
                        "endAngle": round(float(entity.dxf.end_angle), 3),
                        "layer": lname,
                        "color": color,
                    }
                )
            return

        if etype in {"LWPOLYLINE", "POLYLINE"}:
            if callable(getattr(entity, "virtual_entities", None)):
                try:
                    segs = list(entity.virtual_entities())
                    if segs:
                        for seg in segs:
                            emit_entity(seg, color, lname, depth + 1)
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
                entities.append(
                    {
                        "type": "POLYLINE",
                        "points": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for p in pts_raw],
                        "closed": bool(getattr(entity, "closed", False) or getattr(entity, "is_closed", False)),
                        "layer": lname,
                        "color": color,
                    }
                )
            return

        if etype in {"SOLID", "TRACE", "3DFACE"}:
            dxf = entity.dxf
            v0 = _xy(dxf.get("vtx0", None))
            v1 = _xy(dxf.get("vtx1", None))
            v2 = _xy(dxf.get("vtx2", None))
            v3 = _xy(dxf.get("vtx3", None)) or v2
            if v0 is not None and v1 is not None and v2 is not None and v3 is not None:
                # DXF SOLID/TRACE stores vertices in bow-tie order -> convert to perimeter order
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
                        entities.append({"type": "POLYLINE", "points": pts, "closed": True, "layer": lname, "color": color})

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
    request = Request(OLLAMA_TAGS_URL, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=3) as response:
            body = response.read(1024 * 1024 + 1)
    except (HTTPError, URLError, OSError):
        return {"connected": False, "models": [], "active_model": VISION_MODEL}
    if len(body) > 1024 * 1024:
        return {"connected": False, "models": [], "active_model": VISION_MODEL}
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"connected": False, "models": [], "active_model": VISION_MODEL}
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return {"connected": False, "models": [], "active_model": VISION_MODEL}
    models = sorted(
        {
            entry["name"]
            for entry in payload["models"]
            if isinstance(entry, dict)
            and isinstance(entry.get("name"), str)
            and re.fullmatch(r"[A-Za-z0-9._:/-]{1,128}", entry["name"])
        }
    )
    return {"connected": True, "models": models, "active_model": VISION_MODEL}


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
    r"\b(?:thence|thereafter|next|finally|lastly|then)\b",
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
    scale = 2200 / longest if longest < 2200 else min(1.0, 3000 / longest)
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

    enhanced = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    high_scale = min(1.8, 3000 / max(enhanced.shape))
    high_resolution = cv2.resize(
        enhanced,
        (
            round(enhanced.shape[1] * high_scale),
            round(enhanced.shape[0] * high_scale),
        ),
        interpolation=cv2.INTER_CUBIC,
    ) if high_scale > 1.01 else enhanced

    blurred = cv2.GaussianBlur(high_resolution, (0, 0), 1.2)
    sharpened = cv2.addWeighted(high_resolution, 1.45, blurred, -0.45, 0)

    kernel_size = max(15, min(61, round(max(gray.shape) * 0.025)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    background_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, background_kernel)
    flattened = cv2.divide(gray, np.maximum(background, 1), scale=255)
    flattened = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(flattened)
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
        for variant in (enhanced, high_resolution, sharpened, adaptive)
    ]


def _suppress_red_stamps(image: np.ndarray) -> np.ndarray:
    """Inpaint saturated red stamp pixels before converting the scan to grayscale."""
    blue, green, red = cv2.split(image.astype(np.int16))
    red_dominant = (red - np.maximum(green, blue)) > 25
    red_saturated = (red - np.minimum(green, blue)) > 55
    stamp_mask = ((red > 90) & red_dominant & red_saturated).astype(np.uint8) * 255
    if not np.any(stamp_mask):
        return image
    return cv2.inpaint(image, stamp_mask, 3, cv2.INPAINT_TELEA)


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
    """Can the remaining pre-processing passes be skipped?

    A title page ends its technical description at the point of beginning, so a
    pass that already found that closing leg (and reads real words with decent
    confidence) does not need the other variants, which cost about ten seconds
    each. A near-complete traverse from a second pass is accepted too, so a
    cropped bearing block still finishes quickly.
    """
    if confidence < _FAST_ACCEPT_MIN_CONFIDENCE:
        return False
    legs = list(_THENCE_LEG_RE.finditer(text))
    if len(legs) < 3:
        return False
    closing = (legs[-1].group("target") or "").lower()
    if "beginning" in closing or re.search(r"\bpoint\s+1\b", closing):
        return _known_word_ratio(text) >= 0.6
    return variant_index >= 2 and len(legs) >= 5 and _known_word_ratio(text) >= 0.8


def scan_image_array_with_details(
    image: np.ndarray,
    crop_box: tuple[float, float, float, float] | None = None,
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
    image = _suppress_red_stamps(image)
    candidates: list[
        tuple[str, float, int, list[tuple[str, float]], list[dict[str, object]]]
    ] = []
    for variant_index, variant in enumerate(_prepare_ocr_variants(image), start=1):
        detections, _ = get_ocr()(variant)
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
    return _dedupe_ocr_lines(best_text), _dedupe_line_details(line_details)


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
        self.connection.settimeout(30)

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
        if self.path not in {"/scan", "/correct", "/deep-read", "/export-ge-dxf", "/ge-sheet-geometry"}:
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
            "Content-Type, X-Crop-Box, X-Ollama-Model",
        )
        self.send_header("Access-Control-Max-Age", "600")
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self) -> None:
        if self.headers.get("Origin") is not None and self._allowed_origin() is None:
            self._send_json(403, {"error": "Origin not allowed."})
        elif self.path == "/health":
            self._send_json(200, {"ok": True})
        elif self.path == "/ollama/models":
            self._send_json(200, _ollama_model_catalog())
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path not in {"/scan", "/correct", "/deep-read", "/export-ge-dxf", "/ge-sheet-geometry"}:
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
            raw_text = _deep_read_image(image, model=model)
            text, issues = summarize_title_with_issues(raw_text)
        except (RuntimeError, OSError) as exc:
            self.log_error("Deep Read failed: %s", exc)
            self._send_json(502, {"error": str(exc)})
            return
        if not text and not raw_text.strip():
            self._send_json(
                422,
                {"error": "Vision model returned no plotting text. Try a clearer crop."},
            )
            return
        self._send_json(
            200,
            {
                "text": text or raw_text.strip(),
                "raw_text": raw_text,
                "warnings": issues,
                "encumbrances": extract_encumbrances(raw_text),
            },
        )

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

        text, warnings = summarize_title_with_issues(payload["text"])
        self._send_json(
            200,
            {
                "text": text or payload["text"].strip(),
                "warnings": warnings,
                "encumbrances": extract_encumbrances(payload["text"]),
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
