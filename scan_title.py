from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import os
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

import cv2
import numpy as np
import pyperclip
from rapidocr_onnxruntime import RapidOCR
from spellchecker import SpellChecker

DEFAULT_PORT = 8765
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_TEXT_BYTES = 2 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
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
    COPY CORNER DEED DEGREE DEGREES DENOMINATED DESCRIPTION DISTANCE DONATION
    DUE EASEMENT EAST EIGHTH ENCUMBRANCE ENCUMBRANCES ENTRY EXECUTED EXECUTORS
    EXPIRED FAVOR FIFTH FINALLY FOLLOWS FORECLOSURE FOURTH FRACTION GEODETIC
    GOVERNMENT GRANT HEIRS HECTARE HECTARES IDENTIFIED IN INSTRUMENT INTEREST
    INTERIOR INTERSECTION ISLAND ISSUED JUDGMENT LAND LASTLY LEASE LESS LIEN
    LINE LINES LOCATED LOT MARKED MEASUREMENT MEMORANDUM MERIDIAN METER METERS
    METRE METRES MINUTE MINUTES MONUMENT MORE MORTGAGE MUNICIPALITY NEXT NORTH
    NORTHERN NOTARIZED NOTARY OF ON ORIGINAL OWNER OWNERSHIP PARCEL PARTY PATENT
    PERIMETER PERPENDICULAR PETITION PLAN PLOTTED POBLACION POINT PORTION
    PROPERTIES PROPERTY
    PRIMARY PROVINCE PROVISION PUBLIC PUROK REFERENCE REGISTER REGISTERED
    REGISTRAR REGISTRATION REGISTRY RELEASE RIGHT RIGHTS ROAD SALE SECOND
    SECONDARY SECTION SEGMENT SEVENTH SITIO SITUATED SIXTH SOUTH SOUTHERN
    SPOUSE SQUARE STATION SUBDIVISION SURVEY TAX TECHNICAL TENANTS THENCE
    THEREFORE THIRD TITLE TO TRANSACTION TRANSFER TRAVERSE VICINITY VILLAGE
    VOLUNTARY WAY WEST WESTERN WHEREAS WITH WITNESS ZERO ONE TWO THREE FOUR
    FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN
    SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY THIRTY FORTY FIFTY SIXTY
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
    {"A", "AN", "AND", "AS", "AT", "BY", "IN", "IS", "NO", "OF", "ON", "THE", "TO"}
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
    r"(?P<ns>[NS])\.?\s*"
    r"(?P<deg>[0-9IlOoQqZzSsGgBb]{1,2})\s*(?:°|º|deg(?:rees?)?\.?|d\.?|o\.?)\s*"
    r"(?:(?P<minutes>[0-9IlOoQqZzSsGgBb]{1,2})\s*(?:['′’]|min(?:utes?)?\.?)?\s*)?"
    r"(?:(?P<seconds>[0-9IlOoQqZzSsGgBb]{1,2}(?:\.[0-9]+)?)\s*(?:[\"″”]|sec(?:onds?)?\.?)?\s*)?"
    r"(?P<ew>[EW])\.?(?:[a-z](?![A-Za-z]))?(?![A-Z])",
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
        re.compile(r"\b(?:thenoe|thoace|thcnce|thence)\b", re.IGNORECASE),
        "thence",
    ),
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
    if upper in _OCR_VALID_WORDS:
        return original
    if upper.endswith("S") and upper[:-1] in _OCR_VALID_WORDS:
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


def _normalize_bearing(match: re.Match[str]) -> str:
    degree_text = _measurement_digits(match.group("deg"))
    minute_text = _measurement_digits(match.group("minutes") or "00")
    second_text = _measurement_digits(match.group("seconds") or "00")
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

    seconds_whole, separator, seconds_fraction = second_text.partition(".")
    seconds_text = seconds_whole.zfill(2)
    if separator:
        seconds_text += separator + seconds_fraction
    return (
        f"{match.group('ns').upper()}. {degree_text.zfill(2)} deg. "
        f"{minute_text.zfill(2)}' {seconds_text}\" {match.group('ew').upper()}."
    )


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
    text = text.translate(str.maketrans({"′": "'", "’": "'", "″": '"', "”": '"', "“": '"'}))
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
    text = text.translate(_FULLWIDTH_TRANSLATION)
    text = _DOT_LEADER_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\|\s*", " | ", text)
    text = re.sub(r"\s+([,;:.!?])", r"\1", text)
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
    r"\b(?:thence|thereafter|next|finally|lastly|then)\s+"
    r"(?P<ns>[NS])\.?\s*(?P<deg>\d{1,2})\s*(?:(?:deg(?:rees?)?\.?|d\.?|°|º)\s*)?"
    r"(?:(?P<minutes>\d{1,2}(?:\.\d+)?)\s*(?:['′]|min(?:utes?)?\.?)?\s*)?"
    r"(?:(?P<seconds>\d{1,2}(?:\.\d+)?)\s*(?:[\"″]|sec(?:onds?)?\.?)?\s*)?"
    r"(?P<ew>[EW])\.?\s*,?\s*"
    r"(?P<distance>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?:meters?|metres?|mts?\.?|mtrs?\.?|m\.?)(?![A-Z])"
    r"(?:\s+to\s+(?P<target>(?:the\s+)?point(?:\s+of)?\s+(?:beginning|\d+)))?",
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


def summarize_title_for_plotting(
    raw_text: str, issues: list[str] | None = None
) -> str:
    """Reduce full-title OCR to the technical description used by the plotter."""
    cleaned = correct_title_ocr_text(raw_text)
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
                r"\bLot\s+[A-Z0-9-]+(?:\s*,\s*(?:Block|Blk\.?)\s+[A-Z0-9-]+)?",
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
                r"\b(?:(?:LRA)\s*)?(?:PCS|PSD|CAD|PLS|PSU|FLS)"
                r"(?:\s*-\s*|\s+)?\d{1,4}(?:\s*-\s*|\s+)\d{2,6}\b",
                flat,
                re.IGNORECASE,
            )
            if not _is_adjoining_reference(flat, match.start())
        ),
        None,
    )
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
        header_parts.append(re.sub(r"\s+", " ", lot_match.group()).strip())
    if plan_match:
        header_parts.append(re.sub(r"[\s-]+", "-", plan_match.group().upper()))
    if location_match:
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
            r"\b(?:beginning|commencing|starting|thence|containing)\b",
            clause,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" ,;.:")

        line_match = re.match(
            r"along\s+(?:the\s+)?(?:lines?|points?)\s+"
            r"(?P<lines>[0-9,\s-]+?)\s+by\b",
            clause,
            re.IGNORECASE,
        )
        by_match = re.search(r"\bby\b", clause, re.IGNORECASE)
        if not by_match:
            continue
        line_spec = re.sub(r"\s+", " ", line_match.group("lines")).strip() if line_match else ""
        adjoining = clause[by_match.end() :].strip(" ,;.:")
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
    leg_cues = re.findall(
        r"\b(?:thence|thereafter|next|finally|lastly|then)\b",
        flat,
        re.IGNORECASE,
    )
    if len(legs) < len(leg_cues):
        return primary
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

    return "\n".join(sections)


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
    return text, issues


def _deep_read_image(image: np.ndarray) -> str:
    height, width = image.shape[:2]
    scale = min(1.0, MAX_VISION_IMAGE_EDGE / max(width, height))
    if scale < 1:
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    encoded_ok, encoded_image = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    if not encoded_ok:
        raise RuntimeError("Could not encode the image for local vision reading.")

    prompt = (
        "Read this Philippine land-title or Memorandum of Encumbrances image. "
        "Transcribe the visible technical description, including the beginning "
        "point, every thence/boundary leg, bearings, distances, point numbers, "
        "lot/adjoining-boundary references, plan references, and area. Preserve "
        "all numbers and directions exactly as printed. Do not infer or repair "
        "uncertain measurements; mark unreadable text as [illegible]. Return only "
        "the transcription, with no explanation."
    )
    payload = {
        "model": VISION_MODEL,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(encoded_image.tobytes()).decode("ascii")],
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
    message = result.get("message") if isinstance(result, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Local Ollama returned no vision transcription.")
    return content.strip()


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

    def _reject_unread_body(self, status: int, message: str) -> None:
        self.close_connection = True
        self._send_json(status, {"error": message})

    def do_OPTIONS(self) -> None:
        if self.path not in {"/scan", "/correct", "/deep-read"}:
            self._send_json(404, {"error": "Not found"})
            return
        origin = self._allowed_origin()
        if self.headers.get("Origin") is not None and origin is None:
            self._send_json(403, {"error": "Origin not allowed."})
            return

        self.send_response(204)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Crop-Box")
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
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path not in {"/scan", "/correct", "/deep-read"}:
            self._reject_unread_body(404, "Use POST /scan, /correct, or /deep-read.")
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
            {"text": text, "raw_text": raw_text, "lines": lines, "warnings": issues},
        )

    def _handle_deep_read_request(self) -> None:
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
            raw_text = _deep_read_image(image)
            text, issues = summarize_title_with_issues(raw_text)
        except (RuntimeError, OSError) as exc:
            self.log_error("Deep Read failed: %s", exc)
            self._send_json(502, {"error": str(exc)})
            return
        if not text:
            self._send_json(
                422,
                {"error": "Vision model returned no plotting text. Try a clearer crop."},
            )
            return
        self._send_json(
            200, {"text": text, "raw_text": raw_text, "warnings": issues}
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

        self._send_json(
            200,
            {"text": summarize_title_for_plotting(payload["text"])},
        )


def serve(port: int = DEFAULT_PORT) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    server = ThreadingHTTPServer(("127.0.0.1", port), ScanHandler)
    print(
        f"Title scanner service listening at http://127.0.0.1:{port} "
        "(endpoints: /scan, /correct, /deep-read; Ctrl+C to stop)"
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
