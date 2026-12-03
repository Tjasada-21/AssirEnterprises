import base64
import io
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import ezdxf
import numpy as np

from scan_title import (
    ScanHandler,
    _crop_image,
    _detections_to_rows,
    _detections_to_text,
    _estimate_skew_angle,
    _prepare_ocr_variants,
    _rotate_bound,
    _suppress_red_stamps,
    _deep_read_image,
    correct_title_ocr_text,
    extract_encumbrances,
    get_ocr,
    main,
    parse_crop_box,
    scan_image_array,
    summarize_title_for_plotting,
    summarize_title_with_issues,
)

SAMPLE_TITLE_OCR = (
    "Owner: Maria Santos. Lot 10-I-3-B PSD-04-187374. "
    "Municipality of Rosario, Province of Batangas. "
    "Bounded on the NW., along line 1-2 by Lot 10-I-2, PSD-04-129497; "
    "on the E., along line 2-3 by Lot 8; "
    'Beginning at a point marked "1" on plan being N. 69 deg. 10\' 00" E., '
    "424.33 m. from BLLM No. 1; "
    'thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2; '
    'thence S. 3 deg. 13\' 00" E., 38.48 m. to point 3; '
    'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 4; '
    'thence N. 3 deg. 13\' 00" W., 38.48 m. to the point of beginning; '
    "containing an area of NINE HUNDRED SEVENTY FIVE (975) SQUARE METERS. "
    "IT IS HEREBY CERTIFIED."
)

TABULAR_TITLE_OCR = """\
LOT NO: 2639-B-3-C-1-W, PLAN NO: PSD-04-266352
LINE BEARING DISTANCE
1-2 N. 72 deg. 21' 00" E.. 60.63 m.
2-3 S. 17 deg. 26' 00" E.. 16.61 m.
3-4 S. 72 deg. 35' 00" W.. 23.37 m.
4-5 S. 17 deg. 12' 00" E.. 9.92 m.
5-6 S. 72 deg 35' N 38.50 m.
6-1 N. 14 deg. 39' 00" W.. 26.32 m.
AREA: ONE THOUSAND THREE HUNDRED EIGHTY SIX (1,386) SQUARE METERS, MORE OR LESS
"""

MULTIPAGE_ETITLE_OCR = """\
--- title.pdf (Page 1) ---
Page No.: 1
TCT No.: T-123456
LOT NO: LOT 2639-B-4-B-2-D-3-C-1
PLAN NO: PSD-04-287291
LOCATION: Barangay San Roque, Municipality of Lipa, Batangas
(Continued on next page)
--- title.pdf (Page 2) ---
Page No.: 2
(Continued from page 1)
BOUNDARIES:
LINE | DIRECTION | ADJOINING LOT(S)
1-2 | NORTHWEST | LOT 2640, PSD-
04-280248
2-3 | NORTHEAST | ROAD
  (ALSO KNOWN AS EAST ACCESS)
3-4 | SOUTHEAST | LOT 2639-B-4
4-1 | SOUTHWEST | LOT 2639-B-4-B-2-D-3-C-2
TIE POINT: BBM NO. 31, CAD 218, LIPA CADASTRE
TO CORNER 1: N. 84 ° 48 ` E., 123.45 m.
LINE | BEARING | DISTANCE
1-2 | N. 0 ° 00 ` E. | 100.00 m.
2-3 | S. 90 ° 00 ` E. | 50.00 m.
3-4 | S. 0 ° 00 ` W. | 100.00 m.
4-1 | N. 90 ° 00 ` W. | 50.00 m.
AREA: 5,000 SQ.M.
MEMORANDUM OF ENCUMBRANCES
Entry No. 10: Mortgage in favor of a creditor.
Entry No. 11: CANCELLATION OF ENTRY NO. 10.
Entry No. 12: Right-of-Way. Beginning at point 1; thence N. 0 deg. 00' 00" E., 5.00 m. to point 2; thence S. 0 deg. 00' 00" E., 5.00 m. to point 3; thence S. 0 deg. 00' 00" W., 5.00 m. to point 4; thence N. 0 deg. 00' 00" W., 5.00 m. to the point of beginning; containing an area of 25 SQUARE METERS.
Entry No. 13: Rule 74 lien dated January 1, 2020.
Entry No. 14: Adverse Claim.
"""


class DeepReadClientTests(unittest.TestCase):
    def test_sends_cropped_image_to_local_ollama_vision_model(self) -> None:
        image = np.full((1800, 2400, 3), 255, dtype=np.uint8)
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(
            {"message": {"content": "Beginning at point 1; thence N. 10 deg. E. 5 m."}}
        ).encode("utf-8")

        with patch("scan_title.urlopen", return_value=response) as open_url:
            transcription = _deep_read_image(image)

        request = open_url.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(payload["model"], "qwen2.5vl:3b")
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertEqual(
            payload["options"],
            {
                "temperature": 0.1,
                "repeat_penalty": 1.08,
                "repeat_last_n": 64,
                "num_ctx": 16384,
                "num_predict": 2048,
            },
        )
        encoded_image = base64.b64decode(payload["messages"][0]["images"][0])
        resized_image = cv2.imdecode(np.frombuffer(encoded_image, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(resized_image.shape[:2], (1200, 1600))
        self.assertIn("Do not infer", payload["messages"][0]["content"])
        self.assertIn("decorative dot leaders", payload["messages"][0]["content"])
        self.assertIn(
            "Return plain text only — do not use Markdown formatting such as **bold**, *italics*, # headings, or code fences.",
            payload["messages"][0]["content"],
        )
        open_url.assert_called_once_with(request, timeout=180)
        self.assertEqual(transcription, "Beginning at point 1; thence N. 10 deg. E. 5 m.")

    def test_strips_markdown_from_vision_output_without_changing_decree(self) -> None:
        image = np.full((120, 180, 3), 255, dtype=np.uint8)
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(
            {
                "message": {
                    "content": (
                        "# **Transfer Certificate of Title**\n"
                        "**Property Registration Decree**\n"
                        "**Decree No.:** 631880"
                    )
                }
            }
        ).encode("utf-8")

        with patch("scan_title.urlopen", return_value=response):
            transcription = _deep_read_image(image)

        self.assertEqual(
            transcription,
            "Transfer Certificate of Title\n"
            "Property Registration Decree\n"
            "Decree No.: 631880",
        )
        corrected = correct_title_ocr_text(transcription)
        self.assertIn("Property Registration Decree", corrected)
        self.assertIn("Decree No.: 631880", corrected)
        self.assertNotIn("deg deg", corrected.lower())
        self.assertNotIn("**", corrected)

    def test_preserves_technical_description_inside_markdown_code_fence(self) -> None:
        image = np.full((120, 180, 3), 255, dtype=np.uint8)
        description = (
            "TECHNICAL DESCRIPTION\n"
            "Beginning at a point marked 1; thence N. 84 deg. 48' 00\" E., "
            "123.45 m. to point 2;\n"
            "thence S. 10 deg. 00' 00\" E., 24.00 m. to point 3."
        )
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(
            {"message": {"content": f"```text\n{description}\n```"}}
        ).encode("utf-8")

        with patch("scan_title.urlopen", return_value=response):
            transcription = _deep_read_image(image)

        self.assertEqual(transcription, description)
        self.assertIn("N. 84 deg. 48' 00\" E., 123.45 m.", transcription)
        self.assertIn("S. 10 deg. 00' 00\" E., 24.00 m.", transcription)

    def test_retries_empty_content_and_reports_ollama_diagnostics(self) -> None:
        image = np.full((1800, 2400, 3), 255, dtype=np.uint8)

        def ollama_response(done_reason: str, prompt_eval_count: int) -> MagicMock:
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = json.dumps(
                {
                    "message": {"content": "", "thinking": ""},
                    "done_reason": done_reason,
                    "prompt_eval_count": prompt_eval_count,
                    "eval_count": 0,
                }
            ).encode("utf-8")
            return response

        with patch(
            "scan_title.urlopen",
            side_effect=[
                ollama_response("length", 17),
                ollama_response("stop", 23),
            ],
        ) as open_url:
            with self.assertRaisesRegex(
                RuntimeError,
                r"Local Ollama \(qwen2\.5vl:3b\) returned empty transcription "
                r"\(done_reason='stop', prompt_eval_count=23, eval_count=0, "
                r"thinking_chars=0\)\.",
            ):
                _deep_read_image(image)

        self.assertEqual(open_url.call_count, 2)
        payloads = [
            json.loads(call.args[0].data.decode("utf-8"))
            for call in open_url.call_args_list
        ]
        self.assertFalse(payloads[0]["think"])
        self.assertEqual(payloads[0]["options"]["repeat_penalty"], 1.08)
        self.assertFalse(payloads[1]["think"])
        self.assertEqual(payloads[1]["options"]["repeat_penalty"], 1.05)
        self.assertEqual(
            payloads[1]["messages"][0]["content"],
            "Transcribe all printed text in this land title image verbatim as plain text.",
        )
        retry_image = base64.b64decode(payloads[1]["messages"][0]["images"][0])
        resized_retry_image = cv2.imdecode(
            np.frombuffer(retry_image, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        self.assertEqual(resized_retry_image.shape[:2], (960, 1280))

    def test_uses_thinking_text_when_retry_content_is_empty(self) -> None:
        image = np.full((120, 180, 3), 255, dtype=np.uint8)
        responses = []
        for thinking in ("", "Beginning at point 1; thence N. 10 deg. E. 5 m."):
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = json.dumps(
                {"message": {"content": "", "thinking": thinking}}
            ).encode("utf-8")
            responses.append(response)

        with patch("scan_title.urlopen", side_effect=responses):
            transcription = _deep_read_image(image)

        self.assertEqual(
            transcription,
            "Beginning at point 1; thence N. 10 deg. E. 5 m.",
        )

    def test_retries_token_repeat_limit_with_safer_vision_options(self) -> None:
        image = np.full((1800, 2400, 3), 255, dtype=np.uint8)
        def repeat_error() -> HTTPError:
            return HTTPError(
                "http://127.0.0.1:11434/api/chat",
                500,
                "Internal Server Error",
                None,
                io.BytesIO(
                    b'{"error":"prediction aborted, token repeat limit reached"}'
                ),
            )

        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(
            {"message": {"content": "Transcription succeeded."}}
        ).encode("utf-8")

        with patch.dict("os.environ", {"OLLAMA_VISION_CPU": "0"}):
            with patch(
                "scan_title.urlopen",
                side_effect=[repeat_error(), repeat_error(), response],
            ) as open_url:
                transcription = _deep_read_image(image)

        requests = [call.args[0] for call in open_url.call_args_list]
        payloads = [json.loads(request.data.decode("utf-8")) for request in requests]
        self.assertEqual(transcription, "Transcription succeeded.")
        self.assertEqual(len(payloads), 3)
        self.assertEqual(payloads[0]["options"]["repeat_penalty"], 1.08)
        self.assertNotIn("num_gpu", payloads[0]["options"])
        self.assertEqual(payloads[1]["options"]["repeat_penalty"], 1.22)
        self.assertEqual(payloads[1]["options"]["temperature"], 0.2)
        self.assertNotIn("num_gpu", payloads[1]["options"])
        self.assertEqual(payloads[2]["options"]["repeat_penalty"], 1.22)
        self.assertEqual(payloads[2]["options"]["num_gpu"], 0)
        retry_prompt = payloads[1]["messages"][0]["content"]
        cpu_retry_prompt = payloads[2]["messages"][0]["content"]
        self.assertIn("Request ID:", retry_prompt)
        self.assertIn("Request ID:", cpu_retry_prompt)
        self.assertNotEqual(retry_prompt, cpu_retry_prompt)
        retry_image = base64.b64decode(payloads[1]["messages"][0]["images"][0])
        resized_retry_image = cv2.imdecode(
            np.frombuffer(retry_image, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        self.assertEqual(resized_retry_image.shape[:2], (960, 1280))
        self.assertEqual([call.kwargs["timeout"] for call in open_url.call_args_list], [180] * 3)

    def test_environment_variable_forces_cpu_vision_on_first_attempt(self) -> None:
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(
            {"message": {"content": "Transcription succeeded."}}
        ).encode("utf-8")

        with patch.dict("os.environ", {"OLLAMA_VISION_CPU": "1"}):
            with patch("scan_title.urlopen", return_value=response) as open_url:
                _deep_read_image(image)

        payload = json.loads(open_url.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["options"]["num_gpu"], 0)


class QuietScanHandler(ScanHandler):
    def log_message(self, _format: str, *_args: object) -> None:
        pass


class CorrectTitleOcrTextTests(unittest.TestCase):
    def test_corrects_misspelled_title_terms_and_ocr_confusables(self) -> None:
        scanned = "THENCC N0RTH to the beglnning of the parcel"

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "THENCE NORTH to the beginning of the parcel",
        )

    def test_preserves_place_names_identifiers_and_measurements(self) -> None:
        scanned = "Mabini PCS-12345 LOT 12 N. 45 deg. 00' 00\" E., 12.34 M."

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "Mabini PCS-12345 LOT 12 N. 45 deg. 00' 00\" E., 12.34 m.",
        )

    def test_corrects_general_words_but_protects_place_names(self) -> None:
        scanned = (
            "LOCATD in Barangay MABINI, Province of CEBU, "
            "at the intersecton; SITUATED IN CEBU"
        )

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "LOCATED in Barangay MABINI, Province of CEBU, "
            "at the intersection; SITUATED IN CEBU",
        )

    def test_repairs_common_errors_from_scanned_title_text(self) -> None:
        scanned = (
            "Tand Registration Authority; Transfer Certificateof Title; "
            "ITIS HEREBY CERTIFIED; Munieipnllty of Ronario; Aparcel of1and; "
            "the mabdivislon plan; thenoe N. 3 deg. 13 W. 8.10m."
        )

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "Land Registration Authority; Transfer Certificate of Title; "
            "IT IS HEREBY CERTIFIED; Municipality of Ronario; A parcel of land; "
            "the subdivision plan; thence N. 03 deg. 13' 00\" W. 8.10 m.",
        )

    def test_repairs_area_text_without_changing_bearings(self) -> None:
        scanned = (
            "thence N. 3 deg. 13' 00\" W. 8.10m. to point 3thence "
            "conteining an area of NINE aUNDrDD SEVNY FIVE (975) "
            "sOt7E MET Rs."
        )

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "thence N. 03 deg. 13' 00\" W. 8.10 m. to point 3 thence "
            "containing an area of NINE HUNDRED SEVENTY FIVE (975) "
            "SQUARE METERS.",
        )

    def test_repairs_glued_cue_bearing_distance_and_point_number(self) -> None:
        scanned = 'THENCEN.78deg.00\'00"E.,10.11m.topoint2'

        self.assertEqual(
            correct_title_ocr_text(scanned),
            'THENCE N. 78 deg. 00\' 00" E., 10.11 m. to point 2',
        )

    def test_corrects_lookalike_letters_and_fused_words(self) -> None:
        scanned = (
            "MUNICIPALJTY OF ROSARIO; BOUNDARLES; ADJOlNING LOT; "
            "BEGINNINGATAPOINTMARKED\"1\""
        )

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "MUNICIPALITY OF ROSARIO; BOUNDARIES; ADJOINING LOT; "
            'BEGINNING AT A POINT MARKED "1"',
        )

    def test_preserves_memorandum_of_encumbrances_vocabulary(self) -> None:
        scanned = (
            "MEMORANDUM OF ENCUMBRANCES; ENTRY NO. 1234; MORTGAGE IN FAVOR OF "
            "BANCO DE ORO; HEIRS OF THE LATE JUAN DELA CRUZ; "
            "EASEMENT OF RIGHT OF WAY"
        )

        self.assertEqual(correct_title_ocr_text(scanned), scanned)

    def test_keeps_square_meter_area_units_readable(self) -> None:
        scanned = "CONTAININGANAREAOF 975 SQM"

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "CONTAINING AN AREA OF 975 SQM",
        )

    def test_splits_only_recognizable_fused_title_phrases(self) -> None:
        scanned = (
            "LOCATDINBARANGAYMABINI,PROVINCEOFCEBU;"
            "ATTHEINTERSECT0N"
        )

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "LOCATED IN BARANGAY MABINI, PROVINCE OF CEBU; "
            "AT THE INTERSECTION",
        )

    def test_corrects_place_name_only_when_dictionary_supports_it(self) -> None:
        scanned = (
            "Mun. of Ronario, Batangas; "
            "Poblaelon,osario, Batangas; Municipality of Rosario; "
            "Barangay MABINI"
        )

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "Municipality of Rosario, Batangas; "
            "Poblacion, Rosario, Batangas; Municipality of Rosario; "
            "Barangay MABINI",
        )


class ScannedTextCleanupTests(unittest.TestCase):
    def test_removes_dot_leaders_and_duplicate_rows(self) -> None:
        raw = (
            'thence N. 78 deg. 00\' 00" E..................., 10.11 m. to point 2;\n'
            'thence N. 78 deg. 00\' 00" E..................., 10.11 m. to point 2;\n'
        )

        cleaned = correct_title_ocr_text(raw)

        self.assertEqual(cleaned.count("thence"), 1)
        self.assertIn('E., 10.11 m. to point 2', cleaned)

    def test_repairs_split_bearing_and_header_noise(self) -> None:
        cleaned = correct_title_ocr_text(
            "being N. 69 deg. 1oEo, 424.33 m. from BtLM #o.1, "
            "municipality of Rosario, Batanga6"
        )

        self.assertIn('N. 69 deg. 10\' 00" E.', cleaned)
        self.assertIn("BLLM No. 1", cleaned)
        self.assertIn("Batangas", cleaned)

    def test_fixes_a_place_word_with_misread_inner_case(self) -> None:
        self.assertEqual(correct_title_ocr_text("RosaRio"), "Rosario")

    def test_splits_words_fused_to_identifiers_and_numbers(self) -> None:
        self.assertEqual(
            correct_title_ocr_text("along line1-2byLot10-1-2"),
            "along line 1-2 by Lot 10-1-2",
        )

    def test_preserves_hyphenated_lot_codes_and_repairs_plan_digit_confusions(self) -> None:
        self.assertEqual(
            correct_title_ocr_text("LOT 2639-B-4-B-2-D-3-B, PSD-04-28024B"),
            "LOT 2639-B-4-B-2-D-3-B, PSD-04-280248",
        )
        self.assertEqual(
            correct_title_ocr_text("PSD-04-28O248"),
            "PSD-04-280248",
        )
        self.assertEqual(
            correct_title_ocr_text("PSD-4A-001260"),
            "PSD-4A-001260",
        )

    def test_does_not_split_digit_attached_to_a_hyphenated_lot_segment(self) -> None:
        self.assertEqual(
            correct_title_ocr_text("LOT 2639-B-4-B-2-D3-C-1"),
            "LOT 2639-B-4-B-2-D3-C-1",
        )

    def test_splits_a_glued_run_of_title_words(self) -> None:
        cleaned = correct_title_ocr_text(
            "Boundedonthenw. containinganareaofNINEHUNDREDSEVENTYFIVE"
        )

        self.assertIn("Bounded on the NW.", cleaned)
        self.assertIn("containing an area of NINE HUNDRED SEVENTY FIVE", cleaned)


class ReadingIntegrityTests(unittest.TestCase):
    def test_does_not_take_an_adjoining_lot_as_the_title_header(self) -> None:
        text = (
            "Bounded on the NW., along line 1-2 by Lot 10-I-2, PSD-04-129497; "
            "on the E., along line 2-3 by Lot 8, PSD-04-187374; "
            'Beginning at a point marked "1"; '
            'thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2; '
            'thence S. 3 deg. 13\' 00" E., 38.48 m. to point 3; '
            'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 4; '
            'thence N. 3 deg. 13\' 00" W., 38.48 m. to the point of beginning;'
        )

        summary, issues = summarize_title_with_issues(text)

        self.assertNotIn(" | ", summary)
        self.assertTrue(any("adjoining lots" in issue for issue in issues))

    def test_keeps_scanned_point_numbers_and_reports_the_gap(self) -> None:
        text = (
            'Beginning at a point marked "1"; '
            'thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2; '
            'thence S. 3 deg. 13\' 00" E., 38.48 m. to point 3; '
            'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 5; '
            'thence N. 3 deg. 13\' 00" W., 38.48 m. to the point of beginning;'
        )

        summary, issues = summarize_title_with_issues(text)

        self.assertIn("10.11 m. to point 5", summary)
        self.assertNotIn("to point 4;", summary)
        self.assertTrue(any("missing or duplicated" in issue for issue in issues))


class TabularTraverseTests(unittest.TestCase):
    def test_normalizes_table_and_infers_only_quadrant_supported_by_area_and_closure(self) -> None:
        summary, issues = summarize_title_with_issues(TABULAR_TITLE_OCR)

        self.assertIn("Lot 2639-B-3-C-1-W | PSD-04-266352", summary)
        self.assertEqual(summary.lower().count("thence"), 6)
        self.assertIn(
            'thence S. 72 deg. 35\' 00" W., 38.50 m. to point 6;',
            summary,
        )
        self.assertIn("AREA = 1,386.00 SQ.M.", summary)
        self.assertTrue(any("inferred as W" in issue for issue in issues))

    def test_does_not_infer_table_quadrant_when_stated_area_conflicts(self) -> None:
        scanned = TABULAR_TITLE_OCR.replace("(1,386)", "(99,999)")

        summary, issues = summarize_title_with_issues(scanned)

        self.assertNotIn("thence", summary.lower())
        self.assertTrue(any("no unique solution" in issue for issue in issues))


class ModernEtitlesAndEncumbranceTests(unittest.TestCase):
    def test_converts_stitched_lra_109d_tables_and_heals_wrapped_plan_numbers(self) -> None:
        summary, issues = summarize_title_with_issues(MULTIPAGE_ETITLE_OCR)

        self.assertIn("Lot 2639-B-4-B-2-D-3-C-1 | PSD-04-287291", summary)
        self.assertIn("Lipa, Batangas", summary)
        self.assertIn("Bounded on the NW.", summary)
        self.assertIn("by LOT 2640, PSD-04-280248", summary)
        self.assertIn("by ROAD (ALSO KNOWN AS EAST ACCESS)", summary)
        self.assertIn('Beginning at a point marked "1" on plan', summary)
        self.assertIn("N. 84 deg. 48' 00\" E.", summary)
        self.assertEqual(summary.lower().count("thence"), 4)
        self.assertIn("containing an area of 5,000 SQUARE METERS.", summary)
        self.assertNotIn("Entry No. 12", summary)
        self.assertFalse(any("no unique solution" in issue for issue in issues))

    def test_extracts_cancellations_expired_liens_and_embedded_right_of_way(self) -> None:
        entries = extract_encumbrances(MULTIPAGE_ETITLE_OCR)
        by_number = {entry["entry_no"]: entry for entry in entries}

        self.assertEqual(by_number["10"]["status"], "CANCELLED")
        self.assertEqual(by_number["11"]["cancels"], ["10"])
        self.assertEqual(by_number["12"]["status"], "ACTIVE")
        self.assertEqual(by_number["13"]["status"], "EXPIRED")
        self.assertEqual(by_number["14"]["status"], "LEGAL ALERT")
        self.assertEqual(
            by_number["12"]["technical_description"].lower().count("thence"),
            4,
        )

    def test_normalizes_grave_and_acute_minute_marks(self) -> None:
        cleaned = correct_title_ocr_text("thence N. 84 ° 48 ` E, 12.34 m.")

        self.assertIn('N. 84 deg. 48\' 00" E.', cleaned)
        self.assertIn("(LRA) PSD-406380", correct_title_ocr_text("(LRA) PSD-\n406380"))


class TraverseDirectionRepairTests(unittest.TestCase):
    def test_repairs_reversed_compass_letter_that_prevents_closure(self) -> None:
        text = (
            'Beginning at a point marked "1"; '
            'thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2; '
            'thence N. 3 deg. 13\' 00" E., 38.48 m. to point 3; '
            'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 4; '
            'thence N. 3 deg. 13\' 00" W., 38.48 m. to the point of beginning.'
        )

        summary = summarize_title_for_plotting(text)

        self.assertIn('thence S. 03 deg. 13\' 00" E., 38.48 m. to point 3', summary)

    def test_keeps_a_closing_traverse_unchanged(self) -> None:
        summary = summarize_title_for_plotting(SAMPLE_TITLE_OCR)

        self.assertIn('thence S. 03 deg. 13\' 00" E., 38.48 m. to point 3', summary)

    def test_drops_a_duplicated_leg_with_a_different_target_number(self) -> None:
        text = (
            'Beginning at a point marked "1"; '
            'thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2; '
            'thence S. 3 deg. 13\' 00" E., 38.48 m. to point 3; '
            'thence S. 3 deg. 13\' 00" E., 38.48 m. to point 4; '
            'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 4; '
            'thence N. 3 deg. 13\' 00" W., 38.48 m. to the point of beginning.'
        )

        summary = summarize_title_for_plotting(text)

        self.assertEqual(summary.lower().count("thence"), 4)
        self.assertIn('38.48 m. to point 3', summary)


class SummarizeTitleForPlottingTests(unittest.TestCase):
    def test_extracts_canonical_description_without_title_boilerplate(self) -> None:
        summary = summarize_title_for_plotting(SAMPLE_TITLE_OCR)

        self.assertIn("Lot 10-I-3-B | PSD-04-187374 | Rosario, Batangas", summary)
        self.assertIn(
            "Bounded on the NW., along line 1-2 by Lot 10-I-2, PSD-04-129497;",
            summary,
        )
        self.assertIn('Beginning at a point marked "1"', summary)
        self.assertIn('thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2;', summary)
        self.assertIn("containing an area of NINE HUNDRED SEVENTY FIVE (975) SQUARE METERS.", summary)
        self.assertNotIn("Owner:", summary)
        self.assertNotIn("IT IS HEREBY CERTIFIED", summary)

    def test_preserves_full_corrected_text_when_no_traverse_is_found(self) -> None:
        self.assertEqual(
            summarize_title_for_plotting("TCT 12345, registered owner"),
            correct_title_ocr_text("TCT 12345, registered owner"),
        )

    def test_extracts_subject_lot_after_lot_no_label_without_traverse(self) -> None:
        self.assertEqual(
            summarize_title_for_plotting(
                "LOT NO: LOT 2639-B-4-B-2-D-3-C-1, "
                "PLAN NO: PSD-04-287291"
            ),
            "Lot 2639-B-4-B-2-D-3-C-1 | PSD-04-287291",
        )

    def test_accepts_leg_with_missing_minute_and_second_marks(self) -> None:
        summary = summarize_title_for_plotting(
            "thence S. 78 deg. 00 W. 10.11 m. to point 4"
        )

        self.assertIn(
            'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 4',
            summary,
        )

    def test_preserves_full_text_when_any_thence_clause_is_unparseable(self) -> None:
        raw = (
            "Beginning at a point marked 1; "
            'thence N. 45 deg. 00\' 00" E., 10.00 m. to point 2; '
            'thence S. 45 deg. 00\' 00" W., 10.00 m. to point 3; '
            "thence [illegible bearing or distance]; "
            "containing an area of ONE HUNDRED (100) SQ.M."
        )

        self.assertEqual(
            summarize_title_for_plotting(raw),
            correct_title_ocr_text(raw),
        )

    def test_accepts_point_target_on_the_following_line(self) -> None:
        summary = summarize_title_for_plotting(
            'thence N. 45 deg. 00\' 00" E., 12.34 m. to\npoint 2'
        )

        self.assertIn(
            'thence N. 45 deg. 00\' 00" E., 12.34 m. to point 2',
            summary,
        )


class ImagePreprocessingTests(unittest.TestCase):
    def test_detects_and_corrects_small_page_skew(self) -> None:
        page = np.full((1200, 1600), 255, dtype=np.uint8)
        for line in range(6):
            cv2.putText(
                page,
                "THENCE N. 45 DEG. 00 00 E. 10.11 M.",
                (80, 180 + line * 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.6,
                0,
                3,
                cv2.LINE_AA,
            )

        tilted = _rotate_bound(page, 3.5)
        correction = _estimate_skew_angle(tilted)
        deskewed = _rotate_bound(tilted, correction)

        self.assertAlmostEqual(correction, -3.5, delta=0.6)
        self.assertLess(abs(_estimate_skew_angle(deskewed)), 0.5)

    def test_builds_lightly_enhanced_multi_scale_variants(self) -> None:
        image = np.full((600, 900, 3), 245, dtype=np.uint8)
        cv2.putText(
            image,
            "FAINT TYPEWRITTEN TEXT",
            (30, 300),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (110, 110, 110),
            2,
            cv2.LINE_AA,
        )

        variants = _prepare_ocr_variants(image)

        self.assertEqual(len(variants), 4)
        self.assertTrue(all(variant.ndim == 3 and variant.shape[2] == 3 for variant in variants))
        self.assertGreater(
            max(max(variant.shape[:2]) for variant in variants[1:]),
            max(variants[0].shape[:2]),
        )
        self.assertEqual(max(variants[0].shape[:2]), 2200)

    def test_suppresses_red_stamp_pixels_without_changing_neutral_regions(self) -> None:
        image = np.full((30, 30, 3), 255, dtype=np.uint8)
        image[10:20, 10:20] = (20, 30, 220)

        cleaned = _suppress_red_stamps(image)

        self.assertFalse(np.array_equal(cleaned[15, 15], image[15, 15]))
        self.assertTrue(np.array_equal(cleaned[2, 2], image[2, 2]))

    def test_groups_tight_rows_and_orders_fragments_left_to_right(self) -> None:
        def box(x1: int, y1: int, x2: int, y2: int) -> list[list[int]]:
            return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        detections = [
            (box(10, 10, 90, 20), "THENCE N.", 0.9),
            (box(100, 12, 190, 22), "78 DEG", 0.9),
            (box(10, 17, 90, 27), "THENCE S.", 0.9),
            (box(100, 19, 190, 29), "3 DEG", 0.9),
        ]

        text, _ = _detections_to_text(detections)

        self.assertEqual(text, "THENCE N. 78 DEG\nTHENCE S. 3 DEG")


class BearingNormalizationTests(unittest.TestCase):
    def test_normalizes_bearings_quotes_and_decimal_distances(self) -> None:
        scanned = (
            "N45°00′00″E 424.33m; "
            "S. 78 deg. 0 min 0 sec W. 10.11 meters; "
            "N. O9 deg. O0' O0\" E. 1O.11 m."
        )

        self.assertEqual(
            correct_title_ocr_text(scanned),
            "N. 45 deg. 00' 00\" E. 424.33 m.; "
            "S. 78 deg. 00' 00\" W. 10.11 m.; "
            "N. 09 deg. 00' 00\" E. 10.11 m.",
        )

    def test_does_not_normalize_out_of_range_bearings(self) -> None:
        scanned = "N. 45 deg. 60' 00\" E."

        self.assertEqual(correct_title_ocr_text(scanned), scanned)


class CropSupportTests(unittest.TestCase):
    def test_parses_normalized_crop_box_and_rejects_out_of_bounds_values(self) -> None:
        self.assertEqual(
            parse_crop_box("0.05, 0.20, 0.90, 0.50"),
            (0.05, 0.2, 0.9, 0.5),
        )
        for invalid in ("0,0,1", "-0.1,0,0.5,0.5", "0.9,0,0.2,0.5", "nan,0,1,1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    parse_crop_box(invalid)

    def test_crops_expected_pixels_and_leaves_uncropped_image_unchanged(self) -> None:
        image = np.arange(100 * 200 * 3, dtype=np.uint8).reshape((100, 200, 3))

        cropped = _crop_image(image, (0.25, 0.25, 0.5, 0.5))

        self.assertEqual(cropped.shape, (50, 100, 3))
        self.assertTrue(np.array_equal(cropped, image[25:75, 50:150]))
        self.assertIs(_crop_image(image, None), image)

    def test_scan_image_array_prepares_only_the_selected_region(self) -> None:
        image = np.arange(100 * 200 * 3, dtype=np.uint8).reshape((100, 200, 3))
        with (
            patch("scan_title._prepare_ocr_variants", return_value=[]) as prepare,
            patch("scan_title._suppress_red_stamps", side_effect=lambda image: image),
        ):
            self.assertEqual(
                scan_image_array(image, crop_box=(0.25, 0.25, 0.5, 0.5)),
                "",
            )

        prepared_image = prepare.call_args.args[0]
        self.assertEqual(prepared_image.shape, (50, 100, 3))
        self.assertTrue(np.array_equal(prepared_image, image[25:75, 50:150]))

    def test_scan_merges_best_leg_lines_across_scale_passes(self) -> None:
        def make_detections(
            targets: list[int],
            confidence: float,
            closes: bool = False,
        ) -> list[tuple[list[list[int]], str, float]]:
            detections = []
            for index, target in enumerate(targets):
                y = index * 30
                box = [[0, y], [200, y], [200, y + 16], [0, y + 16]]
                text = f'THENCE N. 10 DEG. 00\' 00" E., 10.11 M. TO POINT {target}'
                detections.append((box, text, confidence))
            if closes:
                y = len(targets) * 30
                box = [[0, y], [200, y], [200, y + 16], [0, y + 16]]
                text = 'THENCE S. 10 DEG. 00\' 00" W., 10.11 M. TO THE POINT OF BEGINNING'
                detections.append((box, text, confidence))
            return detections

        engine = Mock(
            side_effect=[
                (make_detections([2, 3, 4, 5, 6], 0.95), None),
                (make_detections([6, 7, 8, 9], 0.80, closes=True), None),
            ]
        )
        image = np.full((20, 20, 3), 255, dtype=np.uint8)
        variants = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(2)]

        with (
            patch("scan_title._prepare_ocr_variants", return_value=variants),
            patch("scan_title.get_ocr", return_value=engine),
        ):
            result = scan_image_array(image)

        self.assertEqual(result.lower().count("thence"), 9)
        for target in range(2, 10):
            self.assertIn(f"point {target}", result.lower())

    def test_does_not_duplicate_a_leg_read_with_and_without_its_target(self) -> None:
        def box(y: int) -> list[list[int]]:
            return [[0, y], [200, y], [200, y + 16], [0, y + 16]]

        full = [
            (
                box(0),
                'THENCE N. 10 DEG. 00\' 00" E., 10.11 M. TO POINT 2',
                0.9,
            ),
            (
                box(30),
                'THENCE S. 10 DEG. 00\' 00" W., 10.11 M. TO THE POINT OF BEGINNING',
                0.9,
            ),
        ]
        truncated = [
            (box(0), 'THENCE N. 10 DEG. 00\' 00" E., 10.11 M. TO POINT 2', 0.9),
            (box(30), 'THENCE S. 10 DEG. 00\' 00" W., 10.11 M.', 0.9),
        ]
        engine = Mock(side_effect=[(full, None), (truncated, None)])
        image = np.full((20, 20, 3), 255, dtype=np.uint8)
        variants = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(2)]

        with (
            patch("scan_title._prepare_ocr_variants", return_value=variants),
            patch("scan_title.get_ocr", return_value=engine),
        ):
            result = scan_image_array(image)

        self.assertEqual(result.lower().count("thence"), 2)
        self.assertIn("to the point of beginning", result.lower())

    def test_cli_crop_option_is_passed_to_image_scanner(self) -> None:
        argv = ["scan_title.py", "--crop", "0.1,0.2,0.3,0.4", "title.jpg"]
        with (
            patch("sys.argv", argv),
            patch("scan_title.scan_image", return_value="scanned text") as scan_image,
            patch("scan_title.pyperclip.copy"),
        ):
            self.assertEqual(main(), 0)

        scan_image.assert_called_once_with(
            Path("title.jpg"),
            crop_box=(0.1, 0.2, 0.3, 0.4),
        )


class FastScanTests(unittest.TestCase):
    def test_stops_after_the_first_complete_pass(self) -> None:
        def box(y: int) -> list[list[int]]:
            return [[0, y], [400, y], [400, y + 16], [0, y + 16]]

        detections = [
            (box(0), 'THENCE N. 78 DEG. 00\' 00" E., 10.11 M. TO POINT 2', 0.94),
            (box(30), 'THENCE S. 3 DEG. 13\' 00" E., 38.48 M. TO POINT 3', 0.93),
            (box(60), 'THENCE S. 78 DEG. 00\' 00" W., 10.11 M. TO POINT 4', 0.93),
            (
                box(90),
                'THENCE N. 3 DEG. 13\' 00" W., 38.48 M. TO THE POINT OF BEGINNING',
                0.92,
            ),
        ]
        engine = Mock(side_effect=[(detections, None)])
        image = np.full((20, 20, 3), 255, dtype=np.uint8)
        variants = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(4)]

        with (
            patch("scan_title._prepare_ocr_variants", return_value=variants),
            patch("scan_title.get_ocr", return_value=engine),
        ):
            result = scan_image_array(image)

        self.assertEqual(engine.call_count, 1)
        self.assertEqual(result.lower().count("thence"), 4)


class OcrEngineSettingsTests(unittest.TestCase):
    def test_engine_reads_full_resolution_pages_and_wide_lines(self) -> None:
        with (
            patch("scan_title._OCR_ENGINE", None),
            patch("scan_title.RapidOCR") as engine,
        ):
            get_ocr()

        options = engine.call_args.kwargs
        self.assertGreaterEqual(options["max_side_len"], 3000)
        self.assertEqual(options["rec_img_shape"], [3, 48, 640])
        self.assertLessEqual(options["det_limit_side_len"], 1000)


class CorrectionEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), QuietScanHandler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_correct_endpoint_uses_all_scanned_pages_as_context(self) -> None:
        text = (
            "Mun. of Ronario, Batangas; "
            "Poblacion,osario, Batangas; Municipality of Rosario"
        )
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/correct",
            data=json.dumps({"text": text}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "null"},
            method="POST",
        )

        with urlopen(request, timeout=5) as response:
            result = json.loads(response.read().decode("utf-8"))
            self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), "null")

        self.assertEqual(
            result["text"],
            "Municipality of Rosario, Batangas; "
            "Poblacion, Rosario, Batangas; Municipality of Rosario",
        )

    def test_correct_endpoint_summarizes_combined_title_pages(self) -> None:
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/correct",
            data=json.dumps({"text": SAMPLE_TITLE_OCR}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "null"},
            method="POST",
        )

        with urlopen(request, timeout=5) as response:
            result = json.loads(response.read().decode("utf-8"))

        self.assertIn("Lot 10-I-3-B | PSD-04-187374 | Rosario, Batangas", result["text"])
        self.assertNotIn("Owner:", result["text"])

    def test_correct_endpoint_returns_tabular_inference_warnings(self) -> None:
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/correct",
            data=json.dumps({"text": TABULAR_TITLE_OCR}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "null"},
            method="POST",
        )

        with urlopen(request, timeout=5) as response:
            result = json.loads(response.read().decode("utf-8"))

        self.assertIn('thence S. 72 deg. 35\' 00" W., 38.50 m.', result["text"])
        self.assertTrue(any("inferred as W" in warning for warning in result["warnings"]))

    def test_correct_endpoint_returns_encumbrances_separately(self) -> None:
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/correct",
            data=json.dumps({"text": MULTIPAGE_ETITLE_OCR}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "null"},
            method="POST",
        )

        with urlopen(request, timeout=5) as response:
            result = json.loads(response.read().decode("utf-8"))

        self.assertIn("encumbrances", result)
        self.assertEqual(len(result["encumbrances"]), 5)
        self.assertNotIn("Entry No. 12", result["text"])

    def test_scan_endpoint_applies_optional_crop_header(self) -> None:
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(encoded_ok)
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/scan",
            data=encoded.tobytes(),
            headers={
                "Content-Type": "image/jpeg",
                "Origin": "null",
                "X-Crop-Box": "0.1,0.2,0.6,0.5",
            },
            method="POST",
        )

        with patch(
            "scan_title.scan_image_array_with_details",
            return_value=(
                SAMPLE_TITLE_OCR,
                [
                    {
                        "text": 'THENCE N. 78 deg. 00\' 00" E., 10.11 m. to point 2',
                        "confidence": 0.88,
                        "box": [0.1, 0.2, 0.9, 0.25],
                    }
                ],
            ),
        ) as scan_image:
            with urlopen(request, timeout=5) as response:
                result = json.loads(response.read().decode("utf-8"))

        self.assertIn("Lot 10-I-3-B | PSD-04-187374 | Rosario, Batangas", result["text"])
        self.assertNotIn("Owner:", result["text"])
        self.assertEqual(result["raw_text"], SAMPLE_TITLE_OCR)
        self.assertEqual(result["lines"][0]["confidence"], 0.88)
        self.assertEqual(scan_image.call_args.kwargs["crop_box"], (0.1, 0.2, 0.6, 0.5))

    def test_scan_preflight_allows_crop_header(self) -> None:
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/scan",
            headers={
                "Origin": "null",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-crop-box",
            },
            method="OPTIONS",
        )

        with urlopen(request, timeout=5) as response:
            allowed_headers = response.headers.get("Access-Control-Allow-Headers", "")

        self.assertIn("X-Crop-Box", allowed_headers)

    def test_deep_read_endpoint_uses_vision_output_and_summarizes_it(self) -> None:
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(encoded_ok)
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/deep-read",
            data=encoded.tobytes(),
            headers={"Content-Type": "image/jpeg", "Origin": "null"},
            method="POST",
        )

        with patch("scan_title._deep_read_image", return_value=SAMPLE_TITLE_OCR) as deep_read:
            with urlopen(request, timeout=5) as response:
                result = json.loads(response.read().decode("utf-8"))

        self.assertEqual(deep_read.call_count, 1)
        self.assertTrue(
            np.array_equal(
                deep_read.call_args.args[0],
                cv2.imdecode(encoded, cv2.IMREAD_COLOR),
            )
        )
        self.assertIn("Lot 10-I-3-B | PSD-04-187374 | Rosario, Batangas", result["text"])
        self.assertEqual(result["raw_text"], SAMPLE_TITLE_OCR)
        self.assertIn("encumbrances", result)

    def test_deep_read_endpoint_accepts_metadata_only_pages(self) -> None:
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(encoded_ok)
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/deep-read",
            data=encoded.tobytes(),
            headers={"Content-Type": "image/jpeg", "Origin": "null"},
            method="POST",
        )
        metadata = "Page No.: 1\nLOT NO: LOT 2639-B-4-B-2-D-3-C-1\nPLAN NO: PSD-04-287291"

        with patch("scan_title._deep_read_image", return_value=metadata):
            with urlopen(request, timeout=5) as response:
                result = json.loads(response.read().decode("utf-8"))

        self.assertEqual(result["text"], metadata)
        self.assertEqual(result["encumbrances"], [])

    def test_deep_read_endpoint_accepts_memorandum_only_pages(self) -> None:
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(encoded_ok)
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/deep-read",
            data=encoded.tobytes(),
            headers={"Content-Type": "image/jpeg", "Origin": "null"},
            method="POST",
        )
        memo = "MEMORANDUM OF ENCUMBRANCES\nEntry No. 7: Right of Way."

        with patch("scan_title._deep_read_image", return_value=memo):
            with urlopen(request, timeout=5) as response:
                result = json.loads(response.read().decode("utf-8"))

        self.assertIn("MEMORANDUM OF ENCUMBRANCES", result["text"])
        self.assertEqual(result["encumbrances"][0]["entry_no"], "7")

    def test_deep_read_preflight_is_allowed(self) -> None:
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/deep-read",
            headers={
                "Origin": "null",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
            method="OPTIONS",
        )

        with urlopen(request, timeout=5) as response:
            self.assertEqual(response.status, 204)

    def test_ollama_models_endpoint_returns_local_model_catalog(self) -> None:
        catalog = {"models": [{"name": "qwen2.5vl:3b"}, {"name": "llama3.2-vision:11b"}]}
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(catalog).encode("utf-8")
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/ollama/models",
            headers={"Origin": "null"},
        )

        with patch("scan_title.urlopen", return_value=response):
            with urlopen(request, timeout=5) as result:
                data = json.loads(result.read().decode("utf-8"))
                self.assertEqual(result.headers.get("Access-Control-Allow-Origin"), "null")

        self.assertTrue(data["connected"])
        self.assertEqual(data["active_model"], "qwen2.5vl:3b")
        self.assertEqual(data["models"], ["llama3.2-vision:11b", "qwen2.5vl:3b"])

    def test_deep_read_endpoint_passes_selected_ollama_model(self) -> None:
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(encoded_ok)
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/deep-read",
            data=encoded.tobytes(),
            headers={
                "Content-Type": "image/jpeg",
                "Origin": "null",
                "X-Ollama-Model": "llama3.2-vision:11b",
            },
            method="POST",
        )

        with patch("scan_title._deep_read_image", return_value=SAMPLE_TITLE_OCR) as deep_read:
            with urlopen(request, timeout=5) as response:
                self.assertEqual(response.status, 200)

        self.assertEqual(
            deep_read.call_args.kwargs["model"],
            "llama3.2-vision:11b",
        )

    def test_export_ge_dxf_preserves_template_and_writes_ge_plot_entities(self) -> None:
        payload = {
            "drawing": {
                "vertices": [
                    {"x": 0, "y": 0},
                    {"x": 10, "y": 0},
                    {"x": 10, "y": 10},
                    {"x": 0, "y": 10},
                ],
                "labels": [
                    {"x": 5, "y": 5, "text": "LOT 2639-B-1", "height": 0.4, "isInside": True, "isLotNumber": True},
                    {"x": 5, "y": 4.2, "text": "AREA = 100 SQ.M.", "height": 0.4, "isInside": True, "isArea": True},
                    {"x": 5, "y": -3, "text": "LOT 2639-B-2 PSD-04-280248", "height": 0.4, "isAdjoining": True},
                    {"x": 0, "y": 0, "text": "1", "height": 0.32, "isPoint": True},
                ],
                "adjacentSegments": [[{"x": 0, "y": 0}, {"x": 0, "y": -3}]],
                "roadSegments": [],
                "centerSegments": [[{"x": 4, "y": 5}, {"x": 6, "y": 5}]],
            },
            "legs": [
                {"cad": "N. 90 deg. 00' E.", "dist": 10},
                {"cad": "S. 00 deg. 00' E.", "dist": 10},
                {"cad": "S. 90 deg. 00' W.", "dist": 10},
                {"cad": "N. 00 deg. 00' W.", "dist": 10},
            ],
            "metadata": {
                "planType": "SUBDIVISION",
                "claimant": "OWNER TEST",
                "urbanCode": "RURBAN",
                "barangay": "SAN JOSE",
                "municipality": "LIPA CITY",
                "province": "BATANGAS",
                "island": "LUZON",
                "surveyDate": "2026",
                "geName": "ENGINEER TEST",
                "prcId": "12345",
                "prcDate": "2026",
                "ptrNo": "54321",
                "ptrDate": "2026",
                "tin": "987654",
                "denrRegion": "CALABARZON REGION",
                "office": "Calamba City",
            },
            "tie": None,
            "lotTitle": "LOT 2639-B-1",
            "areaLabel": "AREA = 100 SQ.M.",
            "computedArea": 100,
            "scale": 200,
            "includeTechnicalTable": True,
        }
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/export-ge-dxf",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "null"},
            method="POST",
        )

        with urlopen(request, timeout=10) as response:
            content = response.read()
            self.assertEqual(response.headers.get("Content-Type"), "application/dxf")
            self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), "null")

        doc = ezdxf.read(io.StringIO(content.decode("utf-8")))
        modelspace = doc.modelspace()
        insert_names = {entity.dxf.name for entity in modelspace.query("INSERT")}
        self.assertTrue({"BL-FORM-NEW", "Logo-Pvt-00", "TdHead", "ge-tdesc"} <= insert_names)
        self.assertEqual(doc.dxfversion, "AC1032")
        self.assertEqual(doc.header["$AUNITS"], 4)
        self.assertEqual(doc.header["$LUNITS"], 2)
        self.assertEqual(doc.layers.get("LOT").dxf.color, 5)
        self.assertEqual(doc.layers.get("ADJ-LOT").dxf.color, 8)
        self.assertEqual(doc.layers.get("ADJ-LOT").dxf.linetype.upper(), "HIDDEN")
        self.assertTrue(any(entity.dxf.layer == "LOT" and entity.closed for entity in modelspace.query("LWPOLYLINE")))
        self.assertTrue(any(entity.dxf.layer == "ADJ-LOT" and entity.dxf.linetype.upper() == "HIDDEN" for entity in modelspace.query("LINE")))
        self.assertTrue(any(entity.dxf.layer == "$LOTNO" and entity.dxf.text == "LOT 2639-B-1" for entity in modelspace.query("TEXT")))
        self.assertTrue(any(entity.dxf.layer == "lot-area" and entity.dxf.text.startswith("AREA") for entity in modelspace.query("TEXT")))
        self.assertTrue(any(entity.dxf.layer == "Txt-Tab" for entity in modelspace))
        form = next(entity for entity in modelspace.query("INSERT") if entity.dxf.name == "BL-FORM-NEW")
        attributes = {attribute.dxf.tag: attribute.dxf.text for attribute in form.attribs}
        self.assertEqual(attributes["CLAIMANT"], "OWNER TEST")
        self.assertEqual(attributes["SCALE"], "200")
        self.assertEqual(attributes["REGION"], "CALABARZON REGION")
        self.assertEqual(attributes["OFFICE"], "Calamba City")

    def test_scan_endpoint_rejects_invalid_crop_header(self) -> None:
        image = np.full((20, 30, 3), 255, dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(encoded_ok)
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}/scan",
            data=encoded.tobytes(),
            headers={
                "Content-Type": "image/jpeg",
                "Origin": "null",
                "X-Crop-Box": "0.8,0.2,0.5,0.5",
            },
            method="POST",
        )

        with self.assertRaises(HTTPError) as response:
            urlopen(request, timeout=5)

        self.assertEqual(response.exception.code, 400)
        self.assertIn("must not exceed 1.0", response.exception.read().decode("utf-8"))


class SplitLegStitchingTests(unittest.TestCase):
    def test_joins_bearing_and_distance_split_across_ocr_rows(self) -> None:
        def box(y: int) -> list[list[int]]:
            return [[0, y], [400, y], [400, y + 18], [0, y + 18]]

        detections = [
            (box(10), 'THENCE N. 78 DEG. 00\' 00" E.,', 0.91),
            (box(40), "10.11 M. TO POINT 2", 0.84),
        ]

        rows = _detections_to_rows(detections)

        self.assertEqual(len(rows), 1)
        self.assertIn("THENCE", rows[0][0])
        self.assertIn("10.11", rows[0][0])
        self.assertAlmostEqual(rows[0][1], 0.84, places=2)

    def test_keeps_separate_rows_for_consecutive_complete_legs(self) -> None:
        def box(y: int) -> list[list[int]]:
            return [[0, y], [400, y], [400, y + 18], [0, y + 18]]

        detections = [
            (box(10), 'THENCE N. 78 DEG. 00\' 00" E., 10.11 M. TO POINT 2', 0.9),
            (box(40), 'THENCE S. 3 DEG. 13\' 00" E., 38.48 M. TO POINT 3', 0.9),
        ]

        rows = _detections_to_rows(detections)

        self.assertEqual(len(rows), 2)

    def test_joins_a_closing_target_wrapped_onto_the_next_row(self) -> None:
        def box(y: int) -> list[list[int]]:
            return [[0, y], [400, y], [400, y + 18], [0, y + 18]]

        detections = [
            (
                box(10),
                'THENCE N. 3 DEG. 13\' 00" W., 38.48 M. TO THE POINT OF',
                0.9,
            ),
            (box(40), "BEGINNING: CONTAINING AN AREA OF 975 SQUARE METERS.", 0.9),
        ]

        rows = _detections_to_rows(detections)

        self.assertEqual(len(rows), 1)
        self.assertIn("TO THE POINT OF BEGINNING", rows[0][0])
        self.assertIn("CONTAINING AN AREA OF 975 SQUARE METERS", rows[0][0])


class TitlePackageSelectionTests(unittest.TestCase):
    def test_ignores_memorandum_of_encumbrances_traverse(self) -> None:
        text = (
            "--- tct.pdf (Page 1) ---\n"
            + SAMPLE_TITLE_OCR
            + "\n--- tct.pdf (Page 2) ---\n"
            "MEMORANDUM OF ENCUMBRANCES\n"
            "Entry No. 2024-001: a portion is subject to a right of way, "
            'thence N. 10 deg. 00\' 00" E., 5.00 m. to point 9; '
            'thence S. 10 deg. 00\' 00" W., 5.00 m. to point 10; '
            "containing an area of 25 SQUARE METERS."
        )

        summary = summarize_title_for_plotting(text)

        self.assertEqual(summary.lower().count("thence"), 4)
        self.assertNotIn("5.00 m.", summary)
        self.assertNotIn("point 9", summary)

    def test_ignores_traverse_text_after_the_point_of_beginning(self) -> None:
        text = (
            'Beginning at a point marked "1" on plan; '
            'thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2; '
            'thence S. 3 deg. 13\' 00" E., 38.48 m. to point 3; '
            'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 4; '
            'thence N. 3 deg. 13\' 00" W., 38.48 m. to the point of beginning; '
            "MEMORANDUM OF ENCUMBRANCES: right of way "
            'thence N. 10 deg. 00\' 00" E., 5.00 m. to point 9; '
            "containing an area of 975 SQUARE METERS."
        )

        summary = summarize_title_for_plotting(text)

        self.assertEqual(summary.lower().count("thence"), 4)
        self.assertNotIn("point 9", summary)
        self.assertIn("975 SQUARE METERS", summary)

    def test_keeps_legs_that_continue_on_the_following_page(self) -> None:
        text = (
            "--- tct.pdf (Page 1) ---\n"
            'Beginning at a point marked "1" on plan;\n'
            'thence N. 78 deg. 00\' 00" E., 10.11 m. to point 2;\n'
            "--- tct.pdf (Page 2) ---\n"
            'thence S. 3 deg. 13\' 00" E., 38.48 m. to point 3;\n'
            'thence S. 78 deg. 00\' 00" W., 10.11 m. to point 4;\n'
            'thence N. 3 deg. 13\' 00" W., 38.48 m. to the point of beginning;\n'
            "containing an area of 975 SQUARE METERS."
        )

        summary = summarize_title_for_plotting(text)

        self.assertEqual(summary.lower().count("thence"), 4)
        self.assertIn("point 4", summary)


class TolerantLegParsingTests(unittest.TestCase):
    def test_accepts_then_cue_and_mts_unit(self) -> None:
        summary = summarize_title_for_plotting(
            'Beginning at a point marked "1"; '
            'then N. 45 deg. 00\' 00" E., 12.34 mts. to point 2; '
            'thence S. 45 deg. 00\' 00" W., 12.34 M. to the point of beginning; '
            "containing an area of 152.30 SQUARE METERS."
        )

        self.assertIn("12.34 m.", summary)
        self.assertIn("point 2", summary)

    def test_normalizes_comma_decimal_distance(self) -> None:
        self.assertIn(
            "12.34 m.",
            correct_title_ocr_text('thence N. 45 deg. 00\' 00" E., 12,34 m.'),
        )


if __name__ == "__main__":
    unittest.main()
