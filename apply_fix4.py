from pathlib import Path
import py_compile
import shutil


def patch_file(path: Path, replacements: list[tuple[str, str, str]]) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path.resolve()}")

    backup = path.with_suffix(path.suffix + ".bak7")
    shutil.copy2(path, backup)
    text = path.read_text(encoding="utf-8")

    for label, old, new in replacements:
        if new in text:
            print(f"  [already applied] {path.name}: {label}")
            continue
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"{path.name} -> '{label}' expected 1 match, found {count}. "
                f"Backup saved at {backup.name}."
            )
        text = text.replace(old, new, 1)
        print(f"  [patched] {path.name}: {label}")

    path.write_text(text, encoding="utf-8", newline="\n")


SCAN_TITLE_PATCHES = [
    (
        "preserve 'along lines X-Y-Z' after compound compass clauses like 'on the W., & SE., along lines 4-5-6'",
        r"""        line_match = re.match(
            r"along\s+(?:the\s+)?(?:lines?|points?)\s+"
            r"(?P<lines>[0-9,\s-]+?)\s+by\b",
            clause,
            re.IGNORECASE,
        )
        by_match = re.search(r"\bby\b", clause, re.IGNORECASE)
        if not by_match:
            continue
        line_spec = re.sub(r"\s+", " ", line_match.group("lines")).strip() if line_match else ""
        adjoining = clause[by_match.end() :].strip(" ,;.:")""",
        r"""        by_match = re.search(r"\bby\b", clause, re.IGNORECASE)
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
        adjoining = re.sub(r"-{2,}", "-", clause[by_match.end() :].strip(" ,;.:"))""",
    ),
]


INDEX_PATCHES = [
    (
        "normalize repeated hyphens (e.g. PSD---358523 -> PSD-358523) in cleanAdjoiningName",
        r"""      const orderedPlanRefs = planRefs.map((ref) => ref.replace(/\s*[-–—]\s*/g, "-"));""",
        r"""      const orderedPlanRefs = planRefs.map((ref) => ref.replace(/\s*[-–—]+\s*/g, "-"));""",
    ),
    (
        "match compound compass clauses like 'on the W., & SE., along lines 4-5-6' in mapAdjoiningLotsToLegs",
        r"""      const boundClauseRegex = new RegExp(
        `\\b(?:(?:bounded|bound)\\s+(?:on|to)|on)\\s+(?:the\\s+)?(${COMPASS_DIRECTION_PATTERN})\\b\\s*(?:side|boundary)?\\.?\\s*(?:,?\\s*along\\s+(?:the\\s+)?(?:lines?|points?)\\s*(?:from\\s+)?(?:point\\s*)?([0-9,\\s\\-toand]+?)\\s*)?(?:\\s*,?\\s*(?:(?:which\\s+)?is\\s+bounded\\s+by|\\bbounded\\s+by\\b|\\bbordered\\s+by\\b|\\badjoined\\s+by\\b|\\badjacent\\s+to\\b|\\badjoining\\b|\\babutting\\b|\\bby\\b|\\bwith\\b|\\bis\\b|\\bof\\b)|\\s*[:,])\\s*(.+)$`,
        "i"
      );""",
        r"""      const boundClauseRegex = new RegExp(
        `\\b(?:(?:bounded|bound)\\s+(?:on|to)|on)\\s+(?:the\\s+)?(${COMPASS_DIRECTION_PATTERN})\\b\\s*(?:side|boundary)?\\.?\\s*(?:,?\\s*(?:&|and)\\s+(?:the\\s+)?${COMPASS_DIRECTION_PATTERN}\\b\\s*(?:side|boundary)?\\.?\\s*)*(?:,?\\s*along\\s+(?:the\\s+)?(?:lines?|points?)\\s*(?:from\\s+)?(?:point\\s*)?([0-9,\\s\\-toand]+?)\\s*)?(?:\\s*,?\\s*(?:(?:which\\s+)?is\\s+bounded\\s+by|\\bbounded\\s+by\\b|\\bbordered\\s+by\\b|\\badjoined\\s+by\\b|\\badjacent\\s+to\\b|\\badjoining\\b|\\babutting\\b|\\bby\\b|\\bwith\\b|\\bis\\b|\\bof\\b)|\\s*[:,])\\s*(.+)$`,
        "i"
      );""",
    ),
    (
        "check entire segment (endpoints + samples) in segmentClearOfPolygon so dashed lines never stab into the lot",
        r"""      function segmentClearOfPolygon(segment, incidentEdges = new Set()) {
        const [start, end] = segment;
        const midpoint = {
          x: (start.x + end.x) / 2,
          y: (start.y + end.y) / 2
        };
        if (pointInPolygon(midpoint.x, midpoint.y, polygonPts)) return false;
        for (let edgeIndex = 0; edgeIndex < polygonPts.length; edgeIndex++) {
          if (incidentEdges.has(edgeIndex)) continue;
          if (segmentsIntersect(
            start,
            end,
            polygonPts[edgeIndex],
            polygonPts[(edgeIndex + 1) % polygonPts.length]
          )) return false;
        }
        return true;
      }""",
        r"""      function segmentClearOfPolygon(segment, incidentEdges = new Set()) {
        const [start, end] = segment;
        for (const t of [0, 0.15, 0.35, 0.5, 0.65, 0.85, 1]) {
          const px = start.x + (end.x - start.x) * t;
          const py = start.y + (end.y - start.y) * t;
          if (pointInPolygon(px, py, polygonPts)) return false;
        }
        for (let edgeIndex = 0; edgeIndex < polygonPts.length; edgeIndex++) {
          if (incidentEdges.has(edgeIndex)) continue;
          if (segmentsIntersect(
            start,
            end,
            polygonPts[edgeIndex],
            polygonPts[(edgeIndex + 1) % polygonPts.length]
          )) return false;
        }
        return true;
      }""",
    ),
    (
        "never exempt neighbor polygon edges when validating offset road dashed lines",
        r"""        const first = offsetSegments[0];
        const last = offsetSegments[offsetSegments.length - 1];
        if (first) {
          const edge = edgeNormals[first.index];
          const extendedStart = {
            x: first.start.x - edge.dx / edge.len * dividerLength,
            y: first.start.y - edge.dy / edge.len * dividerLength
          };
          const incidents = new Set([
            first.index,
            (first.index - 1 + legs.length) % legs.length,
            (first.index + 1) % legs.length
          ]);
          if (segmentClearOfPolygon([extendedStart, first.start], incidents)) {
            first.start = extendedStart;
          }
        }
        if (last) {
          const edge = edgeNormals[last.index];
          const extendedEnd = {
            x: last.end.x + edge.dx / edge.len * dividerLength,
            y: last.end.y + edge.dy / edge.len * dividerLength
          };
          const incidents = new Set([
            last.index,
            (last.index - 1 + legs.length) % legs.length,
            (last.index + 1) % legs.length
          ]);
          if (segmentClearOfPolygon([last.end, extendedEnd], incidents)) {
            last.end = extendedEnd;
          }
        }

        for (const offsetSegment of offsetSegments) {
          const incidentEdges = new Set([
            offsetSegment.index,
            (offsetSegment.index - 1 + legs.length) % legs.length,
            (offsetSegment.index + 1) % legs.length
          ]);
          const segment = [offsetSegment.start, offsetSegment.end];
          if (!segmentClearOfPolygon(segment, incidentEdges)) continue;
          roadSegments.push(segment);
          roadSegmentOwners.set(segment, run);
        }""",
        r"""        const first = offsetSegments[0];
        const last = offsetSegments[offsetSegments.length - 1];
        if (first) {
          const edge = edgeNormals[first.index];
          const extendedStart = {
            x: first.start.x - edge.dx / edge.len * dividerLength,
            y: first.start.y - edge.dy / edge.len * dividerLength
          };
          if (segmentClearOfPolygon([extendedStart, first.start])) {
            first.start = extendedStart;
          }
        }
        if (last) {
          const edge = edgeNormals[last.index];
          const extendedEnd = {
            x: last.end.x + edge.dx / edge.len * dividerLength,
            y: last.end.y + edge.dy / edge.len * dividerLength
          };
          if (segmentClearOfPolygon([last.end, extendedEnd])) {
            last.end = extendedEnd;
          }
        }

        for (const offsetSegment of offsetSegments) {
          const segment = [offsetSegment.start, offsetSegment.end];
          const segLen = Math.hypot(segment[1].x - segment[0].x, segment[1].y - segment[0].y);
          if (segLen < 0.5 || !segmentClearOfPolygon(segment)) continue;
          roadSegments.push(segment);
          roadSegmentOwners.set(segment, run);
        }""",
    ),
    (
        "clamp shiftLabelAlongEdge so road & adjoining labels never drift far past their own blue line",
        r"""      function shiftLabelAlongEdge(lbl, awayFrom, distance) {
        const edge = edgeNormals[lbl.edgeIndex];
        const tx = edge.dx / edge.len;
        const ty = edge.dy / edge.len;
        const projection = (lbl.x - awayFrom.x) * tx + (lbl.y - awayFrom.y) * ty;
        const sign = projection < 0 ? -1 : 1;
        lbl.x += tx * sign * distance;
        lbl.y += ty * sign * distance;
      }""",
        r"""      function clampAdjoiningLabelToEdge(lbl) {
        if (!lbl || !lbl.isAdjoining || !Number.isInteger(lbl.edgeIndex)) return;
        const edge = edgeNormals[lbl.edgeIndex];
        if (!edge) return;
        const tx = edge.dx / edge.len;
        const ty = edge.dy / edge.len;
        const nx = lbl.outNx;
        const ny = lbl.outNy;
        const relX = lbl.x - lbl.anchorX;
        const relY = lbl.y - lbl.anchorY;
        const maxAlong = Math.max(0.5, edge.len * 0.42);
        const along = Math.max(-maxAlong, Math.min(maxAlong, relX * tx + relY * ty));
        const minOut = lbl.isRoadAdjoining ? Math.max(1.2, lbl.height * 0.9) : Math.max(0.6, lbl.height * 0.9);
        const maxOut = lbl.isRoadAdjoining ? Math.max(roadWidth - 0.6, 4.4) : Math.max(6, lbl.height * 4.5 + offset * 1.5);
        const out = Math.max(minOut, Math.min(maxOut, relX * nx + relY * ny));
        lbl.x = lbl.anchorX + tx * along + nx * out;
        lbl.y = lbl.anchorY + ty * along + ny * out;
      }

      function shiftLabelAlongEdge(lbl, awayFrom, distance) {
        const edge = edgeNormals[lbl.edgeIndex];
        const tx = edge.dx / edge.len;
        const ty = edge.dy / edge.len;
        const projection = (lbl.x - awayFrom.x) * tx + (lbl.y - awayFrom.y) * ty;
        const sign = projection < 0 ? -1 : 1;
        lbl.x += tx * sign * distance;
        lbl.y += ty * sign * distance;
        clampAdjoiningLabelToEdge(lbl);
      }""",
    ),
    (
        "run clean-fit search for road labels too so they pick the longest clear road edge instead of a concave corner",
        r"""            if (isRoad) {
              chosenPlacement = {
                x: midX + outNx * snugOutDistance,
                y: midY + outNy * snugOutDistance,
                height: baseFittedHeight,
                angle,
                anchorX: midX,
                anchorY: midY,
                outNx,
                outNy,
                edgeIndex: edgeIdx
              };
              break;
            }

            // Never flip outNx/outNy inward: search along the true outward side & edge tangent for a clean fit.
            for (const hScale of [1.0, 0.9, 0.78, 0.68]) {
              const tryHeight = Math.max(0.35, baseFittedHeight * hScale);
              for (const outMult of [1.0, 1.35, 1.75, 2.2]) {
                const tryOut = Math.max(tryHeight * 1.8, snugOutDistance * outMult);
                for (const slide of [0, 0.12, -0.12, 0.24, -0.24, 0.35, -0.35]) {
                  const px = midX + tx * (edge.len * slide) + outNx * tryOut;
                  const py = midY + ty * (edge.len * slide) + outNy * tryOut;
                  const probe = { x: px, y: py, height: tryHeight, angle, text: adjText, textLines };
                  if (!labelHitsPolygon(probe, polygonPts, 1.15)) {""",
        r"""            // Never flip outNx/outNy inward: search along the true outward side & edge tangent for a clean fit (for roads too).
            const outMultipliers = isRoad ? [1.0, 0.85, 1.15] : [1.0, 1.35, 1.75, 2.2];
            for (const hScale of [1.0, 0.9, 0.78, 0.68]) {
              const tryHeight = Math.max(0.35, baseFittedHeight * hScale);
              for (const outMult of outMultipliers) {
                const tryOut = isRoad
                  ? Math.max(tryHeight * 0.95, Math.min(roadWidth - tryHeight * 0.7, snugOutDistance * outMult))
                  : Math.max(tryHeight * 1.8, snugOutDistance * outMult);
                for (const slide of [0, 0.12, -0.12, 0.24, -0.24, 0.35, -0.35]) {
                  const px = midX + tx * (edge.len * slide) + outNx * tryOut;
                  const py = midY + ty * (edge.len * slide) + outNy * tryOut;
                  const probe = { x: px, y: py, height: tryHeight, angle, text: adjText, textLines };
                  if (!labelHitsPolygon(probe, polygonPts, 1.15)) {""",
    ),
    (
        "keep adjoining labels tethered to their own blue edge during collision passes",
        r"""              lbl.x = resolved.x;
              lbl.y = resolved.y;
              moved = true;
            }
          }""",
        r"""              lbl.x = resolved.x;
              lbl.y = resolved.y;
              clampAdjoiningLabelToEdge(lbl);
              moved = true;
            }
            if (lbl.isAdjoining) clampAdjoiningLabelToEdge(lbl);
          }""",
    ),
]


def main() -> int:
    patch_file(Path("scan_title.py"), SCAN_TITLE_PATCHES)
    patch_file(Path("index.html"), INDEX_PATCHES)
    py_compile.compile("scan_title.py", doraise=True)
    print("\nDone! Both scan_title.py and index.html updated and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())