from __future__ import annotations

import re
import sys
from pathlib import Path

NEW_ADJ_AND_ROAD_BLOCK = r"""      const xsAll = polygonPts.map((p) => p.x);
      const ysAll = polygonPts.map((p) => p.y);
      const lotSpan = Math.hypot(
        Math.max(...xsAll) - Math.min(...xsAll),
        Math.max(...ysAll) - Math.min(...ysAll)
      ) || 10;
      const dividerLength = Math.max(
        1.5,
        Math.min(lotSpan * 0.22, Math.max(12 * geScale, perimeter * 0.045))
      );
      const adjacentSegments = [];
      const roadSegments = [];
      const roadSegmentOwners = new Map();
      const cornerCircles = polygonPts.map((point) => ({
        x: point.x,
        y: point.y,
        radius: geLmb ? 0.75 * geScale : 0.15
      }));

      const orientation = (a, b, c) =>
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
      const onSegment = (a, b, p) =>
        p.x >= Math.min(a.x, b.x) - 1e-9 &&
        p.x <= Math.max(a.x, b.x) + 1e-9 &&
        p.y >= Math.min(a.y, b.y) - 1e-9 &&
        p.y <= Math.max(a.y, b.y) + 1e-9;
      function segmentsIntersect(a, b, c, d) {
        const o1 = orientation(a, b, c);
        const o2 = orientation(a, b, d);
        const o3 = orientation(c, d, a);
        const o4 = orientation(c, d, b);
        if (((o1 > 1e-9 && o2 < -1e-9) || (o1 < -1e-9 && o2 > 1e-9)) &&
            ((o3 > 1e-9 && o4 < -1e-9) || (o3 < -1e-9 && o4 > 1e-9))) {
          return true;
        }
        return (
          (Math.abs(o1) <= 1e-9 && onSegment(a, b, c)) ||
          (Math.abs(o2) <= 1e-9 && onSegment(a, b, d)) ||
          (Math.abs(o3) <= 1e-9 && onSegment(c, d, a)) ||
          (Math.abs(o4) <= 1e-9 && onSegment(c, d, b))
        );
      }

      function segmentClearOfPolygon(segment, incidentEdges = new Set()) {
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
      }

      function rayClearOfPolygon(point, direction, length, cornerIndex, previousIndex) {
        const end = {
          x: point.x + direction.x * length,
          y: point.y + direction.y * length
        };
        for (const fraction of [0.08, 0.25, 0.5, 0.75, 1]) {
          if (pointInPolygon(
            point.x + direction.x * length * fraction,
            point.y + direction.y * length * fraction,
            polygonPts
          )) return false;
        }
        for (let edgeIndex = 0; edgeIndex < polygonPts.length; edgeIndex++) {
          if (edgeIndex === cornerIndex || edgeIndex === previousIndex) continue;
          if (segmentsIntersect(
            point,
            end,
            polygonPts[edgeIndex],
            polygonPts[(edgeIndex + 1) % polygonPts.length]
          )) return false;
        }
        return true;
      }

      function normalizedDirection(x, y, fallback) {
        const length = Math.hypot(x, y);
        return length > 1e-9
          ? { x: x / length, y: y / length }
          : fallback;
      }

      function resolveRoadWidth(label) {
        const m = String(label || "").match(/(\d+(?:\.\d+)?)\s*(?:M\.?|METERS?|METRES?)\s*WIDE\b/i);
        if (m) {
          const w = Number(m[1]);
          if (Number.isFinite(w) && w >= 1.5 && w <= 30) return w;
        }
        return Math.max(3.0, Math.min(9.0, Math.max(7.5 * geScale, perimeter * 0.055)));
      }

      const defaultRoadWidth = Math.max(3.0, Math.min(9.0, Math.max(7.5 * geScale, perimeter * 0.055)));
      const roadWidth = runs.reduce((w, run) => {
        if (!isRoadFeature(run.label)) return w;
        return Math.max(w, resolveRoadWidth(run.label));
      }, defaultRoadWidth);

      const winding = Math.sign(computeSignedArea(polygonPts)) || 1;
      for (let i = 0; i < legs.length; i++) {
        const previousIndex = (i - 1 + legs.length) % legs.length;
        const previousName = (adjoiningNames[previousIndex] || "").trim().toUpperCase();
        const currentName = (adjoiningNames[i] || "").trim().toUpperCase();
        if (
          !previousName || !currentName ||
          previousName === UNSTATED_ADJOINING_LABEL ||
          currentName === UNSTATED_ADJOINING_LABEL ||
          previousName === currentName
        ) continue;

        const point = vertices[i];
        const previousEdge = edgeNormals[previousIndex];
        const currentEdge = edgeNormals[i];
        const dirPrev = {
          x: previousEdge.dx / previousEdge.len,
          y: previousEdge.dy / previousEdge.len
        };
        const dirCurr = {
          x: -currentEdge.dx / currentEdge.len,
          y: -currentEdge.dy / currentEdge.len
        };
        const dirBisector = normalizedDirection(
          previousEdge.nx + currentEdge.nx,
          previousEdge.ny + currentEdge.ny,
          { x: currentEdge.nx, y: currentEdge.ny }
        );
        const straightDot =
          dirPrev.x * currentEdge.dx / currentEdge.len +
          dirPrev.y * currentEdge.dy / currentEdge.len;
        const cross =
          previousEdge.dx * currentEdge.dy -
          previousEdge.dy * currentEdge.dx;
        const isCollinear = straightDot > 0.90;
        const isConvex = cross * winding > 1e-6;
        const previousIsRoad = isRoadFeature(previousName);
        const currentIsRoad = isRoadFeature(currentName);

        // At a street intersection (two roads meeting), never poke a diagonal stub into the intersection.
        if (previousIsRoad && currentIsRoad) continue;
        // Skip sharp reflex (inward/concave) corners so stubs never stab across the lot notch.
        if (!isCollinear && !isConvex) continue;

        let directions;
        let targetLength = dividerLength;
        if (isCollinear) {
          // Two different neighbors along the same straight side -> perpendicular outward divider stub.
          directions = [dirBisector];
          if (previousIsRoad || currentIsRoad) {
            targetLength = Math.min(roadWidth, dividerLength * 1.45);
          }
        } else if (previousIsRoad && !currentIsRoad) {
          // Road-to-Lot convex corner -> extend the road frontage cleanly straight past the corner.
          directions = [dirPrev, dirBisector];
        } else if (currentIsRoad && !previousIsRoad) {
          // Lot-to-Road convex corner -> extend the road frontage cleanly backward past the corner.
          directions = [dirCurr, dirBisector];
        } else {
          // Lot-to-Lot convex corner -> symmetric outward corner bisector (avoids pinwheel spikes).
          directions = [dirBisector, dirPrev, dirCurr];
        }

        let clearDirection = directions.find((direction) =>
          rayClearOfPolygon(point, direction, targetLength, i, previousIndex)
        );
        if (!clearDirection) {
          for (const factor of [0.65, 0.4]) {
            if (rayClearOfPolygon(
              point,
              dirBisector,
              targetLength * factor,
              i,
              previousIndex
            )) {
              clearDirection = { ...dirBisector, lengthFactor: factor };
              break;
            }
          }
        }
        if (!clearDirection) continue;
        const segmentLength = targetLength * (clearDirection.lengthFactor || 1);
        adjacentSegments.push([
          point,
          {
            x: point.x + clearDirection.x * segmentLength,
            y: point.y + clearDirection.y * segmentLength
          }
        ]);
      }

      function intersectInfiniteLines(a, b, c, d) {
        const abx = b.x - a.x;
        const aby = b.y - a.y;
        const cdx = d.x - c.x;
        const cdy = d.y - c.y;
        const denominator = abx * cdy - aby * cdx;
        if (Math.abs(denominator) < 1e-9) return null;
        const t = ((c.x - a.x) * cdy - (c.y - a.y) * cdx) / denominator;
        return { x: a.x + abx * t, y: a.y + aby * t };
      }

      for (const run of runs) {
        if (!isRoadFeature(run.label)) continue;
        const runRoadWidth = resolveRoadWidth(run.label);
        const offsetSegments = run.indices.map((index) => {
          const edge = edgeNormals[index];
          const start = vertices[index];
          const end = vertices[(index + 1) % legs.length];
          return {
            index,
            start: { x: start.x + edge.nx * runRoadWidth, y: start.y + edge.ny * runRoadWidth },
            end: { x: end.x + edge.nx * runRoadWidth, y: end.y + edge.ny * runRoadWidth }
          };
        });

        for (let k = 0; k < offsetSegments.length - 1; k++) {
          const first = offsetSegments[k];
          const second = offsetSegments[k + 1];
          if ((first.index + 1) % legs.length !== second.index) continue;
          const miter = intersectInfiniteLines(
            first.start,
            first.end,
            second.start,
            second.end
          );
          const sharedCorner = vertices[second.index];
          if (miter && Math.hypot(miter.x - sharedCorner.x, miter.y - sharedCorner.y) <= runRoadWidth * 3) {
            first.end = miter;
            second.start = miter;
          }
        }

        // Only extend the far road curb past a corner when that corner is a true convex road-to-lot turn
        // (matching the near-side road extension); stop cleanly at collinear lot splits.
        const first = offsetSegments[0];
        const last = offsetSegments[offsetSegments.length - 1];
        if (first) {
          const startIdx = first.index;
          const beforeIdx = (startIdx - 1 + legs.length) % legs.length;
          const edge = edgeNormals[startIdx];
          const prevEdge = edgeNormals[beforeIdx];
          const dotStart = (prevEdge.dx / prevEdge.len) * (edge.dx / edge.len) + (prevEdge.dy / prevEdge.len) * (edge.dy / edge.len);
          const crossStart = prevEdge.dx * edge.dy - prevEdge.dy * edge.dx;
          const beforeIsRoad = isRoadFeature(adjoiningNames[beforeIdx] || "");
          if (dotStart <= 0.90 && crossStart * winding > 1e-6 && !beforeIsRoad) {
            const extendedStart = {
              x: first.start.x - (edge.dx / edge.len) * dividerLength,
              y: first.start.y - (edge.dy / edge.len) * dividerLength
            };
            if (segmentClearOfPolygon([extendedStart, first.start])) {
              first.start = extendedStart;
            }
          }
        }
        if (last) {
          const endIdx = last.index;
          const afterIdx = (endIdx + 1) % legs.length;
          const edge = edgeNormals[endIdx];
          const nextEdge = edgeNormals[afterIdx];
          const dotEnd = (edge.dx / edge.len) * (nextEdge.dx / nextEdge.len) + (edge.dy / edge.len) * (nextEdge.dy / nextEdge.len);
          const crossEnd = edge.dx * nextEdge.dy - edge.dy * nextEdge.dx;
          const afterIsRoad = isRoadFeature(adjoiningNames[afterIdx] || "");
          if (dotEnd <= 0.90 && crossEnd * winding > 1e-6 && !afterIsRoad) {
            const extendedEnd = {
              x: last.end.x + (edge.dx / edge.len) * dividerLength,
              y: last.end.y + (edge.dy / edge.len) * dividerLength
            };
            if (segmentClearOfPolygon([last.end, extendedEnd])) {
              last.end = extendedEnd;
            }
          }
        }

        for (const offsetSegment of offsetSegments) {
          const edge = edgeNormals[offsetSegment.index];
          const segment = [offsetSegment.start, offsetSegment.end];
          const segDx = segment[1].x - segment[0].x;
          const segDy = segment[1].y - segment[0].y;
          const segLen = Math.hypot(segDx, segDy);
          const dirDot = edge ? (segDx * edge.dx + segDy * edge.dy) : 1;
          if (segLen < Math.max(0.8, 1.5 * geScale) || dirDot <= 0 || !segmentClearOfPolygon(segment)) continue;
          roadSegments.push(segment);
          roadSegmentOwners.set(segment, run);
        }
      }"""


def check_js_delimiters(js_code: str) -> None:
    """Verify (), [], {} balance across JS code, strings, regexes, and nested template literals."""
    stack: list[tuple[str, int]] = []
    modes: list[str] = ["code"]
    tpl_brace_depths: list[int] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    i = 0
    n = len(js_code)
    line = 1
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = js_code[i]
        nxt = js_code[i + 1] if i + 1 < n else ""

        if ch == "\n":
            line += 1
            in_line_comment = False
            i += 1
            continue
        if in_line_comment:
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        mode = modes[-1]
        if mode in ("'", '"'):
            if ch == "\\":
                i += 2
                continue
            if ch == mode:
                modes.pop()
            i += 1
            continue
        if mode == "`":
            if ch == "\\":
                i += 2
                continue
            if ch == "`":
                modes.pop()
                i += 1
                continue
            if ch == "$" and nxt == "{":
                tpl_brace_depths.append(len(stack))
                stack.append(("{", line))
                modes.append("code")
                i += 2
                continue
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            modes.append(ch)
            i += 1
            continue
        if ch == "/":
            prev_chunk = js_code[max(0, i - 24):i].rstrip()
            if (
                not prev_chunk
                or prev_chunk[-1] in "(=:,!&|?;{[+-*~%^<>"
                or re.search(r"\b(?:return|case|throw|in|of|typeof|delete|void)$", prev_chunk)
            ):
                j = i + 1
                in_class = False
                closed = False
                while j < n and js_code[j] != "\n":
                    rc = js_code[j]
                    if rc == "\\":
                        j += 2
                        continue
                    if rc == "[":
                        in_class = True
                    elif rc == "]":
                        in_class = False
                    elif rc == "/" and not in_class:
                        j += 1
                        while j < n and js_code[j].isalpha():
                            j += 1
                        closed = True
                        break
                    j += 1
                if closed:
                    i = j
                    continue

        if ch in "([{":
            stack.append((ch, line))
        elif ch in ")]}":
            if not stack or stack[-1][0] != pairs[ch]:
                expected = stack[-1] if stack else ("<none>", 0)
                raise RuntimeError(
                    f"JS delimiter mismatch at script line {line}: unexpected '{ch}' (top of stack: {expected})"
                )
            stack.pop()
            if ch == "}" and tpl_brace_depths and len(stack) == tpl_brace_depths[-1]:
                tpl_brace_depths.pop()
                modes.pop()
        i += 1

    if stack:
        raise RuntimeError(f"Unclosed JS delimiter(s): {stack[-5:]}")
    if len(modes) != 1:
        raise RuntimeError(f"Unclosed string/template literal: {modes}")


def patch_index_html(path: Path) -> None:
    raw = path.read_text(encoding="utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")

    block_re = re.compile(
        r"^[ \t]*(?:const xsAll = polygonPts\.map|const dividerLength = Math\.max)[\s\S]*?(?=\n\n[ \t]*function labelHitsPolygon\()",
        re.MULTILINE,
    )
    text, cnt = block_re.subn(lambda _: NEW_ADJ_AND_ROAD_BLOCK, text, count=1)
    if cnt != 1:
        raise RuntimeError("Could not locate adjacentSegments/roadSegments block in index.html")

    scripts = re.findall(r"<script(?:\s+[^>]*)?>([\s\S]*?)</script>", text, re.IGNORECASE)
    for src in scripts:
        check_js_delimiters(src)

    path.write_text(text.replace("\n", nl), encoding="utf-8")
    print(f"[OK] Patched {path.name} (Symmetric Corner Bisectors + Collinear Split Stubs + Aligned Road Corridors)")


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    index_html = root / "index.html"
    if not index_html.is_file():
        print(f"[ERROR] Could not find index.html in {root.resolve()}")
        return 1
    patch_index_html(index_html)
    print("[DONE] Hard-refresh index.html (Ctrl+Shift+R).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())