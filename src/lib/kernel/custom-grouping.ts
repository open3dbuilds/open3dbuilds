// Shared grouping & profile-classification helpers for CustomAssemblySpec.
// Used identically by the Manifold-3D preview runtime (dsl-runtime.ts) and the
// OpenCASCADE analytic B-Rep STEP exporter (export-step-brep.ts) so preview solids,
// 3MF print-bed parts, and exported STEP bodies always match 1:1.

import type { CustomAssemblySpec, CustomPrimitiveSpec, MaterialKind } from "@/workers/protocol";

const NON_PRINTABLE_MATERIALS = new Set<MaterialKind>([
  "aluminum",
  "brass",
  "ceramic",
  "wood",
  "rubber",
  "acrylic",
]);

/**
 * Tokens in a primitive's name/id that usually indicate a separate, detachable, or moving
 * component (so auto-fusion will not weld a lid shut onto a box base when partGroup is omitted).
 */
const DETACHABLE_PART_RE =
  /\b(lid|cover|cap|door|drawer|plug|stopper|slider|lever|gear|wheel|pin|screw|bolt|nut|weight|insert|clip|latch|hinge|knob|button|tray)\b/i;

function makeTransformMatrix16(
  tx: number,
  ty: number,
  tz: number,
  rxDeg = 0,
  ryDeg = 0,
  rzDeg = 0,
): Float32Array {
  const rx = (rxDeg * Math.PI) / 180;
  const ry = (ryDeg * Math.PI) / 180;
  const rz = (rzDeg * Math.PI) / 180;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  const m = new Float32Array(16);
  m[0] = cy * cz;
  m[1] = cz * sx * sy + cx * sz;
  m[2] = -cx * cz * sy + sx * sz;
  m[3] = 0;

  m[4] = -cy * sz;
  m[5] = cx * cz - sx * sy * sz;
  m[6] = cz * sx + cx * sy * sz;
  m[7] = 0;

  m[8] = sy;
  m[9] = -cy * sx;
  m[10] = cx * cy;
  m[11] = 0;

  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
  m[15] = 1;
  return m;
}

/** Computes a conservative world AABB for a centered primitive with rotation & translation. */
export function estimatePrimWorldBBox(
  prim: CustomPrimitiveSpec,
  scaleFactor: number,
): [number, number, number, number, number, number] {
  let minLx = -Math.max(0.5, (prim.size[0] || 20) * scaleFactor) * 0.5;
  let maxLx = -minLx;
  let minLy = -Math.max(0.5, (prim.size[1] || 20) * scaleFactor) * 0.5;
  let maxLy = -minLy;
  let minLz = -Math.max(0.5, (prim.size[2] || 20) * scaleFactor) * 0.5;
  let maxLz = -minLz;

  if (prim.kind === "cone") {
    const r = Math.max(maxLx, maxLy);
    minLx = minLy = -r;
    maxLx = maxLy = r;
  } else if (prim.kind === "extrude_polygon" && prim.profile2d && prim.profile2d.length >= 3) {
    minLx = Math.min(...prim.profile2d.map((p) => p[0] * scaleFactor));
    maxLx = Math.max(...prim.profile2d.map((p) => p[0] * scaleFactor));
    minLy = Math.min(...prim.profile2d.map((p) => p[1] * scaleFactor));
    maxLy = Math.max(...prim.profile2d.map((p) => p[1] * scaleFactor));
  } else if (prim.kind === "revolve_profile" && prim.profile2d && prim.profile2d.length >= 2) {
    const maxR = Math.max(...prim.profile2d.map((p) => Math.abs(p[0]) * scaleFactor));
    const zs = prim.profile2d.map((p) => p[1] * scaleFactor);
    const halfH = Math.max(0.5, (Math.max(...zs) - Math.min(...zs)) * 0.5);
    minLx = minLy = -maxR;
    maxLx = maxLy = maxR;
    minLz = -halfH;
    maxLz = halfH;
  }

  const [px, py, pz] = prim.position;
  const [rx, ry, rz] = prim.rotationDeg ?? [0, 0, 0];
  const m = makeTransformMatrix16(px * scaleFactor, py * scaleFactor, pz * scaleFactor, rx, ry, rz);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const x of [minLx, maxLx]) {
    for (const y of [minLy, maxLy]) {
      for (const z of [minLz, maxLz]) {
        const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
        const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
        const wz = m[2] * x + m[6] * y + m[10] * z + m[14];
        if (wx < minX) minX = wx;
        if (wy < minY) minY = wy;
        if (wz < minZ) minZ = wz;
        if (wx > maxX) maxX = wx;
        if (wy > maxY) maxY = wy;
        if (wz > maxZ) maxZ = wz;
      }
    }
  }
  return [minX, minY, minZ, maxX, maxY, maxZ];
}

export function bboxesOverlap(
  a: [number, number, number, number, number, number],
  b: [number, number, number, number, number, number],
  pad = 0.05,
): boolean {
  return (
    a[0] <= b[3] + pad &&
    a[3] >= b[0] - pad &&
    a[1] <= b[4] + pad &&
    a[4] >= b[1] - pad &&
    a[2] <= b[5] + pad &&
    a[5] >= b[2] - pad
  );
}

export function unionBBoxes(
  boxes: Array<[number, number, number, number, number, number]>,
): [number, number, number, number, number, number] {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity;
  let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (const b of boxes) {
    if (b[0] < x0) x0 = b[0];
    if (b[1] < y0) y0 = b[1];
    if (b[2] < z0) z0 = b[2];
    if (b[3] > x1) x1 = b[3];
    if (b[4] > y1) y1 = b[4];
    if (b[5] > z1) z1 = b[5];
  }
  return [x0, y0, z0, x1, y1, z1];
}

export interface GroupedAdditivePart {
  groupId: string;
  name: string;
  partGroup?: string;
  colorHex: string;
  material: MaterialKind;
  primitives: CustomPrimitiveSpec[];
  primitiveIds: Set<string>;
  bbox: [number, number, number, number, number, number];
}

function normGroup(g?: string): string {
  return (g ?? "").trim().toLowerCase();
}

function detachableTag(prim: CustomPrimitiveSpec): string | null {
  const m = `${prim.id} ${prim.name}`.match(DETACHABLE_PART_RE);
  return m ? m[1].toLowerCase() : null;
}

/**
 * Groups `"add"` primitives that belong to the same monolithic 3D-printed body so they are
 * boolean-unioned into ONE single solid before cutouts, 3MF bed nesting, overlap checks, and
 * STEP export.
 *
 * 1. Primitives sharing an explicit `partGroup` are always fused together.
 * 2. When `partGroup` is omitted, touching/overlapping printable primitives of the same
 *    material & color are auto-fused unless one is explicitly named as a separate detachable
 *    part (e.g. a lid, cover, cap, drawer, or hardware insert).
 */
export function groupAdditivePrimitives(
  addPrims: CustomPrimitiveSpec[],
  scaleFactor: number,
): GroupedAdditivePart[] {
  const n = addPrims.length;
  if (n === 0) return [];

  const bboxes = addPrims.map((p) => estimatePrimWorldBBox(p, scaleFactor));
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x: number): number => {
    let r = x;
    while (parent[r] !== r) r = parent[r];
    let c = x;
    while (c !== r) {
      const next = parent[c];
      parent[c] = r;
      c = next;
    }
    return r;
  };
  const union = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  for (let i = 0; i < n; i++) {
    const pi = addPrims[i];
    const gi = normGroup(pi.partGroup);
    const mi: MaterialKind = pi.material ?? "pla";
    const ci = (pi.colorHex || "#c4694b").trim().toLowerCase();
    const di = detachableTag(pi);

    for (let j = i + 1; j < n; j++) {
      const pj = addPrims[j];
      const gj = normGroup(pj.partGroup);

      // Rule 1: Explicit partGroup
      if (gi && gj) {
        if (gi === gj) union(i, j);
        continue;
      }
      // If one explicitly declared a partGroup and the other didn't, only merge if neither
      // clashes in material/color/detachable role and they physically touch.
      const mj: MaterialKind = pj.material ?? "pla";
      if (mi !== mj) continue;
      if (NON_PRINTABLE_MATERIALS.has(mi)) continue;

      const cj = (pj.colorHex || "#c4694b").trim().toLowerCase();
      if (ci !== cj) continue;

      const dj = detachableTag(pj);
      if (di !== dj) continue;

      // Require physical contact or overlap (0.2 mm weld tolerance for flush-mating bosses/flanges)
      if (bboxesOverlap(bboxes[i], bboxes[j], 0.2)) {
        union(i, j);
      }
    }
  }

  // Preserve original primitive declaration order for deterministic part lists
  const buckets = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    let arr = buckets.get(root);
    if (!arr) {
      arr = [];
      buckets.set(root, arr);
    }
    arr.push(i);
  }

  const groups: GroupedAdditivePart[] = [];
  for (const idxs of buckets.values()) {
    const prims = idxs.map((i) => addPrims[i]);
    const explicitGroup = prims.find((p) => normGroup(p.partGroup))?.partGroup?.trim();
    // Pick the largest-volume-bbox primitive as the representative name if no explicit partGroup
    let primary = prims[0];
    let bestVol = -1;
    for (const i of idxs) {
      const b = bboxes[i];
      const v = Math.max(0, b[3] - b[0]) * Math.max(0, b[4] - b[1]) * Math.max(0, b[5] - b[2]);
      if (v > bestVol) {
        bestVol = v;
        primary = addPrims[i];
      }
    }
    const groupId = explicitGroup
      ? explicitGroup.replace(/[^a-zA-Z0-9_-]+/g, "_")
      : primary.id;
    const prettyGroupName = explicitGroup
      ? explicitGroup
          .replace(/[_-]+/g, " ")
          .replace(/\b\w/g, (c) => c.toUpperCase())
      : primary.name;

    groups.push({
      groupId,
      name: prims.length > 1 && explicitGroup ? prettyGroupName : primary.name,
      partGroup: explicitGroup,
      colorHex: primary.colorHex || "#c4694b",
      material: primary.material ?? "pla",
      primitives: prims,
      primitiveIds: new Set(prims.map((p) => p.id)),
      bbox: unionBBoxes(idxs.map((i) => bboxes[i])),
    });
  }

  return groups;
}

export interface ClassifiedRevolveProfile {
  /**
   * - `closed_off_axis`: hollow cross-section polygon in the r > 0 half-plane (close directly, never connect to r=0)
   * - `closed_on_axis`: hollow or solid polygon whose start and end already touch r=0 (close along axis)
   * - `open_solid`: monotonic open silhouette from bottom to top (cap to r=0 at start & end)
   */
  mode: "closed_off_axis" | "closed_on_axis" | "open_solid";
  /** Centered (r, z) points in mm (midZ = 0). */
  points: Array<[number, number]>;
}

/**
 * Classifies a 2D `[radius, z]` revolve profile so hollow walls (vases, cups, rings) stay
 * genuinely hollow in both the live Manifold mesh and OpenCASCADE analytic B-Rep STEP.
 */
export function classifyRevolveProfile(
  rawProfile: Array<[number, number]>,
  scaleFactor: number,
): ClassifiedRevolveProfile | null {
  const scaled: Array<[number, number]> = [];
  for (const [r, z] of rawProfile) {
    const pt: [number, number] = [Math.max(0, r * scaleFactor), z * scaleFactor];
    if (
      scaled.length === 0 ||
      Math.hypot(pt[0] - scaled[scaled.length - 1][0], pt[1] - scaled[scaled.length - 1][1]) > 1e-4
    ) {
      scaled.push(pt);
    }
  }
  if (scaled.length < 2) return null;

  const minZ = Math.min(...scaled.map((p) => p[1]));
  const maxZ = Math.max(...scaled.map((p) => p[1]));
  const midZ = (minZ + maxZ) * 0.5;
  const pts: Array<[number, number]> = scaled.map(([r, z]) => [r, z - midZ]);

  const first = pts[0];
  const last = pts[pts.length - 1];
  const endpointsClose = Math.hypot(first[0] - last[0], first[1] - last[1]) <= 0.5;
  if (endpointsClose && pts.length > 3) {
    pts.pop();
  }
  const endPt = pts[pts.length - 1];

  const startsOnAxis = first[0] <= 0.25;
  const endsOnAxis = endPt[0] <= 0.25;

  // Detect Z reversal (e.g. outer wall going up, inner wall coming back down)
  let sawUp = false;
  let sawDown = false;
  for (let i = 1; i < pts.length; i++) {
    const dz = pts[i][1] - pts[i - 1][1];
    if (dz > 0.5) sawUp = true;
    if (dz < -0.5) sawDown = true;
  }
  const hasZReversal = sawUp && sawDown;

  // Also recognize closed off-axis rings whose implied closing edge is the only return leg in Z
  // (e.g. a 4+ corner ring starting at any corner with flat horizontal bottom and top edges).
  let hasOppositeHorizontalCaps = false;
  if (pts.length >= 4) {
    const firstDr = pts[1][0] - pts[0][0];
    const firstDz = pts[1][1] - pts[0][1];
    const lastDr = endPt[0] - pts[pts.length - 2][0];
    const lastDz = endPt[1] - pts[pts.length - 2][1];
    const isHorizontalCap = (dr: number, dz: number) =>
      Math.abs(dr) > 0.25 && Math.abs(dz) <= 0.05 && Math.abs(dz) < Math.abs(dr) * 0.1;
    hasOppositeHorizontalCaps =
      isHorizontalCap(firstDr, firstDz) &&
      isHorizontalCap(lastDr, lastDz) &&
      firstDr * lastDr < 0 &&
      Math.abs(endPt[1] - first[1]) > 0.25;
  }

  // Case 1: Both endpoints lie on the Z axis (e.g. hollow cup with solid bottom touching r=0)
  if (startsOnAxis && endsOnAxis && pts.length >= 3) {
    const snapped = pts.map(([r, z], idx): [number, number] => [
      idx === 0 || idx === pts.length - 1 ? 0 : Math.max(0.05, r),
      z,
    ]);
    return { mode: "closed_on_axis", points: snapped };
  }

  // Case 2: Self-closed or folding wall loop whose endpoints stay off-axis (hollow vase/ring)
  if (
    pts.length >= 3 &&
    !startsOnAxis &&
    !endsOnAxis &&
    (endpointsClose || hasZReversal || hasOppositeHorizontalCaps)
  ) {
    const clamped = pts.map(([r, z]): [number, number] => [Math.max(0.1, r), z]);
    return { mode: "closed_off_axis", points: clamped };
  }

  // Case 3: Folding loop where exactly ONE endpoint touches the axis (e.g. starts at outer base, ends at inner floor center)
  if (pts.length >= 3 && hasZReversal && (startsOnAxis !== endsOnAxis)) {
    const out: Array<[number, number]> = pts.map(([r, z]): [number, number] => [r <= 0.25 ? 0 : r, z]);
    if (!startsOnAxis) out.unshift([0, out[0][1]]);
    if (!endsOnAxis) out.push([0, out[out.length - 1][1]]);
    return { mode: "closed_on_axis", points: out };
  }

  // Case 4: Monotonic open silhouette (solid knob, boss, tapered cylinder)
  const clamped = pts.map(([r, z]): [number, number] => [Math.max(0.05, r), z]);
  return { mode: "open_solid", points: clamped };
}

/**
 * Zero-eval recursive-descent arithmetic evaluator for parametric CAD expressions
 * (`+`, `-`, `*`, `/`, unary `-`, parentheses, numeric literals, and `spec.params` variables).
 * Returns `fallback` on any syntax error, division by zero, or unknown identifier.
 */
export function evalParamExpr(expr: string, vars: Record<string, number>, fallback: number): number {
  const src = expr.trim();
  if (!src) return fallback;
  let pos = 0;

  const skipWs = () => {
    while (pos < src.length && /\s/.test(src[pos])) pos++;
  };

  const parseAddSub = (): number => {
    let left = parseMulDiv();
    while (true) {
      skipWs();
      if (src[pos] === "+") {
        pos++;
        left += parseMulDiv();
      } else if (src[pos] === "-") {
        pos++;
        left -= parseMulDiv();
      } else {
        break;
      }
    }
    return left;
  };

  const parseMulDiv = (): number => {
    let left = parseUnary();
    while (true) {
      skipWs();
      if (src[pos] === "*") {
        pos++;
        left *= parseUnary();
      } else if (src[pos] === "/") {
        pos++;
        const right = parseUnary();
        if (Math.abs(right) < 1e-9) return NaN;
        left /= right;
      } else {
        break;
      }
    }
    return left;
  };

  const parseUnary = (): number => {
    skipWs();
    if (src[pos] === "+") {
      pos++;
      return parseUnary();
    }
    if (src[pos] === "-") {
      pos++;
      return -parseUnary();
    }
    return parsePrimary();
  };

  const parsePrimary = (): number => {
    skipWs();
    if (src[pos] === "(") {
      pos++;
      const v = parseAddSub();
      skipWs();
      if (src[pos] !== ")") return NaN;
      pos++;
      return v;
    }
    const numMatch = /^[0-9]+(?:\.[0-9]+)?/.exec(src.slice(pos));
    if (numMatch) {
      pos += numMatch[0].length;
      return Number(numMatch[0]);
    }
    const idMatch = /^[a-zA-Z_][a-zA-Z0-9_]*/.exec(src.slice(pos));
    if (idMatch) {
      pos += idMatch[0].length;
      const name = idMatch[0];
      if (Object.prototype.hasOwnProperty.call(vars, name)) {
        return vars[name];
      }
      return NaN;
    }
    return NaN;
  };

  const result = parseAddSub();
  skipWs();
  if (pos !== src.length || !Number.isFinite(result)) return fallback;
  return result;
}

/**
 * Resolves `sizeExpr`/`positionExpr`, expands `repeat` linear/polar patterns, and lowers
 * built-in mechanical library kinds (`bolt_pattern`, `vent_grille`, `pcb_standoff`) into
 * concrete primitives so Manifold preview and OpenCASCADE analytic STEP stay 100% identical.
 */
export function expandCustomSpec(
  spec: CustomAssemblySpec,
  liveParams: Record<string, number>,
): CustomPrimitiveSpec[] {
  const vars: Record<string, number> = {};
  for (const def of spec.params ?? []) {
    vars[def.key] = def.value;
  }
  for (const [k, v] of Object.entries(liveParams)) {
    if (typeof v === "number" && Number.isFinite(v)) vars[k] = v;
  }

  const expanded: CustomPrimitiveSpec[] = [];
  const repeatedIdMap = new Map<string, string[]>();

  for (const rawPrim of spec.primitives) {
    const rawSize = rawPrim.size ?? [20, 20, 20];
    const rawPos = rawPrim.position ?? [0, 0, 0];
    const resolvedSize: [number, number, number] = [
      rawPrim.sizeExpr ? evalParamExpr(rawPrim.sizeExpr[0], vars, rawSize[0]) : rawSize[0],
      rawPrim.sizeExpr ? evalParamExpr(rawPrim.sizeExpr[1], vars, rawSize[1]) : rawSize[1],
      rawPrim.sizeExpr ? evalParamExpr(rawPrim.sizeExpr[2], vars, rawSize[2]) : rawSize[2],
    ];
    const resolvedPos: [number, number, number] = [
      rawPrim.positionExpr ? evalParamExpr(rawPrim.positionExpr[0], vars, rawPos[0]) : rawPos[0],
      rawPrim.positionExpr ? evalParamExpr(rawPrim.positionExpr[1], vars, rawPos[1]) : rawPos[1],
      rawPrim.positionExpr ? evalParamExpr(rawPrim.positionExpr[2], vars, rawPos[2]) : rawPos[2],
    ];

    const basePrim: CustomPrimitiveSpec = {
      ...rawPrim,
      size: resolvedSize,
      position: resolvedPos,
    };

    const repeatCount = Math.max(1, Math.min(36, Math.round(rawPrim.repeat?.count ?? 1)));
    const offset = rawPrim.repeat?.offsetMm ?? [0, 0, 0];
    const stepDeg = rawPrim.repeat?.angleDeg ?? 0;
    const expandedIdsForBase: string[] = [];

    for (let k = 0; k < repeatCount; k++) {
      const angRad = ((stepDeg * k) * Math.PI) / 180;
      const cosA = Math.cos(angRad);
      const sinA = Math.sin(angRad);
      const bx = basePrim.position[0] + offset[0] * k;
      const by = basePrim.position[1] + offset[1] * k;
      const bz = basePrim.position[2] + offset[2] * k;
      const px = stepDeg !== 0 ? bx * cosA - by * sinA : bx;
      const py = stepDeg !== 0 ? bx * sinA + by * cosA : by;
      const pz = bz;
      const rot: [number, number, number] = [
        basePrim.rotationDeg?.[0] ?? 0,
        basePrim.rotationDeg?.[1] ?? 0,
        (basePrim.rotationDeg?.[2] ?? 0) + stepDeg * k,
      ];
      const suffix = repeatCount > 1 ? `__r${k}` : "";
      const instId = `${basePrim.id}${suffix}`;
      if (repeatCount > 1) expandedIdsForBase.push(instId);
      const inst: CustomPrimitiveSpec = {
        ...basePrim,
        id: instId,
        name: repeatCount > 1 ? `${basePrim.name} #${k + 1}` : basePrim.name,
        position: [px, py, pz],
        rotationDeg: rot,
        repeat: undefined,
      };

      // Lower built-in mechanical library primitives
      if (inst.kind === "bolt_pattern") {
        const holeDia = Math.max(1, inst.holeDiameter ?? 4);
        const holeCount = Math.max(2, Math.min(24, Math.round(inst.holeCount ?? 4)));
        const mode = inst.patternMode ?? "rect";
        const spanX = Math.max(2, inst.size[0]);
        const spanY = Math.max(2, inst.size[1]);
        const hZ = Math.max(2, inst.size[2]);
        const localPts: Array<[number, number]> = [];
        if (mode === "circle") {
          const rad = spanX * 0.5;
          for (let h = 0; h < holeCount; h++) {
            const a = (h / holeCount) * Math.PI * 2;
            localPts.push([Math.cos(a) * rad, Math.sin(a) * rad]);
          }
        } else {
          // Rectangular 4-corner or 2-row pattern
          const cols = Math.max(2, Math.ceil(holeCount / 2));
          const rows = holeCount <= 2 ? 1 : 2;
          for (let r = 0; r < rows; r++) {
            const ly = rows === 1 ? 0 : (r === 0 ? -spanY * 0.5 : spanY * 0.5);
            for (let c = 0; c < cols; c++) {
              if (localPts.length >= holeCount) break;
              const lx = cols === 1 ? 0 : -spanX * 0.5 + (spanX * c) / (cols - 1);
              localPts.push([lx, ly]);
            }
          }
        }
        const m = makeTransformMatrix16(px, py, pz, rot[0], rot[1], rot[2]);
        localPts.forEach(([lx, ly], hi) => {
          const wx = m[0] * lx + m[4] * ly + m[12];
          const wy = m[1] * lx + m[5] * ly + m[13];
          const wz = m[2] * lx + m[6] * ly + m[14];
          expanded.push({
            ...inst,
            id: `${inst.id}_h${hi}`,
            name: `${inst.name} Hole ${hi + 1}`,
            kind: "cylinder",
            operation: inst.operation ?? "subtract",
            position: [wx, wy, wz],
            size: [holeDia, holeDia, hZ],
          });
        });
        continue;
      }

      if (inst.kind === "vent_grille") {
        const slots = Math.max(2, Math.min(24, Math.round(inst.slotCount ?? 6)));
        const spanX = Math.max(6, inst.size[0]);
        const spanY = Math.max(6, inst.size[1]);
        const depthZ = Math.max(2, inst.size[2]);
        const alongX = spanX >= spanY;
        const majorSpan = alongX ? spanX : spanY;
        const minorSpan = alongX ? spanY : spanX;
        const slotW = Math.max(1.2, Math.min(inst.slotWidth ?? (majorSpan / (slots * 2)), majorSpan / (slots + 0.5)));
        const pitch = slots > 1 ? (majorSpan - slotW) / (slots - 1) : 0;
        const m = makeTransformMatrix16(px, py, pz, rot[0], rot[1], rot[2]);
        for (let si = 0; si < slots; si++) {
          const offsetMajor = slots === 1 ? 0 : -majorSpan * 0.5 + slotW * 0.5 + si * pitch;
          const lx = alongX ? offsetMajor : 0;
          const ly = alongX ? 0 : offsetMajor;
          const wx = m[0] * lx + m[4] * ly + m[12];
          const wy = m[1] * lx + m[5] * ly + m[13];
          const wz = m[2] * lx + m[6] * ly + m[14];
          expanded.push({
            ...inst,
            id: `${inst.id}_s${si}`,
            name: `${inst.name} Slot ${si + 1}`,
            kind: "box",
            operation: inst.operation ?? "subtract",
            position: [wx, wy, wz],
            size: alongX ? [slotW, minorSpan, depthZ] : [minorSpan, slotW, depthZ],
          });
        }
        continue;
      }

      if (inst.kind === "pcb_standoff") {
        const outerDia = Math.max(3, inst.size[0] || 6);
        const boreDia = Math.max(1.2, Math.min(outerDia - 1.4, inst.boreDiameter ?? (inst.size[1] || 2.8)));
        const height = Math.max(2, inst.size[2] || 5);
        const bossId = inst.id;
        expanded.push({
          ...inst,
          id: bossId,
          kind: "cylinder",
          operation: "add",
          size: [outerDia, outerDia, height],
        });
        expanded.push({
          id: `${bossId}__bore`,
          name: `${inst.name} Bore`,
          kind: "cylinder",
          operation: "subtract",
          targetIds: [bossId],
          position: [px, py, pz],
          rotationDeg: rot,
          size: [boreDia, boreDia, height + 2.4],
          colorHex: "#000000",
        });
        continue;
      }

      if (inst.kind === "snap_clip") {
        // Cantilever snap-fit arm with tapered beam, 90° retention catch, and 30° lead-in ramp.
        // Profile is defined in local XY (arm along +X, catch along +Y) extruded along Z = width,
        // then rotated so user `size = [widthX, armLengthY, armThicknessZ]` aligns naturally!
        const width = Math.max(3, inst.size[0] || 8);
        const armLen = Math.max(8, inst.size[1] || 18);
        const baseT = Math.max(1.2, inst.size[2] || 2.4);
        const tipT = Math.max(0.9, baseT * 0.72);
        const hook = Math.max(0.5, Math.min(baseT * 2.2, inst.hookOverhangMm ?? 1.6));
        const catchLen = Math.min(armLen * 0.28, Math.max(2.2, hook * 1.8));
        const halfL = armLen * 0.5;
        const halfT = baseT * 0.5;
        // 2D side-profile in XY (X = arm length, Y = beam thickness + catch protrusion)
        const profile2d: Array<[number, number]> = [
          [-halfL, -halfT],
          [halfL, -halfT],
          [halfL, -halfT + tipT],
          [halfL - catchLen, -halfT + tipT + hook],
          [halfL - catchLen - 0.8, -halfT + tipT + hook],
          [halfL - catchLen - 0.8, -halfT + tipT],
          [-halfL, halfT],
        ];
        expanded.push({
          ...inst,
          kind: "extrude_polygon",
          operation: inst.operation ?? "add",
          size: [armLen, baseT + hook, width],
          profile2d,
          // Rotate local XY profile so extrusion Z becomes width along X and arm extends along +Y
          rotationDeg: [rot[0] + 90, rot[1], rot[2] + 90],
        });
        continue;
      }

      if (inst.kind === "hinge_joint") {
        // Barrel hinge knuckle + integrated mounting leaf + concentric through-pin bore.
        // size = [knuckleOuterDia, barrelLengthY, pinDia]
        const outerDia = Math.max(5, inst.size[0] || 10);
        const length = Math.max(6, inst.size[1] || 20);
        const clearance = Math.max(0.15, Math.min(1.0, inst.clearanceMm ?? 0.35));
        const pinDia = Math.max(1.8, Math.min(outerDia - 2.4, inst.size[2] || outerDia * 0.44));
        const boreDia = Math.min(outerDia - 1.6, pinDia + clearance * 2);
        const barrelId = `${inst.id}__barrel`;
        const leafId = `${inst.id}__leaf`;
        const groupTag = inst.partGroup || inst.id;
        // Horizontal knuckle barrel along Y (rotate cylinder +90° around X)
        expanded.push({
          ...inst,
          id: barrelId,
          partGroup: groupTag,
          kind: "cylinder",
          operation: "add",
          position: [px, py, pz],
          rotationDeg: [rot[0] + 90, rot[1], rot[2]],
          size: [outerDia, outerDia, length],
        });
        // Integrated tangential mounting leaf extending -X so the barrel attaches solidly to a wall/lid
        const leafLen = outerDia * 0.85;
        const leafThick = Math.max(2, outerDia * 0.38);
        const m = makeTransformMatrix16(px, py, pz, rot[0], rot[1], rot[2]);
        const lx = -outerDia * 0.45;
        expanded.push({
          ...inst,
          id: leafId,
          name: `${inst.name} Leaf`,
          partGroup: groupTag,
          kind: "box",
          operation: "add",
          position: [m[0] * lx + m[12], m[1] * lx + m[13], m[2] * lx + m[14]],
          rotationDeg: rot,
          size: [leafLen, length * 0.92, leafThick],
        });
        // Concentric hinge pin bore cut along Y through the barrel
        expanded.push({
          id: `${inst.id}__pin_bore`,
          name: `${inst.name} Pin Bore`,
          kind: "cylinder",
          operation: "subtract",
          targetIds: [barrelId, leafId],
          position: [px, py, pz],
          rotationDeg: [rot[0] + 90, rot[1], rot[2]],
          size: [boreDia, boreDia, length + 3],
          colorHex: "#000000",
        });
        continue;
      }

      expanded.push(inst);
    }

    if (expandedIdsForBase.length > 0) {
      repeatedIdMap.set(basePrim.id, expandedIdsForBase);
    }
  }

  // Remap any boolean `targetIds` referencing a repeated base primitive ID (e.g. "boss")
  // onto every expanded copy ("boss__r0", "boss__r1", ...) so cuts target all arrayed bosses!
  if (repeatedIdMap.size > 0) {
    for (const item of expanded) {
      if (!item.targetIds || item.targetIds.length === 0) continue;
      const remapped: string[] = [];
      for (const t of item.targetIds) {
        const copies = repeatedIdMap.get(t);
        if (copies) remapped.push(...copies);
        else remapped.push(t);
      }
      item.targetIds = Array.from(new Set(remapped));
    }
  }

  return expanded;
}

/**
 * Determines whether a boolean primitive is scoped to a strict subset of individual additive
 * primitives inside `group` (e.g. `targetIds: ["outer_shell"]` on an enclosure that also has
 * internal standoffs in the same `partGroup`). Primitive-scoped cuts MUST execute BEFORE
 * unioning the group so internal standoffs inside the hollowed cavity are NEVER wiped out!
 */
export function isPrimitiveScopedBoolean(
  boolPrim: CustomPrimitiveSpec,
  group: GroupedAdditivePart,
): boolean {
  const targets = boolPrim.targetIds;
  if (!targets || targets.length === 0 || group.primitives.length <= 1) return false;
  const gLower = group.partGroup?.trim().toLowerCase();
  const targetsWholeGroup = targets.some(
    (t) => t === group.groupId || (gLower && t.trim().toLowerCase() === gLower),
  );
  if (targetsWholeGroup) return false;
  const matchedPrims = group.primitives.filter((p) => targets.includes(p.id));
  return matchedPrims.length > 0 && matchedPrims.length < group.primitives.length;
}
