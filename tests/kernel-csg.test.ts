import assert from "node:assert/strict";
import path from "node:path";
import { describe, it, before } from "node:test";
import {
  buildCustomAssembly,
  buildPhoneStandAssembly,
  buildDeskFigurineAssembly,
  buildHeadphoneClampAssembly,
  buildPlanetaryGearAssembly,
  computeOverallBBox,
  type ManifoldApi,
} from "@/lib/kernel/dsl-runtime";
import {
  computeExactManifoldOverlap,
  worldMeshToManifold,
  type OverlapManifoldApi,
} from "@/lib/kernel/overlap-exact";
import { classifyRevolveProfile } from "@/lib/kernel/custom-grouping";
import { computeFeatureDigest } from "@/lib/importers/feature-digest";
import { SHOWCASE_ASSEMBLIES } from "@/lib/kernel/showcase-assemblies";
import { SHOWCASE_CARDS } from "@/lib/kernel/showcase-cards";
import type { CustomAssemblySpec } from "@/workers/protocol";

let mApi: ManifoldApi;

before(async () => {
  const manifoldMod = await import("../node_modules/manifold-3d/manifold.js");
  const factory = manifoldMod.default as unknown as (opts?: { locateFile?: () => string }) => Promise<
    ManifoldApi & { setup?: () => void }
  >;
  const wasm = await factory({
    locateFile: () => path.resolve(process.cwd(), "public/wasm/manifold.wasm"),
  });
  if (typeof wasm.setup === "function") wasm.setup();
  mApi = wasm;
});

describe("Manifold-3D custom CSG kernel", () => {
  it("subtracts cavities & recesses in center coordinates on a tapered pen cup", () => {
    const spec: CustomAssemblySpec = {
      id: "pen-cup",
      title: "Tapered Pen Cup",
      description: "Tapered cup with hollow interior and bottom weight recess",
      primitives: [
        {
          id: "cup",
          name: "Outer Cup",
          kind: "cone",
          operation: "add",
          position: [0, 0, 50],
          size: [74, 86, 100],
          colorHex: "#c4694b",
          material: "pla",
        },
        {
          id: "cavity",
          name: "Inner Cavity",
          kind: "cone",
          operation: "subtract",
          targetIds: ["cup"],
          position: [0, 0, 56],
          size: [64, 76, 94],
          colorHex: "#000000",
        },
        {
          id: "weight",
          name: "Brass Weight",
          kind: "cylinder",
          operation: "add",
          position: [0, 0, 3],
          size: [50, 50, 6],
          colorHex: "#d4af37",
          material: "brass",
        },
      ],
    };

    const built = buildCustomAssembly(spec, { scale: 1 }, {}, "standard", mApi);
    assert.equal(built.parts.length, 2);
    const cup = built.parts.find((p) => p.partId === "cup")!;
    assert.equal(cup.engineUsed, "manifold");
    assert.equal(cup.isWatertight, true);
    const solidVol = ((Math.PI * 100) / 3) * (37 * 37 + 37 * 43 + 43 * 43);
    assert.ok(cup.volumeMm3 < solidVol * 0.4, `Expected hollow cup, got vol=${cup.volumeMm3}`);
    const bbox = computeOverallBBox(built.parts, built.instances);
    assert.ok(Math.abs(bbox[2]) < 0.2, `Expected cup resting on Z=0, got Zmin=${bbox[2]}`);
    assert.ok(Math.abs(bbox[5] - 100) < 0.2, `Expected cup height 100, got Zmax=${bbox[5]}`);
  });

  it("cuts 4 exact Ø5 mm through-holes in a mounting plate", () => {
    const spec: CustomAssemblySpec = {
      id: "bracket-plate",
      title: "Mounting Plate",
      description: "60x40x5 plate with 4x 5mm holes",
      primitives: [
        { id: "plate", name: "Plate", kind: "box", operation: "add", position: [0, 0, 2.5], size: [60, 40, 5], colorHex: "#3e4652" },
        { id: "h1", name: "H1", kind: "cylinder", operation: "subtract", position: [-20, -10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
        { id: "h2", name: "H2", kind: "cylinder", operation: "subtract", position: [20, -10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
        { id: "h3", name: "H3", kind: "cylinder", operation: "subtract", position: [-20, 10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
        { id: "h4", name: "H4", kind: "cylinder", operation: "subtract", position: [20, 10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
      ],
    };

    const built = buildCustomAssembly(spec, { scale: 1 }, {}, "standard", mApi);
    const plate = built.parts[0];
    const expectedVol = 60 * 40 * 5 - 4 * Math.PI * 2.5 * 2.5 * 5;
    assert.equal(plate.isWatertight, true);
    assert.ok(Math.abs(plate.volumeMm3 - expectedVol) < 35);
    const digest = computeFeatureDigest(plate, "plate.stl", "stl", "mm");
    assert.deepEqual(digest.boreDiametersMm, [5]);
  });

  it("supports extrude_polygon, revolve_profile, and CSG intersect", () => {
    const spec: CustomAssemblySpec = {
      id: "advanced-dsl",
      title: "Advanced DSL Test",
      description: "L-extrusion, revolved bushing, and cube-sphere intersection",
      primitives: [
        {
          id: "l_bracket",
          name: "L-Bracket Profile",
          kind: "extrude_polygon",
          operation: "add",
          position: [0, 0, 5],
          size: [40, 40, 10],
          profile2d: [
            [0, 0],
            [40, 0],
            [40, 10],
            [10, 10],
            [10, 40],
            [0, 40],
          ],
          colorHex: "#6b8ab5",
        },
        {
          id: "bushing",
          name: "Stepped Bushing",
          kind: "revolve_profile",
          operation: "add",
          position: [80, 0, 10],
          size: [30, 30, 20],
          profile2d: [
            [15, 0],
            [15, 6],
            [9, 6],
            [9, 20],
          ],
          colorHex: "#c4694b",
        },
        {
          id: "dice_base",
          name: "Intersected Dice",
          kind: "box",
          operation: "add",
          position: [-60, 0, 10],
          size: [20, 20, 20],
          colorHex: "#e8e2d5",
        },
        {
          id: "dice_sphere",
          name: "Rounding Sphere",
          kind: "sphere",
          operation: "intersect",
          targetIds: ["dice_base"],
          position: [-60, 0, 10],
          size: [26, 26, 26],
          colorHex: "#000000",
        },
      ],
    };

    const built = buildCustomAssembly(spec, { scale: 1 }, {}, "standard", mApi);
    assert.equal(built.parts.length, 3);

    const lPart = built.parts.find((p) => p.partId === "l_bracket")!;
    assert.equal(lPart.isWatertight, true);
    // Area of L = 40*10 + 30*10 = 700 mm², thickness 10 mm -> 7000 mm³
    assert.ok(Math.abs(lPart.volumeMm3 - 7000) < 20, `L-bracket vol=${lPart.volumeMm3}`);

    const bush = built.parts.find((p) => p.partId === "bushing")!;
    assert.equal(bush.isWatertight, true);
    const expectedBushVol = Math.PI * 15 * 15 * 6 + Math.PI * 9 * 9 * 14;
    assert.ok(Math.abs(bush.volumeMm3 - expectedBushVol) < 120, `Bushing vol=${bush.volumeMm3}`);

    const dice = built.parts.find((p) => p.partId === "dice_base")!;
    assert.equal(dice.engineUsed, "manifold");
    assert.equal(dice.isWatertight, true);
    assert.ok(dice.volumeMm3 > 4000 && dice.volumeMm3 < 7950, `Expected clipped cube vol, got ${dice.volumeMm3}`);
  });

  it("fuses monolithic multi-primitive AI builds (L-bracket & enclosure standoffs) into single printable bodies", () => {
    // 1. L-bracket without explicit partGroup: 3 touching same-color PLA primitives + 4 holes -> 1 solid part
    const lBracket: CustomAssemblySpec = {
      id: "auto-fused-bracket",
      title: "L-Bracket",
      description: "Monolithic L-bracket auto-fused from flanges and gusset",
      primitives: [
        { id: "horiz", name: "Horizontal Flange", kind: "box", operation: "add", position: [30, 0, 3], size: [60, 40, 6], colorHex: "#3e4652", material: "pla" },
        { id: "vert", name: "Vertical Flange", kind: "box", operation: "add", position: [3, 0, 30], size: [6, 40, 60], colorHex: "#3e4652", material: "pla" },
        { id: "gusset", name: "Triangular Gusset", kind: "box", operation: "add", position: [16, 0, 16], size: [26, 6, 26], colorHex: "#3e4652", material: "pla" },
        { id: "h1", name: "Hole 1", kind: "cylinder", operation: "subtract", position: [45, -12, 3], size: [5, 5, 12], colorHex: "#000000" },
        { id: "h2", name: "Hole 2", kind: "cylinder", operation: "subtract", position: [45, 12, 3], size: [5, 5, 12], colorHex: "#000000" },
      ],
    };
    const builtBracket = buildCustomAssembly(lBracket, { scale: 1 }, {}, "standard", mApi);
    assert.equal(builtBracket.parts.length, 1, "L-bracket flanges + gusset should fuse into 1 printed body");
    assert.equal(builtBracket.parts[0].isWatertight, true);
    assert.equal(builtBracket.parts[0].engineUsed, "manifold");

    // 2. Enclosure with base + walls + standoffs + separate detachable Lid -> 2 printable bodies
    const piCase: CustomAssemblySpec = {
      id: "pi-case",
      title: "SBC Enclosure",
      description: "Case base with integrated standoffs plus removable lid",
      primitives: [
        { id: "floor", name: "Case Floor", kind: "box", operation: "add", partGroup: "case_base", position: [0, 0, 1.5], size: [90, 60, 3], colorHex: "#2c3440", material: "pla" },
        { id: "standoff_1", name: "PCB Standoff 1", kind: "cylinder", operation: "add", partGroup: "case_base", position: [-30, -20, 4.9], size: [6, 6, 3.8], colorHex: "#2c3440", material: "pla" },
        { id: "standoff_2", name: "PCB Standoff 2", kind: "cylinder", operation: "add", partGroup: "case_base", position: [30, 20, 4.9], size: [6, 6, 3.8], colorHex: "#2c3440", material: "pla" },
        { id: "lid", name: "Case Lid", kind: "box", operation: "add", partGroup: "case_lid", position: [0, 0, 24], size: [90, 60, 3], colorHex: "#2c3440", material: "pla" },
      ],
    };
    const builtCase = buildCustomAssembly(piCase, { scale: 1 }, {}, "standard", mApi);
    assert.equal(builtCase.parts.length, 2, "Enclosure should produce 2 parts (fused case_base + case_lid)");
    assert.ok(builtCase.parts.every((p) => p.isWatertight));
  });

  it("preserves internal PCB standoffs when cavity targets only outer_shell, and supports parametric formulas, mechanical library, and per-part cache", () => {
    // 1. Hollow enclosure with 4 internal hollow PCB standoffs in the same partGroup
    const shellOnlySpec: CustomAssemblySpec = {
      id: "enclosure-shell-only",
      title: "Shell Only",
      description: "Baseline hollowed shell",
      primitives: [
        { id: "outer_shell", name: "Outer Shell", kind: "box", operation: "add", partGroup: "case_base", position: [0, 0, 12.5], size: [90, 60, 25], colorHex: "#2c3440" },
        { id: "cavity", name: "Interior Cavity", kind: "box", operation: "subtract", targetIds: ["outer_shell"], position: [0, 0, 15.5], size: [84, 54, 24], colorHex: "#000000" },
      ],
    };
    const withStandoffsSpec: CustomAssemblySpec = {
      id: "enclosure-with-standoffs",
      title: "SBC Case",
      description: "Hollowed shell + 4 internal PCB standoffs in the same partGroup",
      primitives: [
        ...shellOnlySpec.primitives,
        { id: "s1", name: "Standoff 1", kind: "pcb_standoff", operation: "add", partGroup: "case_base", position: [-30, -18, 6], size: [7, 2.8, 6], colorHex: "#2c3440" },
        { id: "s2", name: "Standoff 2", kind: "pcb_standoff", operation: "add", partGroup: "case_base", position: [30, -18, 6], size: [7, 2.8, 6], colorHex: "#2c3440" },
        { id: "s3", name: "Standoff 3", kind: "pcb_standoff", operation: "add", partGroup: "case_base", position: [-30, 18, 6], size: [7, 2.8, 6], colorHex: "#2c3440" },
        { id: "s4", name: "Standoff 4", kind: "pcb_standoff", operation: "add", partGroup: "case_base", position: [30, 18, 6], size: [7, 2.8, 6], colorHex: "#2c3440" },
      ],
    };

    const shellOnly = buildCustomAssembly(shellOnlySpec, { scale: 1 }, {}, "standard", mApi);
    const withStandoffs = buildCustomAssembly(withStandoffsSpec, { scale: 1 }, {}, "standard", mApi);
    assert.equal(withStandoffs.parts.length, 1);
    assert.equal(withStandoffs.parts[0].isWatertight, true);
    // 4 hollow standoffs: 4 * pi * (3.5^2 - 1.4^2) * 6 ≈ 776 mm³ added cleanly inside the hollowed cavity
    const addedVol = withStandoffs.parts[0].volumeMm3 - shellOnly.parts[0].volumeMm3;
    assert.ok(addedVol > 550 && addedVol < 1000, `Expected 4 intact standoffs (~776 mm³), got delta ${addedVol.toFixed(1)} mm³`);
    // Custom feature timeline must reflect real primitives, never "Articulated Limb"
    const featNames = withStandoffs.parts[0].features.map((f) => f.name).join(" ");
    assert.ok(featNames.includes("Outer Shell") && featNames.includes("Interior Cavity"));
    assert.ok(!featNames.includes("Articulated Limb"));

    // 2. Parametric formula expressions + bolt_pattern + vent_grille + spur_gear + repeat + per-part cache
    const parametricSpec: CustomAssemblySpec = {
      id: "parametric-kit",
      title: "Parametric Mechanical Kit",
      description: "Live formulas, gear, bolt pattern, vent grille, and radial repeat",
      params: [
        { key: "plateH", label: "Plate Height", value: 10, min: 4, max: 30, step: 1, unit: "mm" },
      ],
      primitives: [
        {
          id: "plate",
          name: "Mounting Plate",
          kind: "box",
          operation: "add",
          position: [0, 0, 5],
          positionExpr: ["0", "0", "plateH / 2"],
          size: [70, 50, 10],
          sizeExpr: ["70", "50", "plateH"],
          colorHex: "#3e4652",
        },
        {
          id: "bolts",
          name: "Corner Bolts",
          kind: "bolt_pattern",
          operation: "subtract",
          targetIds: ["plate"],
          patternMode: "rect",
          holeCount: 4,
          holeDiameter: 5,
          position: [0, 0, 5],
          positionExpr: ["0", "0", "plateH / 2"],
          size: [54, 34, 40],
          colorHex: "#000000",
        },
        {
          id: "vents",
          name: "Cooling Grille",
          kind: "vent_grille",
          operation: "subtract",
          targetIds: ["plate"],
          slotCount: 4,
          slotWidth: 3,
          position: [0, 0, 5],
          positionExpr: ["0", "0", "plateH / 2"],
          size: [28, 18, 40],
          colorHex: "#000000",
        },
        {
          id: "gear",
          name: "Drive Spur Gear",
          kind: "spur_gear",
          operation: "add",
          teeth: 16,
          moduleMm: 1.5,
          boreDiameter: 6,
          position: [75, 0, 5],
          size: [27, 27, 10],
          colorHex: "#c4694b",
        },
      ],
    };

    const cacheMap = new Map<string, ReturnType<typeof buildCustomAssembly>["parts"][number]>();
    const cache = {
      get: (k: string) => cacheMap.get(k),
      set: (k: string, v: ReturnType<typeof buildCustomAssembly>["parts"][number]) => {
        cacheMap.set(k, v);
      },
    };

    const run1 = buildCustomAssembly(parametricSpec, { scale: 1, plateH: 10 }, {}, "standard", mApi, cache);
    assert.equal(run1.parts.length, 2);
    const p1 = run1.parts.find((p) => p.partId === "plate")!;
    const g1 = run1.parts.find((p) => p.partId === "gear")!;
    assert.equal(p1.isWatertight, true);
    assert.equal(g1.isWatertight, true);
    assert.ok(Math.abs((p1.bbox[5] - p1.bbox[2]) - 10) < 0.2);

    // Change only plateH (10 -> 20): plate rebuilds taller, gear is reused straight from per-part cache!
    const run2 = buildCustomAssembly(parametricSpec, { scale: 1, plateH: 20 }, {}, "standard", mApi, cache);
    const p2 = run2.parts.find((p) => p.partId === "plate")!;
    const g2 = run2.parts.find((p) => p.partId === "gear")!;
    assert.ok(Math.abs((p2.bbox[5] - p2.bbox[2]) - 20) < 0.2, `Expected live height 20 mm, got ${p2.bbox[5] - p2.bbox[2]}`);
    assert.equal(g2, g1, "Unchanged gear part should be reused verbatim from per-part DAG cache");
  });

  it("builds watertight helical_thread, snap_clip, hinge_joint, shelled boxes, and detects exact Manifold overlap volume", () => {
    const mechSpec: CustomAssemblySpec = {
      id: "mech-lib-v2",
      title: "Mechanical Library V2",
      description: "Thread, cantilever snap clip, barrel hinge joint, and uniform-wall shelled enclosure",
      primitives: [
        { id: "bolt", name: "M12 Thread", kind: "helical_thread", operation: "add", pitchMm: 2.0, position: [0, 0, 12], size: [12, 12, 24], colorHex: "#3e4652" },
        { id: "clip", name: "Snap Clip", kind: "snap_clip", operation: "add", hookOverhangMm: 1.8, position: [40, 0, 10], size: [8, 18, 2.6], colorHex: "#c4694b" },
        { id: "hinge", name: "Lid Hinge", kind: "hinge_joint", operation: "add", clearanceMm: 0.35, position: [80, 0, 10], size: [10, 22, 4.2], colorHex: "#e8e2d5" },
        { id: "tray", name: "Shelled Tray", kind: "box", operation: "add", shellThicknessMm: 2.5, shellOpenFace: "top", position: [-60, 0, 10], size: [50, 40, 20], colorHex: "#2563eb" },
      ],
    };

    const built = buildCustomAssembly(mechSpec, { scale: 1 }, {}, "standard", mApi);
    assert.equal(built.parts.length, 4);
    for (const part of built.parts) {
      assert.equal(part.isWatertight, true, `${part.name} must be watertight`);
      assert.ok(part.volumeMm3 > 100, `${part.name} has invalid volume ${part.volumeMm3}`);
    }
    // Shelled tray: outer 50*40*20 = 40,000 mm³, inner 45*35*17.5 = 27,562.5 mm³ -> wall ≈ 12,437.5 mm³
    const tray = built.parts.find((p) => p.partId === "tray")!;
    assert.ok(Math.abs(tray.volumeMm3 - 12437.5) < 400, `Expected shelled tray vol ~12,437 mm³, got ${tray.volumeMm3}`);

    // Exact Manifold overlap: flush-touching boxes report NULL (0 mm³), overlapping boxes report exact 2000 mm³
    const overlapApi = mApi as unknown as OverlapManifoldApi;
    const boxSpec = (id: string, x: number): CustomAssemblySpec => ({
      id,
      title: id,
      description: id,
      primitives: [{ id, name: id, kind: "box", operation: "add", position: [x, 0, 10], size: [20, 20, 20], colorHex: "#cccccc" }],
    });
    const toWorld = (builtOne: ReturnType<typeof buildCustomAssembly>) => {
      const p = builtOne.parts[0];
      const m = builtOne.instances[0].matrix16;
      const verts = new Float32Array(p.positions.length);
      for (let i = 0; i < p.positions.length; i += 3) {
        verts[i] = m[0] * p.positions[i] + m[4] * p.positions[i + 1] + m[8] * p.positions[i + 2] + m[12];
        verts[i + 1] = m[1] * p.positions[i] + m[5] * p.positions[i + 1] + m[9] * p.positions[i + 2] + m[13];
        verts[i + 2] = m[2] * p.positions[i] + m[6] * p.positions[i + 1] + m[10] * p.positions[i + 2] + m[14];
      }
      return worldMeshToManifold(overlapApi, { worldVerts: verts, indices: p.indices })!;
    };
    const mCenter = toWorld(buildCustomAssembly(boxSpec("a", 0), { scale: 1 }, {}, "standard", mApi));
    const mFlush = toWorld(buildCustomAssembly(boxSpec("b", 20), { scale: 1 }, {}, "standard", mApi));
    const mPenetrating = toWorld(buildCustomAssembly(boxSpec("c", 15), { scale: 1 }, {}, "standard", mApi));
    try {
      assert.equal(computeExactManifoldOverlap(mCenter, mFlush, 0.05), null, "Flush-touching faces must NOT report false overlap");
      const hit = computeExactManifoldOverlap(mCenter, mPenetrating, 0.05);
      assert.ok(hit !== null, "Penetrating 5x20x20 overlap must be detected");
      assert.ok(Math.abs(hit.volumeMm3 - 2000) < 20, `Expected exact 2000 mm³ overlap, got ${hit.volumeMm3}`);
      assert.ok(Math.abs(hit.depthMm - 5) < 0.2, `Expected 5 mm depth, got ${hit.depthMm}`);
    } finally {
      mCenter.delete();
      mFlush.delete();
      mPenetrating.delete();
    }
  });

  it("extrudes multi-hole windmill grates cleanly via Manifold.extrude and flags invalid extrude_polygon instead of returning a solid block", () => {
    const grateSpec: CustomAssemblySpec = {
      id: "windmill-grate",
      title: "Windmill 4-Vane Grate",
      description: "4-hole perforated blade frame",
      primitives: [
        {
          id: "blade_frame",
          name: "Windmill Vane Frame",
          kind: "extrude_polygon",
          operation: "add",
          position: [0, 0, 2.25],
          size: [80, 80, 4.5],
          profile2d: [
            [-40, -40],
            [40, -40],
            [40, 40],
            [-40, 40],
          ],
          holes2d: [
            [[-30, -30], [-5, -30], [-5, -5], [-30, -5]],
            [[5, -30], [30, -30], [30, -5], [5, -5]],
            [[-30, 5], [-5, 5], [-5, 30], [-30, 30]],
            [[5, 5], [30, 5], [30, 30], [5, 30]],
          ],
          colorHex: "#8fae8b",
          material: "pla",
        },
        {
          id: "spool_ref",
          name: "Solder Spool (Reference)",
          kind: "cylinder",
          operation: "add",
          position: [80, 0, 15],
          size: [40, 40, 30],
          colorHex: "#aaaaaa",
          material: "aluminum",
          process: "reference",
        },
      ],
    };

    const res = buildCustomAssembly(grateSpec, { scale: 1 }, {}, "standard", mApi);
    const frame = res.parts.find((p) => p.partId === "blade_frame");
    const spool = res.parts.find((p) => p.partId === "spool_ref");
    assert.ok(frame);
    assert.equal(frame.isWatertight, true);
    const expectedVol = (80 * 80 - 4 * 25 * 25) * 4.5; // 17550 mm³ (solid block would be 28800 mm³)
    assert.ok(
      Math.abs(frame.volumeMm3 - expectedVol) < 30,
      `Expected perforated grate volume ${expectedVol}, got ${frame.volumeMm3.toFixed(1)}`,
    );
    assert.ok(spool);
    assert.equal(spool.process, "reference");

    // Missing profile2d must emit an explicit diagnostic rather than silently turning into a solid block
    const brokenSpec: CustomAssemblySpec = {
      id: "broken-poly",
      title: "Broken Polygon",
      description: "Missing profile2d",
      primitives: [
        {
          id: "bad_vane",
          name: "Bad Vane",
          kind: "extrude_polygon",
          operation: "add",
          position: [0, 0, 2.25],
          size: [80, 80, 4.5],
          colorHex: "#8fae8b",
        },
      ],
    };
    const brokenRes = buildCustomAssembly(brokenSpec, { scale: 1 }, {}, "standard", mApi);
    assert.ok(
      brokenRes.diagnostics.some((d) => d.code === "EXTRUDE_POLYGON_INVALID"),
      "Expected EXTRUDE_POLYGON_INVALID diagnostic when profile2d is missing",
    );
  });

  it("cuts holes into all repeated bosses by base targetId and shells circular extrude_polygon cleanly without square breakthrough", () => {
    // 1. Repeat 4 bosses + cut 4 holes targeting base ID "boss"
    const arraySpec: CustomAssemblySpec = {
      id: "array-bosses",
      title: "Arrayed Bosses",
      description: "4 repeated bosses with targeted bores",
      primitives: [
        {
          id: "boss",
          name: "Mount Boss",
          kind: "cylinder",
          operation: "add",
          position: [0, 0, 5],
          size: [12, 12, 10],
          repeat: { count: 4, offsetMm: [20, 0, 0] },
          colorHex: "#cccccc",
        },
        {
          id: "boss_hole",
          name: "Boss Bore",
          kind: "cylinder",
          operation: "subtract",
          targetIds: ["boss"],
          position: [0, 0, 5],
          size: [6, 6, 14],
          repeat: { count: 4, offsetMm: [20, 0, 0] },
          colorHex: "#000000",
        },
      ],
    };
    const arrRes = buildCustomAssembly(arraySpec, { scale: 1 }, {}, "standard", mApi);
    assert.equal(arrRes.parts.length, 4);
    const expectedOneBossVol = Math.PI * (6 * 6 - 3 * 3) * 10; // ~848.2 mm³ (uncut would be ~1131 mm³)
    for (const p of arrRes.parts) {
      assert.equal(p.isWatertight, true);
      assert.ok(
        Math.abs(p.volumeMm3 - expectedOneBossVol) < 35,
        `Boss "${p.partId}" bore not cut! Got ${p.volumeMm3.toFixed(1)} vs expected ${expectedOneBossVol.toFixed(1)} mm³`,
      );
    }

    // 2. Circular 32-gon extrude_polygon with shellThicknessMm=3 must preserve intact circular wall (not 4 corner scraps!)
    const circlePts: Array<[number, number]> = [];
    for (let i = 0; i < 32; i++) {
      const a = (i / 32) * Math.PI * 2;
      circlePts.push([Math.cos(a) * 30, Math.sin(a) * 30]);
    }
    const circShellSpec: CustomAssemblySpec = {
      id: "circular-shell-cup",
      title: "Circular Shelled Extrusion",
      description: "32-gon shelled circular cup",
      primitives: [
        {
          id: "cup",
          name: "Round Cup",
          kind: "extrude_polygon",
          operation: "add",
          position: [0, 0, 20],
          size: [60, 60, 40],
          profile2d: circlePts,
          shellThicknessMm: 3,
          shellOpenFace: "top",
          colorHex: "#8fae8b",
        },
      ],
    };
    const cupRes = buildCustomAssembly(circShellSpec, { scale: 1 }, {}, "standard", mApi);
    assert.equal(cupRes.parts.length, 1);
    assert.equal(cupRes.parts[0].isWatertight, true);
    const expectedCupVol = Math.PI * 30 * 30 * 40 - Math.PI * 27 * 27 * 37; // ~28,359 mm³
    assert.ok(
      Math.abs(cupRes.parts[0].volumeMm3 - expectedCupVol) < 1200,
      `Circular extrude_polygon shell volume ${cupRes.parts[0].volumeMm3.toFixed(1)} drifted from ~${expectedCupVol.toFixed(1)} mm³`,
    );
  });

  it("keeps closed off-axis revolve_profile rings hollow regardless of starting corner or winding", () => {
    const corners: Array<[number, number]> = [
      [4.2, 0],
      [10, 0],
      [10, 12],
      [4.2, 12],
    ];
    const orderings: Array<Array<[number, number]>> = [];
    for (let start = 0; start < 4; start++) {
      const fwd = Array.from({ length: 4 }, (_, i) => corners[(start + i) % 4]);
      const rev = [...fwd].reverse();
      orderings.push(fwd, rev);
    }

    const expectedHollowVol = Math.PI * (10 * 10 - 4.2 * 4.2) * 12; // ~3105 mm³
    for (const profile2d of orderings) {
      assert.equal(classifyRevolveProfile(profile2d, 1)?.mode, "closed_off_axis");
      const spec: CustomAssemblySpec = {
        id: "spacer-ring",
        title: "Spacer Ring",
        description: "20 mm OD, 8.4 mm ID, 12 mm tall ring",
        primitives: [
          {
            id: "ring",
            name: "Ring",
            kind: "revolve_profile",
            operation: "add",
            position: [0, 0, 6],
            size: [20, 20, 12],
            profile2d,
            colorHex: "#c4694b",
          },
        ],
      };
      const built = buildCustomAssembly(spec, { scale: 1 }, {}, "standard", mApi);
      assert.equal(built.parts.length, 1);
      assert.equal(built.parts[0].isWatertight, true);
      assert.ok(
        Math.abs(built.parts[0].volumeMm3 - expectedHollowVol) < 60,
        `Expected hollow ring ~${expectedHollowVol.toFixed(0)} mm³ for ${JSON.stringify(profile2d)}, got ${built.parts[0].volumeMm3.toFixed(1)}`,
      );
    }

    // Open solid silhouettes (stepped bushing & chamfered solid cylinder) must stay open_solid
    assert.equal(
      classifyRevolveProfile([[15, 0], [15, 6], [9, 6], [9, 20]], 1)?.mode,
      "open_solid",
    );
    assert.equal(
      classifyRevolveProfile([[9.6, 0], [10, 0.4], [10, 11.6], [9.6, 12]], 1)?.mode,
      "open_solid",
    );
  });
});

describe("Showcase assemblies parity", () => {
  it("builds all 4 showcases watertight with printed mass matching SHOWCASE_CARDS", () => {
    const builders = {
      "phone-stand": (p: Record<string, number>) => buildPhoneStandAssembly(p, {}, "standard", mApi),
      "desk-figurine": (p: Record<string, number>) => buildDeskFigurineAssembly(p, {}, "standard"),
      "headphone-clamp": (p: Record<string, number>) => buildHeadphoneClampAssembly(p, {}, "standard"),
      "planetary-gear": (p: Record<string, number>) => buildPlanetaryGearAssembly(p, {}, "standard"),
    } as const;

    for (const card of SHOWCASE_CARDS) {
      const def = SHOWCASE_ASSEMBLIES[card.id];
      const params: Record<string, number> = {};
      for (const d of def.defaultParams) params[d.key] = d.value;
      const built = builders[card.id](params);
      const printedParts = built.parts.filter((p) => (p.process ?? "print") === "print");
      for (const p of printedParts) {
        assert.equal(p.isWatertight, true, `${card.id}/${p.partId} must be watertight`);
      }
      const printedMap = new Map(printedParts.map((p) => [p.partId, p.massGrams]));
      const printedInstances = built.instances.filter((i) => printedMap.has(i.partId));
      const printedMass = printedInstances.reduce((acc, i) => acc + (printedMap.get(i.partId) ?? 0), 0);
      assert.equal(printedInstances.length, card.partCount, `${card.id} printed part count mismatch`);
      assert.ok(
        Math.abs(printedMass - card.massGrams) <= 1.5,
        `${card.id} printed mass ${printedMass.toFixed(1)}g drifted from card ${card.massGrams}g`,
      );
    }
  });
});
