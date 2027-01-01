import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { buildCustomAssembly, type ManifoldApi } from "@/lib/kernel/dsl-runtime";
import { applyAssemblyPatch } from "@/lib/ai/patch-assembly";
import { classifyChatMode } from "@/lib/vision/refinement-loop";
import { classifyPickedMeshFeature } from "@/lib/viewport/mesh-features";
import { analyzePartInOrientation, checkPartClearances } from "@/lib/kernel/print-check";
import { analyzeStaticTipping } from "@/lib/physics/tip-analysis";
import { POST as bridgeInspectPost } from "@/app/api/bridge/inspect/route";
import type { CustomAssemblySpec } from "@/workers/protocol";

let cachedManifold: ManifoldApi | null = null;
async function getManifold(): Promise<ManifoldApi> {
  if (cachedManifold) return cachedManifold;
  const mod = await import("manifold-3d");
  const wasm = await (mod as unknown as { default: () => Promise<ManifoldApi & { setup?: () => void }> }).default();
  if (typeof wasm.setup === "function") wasm.setup();
  cachedManifold = wasm;
  return wasm;
}

describe("L1 incremental JSON patch, Q&A intent routing & semantic mesh picking", () => {
  it("applies surgical add/update/remove assembly patches without mutating untouched primitives", () => {
    const base: CustomAssemblySpec = {
      id: "enclosure-1",
      title: "Sensor Box",
      description: "Simple box",
      primitives: [
        { id: "body", name: "Main Body", kind: "box", position: [0, 0, 10], size: [60, 40, 20], colorHex: "#4b79b5" },
        { id: "hole1", name: "USB Hole", kind: "cylinder", operation: "subtract", position: [0, -20, 10], size: [8, 8, 12], colorHex: "#c4694b" },
      ],
    };
    const res = applyAssemblyPatch(base, {
      update: [{ id: "hole1", size: [12, 12, 12] }],
      add: [{ id: "rib", name: "Center Rib", kind: "box", position: [0, 0, 4], size: [4, 36, 8], colorHex: "#4b79b5" }],
    });
    assert.equal(res.appliedCount, 2);
    assert.equal(res.spec.primitives.length, 3);
    assert.deepEqual(res.spec.primitives[0].size, [60, 40, 20]);
    assert.deepEqual(res.spec.primitives[1].size, [12, 12, 12]);
    assert.equal(res.spec.primitives[2].id, "rib");
  });

  it("reconciles sizeExpr and positionExpr when an assemblyPatch changes numeric dimensions without new expressions", () => {
    const base: CustomAssemblySpec = {
      id: "param-plate",
      title: "Plate",
      description: "Parametric plate",
      params: [
        { key: "width", label: "Width", value: 30, min: 10, max: 100, step: 1, unit: "mm" },
        { key: "height", label: "Height", value: 50, min: 10, max: 100, step: 1, unit: "mm" },
      ],
      primitives: [
        {
          id: "wall",
          name: "Wall",
          kind: "box",
          position: [0, 0, 25],
          positionExpr: ["0", "0", "height / 2"],
          size: [4, 30, 50],
          sizeExpr: ["4", "width", "height"],
          colorHex: "#4b79b5",
        },
      ],
    };

    // Case A: patch changes Z size & position without updating params -> stale height expr is replaced on Z while width expr survives
    const patched = applyAssemblyPatch(base, {
      update: [{ id: "wall", size: [4, 30, 60], position: [0, 0, 30] }],
    });
    assert.deepEqual(patched.spec.primitives[0].sizeExpr, ["4", "width", "60"]);
    assert.equal(patched.spec.primitives[0].positionExpr, undefined);

    // Case B: patch changes Z size alongside liveParams height=60 -> symbolic sizeExpr stays live
    const patchedWithParams = applyAssemblyPatch(
      base,
      { update: [{ id: "wall", size: [4, 30, 60], position: [0, 0, 30] }] },
      { width: 30, height: 60 },
    );
    assert.deepEqual(patchedWithParams.spec.primitives[0].sizeExpr, ["4", "width", "height"]);
    assert.deepEqual(patchedWithParams.spec.primitives[0].positionExpr, ["0", "0", "height / 2"]);
  });

  it("routes read-only engineering questions to qa mode without triggering CAD rebuilds", () => {
    assert.equal(classifyChatMode("What is the clearance around the bore?", true), "qa");
    assert.equal(classifyChatMode("How much filament will this use?", true), "qa");
    assert.equal(classifyChatMode("壁厚多少？能不能用PLA打印？", true), "qa");
    assert.equal(classifyChatMode("What if we widen the slot by 2 mm?", true), "edit");
    assert.equal(classifyChatMode("Add 4 M3 mounting holes", true), "edit");
    assert.equal(classifyChatMode("Start over and build a headphone hook", true), "new");
  });

  it("classifies flat faces and cylindrical holes from triangle meshes", async () => {
    const mApi = await getManifold();
    const spec: CustomAssemblySpec = {
      id: "plate-hole",
      title: "Mounting Plate",
      description: "80x60 plate with 12mm through-hole",
      primitives: [
        { id: "plate", name: "Plate", kind: "box", position: [0, 0, 5], size: [80, 60, 10], colorHex: "#4b79b5" },
        { id: "bore", name: "Center Bore", kind: "cylinder", operation: "subtract", position: [0, 0, 5], size: [12, 12, 16], colorHex: "#c4694b" },
      ],
    };
    const built = buildCustomAssembly(spec, { scale: 1 }, {}, "standard", mApi);
    const part = built.parts[0];

    // Pick top flat face (local Z = +5, normal = +Z)
    const flatHit = classifyPickedMeshFeature(part, [20, 15, 5], [0, 0, 1]);
    assert.equal(flatHit.kind, "flat_face");
    assert.match(flatHit.label, /80 × 60 mm/);

    // Pick inside wall of the Ø12 mm bore (at x=6, y=0, z=0, inward normal [-1, 0, 0])
    const holeHit = classifyPickedMeshFeature(part, [6, 0, 0], [-1, 0, 0]);
    assert.equal(holeHit.kind, "hole");
    assert.ok(Math.abs(holeHit.dimensionsMm[0] - 12) < 0.8, `Expected ~12 mm bore, got ${holeHit.dimensionsMm[0]}`);
  });
});

describe("L1 printability (floating islands, thin walls, clearances), tipping physics & MCP inspect", () => {
  it("detects disconnected floating islands, thin walls (<0.85mm), and tight clearances (<0.25mm)", async () => {
    const mApi = await getManifold();

    // Thin 0.6 mm wall box
    const thinSpec: CustomAssemblySpec = {
      id: "thin-wall",
      title: "Thin Fin",
      description: "0.6mm wall",
      primitives: [
        { id: "fin", name: "Thin Fin", kind: "box", position: [0, 0, 10], size: [40, 0.6, 20], colorHex: "#4b79b5" },
      ],
    };
    const thinBuilt = buildCustomAssembly(thinSpec, { scale: 1 }, {}, "draft", mApi);
    const thinRes = analyzePartInOrientation(
      {
        bodyId: "fin",
        partId: "fin",
        name: "Thin Fin",
        colorHex: "#4b79b5",
        positions: thinBuilt.parts[0].positions,
        indices: thinBuilt.parts[0].indices,
        bbox: thinBuilt.parts[0].bbox,
      },
      [0, 0, 0],
    );
    assert.ok(thinRes.minWallMm !== null && thinRes.minWallMm! < 0.85, `Expected thin wall < 0.85 mm, got ${thinRes.minWallMm}`);
    assert.ok(thinRes.warnings.some((w) => /thin wall/i.test(w)));

    // Two parts separated by 0.15 mm gap -> fusing risk
    const tightSpec: CustomAssemblySpec = {
      id: "tight-gap",
      title: "Tight Hinge",
      description: "Two blocks 0.15 mm apart",
      primitives: [
        { id: "a", name: "Leaf A", kind: "box", partGroup: "a", position: [-10.075, 0, 5], size: [20, 20, 10], colorHex: "#257de0" },
        { id: "b", name: "Leaf B", kind: "box", partGroup: "b", position: [10.075, 0, 5], size: [20, 20, 10], colorHex: "#c4694b" },
      ],
    };
    const tightBuilt = buildCustomAssembly(tightSpec, { scale: 1 }, {}, "draft", mApi);
    const clearances = checkPartClearances(
      tightBuilt.parts.map((p, idx) => ({
        bodyId: p.partId,
        partId: p.partId,
        name: p.name,
        colorHex: "#4b79b5",
        positions: p.positions,
        indices: p.indices,
        bbox: [
          p.bbox[0] + tightBuilt.instances[idx].matrix16[12],
          p.bbox[1] + tightBuilt.instances[idx].matrix16[13],
          p.bbox[2] + tightBuilt.instances[idx].matrix16[14],
          p.bbox[3] + tightBuilt.instances[idx].matrix16[12],
          p.bbox[4] + tightBuilt.instances[idx].matrix16[13],
          p.bbox[5] + tightBuilt.instances[idx].matrix16[14],
        ],
      })),
    );
    assert.equal(clearances.length, 1);
    assert.ok(clearances[0].gapMm < 0.25);

    // Floating disconnected island inside a single partGroup
    const floatSpec: CustomAssemblySpec = {
      id: "floating-island",
      title: "Floating Island",
      description: "Base + floating block in same partGroup",
      primitives: [
        { id: "base", name: "Base", kind: "box", partGroup: "same", position: [0, 0, 3], size: [30, 30, 6], colorHex: "#4b79b5" },
        { id: "float", name: "Floater", kind: "box", partGroup: "same", position: [0, 0, 30], size: [10, 10, 10], colorHex: "#4b79b5" },
      ],
    };
    const floatBuilt = buildCustomAssembly(floatSpec, { scale: 1 }, {}, "draft", mApi);
    const floatRes = analyzePartInOrientation(
      {
        bodyId: "same",
        partId: "same",
        name: "Same",
        colorHex: "#4b79b5",
        positions: floatBuilt.parts[0].positions,
        indices: floatBuilt.parts[0].indices,
        bbox: floatBuilt.parts[0].bbox,
      },
      [0, 0, 0],
    );
    assert.ok((floatRes.floatingComponentCount ?? 0) >= 1, "Must detect floating disconnected shell");
  });

  it("distinguishes stable wide blocks from self-tipping overhanging towers via convex-hull static analysis", async () => {
    const mApi = await getManifold();

    const stableSpec: CustomAssemblySpec = {
      id: "wide-block",
      title: "Stable Block",
      description: "Wide flat block",
      primitives: [
        { id: "b", name: "Base", kind: "box", position: [0, 0, 10], size: [100, 100, 20], colorHex: "#4b79b5" },
      ],
    };
    const stableBuilt = buildCustomAssembly(stableSpec, { scale: 1 }, {}, "draft", mApi);
    const stableRep = analyzeStaticTipping(stableBuilt.parts, stableBuilt.instances);
    assert.equal(stableRep.standsOnItsOwn, true);
    assert.equal(stableRep.slidesBeforeTipping, true);
    assert.ok(stableRep.tipAngleDeg > 70);

    const tippySpec: CustomAssemblySpec = {
      id: "tippy-tower",
      title: "Overhanging Tower",
      description: "Small foot with heavy offset cantilever",
      primitives: [
        { id: "foot", name: "Foot", kind: "box", partGroup: "t", position: [0, 0, 5], size: [16, 16, 10], colorHex: "#c4694b" },
        { id: "arm", name: "Heavy Arm", kind: "box", partGroup: "t", position: [45, 0, 45], size: [100, 30, 30], colorHex: "#c4694b" },
        { id: "stem", name: "Stem", kind: "box", partGroup: "t", position: [0, 0, 22], size: [10, 10, 26], colorHex: "#c4694b" },
      ],
    };
    const tippyBuilt = buildCustomAssembly(tippySpec, { scale: 1 }, {}, "draft", mApi);
    const tippyRep = analyzeStaticTipping(tippyBuilt.parts, tippyBuilt.instances);
    assert.equal(tippyRep.standsOnItsOwn, false, "Heavy offset overhang must tip on its own");
  });

  it("serves closed-loop /api/bridge/inspect look, check, and export on localhost", async () => {
    const spec: CustomAssemblySpec = {
      id: "mcp-cube",
      title: "MCP Bracket",
      description: "Test cube",
      primitives: [
        { id: "b1", name: "Body", kind: "box", position: [0, 0, 10], size: [40, 40, 20], colorHex: "#257de0" },
      ],
    };
    const checkRes = await bridgeInspectPost(
      new Request("http://127.0.0.1:3000/api/bridge/inspect", {
        method: "POST",
        headers: { host: "127.0.0.1:3000", "content-type": "application/json" },
        body: JSON.stringify({ spec, action: "check" }),
      }),
    );
    assert.equal(checkRes.status, 200);
    const checkData = (await checkRes.json()) as { ok: boolean; overallWatertight: boolean; stability: { standsOnItsOwn: boolean } };
    assert.equal(checkData.ok, true);
    assert.equal(checkData.overallWatertight, true);
    assert.equal(checkData.stability.standsOnItsOwn, true);

    const lookRes = await bridgeInspectPost(
      new Request("http://127.0.0.1:3000/api/bridge/inspect", {
        method: "POST",
        headers: { host: "127.0.0.1:3000", "content-type": "application/json" },
        body: JSON.stringify({ spec, action: "look" }),
      }),
    );
    assert.equal(lookRes.status, 200);
    const lookData = (await lookRes.json()) as { ok: boolean; contactSheetBase64: string; sectionCutBase64: string };
    assert.ok(lookData.contactSheetBase64.length > 500);
    assert.ok(lookData.sectionCutBase64.length > 500);

    const expRes = await bridgeInspectPost(
      new Request("http://127.0.0.1:3000/api/bridge/inspect", {
        method: "POST",
        headers: { host: "127.0.0.1:3000", "content-type": "application/json" },
        body: JSON.stringify({ spec, action: "export", format: "stl" }),
      }),
    );
    assert.equal(expRes.status, 200);
    const expData = (await expRes.json()) as { ok: boolean; byteLength: number };
    assert.ok(expData.byteLength > 200);
  });
});
