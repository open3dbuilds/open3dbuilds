import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { describe, it, before } from "node:test";
import { unzipSync } from "fflate";
import {
  buildPhoneStandAssembly,
  buildDeskFigurineAssembly,
  buildHeadphoneClampAssembly,
  buildPlanetaryGearAssembly,
  buildCustomAssembly,
  computeOverallBBox,
  type ManifoldApi,
} from "@/lib/kernel/dsl-runtime";
import { buildStepAp242 } from "@/lib/kernel/exporters/export-step";
import { exportCustomSpecToAnalyticStep, type ReplicadLike } from "@/lib/kernel/exporters/export-step-brep";
import { buildOneToOneTemplateSvg } from "@/lib/kernel/exporters/export-template";
import { buildOfflineKitZip } from "@/lib/kernel/exporters/export-kit";
import { buildMultiSlicer3mf } from "@/lib/kernel/exporters/export-3mf";
import { buildBinaryStl } from "@/lib/kernel/exporters/export-stl";
import { verifyBinaryStl, verifyMultiSlicer3mf, verifyStepBytes } from "@/lib/kernel/exporters/verify-export";
import { SHOWCASE_ASSEMBLIES } from "@/lib/kernel/showcase-assemblies";
import type { CustomAssemblySpec } from "@/workers/protocol";

let mApi: ManifoldApi;
let replicad: ReplicadLike & {
  importSTEP: (
    blob: Blob,
  ) => Promise<{
    wrapped: unknown;
    mesh: (o: { tolerance: number; angularTolerance: number }) => { vertices: number[]; triangles: number[] };
  }>;
};
let ocAny: Record<string, unknown>;

function meshVolumeMm3(m: { vertices: number[]; triangles: number[] }): number {
  let vol6 = 0;
  for (let t = 0; t < m.triangles.length; t += 3) {
    const i0 = m.triangles[t] * 3;
    const i1 = m.triangles[t + 1] * 3;
    const i2 = m.triangles[t + 2] * 3;
    const x0 = m.vertices[i0], y0 = m.vertices[i0 + 1], z0 = m.vertices[i0 + 2];
    const x1 = m.vertices[i1], y1 = m.vertices[i1 + 1], z1 = m.vertices[i1 + 2];
    const x2 = m.vertices[i2], y2 = m.vertices[i2 + 1], z2 = m.vertices[i2 + 2];
    vol6 +=
      x0 * (y1 * z2 - y2 * z1) +
      y0 * (z1 * x2 - z2 * x1) +
      z0 * (x1 * y2 - x2 * y1);
  }
  return vol6 / 6;
}

function countOcctSolids(shape: { wrapped: unknown }): number {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const TopExp = (ocAny as any).TopExp_Explorer_2;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const TopAbs_SOLID = (ocAny as any).TopAbs_ShapeEnum.TopAbs_SOLID;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const TopAbs_SHAPE = (ocAny as any).TopAbs_ShapeEnum.TopAbs_SHAPE;
  const exp = new TopExp(shape.wrapped, TopAbs_SOLID, TopAbs_SHAPE);
  let n = 0;
  while (exp.More()) {
    n++;
    exp.Next();
  }
  exp.delete();
  return n;
}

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

  // Boot real OpenCASCADE WASM via Replicad
  const req = createRequire(path.resolve(process.cwd(), "package.json"));
  (globalThis as Record<string, unknown>).__dirname = path.resolve(process.cwd(), "public/wasm");
  (globalThis as Record<string, unknown>).require = req;
  const [repMod, ocMod] = await Promise.all([
    import("../node_modules/replicad/dist/replicad.js"),
    import("../node_modules/replicad-opencascadejs/src/replicad_single.js"),
  ]);
  const ocFactory = (ocMod as unknown as { default: (opts: { wasmBinary: Buffer }) => Promise<unknown> }).default;
  const wasmBinary = fs.readFileSync(path.resolve(process.cwd(), "public/wasm/replicad_single.wasm"));
  const oc = await ocFactory({ wasmBinary });
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  repMod.setOC(oc as any);
  replicad = repMod as unknown as typeof replicad;
  ocAny = oc as Record<string, unknown>;
});

describe("STEP B-Rep & Faceted Exporters (verified in OpenCASCADE)", () => {
  it("exports analytic OpenCASCADE B-Rep STEP with real CYLINDRICAL_SURFACE holes", async () => {
    const bracket: CustomAssemblySpec = {
      id: "analytic-bracket",
      title: "Analytic L-Bracket",
      description: "Plate with 4 real cylindrical holes and tapered boss",
      primitives: [
        { id: "plate", name: "Plate", kind: "box", operation: "add", position: [0, 0, 2.5], size: [60, 40, 5], colorHex: "#3e4652" },
        { id: "h1", name: "H1", kind: "cylinder", operation: "subtract", position: [-20, -10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
        { id: "h2", name: "H2", kind: "cylinder", operation: "subtract", position: [20, -10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
        { id: "h3", name: "H3", kind: "cylinder", operation: "subtract", position: [-20, 10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
        { id: "h4", name: "H4", kind: "cylinder", operation: "subtract", position: [20, 10, 2.5], size: [5, 5, 10], colorHex: "#000000" },
        { id: "cup", name: "Tapered Boss", kind: "cone", operation: "add", position: [0, 0, 15], size: [24, 18, 20], colorHex: "#c4694b" },
      ],
    };

    const { bytes, solidCount } = await exportCustomSpecToAnalyticStep(replicad, bracket, { scale: 1 });
    assert.equal(solidCount, 2);
    const stepText = new TextDecoder().decode(bytes);
    const cylCount = (stepText.match(/CYLINDRICAL_SURFACE/g) ?? []).length;
    const coneCount = (stepText.match(/CONICAL_SURFACE/g) ?? []).length;
    assert.ok(cylCount >= 4, `Expected >= 4 analytic CYLINDRICAL_SURFACEs, got ${cylCount}`);
    assert.ok(coneCount >= 1, `Expected >= 1 analytic CONICAL_SURFACE, got ${coneCount}`);

    // Re-import back into OpenCASCADE to verify valid closed solids
    const reimported = await replicad.importSTEP(new Blob([bytes.slice()], { type: "application/step" }));
    assert.equal(countOcctSolids(reimported), 2);
    assert.equal(verifyStepBytes(bytes).ok, true);
  });

  it("exports OpenCASCADE shelled + filleted solids with real analytic surfaces and verifies STL/3MF/STEP re-read guards", async () => {
    const shelledBox: CustomAssemblySpec = {
      id: "occt-shell-fillet",
      title: "Shelled Enclosure",
      description: "Uniform 2.5 mm open-top box + filleted block",
      primitives: [
        { id: "enclosure", name: "Enclosure", kind: "box", operation: "add", shellThicknessMm: 2.5, shellOpenFace: "top", position: [0, 0, 12], size: [60, 40, 24], colorHex: "#2c3440" },
        { id: "block", name: "Filleted Block", kind: "box", operation: "add", filletMm: 3, position: [90, 0, 10], size: [30, 30, 20], colorHex: "#c4694b" },
      ],
    };

    const preview = buildCustomAssembly(shelledBox, { scale: 1 }, {}, "standard", mApi);
    const previewVol = preview.parts.reduce((acc, p) => acc + p.volumeMm3, 0);

    const { bytes, solidCount } = await exportCustomSpecToAnalyticStep(replicad, shelledBox, { scale: 1 }, previewVol);
    assert.equal(solidCount, 2);
    const stepText = new TextDecoder().decode(bytes);
    assert.ok((stepText.match(/CYLINDRICAL_SURFACE/g) ?? []).length >= 8, "Filleted block must emit real CYLINDRICAL_SURFACE fillets");
    assert.equal(verifyStepBytes(bytes).ok, true);

    // Verify STL & 3MF re-read guards pass on valid exports
    const stlBytes = buildBinaryStl(preview.parts, preview.instances, { units: "metric" });
    const stlCheck = verifyBinaryStl(stlBytes, previewVol);
    assert.equal(stlCheck.ok, true, stlCheck.warning);

    const mfBytes = buildMultiSlicer3mf("Shelled Enclosure", preview.parts, preview.instances, { bedSizeMm: [256, 256] });
    const mfCheck = verifyMultiSlicer3mf(mfBytes, previewVol, [256, 256]);
    assert.equal(mfCheck.ok, true, mfCheck.warning);
  });

  it("keeps revolved hollow vases hollow in both Manifold preview and OpenCASCADE B-Rep STEP, with volume guard", async () => {
    const hollowVase: CustomAssemblySpec = {
      id: "hollow-vase",
      title: "Hollow Revolved Vase",
      description: "Closed off-axis wall cross-section revolved 360 degrees",
      primitives: [
        {
          id: "vase_wall",
          name: "Vase Wall",
          kind: "revolve_profile",
          operation: "add",
          position: [0, 0, 55],
          size: [70, 70, 110],
          profile2d: [
            [24, 0],
            [35, 50],
            [28, 110],
            [25, 110],
            [31, 50],
            [21, 4],
            [21, 0],
          ],
          colorHex: "#c4694b",
        },
      ],
    };

    const preview = buildCustomAssembly(hollowVase, { scale: 1 }, {}, "standard", mApi);
    const previewVolMm3 = preview.parts[0].volumeMm3;
    // Hollow wall is ~73 cm³ (NOT solid filled ~230+ cm³)
    assert.ok(previewVolMm3 > 60_000 && previewVolMm3 < 85_000, `Expected hollow preview vol ~73 cm³, got ${previewVolMm3}`);

    const { bytes, volumeMm3 } = await exportCustomSpecToAnalyticStep(
      replicad,
      hollowVase,
      { scale: 1 },
      previewVolMm3,
    );
    assert.ok(volumeMm3 && Math.abs(volumeMm3 - previewVolMm3) / previewVolMm3 < 0.04);

    const reimported = await replicad.importSTEP(new Blob([bytes.slice()], { type: "application/step" }));
    const occtVol = meshVolumeMm3(reimported.mesh({ tolerance: 0.25, angularTolerance: 20 }));
    assert.ok(
      Math.abs(occtVol - previewVolMm3) / previewVolMm3 < 0.04,
      `Re-imported vase STEP vol ${(occtVol / 1000).toFixed(1)} cm³ drifted from preview ${(previewVolMm3 / 1000).toFixed(1)} cm³`,
    );

    // Volume parity guard must reject wildly mismatched expected volumes so caller falls back cleanly
    await assert.rejects(
      () => exportCustomSpecToAnalyticStep(replicad, hollowVase, { scale: 1 }, previewVolMm3 * 3),
      /diverged/i,
    );

    // A 4-corner ring starting at the inner bottom corner must also export hollow (not a solid disc)
    const innerBottomRing: CustomAssemblySpec = {
      id: "spacer-ring",
      title: "Spacer Ring",
      description: "20 mm OD, 8.4 mm ID, 12 mm tall ring starting at inner bottom corner",
      primitives: [
        {
          id: "ring",
          name: "Ring",
          kind: "revolve_profile",
          operation: "add",
          position: [0, 0, 6],
          size: [20, 20, 12],
          profile2d: [
            [4.2, 0],
            [10, 0],
            [10, 12],
            [4.2, 12],
          ],
          colorHex: "#c4694b",
        },
      ],
    };
    const ringPreview = buildCustomAssembly(innerBottomRing, { scale: 1 }, {}, "standard", mApi);
    const ringVol = ringPreview.parts[0].volumeMm3;
    const expectedRingVol = Math.PI * (10 * 10 - 4.2 * 4.2) * 12; // ~3105 mm³ (solid would be ~3770)
    assert.ok(Math.abs(ringVol - expectedRingVol) < 60, `Expected hollow ring preview ~3105 mm³, got ${ringVol}`);

    const ringStep = await exportCustomSpecToAnalyticStep(replicad, innerBottomRing, { scale: 1 }, ringVol);
    assert.ok(
      ringStep.volumeMm3 && Math.abs(ringStep.volumeMm3 - expectedRingVol) / expectedRingVol < 0.04,
      `Expected hollow ring STEP ~3105 mm³, got ${ringStep.volumeMm3}`,
    );
    const ringReimported = await replicad.importSTEP(new Blob([ringStep.bytes.slice()], { type: "application/step" }));
    const ringOcctVol = meshVolumeMm3(ringReimported.mesh({ tolerance: 0.1, angularTolerance: 10 }));
    assert.ok(
      Math.abs(ringOcctVol - expectedRingVol) / expectedRingVol < 0.02,
      `Re-imported hollow ring STEP vol ${ringOcctVol.toFixed(1)} mm³ drifted from ~${expectedRingVol.toFixed(1)} mm³`,
    );
  });

  it("exports connected-shell coplanar-merged AP242 STEP with exact OCCT volume parity across showcases", async () => {
    const showcases = [
      { id: "phone-stand" as const, build: (p: Record<string, number>) => buildPhoneStandAssembly(p, {}, "standard", mApi) },
      { id: "headphone-clamp" as const, build: (p: Record<string, number>) => buildHeadphoneClampAssembly(p, {}, "standard") },
      { id: "desk-figurine" as const, build: (p: Record<string, number>) => buildDeskFigurineAssembly(p, {}, "standard") },
    ];

    for (const { id, build } of showcases) {
      const params: Record<string, number> = {};
      for (const d of SHOWCASE_ASSEMBLIES[id].defaultParams) params[d.key] = d.value;
      const built = build(params);
      const pMap = new Map(built.parts.map((p) => [p.partId, p]));
      const insts = built.instances.filter((i) => (pMap.get(i.partId)?.process ?? "print") !== "reference");
      const stlVolMm3 = insts.reduce((acc, i) => acc + (pMap.get(i.partId)?.volumeMm3 ?? 0), 0);

      const stepBytes = buildStepAp242(id, built.parts, insts);
      const imported = await replicad.importSTEP(new Blob([stepBytes.slice()], { type: "application/step" }));
      const occtVolMm3 = meshVolumeMm3(imported.mesh({ tolerance: 0.25, angularTolerance: 30 }));
      const diffPct = (Math.abs(occtVolMm3 - stlVolMm3) / stlVolMm3) * 100;
      assert.ok(
        diffPct < 0.5,
        `${id} STEP vol ${(occtVolMm3 / 1000).toFixed(2)} cm³ vs STL ${(stlVolMm3 / 1000).toFixed(2)} cm³ (${diffPct.toFixed(2)}% diff)`,
      );
      assert.ok(countOcctSolids(imported) >= insts.length);
    }

    // Planetary gear STEP drops from 28.9 MB to < 16 MB via coplanar face merging while preserving all shells
    const pgParams: Record<string, number> = {};
    for (const d of SHOWCASE_ASSEMBLIES["planetary-gear"].defaultParams) pgParams[d.key] = d.value;
    const pg = buildPlanetaryGearAssembly(pgParams, {}, "standard");
    const pgStep = buildStepAp242("planetary-gear", pg.parts, pg.instances);
    assert.ok(pgStep.byteLength < 16 * 1024 * 1024, `Planetary gear STEP too large: ${(pgStep.byteLength / 1048576).toFixed(2)} MB`);
    const pgText = new TextDecoder().decode(pgStep);
    assert.ok((pgText.match(/=MANIFOLD_SOLID_BREP\(/g) ?? []).length >= 7);
  });

  it("exports analytic B-Rep STEP spur_gear with real involute teeth alongside an enclosure (never a solid cube)", async () => {
    const gearAndBox: CustomAssemblySpec = {
      id: "gear-enclosure",
      title: "Gear & Mount",
      description: "Spur gear paired with mounting block",
      primitives: [
        {
          id: "mount_box",
          name: "Mount Base",
          kind: "box",
          operation: "add",
          position: [0, 0, 3],
          size: [60, 60, 6],
          colorHex: "#3e4652",
        },
        {
          id: "drive_gear",
          name: "Drive Spur Gear",
          kind: "spur_gear",
          operation: "add",
          position: [0, 0, 12],
          size: [40, 40, 10],
          teeth: 16,
          moduleMm: 2,
          boreDiameter: 8,
          backlashMm: 0.25,
          colorHex: "#c4694b",
        },
      ],
    };

    const preview = buildCustomAssembly(gearAndBox, { scale: 1 }, {}, "standard", mApi);
    const previewTotalVol = preview.parts.reduce((acc, p) => acc + p.volumeMm3, 0);
    const { bytes, volumeMm3 } = await exportCustomSpecToAnalyticStep(
      replicad,
      gearAndBox,
      { scale: 1 },
      previewTotalVol,
    );
    assert.ok(volumeMm3 && Math.abs(volumeMm3 - previewTotalVol) / previewTotalVol < 0.04);

    // A solid 40x40x10 cube would add 16,000 mm³ (total ~37,600 mm³); real gear + box is ~29,000 mm³!
    const reimported = await replicad.importSTEP(new Blob([bytes.slice()], { type: "application/step" }));
    const occtVol = meshVolumeMm3(reimported.mesh({ tolerance: 0.25, angularTolerance: 25 }));
    assert.ok(
      Math.abs(occtVol - previewTotalVol) / previewTotalVol < 0.04,
      `Gear+box STEP vol ${occtVol.toFixed(0)} drifted from preview ${previewTotalVol.toFixed(0)} (would be ~37600 if gear fell back to cube)`,
    );
    assert.ok(countOcctSolids(reimported) >= 2);
  });
});

describe("1:1 SVG Template & Offline kit.zip", () => {
  it("exports planetary gear and headphone clamp 1:1 templates and complete kit.zip archives", () => {
    const configs = [
      { id: "planetary-gear" as const, build: (p: Record<string, number>) => buildPlanetaryGearAssembly(p, {}, "standard") },
      { id: "headphone-clamp" as const, build: (p: Record<string, number>) => buildHeadphoneClampAssembly(p, {}, "standard") },
    ];

    for (const { id, build } of configs) {
      const def = SHOWCASE_ASSEMBLIES[id];
      const params: Record<string, number> = {};
      for (const d of def.defaultParams) params[d.key] = d.value;
      const built = build(params);
      const svg = buildOneToOneTemplateSvg(built.parts, built.instances, { projectTitle: def.title });
      assert.ok((svg.match(/<path d="M/g) ?? []).length >= 5, `${id} template missing contours`);

      const kit = buildOfflineKitZip(built.parts, built.instances, {
        projectTitle: def.title,
        printerName: "Bambu Lab P1S",
        bedSizeMm: [256, 256],
        buildSteps: def.buildSteps,
        bom: def.bom,
        overallBbox: computeOverallBBox(built.parts, built.instances),
        totalMassGrams: 50,
      });
      const files = Object.keys(unzipSync(kit));
      assert.ok(files.includes("index.html"));
      assert.ok(files.includes("files/template-1to1.svg"));
      assert.ok(files.includes("files/assembly.step"));
      assert.ok(files.includes("files/plate-01.3mf"));
      assert.ok(files.includes("files/make.md"));
    }
  });

  it("splits overflowing multi-part assemblies across multiple plates in 3MF export", () => {
    const bigSpec: CustomAssemblySpec = {
      id: "multi-plate-test",
      title: "Multi Plate Batch",
      description: "6 large blocks that exceed a single 180x180 bed",
      primitives: Array.from({ length: 6 }, (_, i) => ({
        id: `block_${i}`,
        name: `Block ${i + 1}`,
        kind: "box" as const,
        operation: "add" as const,
        partGroup: `grp_${i}`,
        position: [i * 110, 0, 10] as [number, number, number],
        size: [95, 95, 20] as [number, number, number],
        colorHex: "#c4694b",
      })),
    };
    const built = buildCustomAssembly(bigSpec, { scale: 1 }, {}, "standard", mApi);
    assert.equal(built.parts.length, 6);
    const bytes = buildMultiSlicer3mf("Multi Plate Batch", built.parts, built.instances, {
      bedSizeMm: [180, 180],
      printerName: "Bambu Lab A1 mini",
    });
    const unzipped = unzipSync(bytes);
    const settingsXml = new TextDecoder().decode(unzipped["Metadata/model_settings.config"]);
    const plateMatches = settingsXml.match(/<plate>/g) ?? [];
    assert.ok(plateMatches.length >= 3, `Expected >= 3 plates for 6x95mm blocks on 180mm bed, got ${plateMatches.length}`);
  });
});
