import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { after, afterEach, beforeEach, describe, it } from "node:test";
import { zodSchema } from "ai";
import { POST as cadAuthor } from "@/app/api/cad-author/route";
import { authorDeadlineMs } from "@/lib/ai/author-deadline";
import { briefThinkingHint } from "@/lib/ai/structured-output";
import { sanitizeAiError } from "@/lib/ai/error-sanitize";
import { VisionCritiqueSchema } from "@/lib/ai/schemas";
import { PROVIDER_PRESETS } from "@/lib/ai/providers-catalog";
import { isStaleBuildError } from "@/lib/crash-report";
import { expandCustomSpec } from "@/lib/kernel/custom-grouping";
import { getCadKernelSupervisor } from "@/lib/kernel/supervisor";
import { runMultimodalRefinementLoop } from "@/lib/vision/refinement-loop";
import { useWorkbenchStore } from "@/stores/useWorkbenchStore";
import type { CustomAssemblySpec, PackedPartMesh, PartInstance } from "@/workers/protocol";

const spec = (height: number, count = 2): CustomAssemblySpec => ({
  id: "t",
  title: "Windmill",
  description: "d",
  primitives: Array.from({ length: count }, (_, i) => ({
    id: `p${i}`,
    name: `Part ${i}`,
    kind: "box" as const,
    operation: "add" as const,
    position: [i * 40, 0, height / 2] as [number, number, number],
    size: [30, 30, height] as [number, number, number],
    colorHex: "#9caf88",
  })),
});

type AuthorStep = { result: CustomAssemblySpec } | { partial: CustomAssemblySpec } | "dropped";
type CritiqueStep = "PASS" | "REVISE" | "error";

const originalFetch = globalThis.fetch;
const supervisor = getCadKernelSupervisor();
const originalBuild = supervisor.build;

/** One triangle per primitive is enough: these tests are about which round gets delivered. */
function fakeBuild(req: { customSpec?: CustomAssemblySpec | null }) {
  const prims = req.customSpec?.primitives ?? [];
  const parts = prims.map((p) => ({
    partId: p.id,
    name: p.name,
    process: "print",
    positions: new Float32Array([0, 0, 0, 10, 0, 0, 0, 10, p.size[2]]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2]),
    bbox: [0, 0, 0, 10, 10, p.size[2]],
    massGrams: 1,
    volumeMm3: 1,
    features: [],
    faceOf: new Uint32Array([0]),
    edgeLines: new Float32Array(),
    facesMeta: [],
  })) as unknown as PackedPartMesh[];
  const instances = prims.map((p) => ({
    bodyId: p.id,
    partId: p.id,
    name: p.name,
    colorHex: p.colorHex,
    material: "pla",
    materialLabel: "PLA",
    matrix16: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    explodeDir: [0, 0, 1],
  })) as unknown as PartInstance[];
  return Promise.resolve({
    elapsedMs: 1,
    cacheHitRatio: 0,
    wasmStatus: { replicadReady: true, manifoldReady: true },
    parts,
    instances,
    overallBbox: [0, 0, 0, 10, 10, prims[0]?.size[2] ?? 1],
    totalMassGrams: prims.length,
    diagnostics: [],
  });
}

function mockAi(author: AuthorStep[], critiques: CritiqueStep[], sketch?: CustomAssemblySpec) {
  const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/sketch")) return sketch ? json({ sketch }) : json({ error: "x" }, 500);
    if (url.includes("/api/vision/critique")) {
      const step = critiques.shift();
      if (step === "error") return json({ error: "Vision overloaded" }, 500);
      const score = step === "PASS" ? 5 : 3;
      return json({
        critique: {
          verdict: step,
          scores: {
            proportionAndSilhouette: score,
            structuralIntegrity: score,
            manufacturability: score,
            industrialCraft: score,
          },
          defects: step === "PASS" ? [] : [{ severity: "major", description: "gap", fix: "x" }],
        },
      });
    }
    const step = author.shift();
    const lines: unknown[] = [{ type: "ping" }];
    if (step && step !== "dropped") {
      const s = "result" in step ? step.result : step.partial;
      lines.push({ type: "progress", title: s.title, primitives: s.primitives });
      if ("result" in step) {
        lines.push({
          type: "result",
          data: { summary: "Made it.", changeTitle: "v", changeReason: "r", customAssembly: s },
        });
      }
    }
    return new Response(lines.map((l) => `${JSON.stringify(l)}\n`).join(""), {
      headers: { "Content-Type": "application/x-ndjson" },
    });
  }) as typeof fetch;
}

const state = () => useWorkbenchStore.getState();
const lastMessage = () => state().chatMessages[state().chatMessages.length - 1];
const shownHeight = () => state().customSpec?.primitives[0].size[2];

describe("AI refinement delivery", () => {
  beforeEach(() => {
    supervisor.build = fakeBuild as unknown as typeof supervisor.build;
    useWorkbenchStore.setState({
      assemblyId: "custom",
      customSpec: null,
      importedModel: null,
      parts: [],
      instances: [],
      versions: [],
      activeVersion: 1,
      chatMessages: [],
      projectTitle: "New Build",
      byok: { ...state().byok, maxVisionRounds: 3 },
    });
  });
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });
  after(() => {
    supervisor.build = originalBuild;
  });

  it("delivers the finished round when a later round is dropped or only partly streamed", async () => {
    for (const second of ["dropped", { partial: spec(99, 1) }] as AuthorStep[]) {
      useWorkbenchStore.setState({ versions: [], customSpec: null, parts: [], chatMessages: [] });
      mockAi([{ result: spec(30) }, second], ["REVISE"]);
      await runMultimodalRefinementLoop("Make a windmill", [], { freshBuild: true });
      assert.equal(shownHeight(), 30);
      assert.equal(state().versions.length, 1);
      assert.equal(lastMessage().artifactCard?.version, "v1");
      assert.match(lastMessage().content, /Kept the build from round 1/);
      assert.doesNotMatch(lastMessage().content, /Request failed/);
    }
  });

  it("keeps the checked round when the next round's visual check fails", async () => {
    mockAi([{ result: spec(30) }, { result: spec(4) }], ["REVISE", "error"]);
    await runMultimodalRefinementLoop("Make a windmill", [], { freshBuild: true });
    assert.equal(shownHeight(), 30);
    assert.equal(state().versions.length, 1);
    assert.match(lastMessage().content, /Round 2 could not be visually checked/);
  });

  it("labels a leftover sketch or partial build as unfinished, without a version card", async () => {
    mockAi(["dropped"], [], spec(50, 1));
    await runMultimodalRefinementLoop("Make a windmill", [], { freshBuild: true });
    assert.match(state().projectTitle, /\(rough sketch\)$/);
    assert.match(lastMessage().content, /only the rough first sketch/);
    assert.equal(lastMessage().artifactCard, undefined);

    useWorkbenchStore.setState({ versions: [], customSpec: null, parts: [], chatMessages: [] });
    mockAi([{ partial: spec(30, 2) }], []);
    await runMultimodalRefinementLoop("Make a windmill", [], { freshBuild: true });
    assert.match(state().projectTitle, /\(unfinished\)$/);
    assert.match(lastMessage().content, /Only 2 parts arrived/);
  });

  it("leaves the previous model untouched when an edit stops part-way", async () => {
    mockAi([{ result: spec(30) }], ["PASS"]);
    await runMultimodalRefinementLoop("Make a windmill", [], { freshBuild: true });
    mockAi([{ partial: spec(99, 1) }], []);
    await runMultimodalRefinementLoop("make it taller", []);
    assert.equal(shownHeight(), 30);
    assert.equal(state().parts.length, 2);
    assert.equal(state().versions.length, 1);
    assert.match(lastMessage().content, /previous model is unchanged/);
  });

  it("restores the whole recipe, including suppressed features, after a failed edit", async () => {
    mockAi([{ result: spec(30) }], ["PASS"]);
    await runMultimodalRefinementLoop("Make a windmill", [], { freshBuild: true });
    useWorkbenchStore.setState({ suppressedFeatures: { p0: true } });
    const before = state();
    mockAi([{ result: { ...spec(4), title: "Other" } }, { result: { ...spec(5), title: "Third" } }], ["REVISE", "error"]);
    await runMultimodalRefinementLoop("make it flatter", []);
    assert.equal(shownHeight(), 4);
    assert.equal(state().projectTitle, "Other");
    assert.equal(state().versions.length, 2);

    useWorkbenchStore.setState({ ...before });
    mockAi([{ partial: spec(99, 1) }], []);
    await runMultimodalRefinementLoop("make it taller", []);
    assert.deepEqual(state().suppressedFeatures, { p0: true });
    assert.equal(state().versions.length, 1);
  });

  it("applies paramUpdates together with assemblyPatch or customAssembly, and honors patched size over stale sizeExpr", async () => {
    const parametricPlate = (): CustomAssemblySpec => ({
      id: "plate-1",
      title: "Plate",
      description: "Parametric plate",
      params: [{ key: "height", label: "Height", value: 50, min: 20, max: 100, step: 1, unit: "mm" }],
      primitives: [
        {
          id: "wall",
          name: "Wall",
          kind: "box",
          operation: "add",
          position: [0, 0, 25],
          positionExpr: ["0", "0", "height / 2"],
          size: [4, 30, 50],
          sizeExpr: ["4", "30", "height"],
          colorHex: "#9caf88",
        },
      ],
    });

    const mockReply = (reply: Record<string, unknown>) => {
      const json = (body: unknown, status = 200) =>
        new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/vision/critique")) return json({ skipped: true });
        return json({
          summary: "Increased height to 60 mm.",
          changeTitle: "Taller plate",
          changeReason: "Requested",
          ...reply,
        });
      }) as typeof fetch;
    };

    const seedPlate = () => {
      useWorkbenchStore.getState().setCustomAssembly(parametricPlate());
      return supervisor
        .build({
          assemblyId: "custom",
          params: state().params,
          suppressedFeatures: {},
          customSpec: state().customSpec,
          quality: "standard",
        })
        .then((res) => useWorkbenchStore.getState().setBuildResult(res));
    };

    const evaluatedHeight = () => {
      const st = state();
      return expandCustomSpec(st.customSpec!, st.params)[0].size[2];
    };

    // 1. paramUpdates + assemblyPatch (with sizeExpr still referencing height)
    await seedPlate();
    mockReply({
      paramUpdates: { height: 60 },
      assemblyPatch: { update: [{ id: "wall", size: [4, 30, 60], sizeExpr: ["4", "30", "height"] }] },
    });
    await runMultimodalRefinementLoop("Make it 60 mm tall", []);
    assert.equal(state().params.height, 60);
    assert.equal(evaluatedHeight(), 60);

    // 2. paramUpdates + customAssembly (whose params still had old height=50)
    await seedPlate();
    const staleCustom = parametricPlate();
    staleCustom.primitives[0].size = [4, 30, 60];
    mockReply({
      paramUpdates: { height: 60 },
      customAssembly: staleCustom,
    });
    await runMultimodalRefinementLoop("Make it 60 mm tall", []);
    assert.equal(state().params.height, 60);
    assert.equal(evaluatedHeight(), 60);

    // 3. assemblyPatch with new numeric size while primitive still has old sizeExpr
    await seedPlate();
    mockReply({
      assemblyPatch: { update: [{ id: "wall", size: [4, 30, 60] }] },
    });
    await runMultimodalRefinementLoop("Make it 60 mm tall", []);
    assert.equal(evaluatedHeight(), 60);

    // 4. paramUpdates-only followed by a subsequent assemblyPatch keeps the updated param
    await seedPlate();
    mockReply({ paramUpdates: { height: 60 } });
    await runMultimodalRefinementLoop("Make it 60 mm tall", []);
    assert.equal(state().params.height, 60);
    mockReply({
      assemblyPatch: {
        add: [
          {
            id: "boss",
            name: "Boss",
            kind: "cylinder",
            operation: "add",
            position: [0, 0, 5],
            size: [8, 8, 10],
            colorHex: "#9caf88",
          },
        ],
      },
    });
    await runMultimodalRefinementLoop("Add a boss", []);
    assert.equal(state().params.height, 60);
    assert.equal(evaluatedHeight(), 60);
  });
});

describe("CAD Author deadline & crash classification", () => {
  it("only limits the request on Vercel or when configured", () => {
    assert.equal(authorDeadlineMs({}), null);
    assert.equal(authorDeadlineMs({ VERCEL: "1" }), 275_000);
    assert.equal(authorDeadlineMs({ O3D_AUTHOR_DEADLINE_MS: "5000" }), 5000);
  });

  it("reports a clear timeout instead of silently dropping a model that never answers", async () => {
    const upstream = http.createServer((_req, res) => {
      res.setHeader("Content-Type", "text/event-stream");
      res.write(": thinking\n\n");
    });
    await new Promise<void>((r) => upstream.listen(0, "127.0.0.1", r));
    process.env.O3D_AUTHOR_DEADLINE_MS = "400";
    try {
      const res = await cadAuthor(
        new Request("http://localhost/api/cad-author", {
          method: "POST",
          headers: {
            "x-stream-ndjson": "1",
            "x-byok-protocol": "openai",
            "x-byok-key": "test",
            "x-byok-model": "deepseek-flash",
            "x-byok-base-url": `http://127.0.0.1:${(upstream.address() as AddressInfo).port}/v1`,
          },
          body: JSON.stringify({ userPrompt: "cup", assemblyId: "custom", currentParams: {}, paramDefs: [] }),
        }),
      );
      const events = (await res.text())
        .split("\n")
        .filter(Boolean)
        .map((l) => JSON.parse(l) as { type: string; status?: number; error?: string });
      const last = events[events.length - 1];
      assert.equal(last.type, "error");
      assert.equal(last.status, 504);
      assert.match(last.error ?? "", /did not finish within/);
    } finally {
      delete process.env.O3D_AUTHOR_DEADLINE_MS;
      upstream.closeAllConnections();
      upstream.close();
    }
  });

  it("no longer offers delisted models", () => {
    assert.doesNotMatch(JSON.stringify(PROVIDER_PRESETS.find((p) => p.presetId === "siliconflow")), /Qwen2\.5-VL-72B/);
  });

  it("asks only DeepSeek models to think briefly", () => {
    assert.match(briefThinkingHint("deepseek-ai/DeepSeek-V4.1-Flash"), /Think briefly/);
    assert.equal(briefThinkingHint("claude-sonnet-5-6"), "");
  });

  it("accepts a visual check whose defect uses an unlisted category", () => {
    const answer = (category: unknown) => ({
      verdict: "REVISE",
      scores: { proportionAndSilhouette: 3, structuralIntegrity: 3, manufacturability: 3, industrialCraft: 3 },
      defects: [{ severity: "major", category, viewObservedIn: "iso", description: "d", actionableFix: "f" }],
    });
    assert.equal(VisionCritiqueSchema.parse(answer("structuralIntegrity")).defects[0].category, "floating");
    const bad = VisionCritiqueSchema.safeParse(answer(undefined));
    assert.equal(bad.success, false);
    assert.doesNotMatch(sanitizeAiError(bad.error), /invalid_type|path/);
    const json = JSON.stringify(zodSchema(VisionCritiqueSchema).jsonSchema);
    assert.match(json, /"required":\["severity","category"/);
    assert.match(json, /"missing_feature"/);
  });

  it("tells later rounds that the user's change is already applied", async () => {
    const bodies: string[] = [];
    const upstream = http.createServer((req, res) => {
      let b = "";
      req.on("data", (d) => (b += d));
      req.on("end", () => {
        bodies.push(b);
        res.statusCode = 400;
        res.end('{"error":{"message":"x"}}');
      });
    });
    await new Promise<void>((r) => upstream.listen(0, "127.0.0.1", r));
    const send = async (iteration: number) => {
      bodies.length = 0;
      const res = await cadAuthor(
        new Request("http://localhost/api/cad-author", {
          method: "POST",
          headers: {
            "x-stream-ndjson": "1",
            "x-byok-protocol": "openai",
            "x-byok-key": "test",
            "x-byok-model": "deepseek-flash",
            "x-byok-base-url": `http://127.0.0.1:${(upstream.address() as AddressInfo).port}/v1`,
          },
          body: JSON.stringify({ userPrompt: "20 mm taller", assemblyId: "custom", currentParams: {}, paramDefs: [], iteration }),
        }),
      );
      await res.text();
      return bodies[0];
    };
    try {
      assert.doesNotMatch(await send(1), /ALREADY APPLIED/);
      assert.match(await send(2), /ALREADY APPLIED/);
    } finally {
      upstream.close();
    }
  });

  it("recognises chunks replaced by a newer deployment", () => {
    assert.equal(isStaleBuildError({ name: "ChunkLoadError", message: "x" }), true);
    assert.equal(isStaleBuildError({ name: "Error", message: "Loading chunk 1278 failed." }), true);
    assert.equal(isStaleBuildError({ name: "TypeError", message: "x is not a function" }), false);
  });
});
