import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { describe, it } from "node:test";
import { MujocoWorld, type MujocoModule } from "@/lib/physics/mujoco-sim";

describe("Real MuJoCo WASM mj_step solver", () => {
  it("drops a rigid body under gravity, makes oak-desk contact, and lifts under grab force", async () => {
    const mod = await import("../node_modules/mujoco-js/dist/mujoco_wasm.js");
    const loadMujoco = (mod as unknown as { default: () => Promise<MujocoModule> }).default;
    const mj = await loadMujoco();

    const world = new MujocoWorld(mj, "unit_test", [
      {
        id: "assembly",
        originMm: [0, 0, 0],
        radiusMm: 50,
        heightMm: 100,
        massGrams: 212,
        friction: 0.48,
        shape: "box",
      },
      {
        id: "mug",
        originMm: [195, -55, 0],
        radiusMm: 54,
        heightMm: 94,
        massGrams: 340,
        friction: 0.62,
        shape: "cylinder",
      },
    ]);

    try {
      // 1. Drop assembly from Z = 140 mm above desk and step 0.45s
      world.setBodyState("assembly", [0, 0, 140], [10, -8, 0], [40, 0, 0], [20, 0, 0]);
      let sawContact = false;
      for (let i = 0; i < 28; i++) {
        const res = world.step(0.016);
        if (res.contactCount > 0) sawContact = true;
      }
      const afterDrop = world.readBody("assembly")!;
      assert.equal(sawContact, true, "MuJoCo must detect real desk plane contacts");
      assert.ok(afterDrop.offsetMm[2] < 25, `Expected body to fall onto desk, got Z=${afterDrop.offsetMm[2]}`);

      // 2. Apply hand-weld grab force targeting Z = 120 mm and verify MuJoCo lifts it
      for (let i = 0; i < 30; i++) {
        world.step(0.016, { bodyId: "assembly", targetOffsetMm: [30, -15, 120] });
      }
      const afterGrab = world.readBody("assembly")!;
      assert.ok(afterGrab.offsetMm[2] > 60, `Expected grab force to lift body, got Z=${afterGrab.offsetMm[2]}`);
      assert.ok(afterGrab.offsetMm[0] > 10, `Expected grab force to move body in +X, got X=${afterGrab.offsetMm[0]}`);
    } finally {
      world.dispose();
    }
  });

  it("uses real convex-hull collision + off-center COM so a top-heavy body genuinely topples", async () => {
    const mod = await import("../node_modules/mujoco-js/dist/mujoco_wasm.js");
    const loadMujoco = (mod as unknown as { default: () => Promise<MujocoModule> }).default;
    const mj = await loadMujoco();

    // Narrow 20x20 mm base, 140 mm tall with overhanging top lip at X = +45 mm and high off-center COM
    const hullVerticesMm = [
      -10, -10, 0,   10, -10, 0,   10, 10, 0,   -10, 10, 0,
      -10, -10, 140, 10, -10, 140, 10, 10, 140, -10, 10, 140,
      45, 0, 140,
    ];
    const world = new MujocoWorld(mj, "topple_test", [
      {
        id: "top_heavy",
        originMm: [0, 0, 0],
        radiusMm: 25,
        heightMm: 140,
        massGrams: 120,
        friction: 0.48,
        extentsMm: [55, 20, 140],
        comMm: [22, 0, 110],
        hullVerticesMm,
      },
    ]);

    try {
      // Drop from just 20 mm above desk and let gravity act for 1.5s
      world.setBodyState("top_heavy", [0, 0, 20], [0, 4, 0], [0, 0, 0], [0, 0, 0]);
      for (let i = 0; i < 95; i++) {
        world.step(0.016);
      }
      const settled = world.readBody("top_heavy")!;
      const tiltDeg = Math.hypot(settled.rotDeg[0], settled.rotDeg[1]);
      assert.ok(tiltDeg > 35, `Expected top-heavy convex hull to topple (>35 deg), got ${tiltDeg.toFixed(1)} deg`);
    } finally {
      world.dispose();
    }
  });

  it("loads mujoco_wasm.js from /wasm/ at runtime and configures Turbopack Node built-in stubs", () => {
    const root = process.cwd();
    const workerSrc = fs.readFileSync(path.join(root, "src/workers/mujoco.worker.ts"), "utf8");
    assert.equal(
      /import\(\s*["']mujoco-js["']\s*\)/.test(workerSrc),
      false,
      "mujoco.worker.ts must not bundle the 11 MB mujoco-js file through Turbopack/webpack",
    );
    assert.match(workerSrc, /\/wasm\/mujoco_wasm\.js/);

    const copyScript = fs.readFileSync(path.join(root, "scripts/copy-wasm.mjs"), "utf8");
    assert.match(copyScript, /mujoco_wasm\.js/);
    assert.equal(
      fs.existsSync(path.join(root, "public/wasm/mujoco_wasm.js")),
      true,
      "public/wasm/mujoco_wasm.js must be staged by scripts/copy-wasm.mjs",
    );

    const nextConfigSrc = fs.readFileSync(path.join(root, "next.config.ts"), "utf8");
    assert.match(nextConfigSrc, /turbopack:\s*\{[\s\S]*resolveAlias/);
  });
});
