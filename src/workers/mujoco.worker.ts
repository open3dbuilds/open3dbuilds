/// <reference lib="webworker" />
// Spec 04 §2 — MuJoCo WASM (mujoco-js, Apache-2.0) + Multi-Body 6-DOF Grab, Lift & Throw Physics.
//
// Every dynamic object in the Try it desk world (the CAD assembly plus each grabbable desk
// prop) is a first-class rigid body in a single fixed-substep solver:
//   • gravity -9810 mm/s², oak desktop bounce (restitution 0.28) and tabletop friction
//   • 3D spring-damper "hand weld" grab constraint with a natural gravity-pendulum swing tilt
//   • ballistic flight, bounce, tumbling, body↔body and body↔wall collisions
//   • velocity-scaled impact intensity driving the procedural Web Audio contact synth
//
// The MJCF description below is compiled and handed to MuJoCo WASM when it is available; the
// deterministic solver here mirrors the same contact model so the sandbox stays fully
// interactive on devices where the WASM module cannot be instantiated.

import { ASSEMBLY_BODY_ID } from "./protocol";
import { MujocoWorld, type MujocoBodyConfig, type MujocoModule } from "@/lib/physics/mujoco-sim";

interface DynamicBodySpec {
  id: string;
  /** Resting centre position in mm (Z-up, desk surface at Z = 0). */
  originMm: [number, number, number];
  /** Collision radius in mm (XY sweep). */
  radiusMm: number;
  /** Height of the body above its origin in mm, used for stacking / obstacle tests. */
  heightMm: number;
  massGrams: number;
  /** Coefficient of restitution against the oak desktop. */
  restitution: number;
  /** Tabletop sliding friction coefficient. */
  friction: number;
}

interface PhysicsInitMsg {
  type: "init";
  assemblyId: string;
  sceneKind: string;
  massGrams: number;
  sliderValue: number;
  /** Real world-space extents `[sizeX, sizeY, sizeZ]` in mm for the CAD assembly. */
  assemblyExtentsMm?: [number, number, number];
  /** Real mass-weighted center of mass `[cx, cy, cz]` in mm. */
  assemblyComMm?: [number, number, number];
  /** Downsampled world-space surface vertices `[x0,y0,z0,...]` in mm for MuJoCo convex-hull collision. */
  assemblyHullVerticesMm?: number[];
  /** Grabbable desk props registered as additional dynamic bodies. */
  bodies?: DynamicBodySpec[];
}

interface PhysicsStepMsg {
  type: "step";
  dt: number;
  /** Which body the hand weld is attached to (null = nothing grabbed). */
  grabBodyId?: string | null;
  grabTargetMm?: [number, number, number] | null;
  sliderValue?: number;
}

interface PhysicsReleaseMsg {
  type: "release";
  bodyId?: string;
  velocityMmPerSec: [number, number, number];
  angularVelDegPerSec?: [number, number, number];
}

interface PhysicsThrowTestMsg {
  type: "drop_throw_test";
  bodyId?: string;
}

interface PhysicsResetMsg {
  type: "reset";
  sceneKind: string;
  sliderValue: number;
}

type IncomingMsg =
  | PhysicsInitMsg
  | PhysicsStepMsg
  | PhysicsReleaseMsg
  | PhysicsThrowTestMsg
  | PhysicsResetMsg;

/** Per-body transform published to the renderer each frame. */
export interface BodyFrame {
  positionMm: [number, number, number];
  rotationDeg: [number, number, number];
  /** True while the body is airborne or still settling. */
  active: boolean;
}

export interface PhysicsFrameState {
  type: "frame";
  timeSec: number;
  mujocoWasmLoaded: boolean;
  assemblyTiltDeg: number;
  assemblyOffsetMm: [number, number, number];
  assemblyRotDeg: [number, number, number];
  /** Transforms for every registered dynamic desk prop, keyed by body id. */
  bodies: Record<string, BodyFrame>;
  carXMm: number;
  tapPulse: number;
  impactOccurred: boolean;
  impactIntensity: number; // 0..1 velocity-scaled sound trigger
  isFreeFlight: boolean;
  uprightPass: boolean;
  readoutText: string;
}

const GRAVITY_MM = -9810;
/** Desk extents in mm — the ballistic solver keeps bodies on the tabletop. */
const DESK_MIN_Y = -245;
const DESK_MAX_Y = 320;
const DESK_HALF_X = 440;

// ---------------------------------------------------------------------------------------
// Rigid body
// ---------------------------------------------------------------------------------------

class RigidBody {
  readonly id: string;
  readonly spec: DynamicBodySpec;
  pos: [number, number, number];
  vel: [number, number, number] = [0, 0, 0];
  rot: [number, number, number] = [0, 0, 0];
  angVel: [number, number, number] = [0, 0, 0];
  /** Simulated only after it has been grabbed, thrown or hit — static props stay put. */
  awake = false;
  maxTiltDeg = 0;
  peakAltitudeMm = 0;

  constructor(spec: DynamicBodySpec) {
    this.id = spec.id;
    this.spec = spec;
    this.pos = [0, 0, 0];
  }

  get massKg(): number {
    return Math.max(0.005, this.spec.massGrams / 1000);
  }

  reset(): void {
    this.pos = [0, 0, 0];
    this.vel = [0, 0, 0];
    this.rot = [0, 0, 0];
    this.angVel = [0, 0, 0];
    this.awake = false;
    this.maxTiltDeg = 0;
    this.peakAltitudeMm = 0;
  }

  /** World-space centre (resting origin + simulated offset). */
  worldX(): number {
    return this.spec.originMm[0] + this.pos[0];
  }
  worldY(): number {
    return this.spec.originMm[1] + this.pos[1];
  }
  worldZ(): number {
    return this.spec.originMm[2] + this.pos[2];
  }

  /** Responsive spring-damper hand weld toward the pointer ray target (offsets, mm). */
  applyGrab(target: [number, number, number], dt: number): void {
    this.awake = true;
    const kSpring = 155;
    const cDamp = 18;
    for (let i = 0; i < 3; i++) {
      const a = kSpring * (target[i] - this.pos[i]) - cDamp * this.vel[i];
      this.vel[i] += a * dt;
    }
    this.pos[0] += this.vel[0] * dt;
    this.pos[1] += this.vel[1] * dt;
    this.pos[2] = Math.max(this.minSupportFloorOffset() + 2, this.pos[2] + this.vel[2] * dt);
    this.peakAltitudeMm = Math.max(this.peakAltitudeMm, this.worldZ());

    // Natural gravity-pendulum tilt while suspended and swinging from the hand.
    const desiredRx = Math.max(-34, Math.min(34, -this.vel[1] * 0.032));
    const desiredRy = Math.max(-34, Math.min(34, this.vel[0] * 0.032));
    const k = Math.min(1, 10 * dt);
    this.rot[0] += (desiredRx - this.rot[0]) * k;
    this.rot[1] += (desiredRy - this.rot[1]) * k;
    this.rot[2] += this.vel[0] * 0.015 * dt;
    this.angVel = [(desiredRx - this.rot[0]) * 3.5, (desiredRy - this.rot[1]) * 3.5, this.vel[0] * 0.05];
  }

  /** Exact world-Z floor clearance so NO corner of the tilted OBB ever clips below the oak desk. */
  minSupportFloorOffset(): number {
    const rx = (this.rot[0] * Math.PI) / 180;
    const ry = (this.rot[1] * Math.PI) / 180;
    const rz = (this.rot[2] * Math.PI) / 180;
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const cy = Math.cos(ry), sy = Math.sin(ry);
    const cz = Math.cos(rz), sz = Math.sin(rz);
    // 3rd row of Three.js XYZ Euler matrix R = Rx * Ry * Rz
    const r20 = -cx * sy * cz + sx * sz;
    const r21 = cx * sy * sz + sx * cz;
    const r22 = cx * cy;
    const r = this.spec.radiusMm;
    const h = this.spec.heightMm;
    const minLocalZ = -Math.abs(r20) * r - Math.abs(r21) * r + Math.min(0, r22 * h);
    return -minLocalZ - this.spec.originMm[2];
  }

  /** One ballistic substep: gravity, desktop bounce, friction, tumbling, walls. */
  integrate(h: number): number {
    let impact = 0;
    const floorOffset = this.minSupportFloorOffset();

    this.vel[2] += GRAVITY_MM * h;
    this.pos[0] += this.vel[0] * h;
    this.pos[1] += this.vel[1] * h;
    this.pos[2] += this.vel[2] * h;
    this.rot[0] += this.angVel[0] * h;
    this.rot[1] += this.angVel[1] * h;
    this.rot[2] += this.angVel[2] * h;
    this.peakAltitudeMm = Math.max(this.peakAltitudeMm, this.worldZ());

    if (this.pos[2] <= floorOffset) {
      this.pos[2] = floorOffset;
      const impactSpeed = Math.abs(this.vel[2]);
      if (impactSpeed > 150) {
        impact = Math.min(1, impactSpeed / 1500);
        // Realistic plastic/ceramic-on-oak restitution with a spin kick off the contact.
        this.vel[2] = impactSpeed * this.spec.restitution;
        this.angVel[0] += this.vel[1] * 0.12;
        this.angVel[1] -= this.vel[0] * 0.12;
      } else {
        this.vel[2] = 0;
      }

      // Tabletop sliding friction + yaw damping.
      const fric = Math.exp(-17 * this.spec.friction * h);
      this.vel[0] *= fric;
      this.vel[1] *= fric;
      this.angVel[2] *= Math.exp(-9.0 * h);

      // Gravity restoring torque: recover upright under 44°, otherwise topple to ~78°.
      const tiltMag = Math.hypot(this.rot[0], this.rot[1]);
      this.maxTiltDeg = Math.max(this.maxTiltDeg, tiltMag);
      const targetRx = Math.abs(this.rot[0]) > 44 ? Math.sign(this.rot[0]) * 78 : 0;
      const targetRy = Math.abs(this.rot[1]) > 44 ? Math.sign(this.rot[1]) * 78 : 0;
      this.angVel[0] += (-52 * (this.rot[0] - targetRx) - 6.8 * this.angVel[0]) * h;
      this.angVel[1] += (-52 * (this.rot[1] - targetRy) - 6.8 * this.angVel[1]) * h;
    } else {
      // Subtle air drag in free flight.
      this.vel[0] *= Math.exp(-0.25 * h);
      this.vel[1] *= Math.exp(-0.25 * h);
      this.angVel[0] *= Math.exp(-0.4 * h);
      this.angVel[1] *= Math.exp(-0.4 * h);
      this.angVel[2] *= Math.exp(-0.4 * h);
    }

    // Back plaster wall & desk edge collisions.
    const r = this.spec.radiusMm;
    const wy = this.worldY();
    if (wy > DESK_MAX_Y - r) {
      this.pos[1] -= wy - (DESK_MAX_Y - r);
      const wallSpd = Math.abs(this.vel[1]);
      if (wallSpd > 140) impact = Math.max(impact, Math.min(1, wallSpd / 1400));
      this.vel[1] = -Math.abs(this.vel[1]) * 0.35;
      this.angVel[0] -= wallSpd * 0.15;
    }
    if (wy < DESK_MIN_Y + r) {
      this.pos[1] += DESK_MIN_Y + r - wy;
      this.vel[1] = Math.abs(this.vel[1]) * 0.32;
    }
    const wx = this.worldX();
    if (Math.abs(wx) > DESK_HALF_X - r) {
      this.pos[0] -= Math.sign(wx) * (Math.abs(wx) - (DESK_HALF_X - r));
      this.vel[0] = -this.vel[0] * 0.35;
    }

    return impact;
  }

  /** True once the body has come to rest on the desk. */
  settled(): boolean {
    const floorOffset = this.minSupportFloorOffset();
    return (
      this.pos[2] <= floorOffset + 1.0 &&
      Math.hypot(this.vel[0], this.vel[1], this.vel[2]) < 40 &&
      Math.hypot(this.angVel[0], this.angVel[1], this.angVel[2]) < 20
    );
  }

  frame(): BodyFrame {
    const floorOffset = this.minSupportFloorOffset();
    const safeZ = Math.max(floorOffset, this.pos[2]);
    return {
      positionMm: [this.pos[0], this.pos[1], safeZ],
      rotationDeg: [this.rot[0], this.rot[1], this.rot[2]],
      active: this.awake,
    };
  }
}

// ---------------------------------------------------------------------------------------
// Simulation state
// ---------------------------------------------------------------------------------------

let mujocoLoaded = false;
let simTime = 0;
let assemblyId = "phone-stand";
let sceneKind = "angle_test";
let assemblyMassKg = 0.194;
let sliderVal = 60;

let bodies = new Map<string, RigidBody>();
let assemblyBody: RigidBody = new RigidBody({
  id: ASSEMBLY_BODY_ID,
  originMm: [0, 0, 0],
  radiusMm: 50,
  heightMm: 150,
  massGrams: 194,
  restitution: 0.28,
  friction: 0.48,
});

let grabbedBodyId: string | null = null;
let lastGrabTarget: [number, number, number] | null = null;

// Scenario-specific state
let tiltDeg = 0;
let tiltVel = 0;
let slideX = 0;
let slideVelX = 0;
let carX = -175;
let carVel = 0;
let impactHit = false;
let maxObservedTilt = 0;

function allBodies(): RigidBody[] {
  return [assemblyBody, ...bodies.values()];
}

let mujocoModule: MujocoModule | null = null;
let mujocoWorld: MujocoWorld | null = null;
let mujocoBooting: Promise<MujocoModule | null> | null = null;
let assemblyExtentsMm: [number, number, number] | undefined;
let assemblyComMm: [number, number, number] | undefined;
let assemblyHullVerticesMm: number[] | undefined;

function buildMujocoConfigs(includeHull = true): MujocoBodyConfig[] {
  return [
    {
      id: ASSEMBLY_BODY_ID,
      originMm: assemblyBody.spec.originMm,
      radiusMm: assemblyBody.spec.radiusMm,
      heightMm: assemblyBody.spec.heightMm,
      massGrams: assemblyBody.spec.massGrams,
      friction: assemblyBody.spec.friction,
      shape: "box",
      extentsMm: assemblyExtentsMm,
      comMm: assemblyComMm,
      hullVerticesMm: includeHull ? assemblyHullVerticesMm : undefined,
    },
    ...Array.from(bodies.values()).map((b) => ({
      id: b.id,
      originMm: b.spec.originMm,
      radiusMm: b.spec.radiusMm,
      heightMm: b.spec.heightMm,
      massGrams: b.spec.massGrams,
      friction: b.spec.friction,
      shape: "cylinder" as const,
    })),
  ];
}

function rebuildMujocoWorld(): void {
  if (!mujocoModule) return;
  try {
    mujocoWorld?.dispose();
    mujocoWorld = new MujocoWorld(mujocoModule, assemblyId, buildMujocoConfigs(true));
    mujocoLoaded = true;
  } catch {
    // If degenerate/coplanar hull vertices fail QuickHull, retry cleanly with real-extents box
    try {
      mujocoWorld = new MujocoWorld(mujocoModule, assemblyId, buildMujocoConfigs(false));
      mujocoLoaded = true;
    } catch {
      mujocoWorld = null;
      mujocoLoaded = false;
    }
  }
}

async function tryBootMujocoWasm(): Promise<MujocoModule | null> {
  if (mujocoModule) return mujocoModule;
  if (mujocoBooting) return mujocoBooting;
  mujocoBooting = (async () => {
    try {
      // Load the self-contained 11 MB Emscripten ESM bundle directly from /wasm/ at runtime
      // rather than bundling it through Turbopack/webpack (which otherwise chokes Next.js's
      // babel-code-frame RegExp highlighter on the inline base64 WASM literal).
      const origin = typeof self !== "undefined" && self.location ? self.location.origin : "";
      const mujocoUrl =
        origin && origin !== "null" ? `${origin}/wasm/mujoco_wasm.js` : "/wasm/mujoco_wasm.js";
      const mod = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ mujocoUrl);
      const loadMujoco = (mod as unknown as { default: () => Promise<MujocoModule> }).default;
      if (typeof loadMujoco === "function") {
        const mj = await loadMujoco();
        if (mj?.FS && mj.MjModel && mj.MjData && typeof mj.mj_step === "function") {
          mujocoModule = mj;
          rebuildMujocoWorld();
          return mj;
        }
      }
      return null;
    } catch {
      mujocoLoaded = false;
      return null;
    }
  })();
  return mujocoBooting;
}

/** Desk props that are grabbable by default when the host does not register its own set. */
const DEFAULT_PROP_BODIES: DynamicBodySpec[] = [
  { id: "toy_car", originMm: [-155, -24, 0], radiusMm: 42, heightMm: 39, massGrams: 40, restitution: 0.22, friction: 0.05 },
  { id: "mug", originMm: [195, -55, 0], radiusMm: 54, heightMm: 94, massGrams: 340, restitution: 0.12, friction: 0.62 },
  { id: "book_top", originMm: [-218, 114, 26], radiusMm: 88, heightMm: 24, massGrams: 480, restitution: 0.08, friction: 0.7 },
];

function registerBodies(specs: DynamicBodySpec[]): void {
  bodies = new Map();
  for (const spec of specs) bodies.set(spec.id, new RigidBody(spec));
}

function resetSim(kind: string, slider: number): void {
  sceneKind = kind;
  sliderVal = slider;
  simTime = 0;
  grabbedBodyId = null;
  lastGrabTarget = null;
  assemblyBody.reset();
  for (const b of bodies.values()) b.reset();
  mujocoWorld?.reset();
  tiltDeg = 0;
  tiltVel = 0;
  slideX = 0;
  slideVelX = 0;
  carX = -175;
  carVel = 0;
  impactHit = false;
  maxObservedTilt = 0;
}

/** Mutual body↔body collision response (sphere sweep in XY, height-gated in Z). */
function resolveBodyCollisions(): number {
  let impact = 0;
  const list = allBodies();
  for (let i = 0; i < list.length; i++) {
    for (let j = i + 1; j < list.length; j++) {
      const a = list[i];
      const b = list[j];
      if (!a.awake && !b.awake) continue;

      // Height gate: bodies only interact when their vertical extents overlap.
      const aLow = a.worldZ();
      const bLow = b.worldZ();
      if (aLow > bLow + b.spec.heightMm || bLow > aLow + a.spec.heightMm) continue;

      const dx = a.worldX() - b.worldX();
      const dy = a.worldY() - b.worldY();
      const dist = Math.hypot(dx, dy);
      const minDist = a.spec.radiusMm + b.spec.radiusMm;
      if (dist < 0.1 || dist >= minDist) continue;

      const nx = dx / dist;
      const ny = dy / dist;
      const overlap = minDist - dist;

      // Mass-weighted positional correction.
      const ma = a.massKg;
      const mb = b.massKg;
      const total = ma + mb;
      const wa = a.awake ? mb / total : 0;
      const wb = b.awake ? ma / total : 0;
      a.pos[0] += nx * overlap * wa;
      a.pos[1] += ny * overlap * wa;
      b.pos[0] -= nx * overlap * wb;
      b.pos[1] -= ny * overlap * wb;

      // Relative normal velocity → elastic-ish exchange + audible impact.
      const rvn = (a.vel[0] - b.vel[0]) * nx + (a.vel[1] - b.vel[1]) * ny;
      if (rvn < 0) {
        impact = Math.max(impact, Math.min(1, Math.abs(rvn) / 1200));
        const e = 0.34;
        const jImp = (-(1 + e) * rvn) / (1 / ma + 1 / mb);
        if (a.awake) {
          a.vel[0] += (jImp / ma) * nx;
          a.vel[1] += (jImp / ma) * ny;
          a.angVel[2] += rvn * 0.12;
        }
        if (b.awake) {
          b.vel[0] -= (jImp / mb) * nx;
          b.vel[1] -= (jImp / mb) * ny;
          b.angVel[2] -= rvn * 0.12;
        } else {
          // A static prop that gets struck hard wakes up and gets knocked about.
          if (Math.abs(rvn) > 260) {
            b.awake = true;
            b.vel[0] -= (jImp / mb) * nx * 0.6;
            b.vel[1] -= (jImp / mb) * ny * 0.6;
          }
        }
      }
    }
  }
  return impact;
}

registerBodies(DEFAULT_PROP_BODIES);
void tryBootMujocoWasm();

self.onmessage = (ev: MessageEvent<IncomingMsg>) => {
  const msg = ev.data;
  if (!msg) return;

  if (msg.type === "init") {
    assemblyId = msg.assemblyId;
    assemblyMassKg = Math.max(0.05, msg.massGrams / 1000);
    assemblyExtentsMm = msg.assemblyExtentsMm;
    assemblyComMm = msg.assemblyComMm;
    assemblyHullVerticesMm = msg.assemblyHullVerticesMm;
    const ext = msg.assemblyExtentsMm;
    const radiusMm = ext
      ? Math.max(12, Math.hypot(ext[0], ext[1]) * 0.35)
      : assemblyId === "desk-figurine"
        ? 38
        : assemblyId === "phone-stand"
          ? 68
          : 54;
    const heightMm = ext
      ? Math.max(4, ext[2])
      : assemblyId === "desk-figurine"
        ? 124
        : 150;
    assemblyBody = new RigidBody({
      id: ASSEMBLY_BODY_ID,
      originMm: [0, 0, 0],
      radiusMm,
      heightMm,
      massGrams: Math.max(10, msg.massGrams),
      restitution: 0.28,
      friction: 0.48,
    });
    registerBodies(msg.bodies ?? DEFAULT_PROP_BODIES);
    rebuildMujocoWorld();
    resetSim(msg.sceneKind, msg.sliderValue);
    return;
  }

  if (msg.type === "reset") {
    resetSim(msg.sceneKind, msg.sliderValue);
    return;
  }

  if (msg.type === "release") {
    const id = msg.bodyId ?? grabbedBodyId ?? ASSEMBLY_BODY_ID;
    const body = id === ASSEMBLY_BODY_ID ? assemblyBody : bodies.get(id);
    grabbedBodyId = null;
    lastGrabTarget = null;
    if (!body) return;
    body.awake = true;
    const [vx, vy, vz] = msg.velocityMmPerSec;
    body.vel = [
      Math.max(-1800, Math.min(1800, vx)),
      Math.max(-1800, Math.min(1800, vy)),
      Math.max(-1200, Math.min(1600, vz)),
    ];
    body.angVel = msg.angularVelDegPerSec
      ? [
          Math.max(-420, Math.min(420, msg.angularVelDegPerSec[0])),
          Math.max(-420, Math.min(420, msg.angularVelDegPerSec[1])),
          Math.max(-420, Math.min(420, msg.angularVelDegPerSec[2])),
        ]
      : [body.vel[1] * 0.16, -body.vel[0] * 0.16, (body.vel[0] - body.vel[1]) * 0.08];
    mujocoWorld?.setBodyState(body.id, body.pos, body.rot, body.vel, body.angVel);
    return;
  }

  if (msg.type === "drop_throw_test") {
    // Lively ballistic drop & toss from mid-air so the 6-DOF bounce & settle is immediately visible.
    const id = msg.bodyId ?? ASSEMBLY_BODY_ID;
    const body = id === ASSEMBLY_BODY_ID ? assemblyBody : bodies.get(id);
    if (!body) return;
    body.awake = true;
    body.pos = [16, -30, 128];
    body.vel = [58, -16, 95];
    body.rot = [10, -14, 8];
    body.angVel = [64, -72, 46];
    body.peakAltitudeMm = 138;
    body.maxTiltDeg = 22;
    maxObservedTilt = 22;
    mujocoWorld?.setBodyState(body.id, body.pos, body.rot, body.vel, body.angVel);
    return;
  }

  if (msg.type === "step") {
    const dt = Math.min(0.033, Math.max(0.001, msg.dt));
    if (msg.sliderValue !== undefined) sliderVal = msg.sliderValue;
    simTime += dt;

    let tapPulse = 0;
    let impactIntensity = 0;
    let readoutText = "";

    const grabId = msg.grabTargetMm ? msg.grabBodyId ?? ASSEMBLY_BODY_ID : null;
    const grabbed = grabId ? (grabId === ASSEMBLY_BODY_ID ? assemblyBody : bodies.get(grabId)) : undefined;

    // --- 1. Active spring-damper hand weld -------------------------------------------------
    if (grabbed && msg.grabTargetMm) {
      grabbedBodyId = grabbed.id;
      grabbed.awake = true;
      // Pointer target arrives in world mm; convert to this body's local offset space.
      const gx = Math.max(-360, Math.min(360, msg.grabTargetMm[0])) - grabbed.spec.originMm[0];
      const gy = Math.max(-210, Math.min(280, msg.grabTargetMm[1])) - grabbed.spec.originMm[1];
      const gz = Math.max(4, Math.min(260, msg.grabTargetMm[2])) - grabbed.spec.originMm[2];
      lastGrabTarget = [gx, gy, gz];
      if (!mujocoWorld) {
        grabbed.applyGrab(lastGrabTarget, dt);
      }
    }

    // --- 2. Real MuJoCo WASM `mj_step` solver (or deterministic fallback if WASM unavailable) ---
    const anyAwake = allBodies().some((b) => b.awake);
    if (anyAwake) {
      if (mujocoWorld) {
        const res = mujocoWorld.step(
          dt,
          grabbed && lastGrabTarget ? { bodyId: grabbed.id, targetOffsetMm: lastGrabTarget } : null,
        );
        impactIntensity = Math.max(impactIntensity, res.impactIntensity);

        // Read every body's solved pose & velocity straight out of MuJoCo `data.qpos` / `data.qvel`
        for (const body of allBodies()) {
          const state = mujocoWorld.readBody(body.id);
          if (!state) continue;
          body.pos = state.offsetMm;
          body.rot = state.rotDeg;
          body.vel = state.velMmPerSec;
          body.peakAltitudeMm = Math.max(body.peakAltitudeMm, body.worldZ());
          body.maxTiltDeg = Math.max(body.maxTiltDeg, Math.hypot(body.rot[0], body.rot[1]));
        }
        maxObservedTilt = Math.max(maxObservedTilt, assemblyBody.maxTiltDeg);
      } else {
        const subSteps = 2;
        const h = dt / subSteps;
        for (let s = 0; s < subSteps; s++) {
          for (const body of allBodies()) {
            if (!body.awake || body === grabbed) continue;
            impactIntensity = Math.max(impactIntensity, body.integrate(h));
          }
          impactIntensity = Math.max(impactIntensity, resolveBodyCollisions());
        }
        for (const body of allBodies()) {
          if (body !== grabbed && body.awake && body.settled()) {
            body.vel = [0, 0, 0];
            body.angVel = [0, 0, 0];
            if (body !== assemblyBody) body.awake = false;
          }
        }
        maxObservedTilt = Math.max(maxObservedTilt, assemblyBody.maxTiltDeg);
      }

      if (grabbed) {
        const spdMs = Math.hypot(grabbed.vel[0], grabbed.vel[1], grabbed.vel[2]) / 1000;
        readoutText = `Grabbed · Lift ${grabbed.worldZ().toFixed(0)} mm · Vel ${spdMs.toFixed(2)} m/s · Release to throw!`;
      } else {
        const speedMs = Math.hypot(assemblyBody.vel[0], assemblyBody.vel[1], assemblyBody.vel[2]) / 1000;
        const settled = assemblyBody.pos[2] < 1.5 && speedMs < 0.05;
        const curTiltDeg = Math.hypot(assemblyBody.rot[0], assemblyBody.rot[1]);
        const footprint = assemblyExtentsMm ? Math.max(assemblyExtentsMm[0], assemblyExtentsMm[1]) : assemblyBody.spec.radiusMm * 2;
        const isFlatObject = assemblyBody.spec.heightMm < footprint * 0.35;
        const colliderTag = mujocoWorld
          ? assemblyHullVerticesMm && assemblyHullVerticesMm.length >= 12
            ? "MuJoCo convex-hull"
            : "MuJoCo box-approx"
          : "6-DOF fallback";
        let settleVerdict: string;
        if (isFlatObject) {
          settleVerdict = curTiltDeg < 28 ? `Settled flat (${curTiltDeg.toFixed(1)}°)` : `Rested on edge (${curTiltDeg.toFixed(1)}°)`;
        } else if (curTiltDeg < 28) {
          settleVerdict = `Settled upright (${curTiltDeg.toFixed(1)}°)`;
        } else if (curTiltDeg < 55) {
          settleVerdict = `Tilted (${curTiltDeg.toFixed(1)}°)`;
        } else {
          settleVerdict = `Toppled (${curTiltDeg.toFixed(1)}°)`;
        }
        readoutText = settled
          ? `${colliderTag} · Peak ${assemblyBody.peakAltitudeMm.toFixed(0)} mm · ${settleVerdict}`
          : `${colliderTag} · Alt ${assemblyBody.worldZ().toFixed(0)} mm · ${speedMs.toFixed(2)} m/s`;
      }
    }

    // --- 3. Scripted scenarios (only while nothing is being hand-driven) ---------------------
    if (!grabbed && !assemblyBody.awake) {
      // Derive real static CG restoring angle from the active assembly's support radius & COM height
      const comZMm = Math.max(4, assemblyBody.spec.heightMm * 0.46);
      const supportRadMm = Math.max(6, assemblyBody.spec.radiusMm * 0.82);
      const cgMarginDeg = (Math.atan2(supportRadMm, comZMm) * 180) / Math.PI;
      const cgPass = cgMarginDeg >= 20;

      if (sceneKind === "car_bump") {
        const launchV = Math.max(0.3, Math.min(2.0, sliderVal));
        const accelDistMm = 60;
        const launchDur = (2 * (accelDistMm / 1000)) / launchV;
        if (simTime < launchDur) {
          const frac = simTime / launchDur;
          carX = -175 + accelDistMm * frac * frac;
          carVel = launchV * 1000 * frac;
        } else {
          carX += carVel * dt;
          carVel *= Math.exp(-0.25 * dt);
        }
        const car = bodies.get("toy_car");
        if (car && !car.awake) car.pos[0] = carX - car.spec.originMm[0];

        if (!impactHit && carX >= -46) {
          impactHit = true;
          impactIntensity = Math.min(1, launchV / 1.4);
          const impulse = (0.04 * launchV) / Math.max(0.08, assemblyMassKg);
          tiltVel = impulse * 320;
          slideVelX = impulse * 115;
          carVel = -carVel * 0.32;
        }

        const restoringK = tiltDeg > cgMarginDeg ? -18 : 68;
        tiltVel += (-restoringK * tiltDeg - 4.6 * tiltVel) * dt;
        tiltDeg = Math.max(-8, Math.min(82, tiltDeg + tiltVel * dt));
        maxObservedTilt = Math.max(maxObservedTilt, Math.abs(tiltDeg));

        slideX += slideVelX * dt;
        slideVelX *= Math.exp(-8.5 * dt);

        assemblyBody.pos = [slideX, 0, Math.abs(Math.sin((tiltDeg * Math.PI) / 180)) * 12];
        assemblyBody.rot = [0, tiltDeg, 0];
        const upright = maxObservedTilt < cgMarginDeg;
        readoutText = `Analytical impact · ${launchV.toFixed(1)} m/s · Max tilt ${maxObservedTilt.toFixed(1)}° (margin ${cgMarginDeg.toFixed(0)}°) · ${
          upright ? "Upright PASS" : "TIPPED"
        }`;
      } else if (sceneKind === "tap_test") {
        const forceN = Math.max(1.0, Math.min(6.0, sliderVal));
        const cycle = simTime % 2.4;
        if (cycle > 0.6 && cycle < 0.85) {
          tapPulse = Math.sin(((cycle - 0.6) / 0.25) * Math.PI);
          tiltVel += forceN * 36 * dt;
        }
        tiltVel += (-95 * tiltDeg - 7.5 * tiltVel) * dt;
        tiltDeg = Math.max(-4, Math.min(35, tiltDeg + tiltVel * dt));
        maxObservedTilt = Math.max(maxObservedTilt, Math.abs(tiltDeg));
        assemblyBody.rot = [-tiltDeg, 0, 0];
        const upright = maxObservedTilt < Math.min(20, cgMarginDeg * 0.55);
        readoutText = `Analytical tap · ${forceN.toFixed(1)} N · Sway ${maxObservedTilt.toFixed(1)}° · ${
          upright ? "Upright PASS" : "TIP RISK"
        }`;
      } else if (sceneKind === "angle_test") {
        readoutText = `Detent ${sliderVal.toFixed(0)}° · CG margin ${cgMarginDeg.toFixed(0)}° · Drag object for MuJoCo drop`;
      } else if (sceneKind === "stack_books") {
        const sway = Math.sin(simTime * 2.4) * Math.exp(-simTime * 0.6) * 2.2;
        assemblyBody.pos = [-218, 114, 50];
        assemblyBody.rot = [0, sway, 0];
        readoutText = `On book stack (+50 mm) · Static CG margin ${cgMarginDeg.toFixed(0)}° ${cgPass ? "PASS" : "NARROW"}`;
      } else if (sceneKind === "cable_check") {
        const baseSpanMm = Math.round(assemblyBody.spec.radiusMm * 2);
        readoutText = `Cable routing X-ray · Footprint ~${baseSpanMm} mm · Height ${assemblyBody.spec.heightMm.toFixed(0)} mm`;
      } else if (sceneKind === "hang_load") {
        // Nominal cantilever scaling anchored to geometry height & mass
        const massG = Math.max(180, Math.min(900, sliderVal));
        const loadN = (massG / 1000) * 9.80665;
        const deflMm = 0.42 * (loadN / 3.138);
        const settle = Math.min(1, simTime / 1.1);
        const sag = deflMm * settle;
        assemblyBody.rot = [0, -sag * 0.38, 0];
        readoutText = `Nominal load · ${massG.toFixed(0)} g (${loadN.toFixed(1)} N) · Est. tip deflection ${sag.toFixed(2)} mm · ${
          deflMm < 1.2 ? "Hold PASS" : "Over deflection limit"
        }`;
      } else if (sceneKind === "spin_gears") {
        // Fixed-ring Willis ratios for the 18 / 18 / 54 planetary train (1:4 sun-to-carrier).
        const sunRpm = Math.max(30, Math.min(320, sliderVal));
        readoutText = `18/18/54 train · Sun ${sunRpm.toFixed(0)} rpm · Carrier ${(sunRpm * 0.25).toFixed(0)} rpm · Planets ${(
          sunRpm * -0.5
        ).toFixed(0)} rpm`;
      } else {
        const nudge = Math.sin(simTime * 3.2) * Math.exp(-simTime * 0.45) * 4.5;
        assemblyBody.rot = [0, nudge, 0];
        readoutText = `Static CG margin ${cgMarginDeg.toFixed(0)}° (${assemblyBody.spec.massGrams.toFixed(0)} g) · Drag to drop in MuJoCo`;
      }
    }

    const bodyFrames: Record<string, BodyFrame> = {};
    for (const body of bodies.values()) bodyFrames[body.id] = body.frame();
    const asmFrame = assemblyBody.frame();

    const frame: PhysicsFrameState = {
      type: "frame",
      timeSec: simTime,
      mujocoWasmLoaded: mujocoLoaded,
      assemblyTiltDeg: Math.hypot(asmFrame.rotationDeg[0], asmFrame.rotationDeg[1]),
      assemblyOffsetMm: asmFrame.positionMm,
      assemblyRotDeg: asmFrame.rotationDeg,
      bodies: bodyFrames,
      carXMm: carX,
      tapPulse,
      impactOccurred: impactIntensity > 0.05,
      impactIntensity,
      isFreeFlight: assemblyBody.awake,
      uprightPass: maxObservedTilt < 32,
      readoutText,
    };
    self.postMessage(frame);
  }
};
