// Spec 07 §2.2 & §3.4:
// 3-Round Multimodal Vision Self-Critique Refinement Loop State Machine
// Orchestrates: Reference Analysis -> Fast Sketch -> CAD Author -> Deterministic Build ->
// Pure-CPU 2×SSAA 4-View + Hatched Section PNG -> Vision Critic -> Targeted Refinement

import type { PinNote } from "@/stores/useWorkbenchStore";
import { useWorkbenchStore } from "@/stores/useWorkbenchStore";
import { buildByokHeaders } from "@/lib/ai/byok";
import { sanitizeAiError } from "@/lib/ai/error-sanitize";
import { applyAssemblyPatch, type AssemblyPatch } from "@/lib/ai/patch-assembly";
import { pinsForApi, serializeOpenPins } from "@/lib/ai/pin-context";
import { analyzeStaticTipping } from "@/lib/physics/tip-analysis";
import { getCadKernelSupervisor } from "@/lib/kernel/supervisor";
import {
  render4ViewContactSheetPng,
  renderExplodedContactViewPng,
  renderHatchedSectionCutPng,
  type ViewName,
} from "./cpu-rasterizer";
import {
  evaluateDimensionCompliance,
  mergeDimensionConstraints,
  selectCritiqueViews,
  type ReferenceImageMeta,
} from "./view-constraints";
import type { DesignBlueprint, VisionCritique } from "@/lib/ai/schemas";
import type { CustomAssemblySpec, PackedPartMesh, PartInstance } from "@/workers/protocol";

/**
 * Synchronous multi-part interference check used inside the refinement loop so every round's
 * Vision Critic and next-round CAD Author receive live, non-stale overlap warnings (rather
 * than waiting on an out-of-band worker tick).
 */
export function computeLiveOverlapWarnings(
  parts: PackedPartMesh[],
  instances: PartInstance[],
  toleranceMm = 0.25,
): Array<{ bodyA: string; bodyB: string; depthMm: number; atMm: [number, number, number]; message: string }> {
  const partMap = new Map(parts.map((p) => [p.partId, p]));
  const worldBodies: Array<{ name: string; bodyId: string; bbox: [number, number, number, number, number, number] }> = [];
  for (const inst of instances) {
    const part = partMap.get(inst.partId);
    if (!part || (part.process ?? "print") !== "print") continue;
    const m = inst.matrix16;
    const pos = part.positions;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity;
    let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let i = 0; i < pos.length; i += 3) {
      const wx = m[0] * pos[i] + m[4] * pos[i + 1] + m[8] * pos[i + 2] + m[12];
      const wy = m[1] * pos[i] + m[5] * pos[i + 1] + m[9] * pos[i + 2] + m[13];
      const wz = m[2] * pos[i] + m[6] * pos[i + 1] + m[10] * pos[i + 2] + m[14];
      if (wx < x0) x0 = wx;
      if (wy < y0) y0 = wy;
      if (wz < z0) z0 = wz;
      if (wx > x1) x1 = wx;
      if (wy > y1) y1 = wy;
      if (wz > z1) z1 = wz;
    }
    if (Number.isFinite(x0)) {
      worldBodies.push({ name: inst.name, bodyId: inst.bodyId, bbox: [x0, y0, z0, x1, y1, z1] });
    }
  }
  const hits: Array<{ bodyA: string; bodyB: string; depthMm: number; atMm: [number, number, number]; message: string }> = [];
  for (let i = 0; i < worldBodies.length; i++) {
    for (let j = i + 1; j < worldBodies.length; j++) {
      const a = worldBodies[i];
      const b = worldBodies[j];
      if (/pin|hinge/i.test(a.name) || /pin|hinge/i.test(b.name)) continue;
      const ox = Math.min(a.bbox[3], b.bbox[3]) - Math.max(a.bbox[0], b.bbox[0]);
      const oy = Math.min(a.bbox[4], b.bbox[4]) - Math.max(a.bbox[1], b.bbox[1]);
      const oz = Math.min(a.bbox[5], b.bbox[5]) - Math.max(a.bbox[2], b.bbox[2]);
      const minOverlap = Math.min(ox, oy, oz);
      if (minOverlap > toleranceMm) {
        const atMm: [number, number, number] = [
          Number(((Math.max(a.bbox[0], b.bbox[0]) + Math.min(a.bbox[3], b.bbox[3])) * 0.5).toFixed(1)),
          Number(((Math.max(a.bbox[1], b.bbox[1]) + Math.min(a.bbox[4], b.bbox[4])) * 0.5).toFixed(1)),
          Number(((Math.max(a.bbox[2], b.bbox[2]) + Math.min(a.bbox[5], b.bbox[5])) * 0.5).toFixed(1)),
        ];
        hits.push({
          bodyA: a.name,
          bodyB: b.name,
          depthMm: Number(minOverlap.toFixed(2)),
          atMm,
          message: `"${a.name}" and "${b.name}" overlap by ${minOverlap.toFixed(1)} mm near [${atMm.join(", ")}] mm.`,
        });
        if (hits.length >= 6) return hits;
      }
    }
  }
  return hits;
}

/**
 * Deterministically flags unsupported downward-facing overhangs (> 60° from vertical, i.e. nz < -0.5)
 * sitting above the build plate (z > 0.8 mm) so Vision Critic and CAD Author receive real printability warnings.
 */
export function computeOverhangWarnings(parts: PackedPartMesh[], instances: PartInstance[]): string[] {
  const partMap = new Map(parts.map((p) => [p.partId, p]));
  const warnings: string[] = [];
  for (const inst of instances) {
    const part = partMap.get(inst.partId);
    if (!part || (part.process ?? "print") !== "print") continue;
    const m = inst.matrix16;
    const pos = part.positions;
    const idx = part.indices;
    let overhangArea = 0;
    let minZ = Infinity;
    for (let i = 0; i < pos.length; i += 3) {
      const wz = m[2] * pos[i] + m[6] * pos[i + 1] + m[10] * pos[i + 2] + m[14];
      if (wz < minZ) minZ = wz;
    }
    const bedFloorZ = Number.isFinite(minZ) ? minZ + 0.8 : 0.8;
    for (let t = 0; t < idx.length; t += 3) {
      const i0 = idx[t] * 3, i1 = idx[t + 1] * 3, i2 = idx[t + 2] * 3;
      const ax = m[0] * pos[i0] + m[4] * pos[i0 + 1] + m[8] * pos[i0 + 2] + m[12];
      const ay = m[1] * pos[i0] + m[5] * pos[i0 + 1] + m[9] * pos[i0 + 2] + m[13];
      const az = m[2] * pos[i0] + m[6] * pos[i0 + 1] + m[10] * pos[i0 + 2] + m[14];
      const bx = m[0] * pos[i1] + m[4] * pos[i1 + 1] + m[8] * pos[i1 + 2] + m[12];
      const by = m[1] * pos[i1] + m[5] * pos[i1 + 1] + m[9] * pos[i1 + 2] + m[13];
      const bz = m[2] * pos[i1] + m[6] * pos[i1 + 1] + m[10] * pos[i1 + 2] + m[14];
      const cx = m[0] * pos[i2] + m[4] * pos[i2 + 1] + m[8] * pos[i2 + 2] + m[12];
      const cy = m[1] * pos[i2] + m[5] * pos[i2 + 1] + m[9] * pos[i2 + 2] + m[13];
      const cz = m[2] * pos[i2] + m[6] * pos[i2 + 1] + m[10] * pos[i2 + 2] + m[14];
      const triZ = (az + bz + cz) / 3;
      if (triZ <= bedFloorZ) continue;
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-6 && nz / len < -0.5) {
        overhangArea += len * 0.5;
      }
    }
    if (overhangArea >= 45) {
      warnings.push(
        `"${inst.name}" has ~${Math.round(overhangArea)} mm² of steep (>60°) overhang above the build plate.`,
      );
    }
  }
  return warnings.slice(0, 6);
}

class AiRequestError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "AiRequestError";
    this.status = status;
  }
}

/**
 * Explicit phrases where the user asks to discard the open model and start from scratch.
 * Inside an active workbench with a loaded model, any normal feedback ("The lid is too loose",
 * "The hook should hold two headphones", "Add 4 mounting holes") defaults to EDITING the
 * current model rather than wiping it and its version history.
 */
const EXPLICIT_NEW_BUILD_RE =
  /\b(start over|from scratch|brand new|new build|new model|new design|create a new|build a new|design a new|make a new|instead (make|build|create|design)|replace (it|this) with a|forget this)\b|重新做一个|另做一个|新建一个|从头做一个|换成新的/i;

const PURE_QA_RE =
  /^\s*(what|why|how|which|is this|is the|will this|will it|does this|can this|explain|tell me|check if|estimate|how much|how many|how thick|how tall|how wide)\b|^(什么|为什么|怎么|多少|壁厚|间隙|能不能|是否|打印时间|耗材|解释)/i;
const EDIT_VERB_RE =
  /\b(add|remove|delete|cut|make|change|increase|decrease|widen|narrow|raise|lower|thicken|resize|fillet|chamfer|hollow|shell|move|rotate|scale|replace|fix|create|build|design|adjust|set|turn|convert|extrude|modify|update)\b|加一个|加粗|加厚|加高|改大|改小|放大|缩小|切|挖|删除|去掉|修改|调整|做一个|设计一个/i;

/**
 * Classifies whether a user message is a read-only engineering Q&A turn (routed to `/api/chat`
 * without triggering a CAD rebuild), an iterative edit to the active model, or a brand-new build.
 */
export function classifyChatMode(
  userPrompt: string,
  hasCurrentModel: boolean,
  opts?: { freshBuild?: boolean; hasPins?: boolean; hasAttachments?: boolean },
): "qa" | "edit" | "new" {
  const base = classifyPromptIntent(userPrompt, hasCurrentModel, {
    freshBuild: opts?.freshBuild,
    hasPins: opts?.hasPins,
  });
  if (base === "new") return "new";
  if (
    hasCurrentModel &&
    !opts?.hasPins &&
    !opts?.hasAttachments &&
    PURE_QA_RE.test(userPrompt) &&
    !EDIT_VERB_RE.test(userPrompt)
  ) {
    return "qa";
  }
  return "edit";
}

/** Classifies whether a user message intends to start a fresh object or edit the active model. */
export function classifyPromptIntent(
  userPrompt: string,
  hasCurrentModel: boolean,
  opts?: { freshBuild?: boolean; hasPins?: boolean },
): "new" | "edit" {
  if (opts?.freshBuild || !hasCurrentModel) return "new";
  if (opts?.hasPins) return "edit";
  if (EXPLICIT_NEW_BUILD_RE.test(userPrompt)) return "new";
  return "edit";
}

/**
 * Computes a comparable quality score for a refinement round so if a later round regresses
 * (e.g. broken polygon extrusion or worse visual defects), the loop automatically rolls back
 * to the highest-scoring verified round instead of delivering a broken final iteration.
 */
export function scoreRefinementRound(
  critique: VisionCritique,
  opts?: { lockedDimFailed?: boolean; kernelErrorCount?: number },
): number {
  const severeCount = critique.defects.filter(
    (d) => d.severity === "critical" || d.severity === "major",
  ).length;
  const minorCount = critique.defects.length - severeCount;
  const scoreSum =
    critique.scores.proportionAndSilhouette +
    critique.scores.structuralIntegrity +
    critique.scores.manufacturability +
    critique.scores.industrialCraft;
  const passBonus = critique.verdict === "PASS" && !opts?.lockedDimFailed ? 1000 : 0;
  const dimPenalty = opts?.lockedDimFailed ? 160 : 0;
  const kernelPenalty = (opts?.kernelErrorCount ?? 0) * 220;
  return passBonus + scoreSum * 10 - severeCount * 120 - minorCount * 15 - dimPenalty - kernelPenalty;
}

/** Strips verbose raw coordinate dumps from Vision Critic defects into crisp user-facing prose. */
export function formatConciseDefectSummary(defects: VisionCritique["defects"], maxItems = 2): string {
  const prioritized = [
    ...defects.filter((d) => d.severity === "critical"),
    ...defects.filter((d) => d.severity === "major"),
    ...defects.filter((d) => d.severity === "minor"),
  ].slice(0, maxItems);
  return prioritized
    .map((d) => {
      const cleaned = d.description
        .replace(/\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]\s*(?:mm)?/gi, "")
        .replace(/\(\s*[xyz]\s*=\s*-?\d+(?:\.\d+)?[^)]*\)/gi, "")
        .replace(/\s{2,}/g, " ")
        .trim();
      return cleaned.length > 110 ? `${cleaned.slice(0, 107).trimEnd()}…` : cleaned;
    })
    .filter(Boolean)
    .join("; ");
}

let activeAbortController: AbortController | null = null;

/** Aborts any in-flight AI generation / vision-critique loop immediately so no extra credits are spent. */
export function abortActiveRefinementLoop(): void {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  const st = useWorkbenchStore.getState();
  st.setChatBusy(false, null);
  st.setAgentCursor({ active: false, following: false, label: "" });
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && (err.name === "AbortError" || /aborted/i.test(err.message));
}

function isTimeoutError(err: unknown): boolean {
  if (err instanceof AiRequestError && (err.status === 408 || err.status === 504 || err.status === 524)) {
    return true;
  }
  const msg = err instanceof Error ? err.message : String(err ?? "");
  return /504|524|408|timed?\s*out|gateway timeout|deadline exceeded|abort/i.test(msg);
}

function isAuthOrConfigError(err: unknown): boolean {
  if (err instanceof AiRequestError && (err.status === 401 || err.status === 403)) {
    return true;
  }
  const msg = err instanceof Error ? err.message : String(err ?? "");
  return /NO_BYOK_KEY|unauthorized|invalid.*api.?key|incorrect.*api.?key|authentication|forbidden|401|403/i.test(msg);
}

/**
 * Runs the full multi-stage BYOK AI design & 3-round vision critique refinement loop.
 *
 * Reaching this function already means a live `POST /api/providers/test` passed for the
 * configured endpoint: the mandatory key gate in `@/lib/ai/pending-action` holds every
 * prompt, chat message and pin until it does. There is deliberately no silent fallback.
 */
export async function runMultimodalRefinementLoop(
  userPrompt: string,
  referenceImages: string[],
  opts?: {
    freshBuild?: boolean;
    pinNotes?: PinNote[];
    referenceImageMeta?: ReferenceImageMeta[];
    dimensionLock?: { xMm?: number; yMm?: number; zMm?: number } | null;
  },
): Promise<void> {
  const st = useWorkbenchStore.getState();
  const byok = st.byok;
  const headers = buildByokHeaders(byok);
  const supervisor = getCadKernelSupervisor();

  const refMeta = opts?.referenceImageMeta;
  const dimensionConstraints = mergeDimensionConstraints(opts?.dimensionLock, userPrompt);
  const critiqueViews = selectCritiqueViews(refMeta);

  const openPins = (opts?.pinNotes ?? []).filter((p) => p.status === "open" && p.text.trim());
  const pinBlock = serializeOpenPins(openPins, st.projectTitle);
  const promptWithPins = pinBlock ? `${userPrompt}\n\n${pinBlock}` : userPrompt;
  const pinPayload = pinsForApi(openPins);

  // Cancel any stale in-flight loop and bind a fresh AbortController for this run
  if (activeAbortController) {
    activeAbortController.abort();
  }
  const abortController = new AbortController();
  activeAbortController = abortController;
  const { signal } = abortController;

  const hasCurrentModel =
    st.parts.length > 0 || Boolean(st.customSpec) || Boolean(st.importedModel) || st.assemblyId !== "custom";
  const hasPins = openPins.length > 0;

  // Auto-commit any unsaved slider tweaks before running an AI turn so the model on screen is preserved
  if (st.hasUnsavedDraft && st.parts.length > 0) {
    st.commitUnsavedDraft("Auto-saved manual slider tweaks before AI turn");
  }

  const chatMode = classifyChatMode(userPrompt, hasCurrentModel, {
    freshBuild: opts?.freshBuild,
    hasPins,
    hasAttachments: referenceImages.length > 0,
  });

  // Collect recent conversation turns for multi-turn continuity across both /api/chat and /api/cad-author
  const conversationHistory = st.chatMessages
    .filter((m) => m.role === "user" || m.role === "assistant")
    .slice(-8)
    .map((m) => ({ role: m.role as "user" | "assistant", content: m.content }));

  // Fast read-only engineering Q&A path -> streams /api/chat directly without triggering a CAD rebuild
  if (chatMode === "qa") {
    st.setChatBusy(true, "Answering engineering question...");
    try {
      const tipping = st.parts.length > 0 ? analyzeStaticTipping(st.parts, st.instances) : null;
      const projectContext = {
        title: st.projectTitle,
        assemblyId: st.assemblyId,
        partCount: st.instances.length,
        totalMassGrams: st.totalMassGrams,
        overallBboxMm: [
          Number((st.overallBbox[3] - st.overallBbox[0]).toFixed(1)),
          Number((st.overallBbox[4] - st.overallBbox[1]).toFixed(1)),
          Number((st.overallBbox[5] - st.overallBbox[2]).toFixed(1)),
        ],
        params: st.params,
        diagnostics: st.diagnostics.map((d) => d.message),
        printWarnings: st.printWarnings,
        overlapHits: st.overlapHits.map((h) => h.message),
        stability: tipping?.summary,
      };
      const chatRes = await fetch("/api/chat", {
        method: "POST",
        headers,
        signal,
        body: JSON.stringify({
          messages: [...conversationHistory, { role: "user", content: userPrompt }],
          projectContext,
          pinNotes: pinPayload,
          customModelId: byok.modelId,
          customSupportsVision: byok.supportsVision,
        }),
      });
      if (!chatRes.ok) {
        const errJson = (await chatRes.json().catch(() => ({}))) as { error?: string };
        throw new AiRequestError(
          sanitizeAiError(errJson.error || `Chat returned HTTP ${chatRes.status}`, "Chat request failed"),
          chatRes.status,
        );
      }
      const replyText = (await chatRes.text()).trim();
      useWorkbenchStore.getState().addChatMessage({
        role: "assistant",
        content: replyText || "No response received.",
      });
    } catch (err) {
      if (!signal.aborted && !isAbortError(err)) {
        const message = sanitizeAiError(err, "Chat request failed");
        useWorkbenchStore.getState().addChatMessage({
          role: "assistant",
          content: `Could not answer right now: ${message}`,
        });
      }
    } finally {
      if (activeAbortController === abortController) activeAbortController = null;
      useWorkbenchStore.getState().setChatBusy(false, null);
    }
    return;
  }

  const looksLikeNewObject = chatMode === "new";

  // Snapshot the pre-edit workbench state so clicking Stop mid-stream NEVER leaves a partial/broken model
  const preLoopSnapshot =
    !looksLikeNewObject && st.parts.length > 0
      ? {
          assemblyId: st.assemblyId,
          projectTitle: st.projectTitle,
          customSpec: st.customSpec ? structuredClone(st.customSpec) : null,
          importedModel: st.importedModel,
          suppressedFeatures: st.suppressedFeatures,
          paramDefs: st.paramDefs,
          params: { ...st.params },
          userEditedParams: { ...st.userEditedParams },
          parts: st.parts,
          instances: st.instances,
          overallBbox: st.overallBbox,
          totalMassGrams: st.totalMassGrams,
          featureSteps: st.featureSteps,
          timelineStep: st.timelineStep,
          diagnostics: st.diagnostics,
          versions: st.versions,
          activeVersion: st.activeVersion,
        }
      : null;

  const restorePreLoopSnapshotIfNeeded = () => {
    if (!preLoopSnapshot) return;
    if (typeof window !== "undefined") {
      (window as unknown as { __o3dPrebuiltSig?: string }).__o3dPrebuiltSig = JSON.stringify({
        assemblyId: preLoopSnapshot.assemblyId,
        params: preLoopSnapshot.params,
        suppressedFeatures: preLoopSnapshot.suppressedFeatures,
        customSpec: preLoopSnapshot.customSpec,
      });
    }
    useWorkbenchStore.setState({
      assemblyId: preLoopSnapshot.assemblyId,
      projectTitle: preLoopSnapshot.projectTitle,
      customSpec: preLoopSnapshot.customSpec,
      importedModel: preLoopSnapshot.importedModel,
      suppressedFeatures: preLoopSnapshot.suppressedFeatures,
      paramDefs: preLoopSnapshot.paramDefs,
      params: preLoopSnapshot.params,
      userEditedParams: preLoopSnapshot.userEditedParams,
      parts: preLoopSnapshot.parts,
      instances: preLoopSnapshot.instances,
      overallBbox: preLoopSnapshot.overallBbox,
      totalMassGrams: preLoopSnapshot.totalMassGrams,
      featureSteps: preLoopSnapshot.featureSteps,
      timelineStep: preLoopSnapshot.timelineStep,
      diagnostics: preLoopSnapshot.diagnostics,
      versions: preLoopSnapshot.versions,
      activeVersion: preLoopSnapshot.activeVersion,
      isBuilding: false,
    });
  };

  const maxRounds = Math.max(1, Math.min(5, byok.maxVisionRounds || 3));
  const hadExistingVersion = st.versions.length > 0 && !looksLikeNewObject;

  /** A round whose geometry was fully authored and built, with or without a visual check. */
  type CompletedRound = {
    round: number;
    /** Everything that identifies this build; a later round may have replaced any of it. */
    recipe: Pick<
      ReturnType<typeof useWorkbenchStore.getState>,
      | "assemblyId"
      | "projectTitle"
      | "customSpec"
      | "importedModel"
      | "suppressedFeatures"
      | "paramDefs"
      | "params"
      | "userEditedParams"
    >;
    buildRes: Awaited<ReturnType<typeof supervisor.build>>;
    summary: string;
    changeTitle: string;
    changeReason: string;
    dimSummaryLine: string;
    lockedDimFailed: boolean;
  };
  type VerifiedRoundSnapshot = CompletedRound & {
    qualityScore: number;
    severeCount: number;
    sheetDataUrl: string;
    sectionDataUrl: string;
    critique: VisionCritique;
  };
  let bestVerifiedRound: VerifiedRoundSnapshot | null = null;
  let lastCompletedRound: CompletedRound | null = null;
  /** What a failed round 1 left on screen, so it is never presented as a finished model. */
  let unfinishedPreview: { kind: "sketch" } | { kind: "partial"; partCount: number } | null = null;

  /** Puts a completed round back on screen and commits it as this request's single version. */
  const commitRound = (r: CompletedRound) => {
    useWorkbenchStore.setState(r.recipe);
    if (typeof window !== "undefined") {
      (window as unknown as { __o3dPrebuiltSig?: string }).__o3dPrebuiltSig = JSON.stringify({
        assemblyId: r.recipe.assemblyId,
        params: r.recipe.params,
        suppressedFeatures: r.recipe.suppressedFeatures,
        customSpec: r.recipe.customSpec,
      });
    }
    useWorkbenchStore.getState().setBuildResult(r.buildRes, r.changeTitle, r.changeReason);
  };

  const artifactCardFor = (r: CompletedRound) => {
    const stNow = useWorkbenchStore.getState();
    return {
      title: stNow.projectTitle,
      version: `v${stNow.activeVersion}`,
      partCount: r.buildRes.instances.length,
      massGrams: r.buildRes.totalMassGrams,
    };
  };

  const verifiedPassed = (r: VerifiedRoundSnapshot) =>
    r.critique.verdict === "PASS" && r.severeCount === 0 && !r.lockedDimFailed;

  const visionCardFor = (r: VerifiedRoundSnapshot) => ({
    iteration: r.round,
    verdict: verifiedPassed(r) ? ("PASS" as const) : r.critique.verdict === "PASS" ? ("REVISE" as const) : r.critique.verdict,
    contactSheetDataUrl: r.sheetDataUrl,
    sectionCutDataUrl: r.sectionDataUrl,
    scores: r.critique.scores,
    defectCount: r.critique.defects.length + (r.lockedDimFailed ? 1 : 0),
  });

  /**
   * Delivers the best round finished so far when a later round could not complete, so one
   * dropped connection never throws away a usable model. Returns false if there is none.
   */
  const deliverEarlierRound = (why: string, extra?: { connectKeyCta?: boolean }): boolean => {
    const kept = bestVerifiedRound ?? lastCompletedRound;
    if (!kept) return false;
    commitRound(kept);
    const checkNote = bestVerifiedRound
      ? verifiedPassed(bestVerifiedRound)
        ? "it passed the visual check"
        : "its visual check still flagged issues, so inspect it before printing"
      : "it has not been visually checked, so inspect it before printing";
    useWorkbenchStore.getState().addChatMessage({
      role: "assistant",
      content: `${kept.summary}\n\n⚠︎ ${why} Kept the build from round ${kept.round}; ${checkNote}.${kept.dimSummaryLine}`,
      connectKeyCta: extra?.connectKeyCta,
      visionCritique: bestVerifiedRound ? visionCardFor(bestVerifiedRound) : undefined,
      artifactCard: artifactCardFor(kept),
    });
    return true;
  };

  // Starting a genuinely new object task clears any previous model so a failure never leaves
  // an unrelated assembly on screen or lets follow-up prompts edit the wrong object.
  if (looksLikeNewObject && !opts?.freshBuild && hasCurrentModel) {
    const shortTitle =
      userPrompt.trim().replace(/\s+/g, " ").slice(0, 42) + (userPrompt.trim().length > 42 ? "…" : "");
    st.clearActiveModelForNewBuild(shortTitle || "New Build");
  } else {
    st.setGenerationError(null, null);
  }

  st.setChatBusy(true, "Planning geometry...");
  // Yield one task before the agent cursor appears. On a fresh prompt build the viewport
  // canvas is created by the very commit that starts this loop, and the cursor overlay
  // portals through drei's <Html> into that canvas's container — mounting both together
  // leaves React unable to unwind the overlay's DOM node when it next updates.
  await new Promise((r) => setTimeout(r, 0));
  st.setAgentCursor({
    active: true,
    following: true,
    label: "Analyzing design intent...",
    positionMm: [0, 0, 55],
  });

  try {
    // 1. Optional Reference Image Analysis -> DesignBlueprint JSON
    let blueprint: DesignBlueprint | undefined;
    let refWarning: string | null = null;
    if (referenceImages.length > 0) {
      st.setChatBusy(true, "Deconstructing reference photo into DesignBlueprint...");
      st.setAgentCursor({
        active: true,
        following: true,
        label: "Measuring reference image...",
        positionMm: [0, 0, 70],
      });
      const refRes = await fetch("/api/vision/analyze-ref", {
        method: "POST",
        headers,
        signal,
        body: JSON.stringify({
          userPrompt,
          referenceImages,
          referenceImageMeta: refMeta,
          dimensionConstraints,
          customModelId: byok.modelId,
          customSupportsVision: byok.supportsVision,
        }),
      });
      if (refRes.ok) {
        const refData = (await refRes.json()) as {
          blueprint?: DesignBlueprint;
          skipped?: boolean;
          reason?: string;
        };
        blueprint = refData.blueprint;
        if (refData.skipped) {
          refWarning = refData.reason || "Reference image analysis was skipped because the selected model does not support vision.";
        }
      } else {
        const errJson = (await refRes.json().catch(() => ({}))) as { error?: string };
        const msg = sanitizeAiError(errJson.error || `HTTP ${refRes.status}`, `HTTP ${refRes.status}`);
        throw new AiRequestError(`Reference image analysis failed: ${msg}`, refRes.status);
      }
    }

    // 2. Fast Sketcher (<2.5s coarse silhouette) whenever requesting a brand-new object
    // (honors `roleOverrides.sketcher` via x-byok-role-overrides when configured).
    if (looksLikeNewObject) {
      st.setChatBusy(true, "Sketcher generating fast silhouette...");
      st.setAgentCursor({
        active: true,
        following: true,
        label: "Sketching coarse silhouette...",
        positionMm: [0, 0, 45],
      });
      try {
        const sketchRes = await fetch("/api/sketch", {
          method: "POST",
          headers,
          signal,
          body: JSON.stringify({
            userPrompt,
            blueprint,
            customModelId: byok.modelId,
          }),
        });
        if (sketchRes.ok) {
          const sketchData = (await sketchRes.json()) as { sketch?: CustomAssemblySpec };
          if (sketchData.sketch) {
            useWorkbenchStore.getState().setCustomAssembly(sketchData.sketch);
            unfinishedPreview = { kind: "sketch" };
          }
        }
      } catch {
        // Non-fatal; proceed to CAD Author
      }
    }

    // 3. CAD Author + Vision Critic Self-Critique Loop (up to maxVisionRounds)
    let lastCritique: VisionCritique | undefined;
    let lastDimensionFeedback: string[] = [];
    let lastRoundOverlaps: ReturnType<typeof computeLiveOverlapWarnings> = [];

    for (let round = 1; round <= maxRounds; round++) {
      if (signal.aborted) break;
      const isFreshBuildRound1 = looksLikeNewObject && round === 1;
      st.setChatBusy(true, `CAD Author round ${round}/${maxRounds}...`);
      st.setAgentCursor({
        active: true,
        following: true,
        label: round === 1 ? "Authoring parametric geometry..." : `Fixing defects (round ${round})...`,
        positionMm: [round * 14 - 20, -12, 58],
      });

      const currentState = useWorkbenchStore.getState();
      const prevCustomSpecJson = currentState.customSpec ? JSON.stringify(currentState.customSpec) : null;
      const prevParams = { ...currentState.params };

      const combinedDiagnostics = [
        ...lastDimensionFeedback,
        ...currentState.diagnostics
          .filter((d) => d.severity !== "info")
          .map((d) => d.message),
      ].slice(0, 10);

      const activeOverlaps =
        lastRoundOverlaps.length > 0
          ? lastRoundOverlaps
          : currentState.overlapHits.slice(0, 6).map((h) => ({
              bodyA: h.bodyA,
              bodyB: h.bodyB,
              depthMm: h.depthMm,
              atMm: h.atMm,
              message: h.message,
            }));

      const geometryFeedback =
        !isFreshBuildRound1 && (combinedDiagnostics.length > 0 || activeOverlaps.length > 0)
          ? {
              diagnostics: combinedDiagnostics,
              overlaps: activeOverlaps,
            }
          : undefined;

      const authorRes = await fetch("/api/cad-author", {
        method: "POST",
        headers: {
          ...headers,
          "x-stream-ndjson": "1",
        },
        signal,
        body: JSON.stringify({
          userPrompt: promptWithPins,
          assemblyId: isFreshBuildRound1 ? "custom" : currentState.assemblyId,
          isNewBuild: isFreshBuildRound1,
          currentParams: currentState.params,
          paramDefs: isFreshBuildRound1 ? [] : currentState.paramDefs,
          // Never pass the coarse Fast Sketch as "currentCustomAssembly" on round 1 of a fresh build
          currentCustomAssembly: isFreshBuildRound1 ? undefined : (currentState.customSpec ?? undefined),
          importDigests: isFreshBuildRound1
            ? undefined
            : currentState.importDigests.length > 0
              ? currentState.importDigests
              : undefined,
          pinNotes: pinPayload,
          blueprint,
          referenceImages,
          referenceImageMeta: refMeta,
          dimensionConstraints,
          previousCritique: lastCritique,
          geometryFeedback,
          conversationHistory,
          iteration: round,
          customModelId: byok.modelId,
          customSupportsVision: byok.supportsVision,
        }),
      });

      if (!authorRes.ok) {
        const errJson = (await authorRes.json().catch(() => ({}))) as { error?: string };
        const msg = sanitizeAiError(
          errJson.error || `CAD Author returned HTTP ${authorRes.status}`,
          `CAD Author returned HTTP ${authorRes.status}`,
        );
        throw new AiRequestError(msg, authorRes.status);
      }

      type AuthorResponsePayload = {
        error?: string;
        status?: number;
        summary: string;
        changeTitle: string;
        changeReason: string;
        paramUpdates?: Record<string, number>;
        customAssembly?: CustomAssemblySpec;
        assemblyPatch?: AssemblyPatch;
        clarifyingQuestions?: Array<{
          id: string;
          question: string;
          options: Array<{ id: string; label: string; isGuess?: boolean; paramPatch?: Record<string, number> }>;
        }>;
        modelUsed?: string;
      };

      let authorData: AuthorResponsePayload | null = null;
      const contentType = authorRes.headers.get("content-type") ?? "";
      let lastPartialSpec: CustomAssemblySpec | null = null;
      let streamedPartCount = 0;

      if (contentType.includes("ndjson") && authorRes.body) {
        const reader = authorRes.body.getReader();
        const decoder = new TextDecoder();
        let lineBuf = "";
        let streamError: AiRequestError | null = null;
        const startedAt = Date.now();
        let lastPreviewBuildAt = 0;
        let previewChain: Promise<void> = Promise.resolve();

        const schedulePartialPreview = (spec: CustomAssemblySpec, force: boolean) => {
          const now = Date.now();
          if (!force && now - lastPreviewBuildAt < 350) return;
          lastPreviewBuildAt = now;
          previewChain = previewChain.then(async () => {
            if (signal.aborted) return;
            try {
              const previewRes = await supervisor.build({
                assemblyId: "custom",
                params: currentState.params,
                suppressedFeatures: {},
                customSpec: spec,
                quality: "draft",
              });
              if (!signal.aborted && previewRes.parts.length > 0) {
                useWorkbenchStore
                  .getState()
                  .setBuildResult(previewRes, undefined, undefined, { skipVersionCommit: true });
              }
            } catch {
              // Non-fatal: wait for the next complete primitive or final assembly
            }
          });
        };

        const handleNdjsonLine = (rawLine: string) => {
          const trimmed = rawLine.trim();
          if (!trimmed) return;
          let ev: {
            type?: string;
            title?: string;
            primitives?: CustomAssemblySpec["primitives"];
            latestOp?: string;
            latestName?: string;
            data?: AuthorResponsePayload;
            error?: string;
            status?: number;
          };
          try {
            ev = JSON.parse(trimmed);
          } catch {
            return;
          }
          const elapsedSec = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
          if (ev.type === "ping") {
            if (streamedPartCount === 0) {
              st.setChatBusy(true, `CAD Author round ${round}/${maxRounds} (${elapsedSec}s)...`);
            }
          } else if (ev.type === "progress" && Array.isArray(ev.primitives) && ev.primitives.length > 0) {
            streamedPartCount = ev.primitives.length;
            const partialSpec: CustomAssemblySpec = {
              id: currentState.customSpec?.id || "custom-stream",
              title: ev.title || currentState.projectTitle || "Custom Build",
              description: currentState.customSpec?.description || "Streaming parametric build",
              primitives: ev.primitives,
              params: currentState.customSpec?.params,
            };
            lastPartialSpec = partialSpec;
            const opPrefix = ev.latestOp === "subtract" ? "−" : "+";
            const partName = ev.latestName || `part ${streamedPartCount}`;
            st.setChatBusy(true, `Building part ${streamedPartCount} (${elapsedSec}s): ${partName}...`);
            st.setAgentCursor({
              active: true,
              following: true,
              label: `${opPrefix} ${partName}`,
              positionMm: [0, 0, 58],
            });
            schedulePartialPreview(partialSpec, streamedPartCount === 1);
          } else if (ev.type === "result" && ev.data) {
            authorData = ev.data;
          } else if (ev.type === "error") {
            streamError = new AiRequestError(
              sanitizeAiError(ev.error || "CAD Author failed", "CAD Author failed"),
              ev.status ?? 500,
            );
          }
        };

        try {
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            lineBuf += decoder.decode(value, { stream: true });
            let nl = lineBuf.indexOf("\n");
            while (nl !== -1) {
              handleNdjsonLine(lineBuf.slice(0, nl));
              lineBuf = lineBuf.slice(nl + 1);
              nl = lineBuf.indexOf("\n");
            }
          }
          if (lineBuf.trim()) handleNdjsonLine(lineBuf);
        } catch (readErr) {
          if (!signal.aborted && !isAbortError(readErr)) {
            streamError = new AiRequestError(
              sanitizeAiError(readErr, "Stream interrupted"),
              504,
            );
          } else {
            throw readErr;
          }
        } finally {
          await previewChain;
        }

        if (streamError || !authorData) {
          const failure =
            streamError ?? new AiRequestError("the connection closed before the model returned a finished design", 500);
          const partialSpec = lastPartialSpec as CustomAssemblySpec | null;
          // On a brand-new build, keep streamed parts on screen as an editable (but unfinished) spec.
          // Edits and later rounds fall back to the previous complete model instead.
          if (
            partialSpec &&
            !preLoopSnapshot &&
            !lastCompletedRound &&
            useWorkbenchStore.getState().parts.length > 0
          ) {
            const stNow = useWorkbenchStore.getState();
            stNow.setCustomAssembly(partialSpec, { preserveVersions: hadExistingVersion });
            unfinishedPreview = { kind: "partial", partCount: streamedPartCount };
          }
          throw failure;
        }
      } else {
        authorData = (await authorRes.json()) as AuthorResponsePayload;
      }

      if (authorData.error) {
        throw new AiRequestError(
          sanitizeAiError(authorData.error, "CAD Author failed"),
          authorData.status ?? 500,
        );
      }

      const paramUpdates = authorData.paramUpdates ?? {};

      // Apply surgical JSON patch if CAD Author returned `assemblyPatch` instead of a full rewrite
      let resolvedCustomAssembly: CustomAssemblySpec | undefined = authorData.customAssembly;
      if (!resolvedCustomAssembly && authorData.assemblyPatch && currentState.customSpec) {
        const nextVars: Record<string, number> = { ...prevParams };
        for (const [k, v] of Object.entries(paramUpdates)) {
          if (typeof v === "number" && Number.isFinite(v)) nextVars[k] = v;
        }
        const patched = applyAssemblyPatch(currentState.customSpec, authorData.assemblyPatch, nextVars);
        if (patched.appliedCount > 0) {
          resolvedCustomAssembly = patched.spec;
        }
      }

      // Apply explicit `paramUpdates` into `resolvedCustomAssembly.params` and preserve
      // user-tweaked slider values across AI rebuilds whenever a parameter key & range
      // remained unchanged and the AI did not explicitly override it in `paramUpdates`.
      if (resolvedCustomAssembly?.params) {
        const userEdited = currentState.userEditedParams;
        resolvedCustomAssembly = {
          ...resolvedCustomAssembly,
          params: resolvedCustomAssembly.params.map((pDef) => {
            const explicitVal = paramUpdates[pDef.key];
            if (typeof explicitVal === "number" && Number.isFinite(explicitVal)) {
              return {
                ...pDef,
                value: explicitVal,
                min: Math.min(pDef.min, explicitVal),
                max: Math.max(pDef.max, explicitVal),
              };
            }
            if (
              !isFreshBuildRound1 &&
              userEdited[pDef.key] &&
              typeof prevParams[pDef.key] === "number" &&
              prevParams[pDef.key] >= pDef.min &&
              prevParams[pDef.key] <= pDef.max
            ) {
              return { ...pDef, value: prevParams[pDef.key] };
            }
            return pDef;
          }),
        };
      }

      // Surface any LLM-generated non-blocking clarifying questions right in chat
      if (round === 1 && authorData.clarifyingQuestions && authorData.clarifyingQuestions.length > 0) {
        useWorkbenchStore.getState().addChatMessage({
          role: "assistant",
          content: "A couple of quick defaults you can refine while inspecting the model:",
          questions: authorData.clarifyingQuestions.map((q) => ({
            ...q,
            selectedOptionId: q.options.find((o) => o.isGuess)?.id ?? q.options[0]?.id,
          })),
          questionsSubmitted: false,
        });
      }

      const nextCustomJson = resolvedCustomAssembly ? JSON.stringify(resolvedCustomAssembly) : null;
      // On round 1 of a fresh build, ANY returned customAssembly is a genuine new build even if
      // it matches the coarse Fast Sketch preview (so v1 card + vision critique always run!).
      const customChanged = Boolean(
        resolvedCustomAssembly && (isFreshBuildRound1 || nextCustomJson !== prevCustomSpecJson),
      );
      const paramsChanged = Object.entries(paramUpdates).some(
        ([k, v]) => typeof v === "number" && Number.isFinite(v) && Math.abs((prevParams[k] ?? NaN) - v) > 1e-6,
      );
      const hasAnyGeometryChange = customChanged || paramsChanged;

      if (!hasAnyGeometryChange) {
        // If an earlier round in this same user request already produced a verified build, commit it cleanly!
        if (bestVerifiedRound) {
          commitRound(bestVerifiedRound);
          useWorkbenchStore.getState().addChatMessage({
            role: "assistant",
            content: `${bestVerifiedRound.summary} (Kept best verified build from round ${bestVerifiedRound.round}.)${bestVerifiedRound.dimSummaryLine}`,
            artifactCard: artifactCardFor(bestVerifiedRound),
          });
          break;
        }
        if (deliverEarlierRound(`Round ${round} made no further changes.`)) break;

        // Nothing actually changed — do NOT bump the version number or fabricate an artifact card.
        const noChangeNote =
          currentState.parts.length > 0
            ? "\n\n(No geometry changes were applied, so the active version remains unchanged.)"
            : "";
        useWorkbenchStore.getState().addChatMessage({
          role: "assistant",
          content: `${authorData.summary}${noChangeNote}`,
        });
        if (currentState.parts.length === 0) {
          useWorkbenchStore
            .getState()
            .setGenerationError("The model responded without returning 3D geometry.", {
              prompt: userPrompt,
              attachments: referenceImages,
              freshBuild: opts?.freshBuild,
            });
        }
        break;
      }

      if (signal.aborted) break;

      if (customChanged && resolvedCustomAssembly) {
        useWorkbenchStore
          .getState()
          .setCustomAssembly(resolvedCustomAssembly, { preserveVersions: hadExistingVersion || round > 1 });
        // Ensure explicit `paramUpdates` also win over prior user-dragged slider state or
        // implicit params like `scale` that may not appear in `resolvedCustomAssembly.params`.
        const appliedNow = useWorkbenchStore.getState().params;
        const remainingParamUpdates: Record<string, number> = {};
        for (const [k, v] of Object.entries(paramUpdates)) {
          if (typeof v === "number" && Number.isFinite(v) && Math.abs((appliedNow[k] ?? NaN) - v) > 1e-6) {
            remainingParamUpdates[k] = v;
          }
        }
        if (Object.keys(remainingParamUpdates).length > 0) {
          useWorkbenchStore.setState((s) => {
            const nextUserEdited = { ...s.userEditedParams };
            for (const k of Object.keys(remainingParamUpdates)) delete nextUserEdited[k];
            return {
              params: { ...s.params, ...remainingParamUpdates },
              userEditedParams: nextUserEdited,
            };
          });
        }
      } else if (paramsChanged) {
        useWorkbenchStore.getState().patchParams(paramUpdates);
      }

      // Deterministic Hybrid Kernel rebuild (and mark signature so WorkbenchShell skips duplicate build)
      const postEditState = useWorkbenchStore.getState();
      const buildRes = await supervisor.build({
        assemblyId: postEditState.assemblyId,
        params: postEditState.params,
        suppressedFeatures: postEditState.suppressedFeatures,
        customSpec: postEditState.customSpec,
        quality: "standard",
      });
      if (signal.aborted) break;
      if (typeof window !== "undefined") {
        (window as unknown as { __o3dPrebuiltSig?: string }).__o3dPrebuiltSig = JSON.stringify({
          assemblyId: postEditState.assemblyId,
          params: postEditState.params,
          suppressedFeatures: postEditState.suppressedFeatures,
          customSpec: postEditState.customSpec,
        });
      }
      // Show live updated geometry immediately WITHOUT committing intermediate version numbers
      // (a single user prompt commits exactly ONE final version snapshot once the loop finishes).
      useWorkbenchStore
        .getState()
        .setBuildResult(buildRes, undefined, undefined, { skipVersionCommit: true });

      // Resolve ONLY the specific pins that were submitted with this prompt, never unrelated open pins
      if (openPins.length > 0) {
        useWorkbenchStore.getState().resolveOpenPins(
          authorData.summary,
          openPins.map((p) => p.id),
        );
      }

      // Deterministic 3-view dimension compliance check against user-locked / prompt constraints
      const actualDimsMm: [number, number, number] = [
        Number((buildRes.overallBbox[3] - buildRes.overallBbox[0]).toFixed(1)),
        Number((buildRes.overallBbox[4] - buildRes.overallBbox[1]).toFixed(1)),
        Number((buildRes.overallBbox[5] - buildRes.overallBbox[2]).toFixed(1)),
      ];
      const dimCompliance = dimensionConstraints
        ? evaluateDimensionCompliance(actualDimsMm, dimensionConstraints)
        : null;
      lastDimensionFeedback = dimCompliance && !dimCompliance.passed ? dimCompliance.feedbackLines : [];
      const dimSummaryLine = dimCompliance
        ? `\n\n${dimCompliance.passed ? "✓" : "⚠︎"} ${dimCompliance.summary}`
        : "";
      const lockedDimFailed = Boolean(
        dimCompliance && !dimCompliance.passed && dimensionConstraints?.source === "user_lock",
      );
      const kernelErrorCount = buildRes.diagnostics.filter((d) => d.severity === "error").length;

      const completed: CompletedRound = {
        round,
        recipe: {
          assemblyId: postEditState.assemblyId,
          projectTitle: postEditState.projectTitle,
          customSpec: postEditState.customSpec,
          importedModel: postEditState.importedModel,
          suppressedFeatures: postEditState.suppressedFeatures,
          paramDefs: postEditState.paramDefs,
          params: postEditState.params,
          userEditedParams: postEditState.userEditedParams,
        },
        buildRes,
        summary: authorData.summary,
        changeTitle: authorData.changeTitle,
        changeReason: authorData.changeReason,
        dimSummaryLine,
        lockedDimFailed,
      };
      if (buildRes.parts.length > 0) lastCompletedRound = completed;

      // Compute live synchronous overlap feedback for this exact round so both Vision Critic
      // and round N+1 CAD Author see real, non-stale collision telemetry.
      lastRoundOverlaps = computeLiveOverlapWarnings(buildRes.parts, buildRes.instances);

      // Honor Vision Critic's `needsExtraView` request from the previous round (extra angle
      // and/or custom section axis/mm), defaulting section cut to the bbox center rather than x=0.
      const extraView = lastCritique?.needsExtraView?.view;
      const roundViews: [ViewName, ViewName, ViewName, ViewName] = extraView
        ? [critiqueViews[0], critiqueViews[1], critiqueViews[2], extraView]
        : critiqueViews;

      const requestedSection = lastCritique?.needsExtraView?.section;
      const sectionAxis: "x" | "y" | "z" = requestedSection?.axis ?? "x";
      const defaultSectionMm =
        sectionAxis === "x"
          ? (buildRes.overallBbox[0] + buildRes.overallBbox[3]) * 0.5
          : sectionAxis === "y"
            ? (buildRes.overallBbox[1] + buildRes.overallBbox[4]) * 0.5
            : (buildRes.overallBbox[2] + buildRes.overallBbox[5]) * 0.5;
      const sectionMm =
        typeof requestedSection?.mm === "number" && Number.isFinite(requestedSection.mm)
          ? requestedSection.mm
          : Number(defaultSectionMm.toFixed(1));

      // Render pure-CPU 2×SSAA 1280×960 4-view contact sheet + hatched section cut (+ exploded for multi-part)
      st.setChatBusy(true, `Vision Critic inspecting 4-view render (round ${round}/${maxRounds})...`);
      st.setAgentCursor({
        active: true,
        following: true,
        label: `Inspecting 4-view & section (round ${round})...`,
        positionMm: [0, 0, 75],
      });

      const sheet = render4ViewContactSheetPng(
        buildRes.parts,
        buildRes.instances,
        buildRes.overallBbox,
        roundViews,
        1,
      );
      const sectionCut = renderHatchedSectionCutPng(
        buildRes.parts,
        buildRes.instances,
        buildRes.overallBbox,
        sectionAxis,
        sectionMm,
      );
      const explodedView =
        buildRes.instances.length >= 2
          ? renderExplodedContactViewPng(buildRes.parts, buildRes.instances, buildRes.overallBbox, 0.65)
          : null;

      let critiqueRes: Response | null = null;
      let critiqueFetchErr: string | null = null;
      try {
        critiqueRes = await fetch("/api/vision/critique", {
          method: "POST",
          headers,
          signal,
          body: JSON.stringify({
            userPrompt: promptWithPins,
            blueprintJson: blueprint,
            referenceImages,
            referenceImageMeta: refMeta,
            dimensionConstraints,
            critiqueViews: roundViews,
            contactSheetPng: sheet.dataUrl,
            sectionCutPng: sectionCut.dataUrl,
            explodedPng: explodedView?.dataUrl,
            geometryMetrics: {
              overallBboxMm: actualDimsMm,
              partCount: buildRes.instances.length,
              overhangWarnings: computeOverhangWarnings(buildRes.parts, buildRes.instances),
              collisionWarnings: [
                ...lastRoundOverlaps.map((o) => o.message),
                ...buildRes.diagnostics.filter((d) => d.severity !== "info").map((d) => d.message),
              ],
              dimensionCompliance: dimCompliance?.feedbackLines ?? [],
            },
            iteration: round,
            customModelId: byok.modelId,
            customSupportsVision: byok.supportsVision,
          }),
        });
      } catch (e) {
        critiqueFetchErr = sanitizeAiError(e, "Network error");
      }
      if (signal.aborted) break;

      if (critiqueRes && critiqueRes.ok) {
        const cData = (await critiqueRes.json()) as { skipped?: boolean; critique?: VisionCritique };
        if (cData.critique) {
          lastCritique = cData.critique;
          const severeCount = cData.critique.defects.filter(
            (d) => d.severity === "critical" || d.severity === "major",
          ).length;
          const roundQuality = scoreRefinementRound(cData.critique, {
            lockedDimFailed,
            kernelErrorCount,
          });
          const currentSnapshot: VerifiedRoundSnapshot = {
            ...completed,
            qualityScore: roundQuality,
            severeCount,
            sheetDataUrl: sheet.dataUrl,
            sectionDataUrl: sectionCut.dataUrl,
            critique: cData.critique,
          };

          const improvedOrFirst =
            !bestVerifiedRound || currentSnapshot.qualityScore >= bestVerifiedRound.qualityScore;
          if (improvedOrFirst) {
            bestVerifiedRound = currentSnapshot;
          }

          const shouldContinueForDims = lockedDimFailed && round < maxRounds;
          const isPass = cData.critique.verdict === "PASS" && severeCount === 0 && !lockedDimFailed && kernelErrorCount === 0;
          const isFinalRound = (!shouldContinueForDims && isPass) || round === maxRounds;

          if (isFinalRound) {
            // Regression guard: if the final round degraded compared to an earlier verified round, roll back!
            const winner = bestVerifiedRound ?? currentSnapshot;
            const rolledBack = winner.round !== round;
            // Commit EXACTLY ONE clean version snapshot for the entire user request
            if (rolledBack) {
              commitRound(winner);
            } else {
              useWorkbenchStore
                .getState()
                .setBuildResult(winner.buildRes, winner.changeTitle, winner.changeReason);
            }

            const winnerPassed = verifiedPassed(winner);
            const conciseIssues = formatConciseDefectSummary(winner.critique.defects, 2);
            const statusSuffix = rolledBack
              ? ` (Round ${round} regressed — rolled back to best visual check from round ${winner.round}/${maxRounds}${winnerPassed ? ", PASS" : ", needs review"}.)`
              : winnerPassed
                ? ` (Verified via 4-view + section check, round ${round}/${maxRounds}.)`
                : ` (Visual check flagged remaining item${winner.severeCount === 1 ? "" : "s"} after ${round}/${maxRounds} rounds${conciseIssues ? `: ${conciseIssues}` : ""} — inspect before printing.)`;

            useWorkbenchStore.getState().addChatMessage({
              role: "assistant",
              content:
                `${winner.summary}${statusSuffix}` +
                winner.dimSummaryLine +
                (refWarning ? `\n\n⚠︎ ${refWarning}` : ""),
              visionCritique: visionCardFor(winner),
              artifactCard: artifactCardFor(winner),
            });
            break;
          }

          // Intermediate critique round (concise plain-English status, no version bump)
          const conciseIssues = formatConciseDefectSummary(cData.critique.defects, 2);
          useWorkbenchStore.getState().addChatMessage({
            role: "assistant",
            content:
              (shouldContinueForDims && severeCount === 0
                ? `Round ${round} size check spotted scale drift — refining dimensions...`
                : `Round ${round} visual check found ${severeCount || cData.critique.defects.length} issue(s)${conciseIssues ? `: ${conciseIssues}` : ""}. Refining...`) +
              dimSummaryLine,
            visionCritique: {
              iteration: round,
              verdict: shouldContinueForDims ? "REVISE" : cData.critique.verdict,
              contactSheetDataUrl: sheet.dataUrl,
              sectionCutDataUrl: sectionCut.dataUrl,
              scores: cData.critique.scores,
              defectCount: cData.critique.defects.length + (lockedDimFailed ? dimCompliance!.feedbackLines.length : 0),
            },
          });
          continue;
        }

        // Vision intentionally skipped (text-only model), but still enforce user-locked dimensions!
        if (lockedDimFailed && round < maxRounds) {
          useWorkbenchStore.getState().addChatMessage({
            role: "assistant",
            content:
              `Round ${round} dimension lock check detected drift — refining to match exact target dimensions...` +
              dimSummaryLine,
          });
          continue;
        }

        useWorkbenchStore.getState().setBuildResult(buildRes, authorData.changeTitle, authorData.changeReason);
        useWorkbenchStore.getState().addChatMessage({
          role: "assistant",
          content:
            `${authorData.summary}\n\nℹ Visual self-check skipped (text-only model) — inspect the 3D viewport before printing.` +
            dimSummaryLine +
            (refWarning ? `\n\n⚠︎ ${refWarning}` : ""),
          artifactCard: {
            title: useWorkbenchStore.getState().projectTitle,
            version: `v${useWorkbenchStore.getState().activeVersion}`,
            partCount: buildRes.instances.length,
            massGrams: buildRes.totalMassGrams,
          },
        });
        break;
      }

      // Vision critique actually failed (HTTP 500/504/network error): never hide this!
      let critiqueErrMsg = critiqueFetchErr;
      if (!critiqueErrMsg && critiqueRes) {
        const errBody = (await critiqueRes.json().catch(() => ({}))) as { error?: string };
        critiqueErrMsg = sanitizeAiError(
          errBody.error || `HTTP ${critiqueRes.status}`,
          `HTTP ${critiqueRes.status}`,
        );
      }
      if (signal.aborted) break;
      // An unchecked refinement must not replace an earlier round that was actually checked.
      if (
        bestVerifiedRound &&
        deliverEarlierRound(`Round ${round} could not be visually checked (${critiqueErrMsg || "unknown error"}).`)
      ) {
        break;
      }
      useWorkbenchStore.getState().setBuildResult(buildRes, authorData.changeTitle, authorData.changeReason);
      useWorkbenchStore.getState().addChatMessage({
        role: "assistant",
        content:
          `${authorData.summary}` +
          dimSummaryLine +
          (refWarning ? `\n\n⚠︎ ${refWarning}` : "") +
          `\n\n⚠︎ Unverified: visual self-check failed (${critiqueErrMsg || "unknown error"}).`,
        artifactCard: {
          title: useWorkbenchStore.getState().projectTitle,
          version: `v${useWorkbenchStore.getState().activeVersion}`,
          partCount: buildRes.instances.length,
          massGrams: buildRes.totalMassGrams,
        },
      });
      break;
    }

    if (signal.aborted) {
      restorePreLoopSnapshotIfNeeded();
      useWorkbenchStore.getState().addChatMessage({
        role: "assistant",
        content: preLoopSnapshot
          ? "Stopped generation and restored your previous model."
          : "Stopped generation.",
      });
    }
  } catch (err) {
    if (signal.aborted || isAbortError(err)) {
      restorePreLoopSnapshotIfNeeded();
      useWorkbenchStore.getState().addChatMessage({
        role: "assistant",
        content: preLoopSnapshot
          ? "Stopped generation and restored your previous model."
          : "Stopped generation.",
      });
      return;
    }
    const cleanMsg = sanitizeAiError(err, "Unknown error").replace(/[.\s]+$/, "");
    const timedOut = isTimeoutError(err);
    const authErr = isAuthOrConfigError(err);

    // A later round failed after an earlier one finished: deliver the finished model.
    if (deliverEarlierRound(`A later refinement round did not finish (${cleanMsg}).`, { connectKeyCta: authErr })) {
      return;
    }

    // A failed edit must leave the previous model exactly as it was.
    restorePreLoopSnapshotIfNeeded();

    const leftover = unfinishedPreview as { kind: "sketch" } | { kind: "partial"; partCount: number } | null;
    const leftoverNote = !leftover
      ? preLoopSnapshot
        ? " Your previous model is unchanged."
        : ""
      : leftover.kind === "sketch"
        ? " What you see is only the rough first sketch, not a finished model."
        : ` Only ${leftover.partCount} part${leftover.partCount === 1 ? "" : "s"} arrived, so this model is unfinished.`;
    if (leftover) {
      const suffix = leftover.kind === "sketch" ? " (rough sketch)" : " (unfinished)";
      useWorkbenchStore.setState((state) => ({
        projectTitle: state.projectTitle.endsWith(suffix) ? state.projectTitle : `${state.projectTitle}${suffix}`,
      }));
    }

    const content = timedOut
      ? `Model timed out (${cleanMsg}).${leftoverNote} Your API key is working, but this model took too long to finish. Try retrying, simplifying the prompt, or switching to a faster model.`
      : authErr
        ? `Authentication error: ${cleanMsg}.${leftoverNote} Re-test your API key, base URL, and model ID below.`
        : `The model did not finish: ${cleanMsg}.${leftoverNote} You can retry below or adjust your prompt.`;

    const retryPayload = {
      prompt: userPrompt,
      attachments: referenceImages,
      referenceImageMeta: refMeta,
      dimensionLock: opts?.dimensionLock ?? undefined,
      freshBuild: opts?.freshBuild,
    };

    useWorkbenchStore.getState().addChatMessage({
      role: "assistant",
      connectKeyCta: authErr,
      retryAction: authErr ? undefined : retryPayload,
      content,
    });

    if (useWorkbenchStore.getState().parts.length === 0) {
      useWorkbenchStore.getState().setGenerationError(content, retryPayload);
    }
  } finally {
    if (activeAbortController === abortController) {
      activeAbortController = null;
    }
    useWorkbenchStore.getState().setChatBusy(false, null);
    useWorkbenchStore.getState().setAgentCursor({ active: false, following: false, label: "" });
  }
}
