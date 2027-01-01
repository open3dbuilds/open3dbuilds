import { SESSION_STORAGE_KEY } from "@/lib/crash-report";
import { create } from "zustand";
import type {
  BedPlacement,
  CustomAssemblySpec,
  FeatureStep,
  KernelDiagnostic,
  OverlapHit,
  PackedPartMesh,
  ParamDef,
  ParamLimitResult,
  PartInstance,
} from "@/workers/protocol";
import { DEFAULT_PRINTER, DEFAULT_PRINTER_ID } from "@/lib/printers/default-printer";
import {
  loadShowcaseAssemblies,
  peekShowcaseAssemblies,
} from "@/lib/kernel/assembly-registry";
import type {
  ShowcaseAssemblyDefinition,
  ShowcaseAssemblyId,
} from "@/lib/kernel/showcase-assemblies";
import {
  loadSpecExample,
  SPEC_EXAMPLE_CARDS,
  type SpecExampleId,
} from "@/lib/kernel/spec-examples";
import {
  createSnapshotFromBuild,
  type ProjectVersionSnapshot,
} from "@/lib/vfs/project-store";
import {
  createProjectId,
  deleteSavedProject,
  getLastActiveProjectId,
  getSavedProject,
  listSavedProjects,
  parseProjectBundle,
  putSavedProject,
  renameSavedProject,
  serializeProjectBundle,
  setLastActiveProjectId,
  type SavedProjectMeta,
  type SavedProjectRecord,
} from "@/lib/vfs/project-db";
import { getFilamentById } from "@/lib/filaments/catalog";
import {
  applyRedo,
  applyUndo,
  createEmptyUndoState,
  pushUndoSnapshot,
  type UndoState,
} from "@/lib/vfs/undo-stack";
import { DEFAULT_BYOK, byokFingerprint, isByokVerified, type ByokConfig } from "@/lib/ai/byok";
import type { GeometryFeatureDigest, ImportedModel } from "@/lib/importers/types-public";
import type {
  ReferenceImageAttachment,
  ReferenceImageMeta,
} from "@/lib/vision/view-constraints";

export type { ByokConfig } from "@/lib/ai/byok";

export interface DimensionLockInput {
  xMm?: number;
  yMm?: number;
  zMm?: number;
}

/**
 * An AI action the user asked for before a verified API key existed.
 *
 * Nothing is faked and nothing is dropped: the request is parked here, the API Key modal
 * opens, and the moment a live `Test & Save` passes the held action runs for real.
 */
export type PendingPromptAction =
  | {
      kind: "home_prompt";
      text: string;
      attachments: ReferenceImageAttachment[];
      dimensionLock?: DimensionLockInput;
    }
  | {
      kind: "chat_message";
      text: string;
      attachments: ReferenceImageAttachment[];
      dimensionLock?: DimensionLockInput;
    }
  | { kind: "pin"; pinId: string; text: string };

export type WorkspaceMode = "editor" | "try_it" | "build_it" | "stress_test";
export type CadTool =
  | "select"
  | "pan"
  | "zoom_box"
  | "measure"
  | "edit_by_hand"
  | "change"
  | "comment"
  | "pin_note";
export type SketchPrimitiveTool = "select" | "freehand" | "measure" | "rect" | "circle" | "line";
export type CadNavPreset = "default" | "onshape" | "solidworks" | "nx" | "catia";
export type CameraPresetView = "home" | "front" | "top" | "right" | "back" | "left" | "bottom" | "fit";
export type SectionAxis = "x" | "y" | "z";

/**
 * A 3D Pin Note: an instruction anchored to an exact point on a part's surface.
 *
 * The surface normal is stored alongside the point so the AI is told which *face* the user
 * pointed at, not just a coordinate that could belong to either side of a 2 mm wall.
 */
export interface PinNote {
  id: string;
  /** Sequential label shown in the viewport ("1", "2", …). */
  index: number;
  partId: string;
  partLabel: string;
  /** Exact surface hit point in mm, assembly space. */
  point: [number, number, number];
  /** Outward surface normal at the hit point, unit length. */
  normal: [number, number, number];
  text: string;
  status: "open" | "resolved";
  /** The model's concise answer, shown inside the pin popover once it replies. */
  reply?: string;
  createdAt: string;
}

/** Outcome of one background parameter boundary sweep. */
export interface LimitGuardState {
  status: "idle" | "running" | "done";
  testedCount: number;
  passedCount: number;
  results: ParamLimitResult[];
}

export interface AgentCursorState {
  active: boolean;
  following: boolean;
  label: string;
  positionMm: [number, number, number];
  progressPct?: number;
}

export interface MeasurePoint {
  pointMm: [number, number, number];
  snapKind: "center" | "cut" | "corner" | "edge" | "face";
  bodyId?: string;
}

export interface ChatQuestionItem {
  id: string;
  question: string;
  options: Array<{ id: string; label: string; isGuess?: boolean; paramPatch?: Record<string, number> }>;
  selectedOptionId?: string;
  customAnswer?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  timestamp: string;
  attachments?: ReferenceImageAttachment[];
  artifactCard?: {
    title: string;
    version: string;
    partCount: number;
    massGrams: number;
  };
  visionCritique?: {
    iteration: number;
    verdict: string;
    contactSheetDataUrl?: string;
    sectionCutDataUrl?: string;
    scores?: Record<string, number>;
    defectCount?: number;
  };
  questions?: ChatQuestionItem[];
  questionsSubmitted?: boolean;
  /** Renders the one-click "Re-test your AI API key" callout on a provider auth failure. */
  connectKeyCta?: boolean;
  /** Renders a one-click "Retry" callout on transient timeout or generation failure. */
  retryAction?: {
    prompt: string;
    attachments: string[];
    referenceImageMeta?: ReferenceImageMeta[];
    dimensionLock?: DimensionLockInput;
    freshBuild?: boolean;
  };
}

export interface WorkbenchState {
  /**
   * `home` is the default: a clean prompt-first landing workspace with no model loaded and
   * no synthetic chat thread. The 3D workbench only mounts once the user submits a prompt
   * or opens one of the curated examples.
   */
  activeView: "home" | "workbench";

  // Active project & mode
  assemblyId: ShowcaseAssemblyId | "custom";
  customSpec: CustomAssemblySpec | null;
  /**
   * Geometry the user brought in from a file.
   *
   * While this is set the reactive kernel build loop stands down: there is no parametric
   * recipe to re-evaluate, only the triangles that were imported. Asking the AI for a
   * modification produces a real `customSpec`, which clears it again.
   */
  importedModel: ImportedModel | null;
  /** Measured facts about the imported geometry, shown in the chat thread. */
  importDigests: GeometryFeatureDigest[];
  projectTitle: string;
  mode: WorkspaceMode;

  // CAD Build Output
  isBuilding: boolean;
  buildElapsedMs: number;
  cacheHitRatio: number;
  wasmStatus: { replicadReady: boolean; manifoldReady: boolean };
  parts: PackedPartMesh[];
  instances: PartInstance[];
  overallBbox: [number, number, number, number, number, number];
  totalMassGrams: number;
  diagnostics: KernelDiagnostic[];

  // Parameters & Features
  paramDefs: ParamDef[];
  params: Record<string, number>;
  /** Tracks parameters the user explicitly dragged via sliders (so AI edits never get overwritten by untouched old defaults). */
  userEditedParams: Record<string, boolean>;
  suppressedFeatures: Record<string, boolean>;
  hiddenBodies: Record<string, boolean>;
  isolatedBodyId: string | null;
  selectedBodyId: string | null;
  hoveredBodyId: string | null;

  // Viewport Visual Controls
  renderStyle: "studio" | "classic";
  fdmLayersEnabled: boolean;
  showEdges: boolean;
  showFloorGrid: boolean;
  xrayEnabled: boolean;
  explodeAmount: number;
  sectionEnabled: boolean;
  sectionAxis: SectionAxis;
  sectionOffsetMm: number;
  sectionFlip: boolean;

  // Interactive Tools
  activeTool: CadTool;
  sketchTool: SketchPrimitiveTool;
  measurePoints: MeasurePoint[];
  /** 3D Pin Notes for the active project, newest last. */
  pinNotes: PinNote[];
  /** The pin whose popover is expanded, or null when all are collapsed. */
  activePinId: string | null;
  composerAnchorChips: Array<{ id: string; label: string; bodyId: string; positionMm: [number, number, number] }>;
  composerPrefill: string | null;

  // Camera
  cameraPresetRequest: { view: CameraPresetView; seq: number } | null;
  keepViewCube: boolean;

  // Drawers & Modals
  partsDrawerOpen: boolean;
  versionsDrawerOpen: boolean;
  settingsModalOpen: boolean;
  settingsTab: "general" | "shortcuts" | "byok";
  /** The focused BYOK API Key modal — also the mandatory gate in front of every AI action. */
  apiKeyModalOpen: boolean;
  /** Banner shown at the top of the API Key modal when it opened as a gate. */
  apiKeyGateReason: string | null;
  /** The AI action held until a live key test passes, then run automatically. */
  pendingPromptAction: PendingPromptAction | null;
  importModalOpen: boolean;
  /**
   * A file dropped on the Home composer, handed to the Import modal when it mounts.
   *
   * Held in the store rather than passed as a prop because the modal is dynamically imported
   * and so does not exist yet at the moment of the drop.
   */
  droppedImportFile: File | null;
  howToPrintModalOpen: boolean;
  toastMessage: string | null;

  // Settings & Navigation
  navPreset: CadNavPreset;
  inputDevice: "trackpad" | "mouse";
  unitSystem: "metric" | "imperial";
  /** Catalog slug of the selected printer (see `src/lib/printers/catalog.ts`). */
  printerId: string;
  selectedPrinter: string;
  printerBedMm: [number, number];
  /** Maximum build height of the selected printer, in mm. */
  printerBedHeightMm: number;
  /** Slicer keep-out rectangles of the selected printer, in bed coordinates. */
  printerExcludeZones: Array<[number, number, number, number]>;
  printColorMode: "single" | "per_plate" | "ams";
  letterShortcutsEnabled: boolean;
  byok: ByokConfig;

  // Versions & Diff
  versions: ProjectVersionSnapshot[];
  activeVersion: number;
  comparingVersion: number | null;

  // Try it Sandbox
  tryItSceneId: string;
  tryItPlaying: boolean;
  tryItMuted: boolean;
  tryItInteractMode: "rotate" | "drag";
  tryItSliderValue: number;
  tryItWinterLighting: boolean;
  tryItReadoutText: string;

  // Build it Studio
  buildDrawerTab: "steps" | "parts";
  buildViewBed: boolean;
  buildStepIndex: number;
  buildPlaying: boolean;
  buildProgress: number; // 0..1 within current step
  buildMuted: boolean;
  printPlacements: BedPlacement[];
  printPlateCount: number;
  printWarnings: string[];
  overlapHits: OverlapHit[];
  /** Whether 3D red interference volumes & badges are shown in the viewport (collapsed by default). */
  showInterferenceOverlay: boolean;

  // Pro-CAD Intelligence
  limitGuard: LimitGuardState;
  /** Whether translucent `reference` context geometry is drawn in the viewport. */
  showReferenceParts: boolean;

  // Watch-it-Grow Feature Timeline
  featureSteps: FeatureStep[];
  timelineOpen: boolean;
  timelinePlaying: boolean;
  /** Steps revealed so far; equals `featureSteps.length` when the model is complete. */
  timelineStep: number;

  // Stress Test
  stressExaggeration: number;
  stressAnimate: boolean;
  stressLoadScale: number;

  // Agent Cursor & Chat
  agentCursor: AgentCursorState;
  chatMessages: ChatMessage[];
  chatBusy: boolean;
  chatStatusText: string | null;
  /** Shown in the viewport empty state when a new generation fails before producing geometry. */
  generationError: string | null;
  lastFailedRequest: {
    prompt: string;
    attachments: string[];
    referenceImageMeta?: ReferenceImageMeta[];
    dimensionLock?: DimensionLockInput;
    freshBuild?: boolean;
  } | null;

  // Multi-Project Library (IndexedDB) & Two-Layer Undo / Unsaved Drafts
  activeProjectId: string | null;
  activeProjectFolder: string;
  savedProjects: SavedProjectMeta[];
  projectsDrawerOpen: boolean;
  undoState: UndoState;
  hasUnsavedDraft: boolean;
  canUndo: boolean;
  canRedo: boolean;
  /** Live articulated values for declarative custom assembly joints (`jointId -> deg | mm`). */
  customJointValues: Record<string, number>;
  /** Per-part SpoolmanDB filament preset overrides (`partId -> filamentId`). */
  partFilamentOverrides: Record<string, string>;

  // Actions
  setCustomJointValue: (jointId: string, val: number) => void;
  resetCustomJoints: () => void;
  setPartFilament: (partId: string, filamentId: string) => void;
  setProjectsDrawerOpen: (open: boolean) => void;
  refreshProjectLibrary: () => Promise<void>;
  saveCurrentProjectToDb: () => Promise<void>;
  openSavedProject: (id: string) => Promise<void>;
  deleteSavedProjectById: (id: string) => Promise<void>;
  renameSavedProjectById: (id: string, title: string, folder?: string) => Promise<void>;
  exportActiveProjectJson: () => Promise<void>;
  importProjectJson: (rawJson: string) => Promise<void>;
  undo: () => void;
  redo: () => void;
  commitUnsavedDraft: (reason?: string) => void;
  discardUnsavedDraft: () => void;
  setMode: (mode: WorkspaceMode) => void;
  goHome: () => void;
  openExample: (id: ShowcaseAssemblyId) => void;
  openSpecExample: (id: SpecExampleId) => void;
  startPromptBuild: (prompt: string, attachments?: ReferenceImageAttachment[]) => void;
  clearActiveModelForNewBuild: (title?: string) => void;
  setGenerationError: (
    error: string | null,
    failedRequest?: {
      prompt: string;
      attachments: string[];
      referenceImageMeta?: ReferenceImageMeta[];
      dimensionLock?: DimensionLockInput;
      freshBuild?: boolean;
    } | null,
  ) => void;
  loadShowcaseAssembly: (id: ShowcaseAssemblyId, opts?: { keepChat?: boolean }) => Promise<void>;
  setCustomAssembly: (spec: CustomAssemblySpec, opts?: { preserveVersions?: boolean }) => void;
  /** Drops imported geometry straight into the viewport and attaches its feature digest. */
  loadImportedModel: (model: ImportedModel, digests: GeometryFeatureDigest[]) => void;
  setBuildResult: (res: {
    elapsedMs: number;
    cacheHitRatio: number;
    wasmStatus: { replicadReady: boolean; manifoldReady: boolean };
    parts: PackedPartMesh[];
    instances: PartInstance[];
    overallBbox: [number, number, number, number, number, number];
    totalMassGrams: number;
    diagnostics: KernelDiagnostic[];
    featureSteps?: FeatureStep[];
  }, commitVersionTitle?: string, commitReason?: string, opts?: { skipVersionCommit?: boolean }) => void;
  setIsBuilding: (b: boolean) => void;

  setParam: (key: string, value: number) => void;
  patchParams: (patch: Record<string, number>, commitTitle?: string) => void;
  toggleFeatureSuppressed: (featureId: string) => void;
  toggleBodyHidden: (bodyId: string) => void;
  showAllBodies: () => void;
  isolateBody: (bodyId: string | null) => void;
  setSelectedBody: (bodyId: string | null) => void;
  setHoveredBody: (bodyId: string | null) => void;

  setRenderStyle: (style: "studio" | "classic") => void;
  setFdmLayersEnabled: (v: boolean) => void;
  setShowEdges: (v: boolean) => void;
  setShowFloorGrid: (v: boolean) => void;
  setXrayEnabled: (v: boolean) => void;
  setExplodeAmount: (v: number) => void;
  setSectionEnabled: (v: boolean) => void;
  setSectionAxis: (axis: SectionAxis) => void;
  setSectionOffsetMm: (mm: number) => void;
  setSectionFlip: (flip: boolean) => void;

  setActiveTool: (tool: CadTool) => void;
  setSketchTool: (tool: SketchPrimitiveTool) => void;
  addMeasurePoint: (pt: MeasurePoint) => void;
  clearMeasurePoints: () => void;
  addPinNote: (pin: Omit<PinNote, "id" | "index" | "status" | "createdAt">) => string;
  updatePinNote: (id: string, patch: Partial<Pick<PinNote, "text" | "status" | "reply">>) => void;
  removePinNote: (id: string) => void;
  setActivePin: (id: string | null) => void;
  resolveOpenPins: (reply: string, pinIds?: string[]) => void;
  clearPinNotes: () => void;
  addComposerAnchorChip: (bodyId: string, positionMm: [number, number, number]) => void;
  removeComposerAnchorChip: (id: string) => void;
  clearComposerAnchorChips: () => void;
  setComposerPrefill: (text: string | null) => void;

  requestCameraView: (view: CameraPresetView) => void;
  setKeepViewCube: (v: boolean) => void;

  setPartsDrawerOpen: (open: boolean) => void;
  setVersionsDrawerOpen: (open: boolean) => void;
  openSettingsModal: (tab?: "general" | "shortcuts" | "byok") => void;
  closeSettingsModal: () => void;
  openApiKeyModal: (gateReason?: string | null) => void;
  closeApiKeyModal: () => void;
  /** Parks an AI action and opens the API Key modal with the gate banner. */
  requireVerifiedKey: (action: PendingPromptAction, reason?: string) => void;
  /** Hands back the held action exactly once, clearing it. */
  takePendingPromptAction: () => PendingPromptAction | null;
  setImportModalOpen: (open: boolean) => void;
  setDroppedImportFile: (file: File | null) => void;
  setHowToPrintModalOpen: (open: boolean) => void;
  showToast: (msg: string) => void;

  setNavPreset: (preset: CadNavPreset) => void;
  setInputDevice: (dev: "trackpad" | "mouse") => void;
  setUnitSystem: (u: "metric" | "imperial") => void;
  setPrinterById: (printerId: string) => void;
  setPrintColorMode: (m: "single" | "per_plate" | "ams") => void;
  setLetterShortcutsEnabled: (v: boolean) => void;
  /** Any change to protocol/key/baseUrl/model clears `verified` until a live test passes. */
  updateByok: (patch: Partial<ByokConfig>) => void;
  /** Called only by a `POST /api/providers/test` that answered HTTP 200. */
  markByokVerified: () => void;
  hydrateByokFromStorage: () => void;
  saveSessionToStorage: () => void;
  hydrateSessionFromStorage: () => Promise<void>;

  setComparingVersion: (v: number | null) => void;
  restoreVersion: (v: number) => void;

  setTryItScene: (sceneId: string) => void;
  setTryItPlaying: (p: boolean) => void;
  setTryItMuted: (m: boolean) => void;
  setTryItInteractMode: (m: "rotate" | "drag") => void;
  setTryItSliderValue: (v: number) => void;
  setTryItWinterLighting: (v: boolean) => void;
  setTryItReadoutText: (t: string) => void;

  setBuildDrawerTab: (t: "steps" | "parts") => void;
  setBuildViewBed: (v: boolean) => void;
  setBuildStepIndex: (idx: number) => void;
  setBuildPlaying: (p: boolean) => void;
  setBuildProgress: (p: number) => void;
  setBuildMuted: (m: boolean) => void;
  setPrintAnalysis: (placements: BedPlacement[], plateCount: number, warnings: string[]) => void;
  setOverlapHits: (hits: OverlapHit[]) => void;
  setShowInterferenceOverlay: (show: boolean) => void;

  setLimitGuard: (patch: Partial<LimitGuardState>) => void;
  clampSafeBounds: () => void;
  setShowReferenceParts: (v: boolean) => void;

  setFeatureSteps: (steps: FeatureStep[]) => void;
  setTimelineOpen: (open: boolean) => void;
  setTimelinePlaying: (playing: boolean) => void;
  setTimelineStep: (step: number) => void;

  setStressExaggeration: (v: number) => void;
  setStressAnimate: (v: boolean) => void;
  setStressLoadScale: (v: number) => void;

  setAgentCursor: (cursor: Partial<AgentCursorState>) => void;
  stopFollowingAgent: () => void;
  addChatMessage: (msg: Omit<ChatMessage, "id" | "timestamp">) => void;
  answerQuestionCard: (msgId: string, questionId: string, optionId: string, customAnswer?: string) => void;
  submitQuestionCard: (msgId: string) => void;
  setChatBusy: (busy: boolean, statusText?: string | null) => void;
}

const BYOK_STORAGE_KEY = "open3dbuilds:byok:v2";
const SETTINGS_STORAGE_KEY = "open3dbuilds:cad-settings:v1";
const PRINTER_STORAGE_KEY = "open3dbuilds:printer:v1";

function defaultParamsRecord(def: ShowcaseAssemblyDefinition): Record<string, number> {
  const rec: Record<string, number> = {};
  for (const p of def.defaultParams) {
    rec[p.key] = p.value;
  }
  return rec;
}

function initialChatForSpecExample(id: SpecExampleId, title: string, description: string): ChatMessage[] {
  const card = SPEC_EXAMPLE_CARDS.find((c) => c.id === id);
  return [
    {
      id: `sys-welcome-${id}`,
      role: "assistant",
      timestamp: "Just now",
      content: `I've built **${title}** from a CAD DSL spec — the same payload the agent bridge pushes into this workbench, so you can ask for changes to it the way you would to anything you prompt from scratch. ${description} Drag the sliders in **Parts**, explode the assembly, or step through the print in **Build it**.`,
      artifactCard: {
        title,
        version: "v1",
        partCount: card?.partCount ?? 0,
        massGrams: card?.massGrams ?? 0,
      },
    },
  ];
}

function initialChatForAssembly(def: ShowcaseAssemblyDefinition): ChatMessage[] {
  const id = def.id;
  return [
    {
      id: `sys-welcome-${id}`,
      role: "assistant",
      timestamp: "Just now",
      content: `I've built the **${def.title}** parametric assembly (${def.homeCard.partCount} parts, ${def.homeCard.weightLabel} of filament) ready for FDM printing. ${def.description} Inspect sections, explode the assembly, adjust sliders in **Parts**, test it in **Try it**, preview layer-by-layer printing in **Build it**, or run **Stress Test**.`,
      artifactCard: {
        title: def.title,
        version: "v1",
        partCount: def.homeCard.partCount,
        massGrams: Number(def.homeCard.weightLabel.replace(/[^0-9.]/g, "")) || 0,
      },
    },
    {
      id: `q-card-${id}`,
      role: "assistant",
      timestamp: "Just now",
      content: "While you explore the 3D viewport, feel free to tailor two quick manufacturing defaults:",
      questions: def.defaultQuestions.map((q) => ({
        ...q,
        selectedOptionId: q.options.find((o) => o.isGuess)?.id ?? q.options[0]?.id,
      })),
      questionsSubmitted: false,
    },
  ];
}

export const useWorkbenchStore = create<WorkbenchState>((set, get) => ({
  activeView: "home",
  assemblyId: "phone-stand",
  customSpec: null,
  importedModel: null,
  importDigests: [],
  projectTitle: "Untitled Build",
  mode: "editor",
  activeProjectId: null,
  activeProjectFolder: "My Projects",
  savedProjects: [],
  projectsDrawerOpen: false,
  undoState: createEmptyUndoState(),
  hasUnsavedDraft: false,
  canUndo: false,
  canRedo: false,
  customJointValues: {},
  partFilamentOverrides: {},

  isBuilding: false,
  buildElapsedMs: 0,
  cacheHitRatio: 0,
  wasmStatus: { replicadReady: false, manifoldReady: false },
  parts: [],
  instances: [],
  overallBbox: [-50, -30, 0, 50, 125, 140],
  totalMassGrams: 0,
  diagnostics: [],

  paramDefs: [],
  params: {},
  userEditedParams: {},
  suppressedFeatures: {},
  hiddenBodies: {},
  isolatedBodyId: null,
  selectedBodyId: null,
  hoveredBodyId: null,

  renderStyle: "studio",
  fdmLayersEnabled: true,
  showEdges: true,
  showFloorGrid: true,
  xrayEnabled: false,
  explodeAmount: 0,
  sectionEnabled: false,
  sectionAxis: "x",
  sectionOffsetMm: 0,
  sectionFlip: false,

  activeTool: "select",
  sketchTool: "rect",
  measurePoints: [],
  pinNotes: [],
  activePinId: null,
  composerAnchorChips: [],
  composerPrefill: null,

  cameraPresetRequest: null,
  keepViewCube: true,

  partsDrawerOpen: false,
  versionsDrawerOpen: false,
  settingsModalOpen: false,
  settingsTab: "general",
  apiKeyModalOpen: false,
  apiKeyGateReason: null,
  pendingPromptAction: null,
  importModalOpen: false,
  droppedImportFile: null,
  howToPrintModalOpen: false,
  toastMessage: null,

  navPreset: "default",
  inputDevice: "trackpad",
  unitSystem: "metric",
  printerId: DEFAULT_PRINTER_ID,
  selectedPrinter: DEFAULT_PRINTER.label,
  printerBedMm: [DEFAULT_PRINTER.bed[0], DEFAULT_PRINTER.bed[1]],
  printerBedHeightMm: DEFAULT_PRINTER.bed[2],
  printerExcludeZones: DEFAULT_PRINTER.exclude,
  printColorMode: "per_plate",
  letterShortcutsEnabled: true,
  byok: DEFAULT_BYOK,

  versions: [],
  activeVersion: 1,
  comparingVersion: null,

  tryItSceneId: "",
  tryItPlaying: true,
  tryItMuted: true,
  tryItInteractMode: "rotate",
  tryItSliderValue: 60,
  tryItWinterLighting: false,
  tryItReadoutText: "",

  buildDrawerTab: "steps",
  buildViewBed: false,
  buildStepIndex: 0,
  buildPlaying: true,
  buildProgress: 0.45,
  buildMuted: true,
  printPlacements: [],
  printPlateCount: 1,
  printWarnings: [],
  overlapHits: [],
  showInterferenceOverlay: false,

  limitGuard: { status: "idle", testedCount: 0, passedCount: 0, results: [] },
  showReferenceParts: false,

  featureSteps: [],
  timelineOpen: false,
  timelinePlaying: false,
  timelineStep: 0,

  stressExaggeration: 6,
  stressAnimate: true,
  stressLoadScale: 1.0,

  agentCursor: {
    active: false,
    following: false,
    label: "",
    positionMm: [0, 0, 40],
  },
  chatMessages: [],
  chatBusy: false,
  chatStatusText: null,
  generationError: null,
  lastFailedRequest: null,

  setMode: (mode) =>
    set((state) => {
      if (typeof document !== "undefined") {
        document.documentElement.removeAttribute("data-by-hand");
      }
      // Custom models have no declared load case, so never enter Stress Test on them.
      const safeMode = mode === "stress_test" && state.assemblyId === "custom" ? "editor" : mode;
      return {
        mode: safeMode,
        activeTool: safeMode === "editor" ? (state.activeTool === "edit_by_hand" ? "select" : state.activeTool) : "select",
        sectionEnabled: safeMode === "editor" ? state.sectionEnabled : false,
        versionsDrawerOpen: safeMode === "editor" ? state.versionsDrawerOpen : false,
      };
    }),

  goHome: () => {
    try {
      sessionStorage.removeItem(SESSION_STORAGE_KEY);
    } catch {
      // ignore
    }
    set({
      activeView: "home",
      mode: "editor",
      assemblyId: "custom",
      customSpec: null,
      importedModel: null,
      importDigests: [],
      projectTitle: "Untitled Build",
      paramDefs: [],
      params: {},
      chatMessages: [],
      parts: [],
      instances: [],
      diagnostics: [],
      overlapHits: [],
  showInterferenceOverlay: false,
      versions: [],
      activeVersion: 1,
      comparingVersion: null,
      isBuilding: false,
      generationError: null,
      lastFailedRequest: null,
      explodeAmount: 0,
      sectionEnabled: false,
      xrayEnabled: false,
      measurePoints: [],
      pinNotes: [],
      activePinId: null,
      limitGuard: { status: "idle" as const, testedCount: 0, passedCount: 0, results: [] },
      featureSteps: [],
      timelineStep: 0,
      timelinePlaying: false,
      selectedBodyId: null,
      isolatedBodyId: null,
      hiddenBodies: {},
      partsDrawerOpen: false,
      versionsDrawerOpen: false,
      chatBusy: false,
      chatStatusText: null,
    });
  },

  openExample: (id) => {
    // Opening an example needs zero API key and zero sign-up: load the real definition,
    // then switch views so the workbench never renders a half-populated assembly.
    void get()
      .loadShowcaseAssembly(id)
      .then(() => set({ activeView: "workbench", mode: "editor" }));
  },

  openSpecExample: (id) => {
    // Spec-backed examples go through `setCustomAssembly`, exactly like an AI-authored
    // model, so there is no second kernel path to keep in step. The extra resets here are
    // the ones `setCustomAssembly` leaves alone because a mid-session edit must keep them.
    void loadSpecExample(id).then((spec) => {
      if (typeof document !== "undefined") {
        document.documentElement.removeAttribute("data-by-hand");
      }
      set({
        parts: [],
        instances: [],
        diagnostics: [],
        overlapHits: [],
        showInterferenceOverlay: false,
        selectedBodyId: null,
        explodeAmount: 0,
        sectionEnabled: false,
        measurePoints: [],
        pinNotes: [],
        activePinId: null,
        limitGuard: { status: "idle" as const, testedCount: 0, passedCount: 0, results: [] },
        featureSteps: [],
        timelineStep: 0,
        timelinePlaying: false,
        buildStepIndex: 0,
        buildProgress: 0.45,
        buildViewBed: false,
        chatMessages: initialChatForSpecExample(id, spec.title, spec.description),
      });
      get().setCustomAssembly(spec);
      set({ activeView: "workbench", mode: "editor" });
    });
  },

  startPromptBuild: (prompt, attachments) => {
    const trimmed = prompt.trim();
    const shortTitle = trimmed
      ? trimmed.replace(/\s+/g, " ").slice(0, 42) + (trimmed.length > 42 ? "…" : "")
      : "Custom Build";
    set({
      activeView: "workbench",
      mode: "editor",
      // Explicitly enter an empty custom build so the kernel NEVER falls back to phone-stand.
      assemblyId: "custom",
      customSpec: null,
      importedModel: null,
      importDigests: [],
      projectTitle: shortTitle,
      paramDefs: [],
      params: {},
      userEditedParams: {},
      // A brand-new prompt build starts from a genuinely empty thread: only what the user wrote.
      chatMessages: [
        {
          id: `u-${Date.now().toString(36)}`,
          role: "user",
          content: trimmed || "Analyze attached reference image",
          timestamp: "Just now",
          attachments: attachments && attachments.length > 0 ? attachments : undefined,
        },
      ],
      parts: [],
      instances: [],
      diagnostics: [],
      overlapHits: [],
  showInterferenceOverlay: false,
      versions: [],
      activeVersion: 1,
      comparingVersion: null,
      explodeAmount: 0,
      sectionEnabled: false,
      xrayEnabled: false,
      measurePoints: [],
      pinNotes: [],
      activePinId: null,
      limitGuard: { status: "idle" as const, testedCount: 0, passedCount: 0, results: [] },
      featureSteps: [],
      timelineStep: 0,
      timelinePlaying: false,
      selectedBodyId: null,
      isolatedBodyId: null,
      hiddenBodies: {},
      generationError: null,
      lastFailedRequest: null,
      isBuilding: false,
    });
  },

  clearActiveModelForNewBuild: (title) => {
    set({
      mode: "editor",
      assemblyId: "custom",
      customSpec: null,
      importedModel: null,
      importDigests: [],
      projectTitle: title || "New Build",
      paramDefs: [],
      params: {},
      userEditedParams: {},
      parts: [],
      instances: [],
      diagnostics: [],
      overlapHits: [],
  showInterferenceOverlay: false,
      versions: [],
      activeVersion: 1,
      comparingVersion: null,
      suppressedFeatures: {},
      hiddenBodies: {},
      isolatedBodyId: null,
      selectedBodyId: null,
      explodeAmount: 0,
      sectionEnabled: false,
      measurePoints: [],
      pinNotes: [],
      activePinId: null,
      limitGuard: { status: "idle" as const, testedCount: 0, passedCount: 0, results: [] },
      featureSteps: [],
      timelineStep: 0,
      timelinePlaying: false,
      generationError: null,
      lastFailedRequest: null,
      isBuilding: false,
    });
  },

  setGenerationError: (generationError, failedRequest) =>
    set({
      generationError,
      lastFailedRequest: failedRequest === undefined ? get().lastFailedRequest : failedRequest,
      isBuilding: false,
    }),

  loadShowcaseAssembly: async (id, opts) => {
    const def = (await loadShowcaseAssemblies())[id];
    const params = defaultParamsRecord(def);
    if (typeof document !== "undefined") {
      document.documentElement.removeAttribute("data-by-hand");
    }
    set({
      assemblyId: id,
      customSpec: null,
      importedModel: null,
      importDigests: [],
      projectTitle: def.title,
      paramDefs: def.defaultParams,
      params,
      userEditedParams: {},
      // Drop the previous build so the viewport never shows one model under another's
      // title, and so the camera refit waits for the new geometry.
      parts: [],
      instances: [],
      diagnostics: [],
      overlapHits: [],
  showInterferenceOverlay: false,
      suppressedFeatures: {},
      hiddenBodies: {},
      isolatedBodyId: null,
      selectedBodyId: null,
      explodeAmount: 0,
      sectionEnabled: false,
      measurePoints: [],
      pinNotes: [],
      activePinId: null,
      limitGuard: { status: "idle" as const, testedCount: 0, passedCount: 0, results: [] },
      featureSteps: [],
      timelineStep: 0,
      timelinePlaying: false,
      versions: [],
      activeVersion: 1,
      comparingVersion: null,
      tryItSceneId: def.tryItScenes[0].id,
      tryItSliderValue: def.tryItScenes[0].sliderDefault ?? 0.9,
      tryItReadoutText: def.tryItScenes[0].expectedPassText,
      buildStepIndex: 0,
      buildProgress: 0.45,
      buildViewBed: false,
      chatMessages: opts?.keepChat ? get().chatMessages : initialChatForAssembly(def),
      isBuilding: true,
    });
  },

  setCustomAssembly: (spec, opts) => {
    const rawDefs: ParamDef[] =
      spec.params && spec.params.length > 0
        ? spec.params
        : [{ key: "scale", label: "Overall Scale", value: 1.0, min: 0.5, max: 2.0, step: 0.05, unit: "ratio" }];
    // Always ensure an overall scale slider is present alongside custom parametric sliders
    const paramDefs: ParamDef[] = rawDefs.some((d) => d.key === "scale")
      ? rawDefs
      : [
          ...rawDefs,
          { key: "scale", label: "Overall Scale", value: 1.0, min: 0.5, max: 2.0, step: 0.05, unit: "ratio" },
        ];
    const preserve = Boolean(opts?.preserveVersions);
    set((state) => {
      // Only preserve a previous slider value when the user explicitly edited that slider
      // AND the AI did NOT intentionally change that parameter's default value in this edit.
      const prevDefMap = new Map(state.paramDefs.map((pd) => [pd.key, pd]));
      const params: Record<string, number> = {};
      const nextUserEdited: Record<string, boolean> = {};
      for (const d of paramDefs) {
        const prevDef = prevDefMap.get(d.key);
        const aiChangedDefault = !prevDef || Math.abs(prevDef.value - d.value) > 1e-6;
        const userEdited = preserve && Boolean(state.userEditedParams[d.key]);
        const prevVal = preserve ? state.params[d.key] : undefined;
        if (
          userEdited &&
          !aiChangedDefault &&
          typeof prevVal === "number" &&
          Number.isFinite(prevVal) &&
          prevVal >= d.min &&
          prevVal <= d.max
        ) {
          params[d.key] = prevVal;
          nextUserEdited[d.key] = true;
        } else {
          params[d.key] = d.value;
        }
      }
      return {
        assemblyId: "custom",
        customSpec: spec,
        // A real parametric recipe supersedes imported triangles.
        importedModel: null,
        projectTitle: spec.title,
        paramDefs,
        params,
        userEditedParams: nextUserEdited,
        suppressedFeatures: {},
        hiddenBodies: {},
        isolatedBodyId: null,
        mode: state.mode === "stress_test" ? "editor" : state.mode,
        versions: preserve ? state.versions : [],
        activeVersion: preserve ? state.activeVersion : 1,
        comparingVersion: null,
        generationError: null,
        lastFailedRequest: null,
        isBuilding: true,
      };
    });
  },

  loadImportedModel: (model, digests) => {
    if (typeof document !== "undefined") {
      document.documentElement.removeAttribute("data-by-hand");
    }
    set({
      activeView: "workbench",
      mode: "editor",
      assemblyId: "custom",
      customSpec: null,
      importedModel: model,
      importDigests: digests,
      projectTitle: model.title,
      // Imported geometry has no parametric recipe, so there are no sliders to show.
      paramDefs: [],
      params: {},
      suppressedFeatures: {},
      hiddenBodies: {},
      isolatedBodyId: null,
      selectedBodyId: null,
      explodeAmount: 0,
      sectionEnabled: false,
      measurePoints: [],
      pinNotes: [],
      activePinId: null,
      limitGuard: { status: "idle" as const, testedCount: 0, passedCount: 0, results: [] },
      featureSteps: [],
      timelineStep: 0,
      timelinePlaying: false,
      versions: [],
      activeVersion: 1,
      comparingVersion: null,
      overlapHits: [],
  showInterferenceOverlay: false,
      diagnostics: [],
      parts: model.parts,
      instances: model.instances,
      overallBbox: model.overallBbox,
      totalMassGrams: model.totalMassGrams,
      isBuilding: false,
      importModalOpen: false,
    });
  },

  setBuildResult: (res, commitVersionTitle, commitReason, opts) =>
    set((state) => {
      // Never blank out an already-rendered valid model when a rebuild fails with a kernel error.
      const hasFatalError = res.diagnostics.some((d) => d.severity === "error");
      if (res.parts.length === 0 && hasFatalError && state.parts.length > 0) {
        const errMsg = res.diagnostics.find((d) => d.severity === "error")?.message ?? "Kernel rebuild failed";
        return {
          isBuilding: false,
          buildElapsedMs: res.elapsedMs,
          wasmStatus: res.wasmStatus,
          diagnostics: res.diagnostics,
          toastMessage: `Build failed (${errMsg}) — kept previous valid geometry.`,
        };
      }

      let versions = state.versions;
      let activeVersion = state.activeVersion;

      // Record initial v1 automatically or explicit new version on user commit
      if (!opts?.skipVersionCommit && versions.length === 0 && res.parts.length > 0) {
        const snap = createSnapshotFromBuild(
          1,
          "Initial parametric build",
          "Baseline assembly generated in Hybrid CAD Kernel",
          state.assemblyId,
          state.params,
          state.suppressedFeatures,
          res.parts,
          res.instances,
          res.totalMassGrams,
          state.customSpec,
        );
        versions = [snap];
        activeVersion = 1;
      } else if (!opts?.skipVersionCommit && commitVersionTitle && res.parts.length > 0) {
        const nextNum = (versions[versions.length - 1]?.version ?? 0) + 1;
        const snap = createSnapshotFromBuild(
          nextNum,
          commitVersionTitle,
          commitReason ?? "",
          state.assemblyId,
          state.params,
          state.suppressedFeatures,
          res.parts,
          res.instances,
          res.totalMassGrams,
          state.customSpec,
        );
        versions = [...versions, snap];
        activeVersion = nextNum;
      }

      const featureSteps = res.featureSteps ?? state.featureSteps;
      // Keep the welcome card's printed part count & mass synchronized with the deterministic build.
      const printedIds = new Set(res.parts.filter((p) => (p.process ?? "print") === "print").map((p) => p.partId));
      const printedCount = res.instances.filter((i) => printedIds.has(i.partId)).length;
      const welcomeId = `sys-welcome-${state.assemblyId}`;
      const chatMessages =
        res.parts.length > 0 && state.chatMessages.some((m) => m.id === welcomeId)
          ? state.chatMessages.map((m) => {
              if (m.id !== welcomeId || !m.artifactCard) return m;
              return {
                ...m,
                artifactCard: {
                  ...m.artifactCard,
                  partCount: printedCount,
                  massGrams: res.totalMassGrams,
                },
              };
            })
          : state.chatMessages;

      return {
        isBuilding: false,
        generationError: res.parts.length > 0 ? null : state.generationError,
        featureSteps,
        // Each rebuild lands on the finished model unless the user is mid-playback.
        timelineStep: state.timelinePlaying
          ? Math.min(state.timelineStep, featureSteps.length)
          : featureSteps.length,
        buildElapsedMs: res.elapsedMs,
        cacheHitRatio: res.cacheHitRatio,
        wasmStatus: res.wasmStatus,
        parts: res.parts,
        instances: res.instances,
        overallBbox: res.overallBbox,
        totalMassGrams: res.totalMassGrams,
        diagnostics: res.diagnostics,
        versions,
        activeVersion,
        chatMessages,
      };
    }),

  setIsBuilding: (b) => set({ isBuilding: b }),

  setParam: (key, value) =>
    set((state) => {
      const nextUndo = pushUndoSnapshot(
        state.undoState,
        {
          kind: "draft",
          label: `Adjust ${key}`,
          coalesceKey: `param:${key}`,
          timestamp: Date.now(),
          activeVersion: state.activeVersion,
          params: state.params,
          suppressedFeatures: state.suppressedFeatures,
          customSpec: state.customSpec,
        },
        true,
      );
      return {
        params: { ...state.params, [key]: value },
        userEditedParams: { ...state.userEditedParams, [key]: true },
        comparingVersion: null,
        undoState: nextUndo,
        hasUnsavedDraft: nextUndo.hasUnsavedDraft,
        canUndo: nextUndo.past.length > 0,
        canRedo: nextUndo.future.length > 0,
      };
    }),

  patchParams: (patch, commitTitle) => {
    const st = get();
    const nextParams = { ...st.params, ...patch };
    const nextParamDefs = st.paramDefs.map((d) => {
      const v = patch[d.key];
      if (typeof v === "number" && Number.isFinite(v)) {
        return { ...d, value: v, min: Math.min(d.min, v), max: Math.max(d.max, v) };
      }
      return d;
    });
    const nextCustomSpec = st.customSpec?.params
      ? {
          ...st.customSpec,
          params: st.customSpec.params.map((d) => {
            const v = patch[d.key];
            if (typeof v === "number" && Number.isFinite(v)) {
              return { ...d, value: v, min: Math.min(d.min, v), max: Math.max(d.max, v) };
            }
            return d;
          }),
        }
      : st.customSpec;
    const nextUserEdited = { ...st.userEditedParams };
    for (const k of Object.keys(patch)) delete nextUserEdited[k];
    const nextUndo = pushUndoSnapshot(
      st.undoState,
      {
        kind: commitTitle ? "version" : "draft",
        label: commitTitle ?? "Patch parameters",
        timestamp: Date.now(),
        activeVersion: st.activeVersion,
        params: st.params,
        suppressedFeatures: st.suppressedFeatures,
        customSpec: st.customSpec,
      },
      !commitTitle,
    );
    set({
      params: nextParams,
      paramDefs: nextParamDefs,
      customSpec: nextCustomSpec,
      userEditedParams: nextUserEdited,
      comparingVersion: null,
      undoState: nextUndo,
      hasUnsavedDraft: nextUndo.hasUnsavedDraft,
      canUndo: nextUndo.past.length > 0,
      canRedo: nextUndo.future.length > 0,
    });
    if (commitTitle && st.parts.length > 0) {
      const nextNum = (st.versions[st.versions.length - 1]?.version ?? 0) + 1;
      const snap = createSnapshotFromBuild(
        nextNum,
        commitTitle,
        "Parameter adjustment",
        st.assemblyId,
        nextParams,
        st.suppressedFeatures,
        st.parts,
        st.instances,
        st.totalMassGrams,
        nextCustomSpec,
      );
      set({
        versions: [...st.versions, snap],
        activeVersion: nextNum,
        hasUnsavedDraft: false,
      });
    }
  },

  toggleFeatureSuppressed: (featureId) =>
    set((state) => {
      const nextUndo = pushUndoSnapshot(
        state.undoState,
        {
          kind: "draft",
          label: `Toggle ${featureId}`,
          timestamp: Date.now(),
          activeVersion: state.activeVersion,
          params: state.params,
          suppressedFeatures: state.suppressedFeatures,
          customSpec: state.customSpec,
        },
        true,
      );
      return {
        suppressedFeatures: {
          ...state.suppressedFeatures,
          [featureId]: !state.suppressedFeatures[featureId],
        },
        undoState: nextUndo,
        hasUnsavedDraft: nextUndo.hasUnsavedDraft,
        canUndo: nextUndo.past.length > 0,
        canRedo: nextUndo.future.length > 0,
      };
    }),

  undo: () => {
    const st = get();
    const res = applyUndo(st.undoState, {
      kind: st.hasUnsavedDraft ? "draft" : "version",
      label: `v${st.activeVersion}`,
      timestamp: Date.now(),
      activeVersion: st.activeVersion,
      params: st.params,
      suppressedFeatures: st.suppressedFeatures,
      customSpec: st.customSpec,
    });
    if (!res) {
      // Fallback: walk back one version if available
      const idx = st.versions.findIndex((v) => v.version === st.activeVersion);
      if (idx > 0) {
        const prev = st.versions[idx - 1];
        get().restoreVersion(prev.version);
        get().showToast(`Restored ${prev.label}`);
      }
      return;
    }
    set({
      params: res.target.params,
      suppressedFeatures: res.target.suppressedFeatures,
      customSpec: res.target.customSpec,
      activeVersion: res.target.activeVersion,
      undoState: res.nextState,
      hasUnsavedDraft: res.nextState.hasUnsavedDraft,
      canUndo: res.nextState.past.length > 0,
      canRedo: res.nextState.future.length > 0,
      comparingVersion: null,
      toastMessage: `Undid: ${res.target.label}`,
    });
  },

  redo: () => {
    const st = get();
    const res = applyRedo(st.undoState, {
      kind: st.hasUnsavedDraft ? "draft" : "version",
      label: `v${st.activeVersion}`,
      timestamp: Date.now(),
      activeVersion: st.activeVersion,
      params: st.params,
      suppressedFeatures: st.suppressedFeatures,
      customSpec: st.customSpec,
    });
    if (!res) return;
    set({
      params: res.target.params,
      suppressedFeatures: res.target.suppressedFeatures,
      customSpec: res.target.customSpec,
      activeVersion: res.target.activeVersion,
      undoState: res.nextState,
      hasUnsavedDraft: res.nextState.hasUnsavedDraft,
      canUndo: res.nextState.past.length > 0,
      canRedo: res.nextState.future.length > 0,
      comparingVersion: null,
      toastMessage: `Redid: ${res.target.label}`,
    });
  },

  commitUnsavedDraft: (reason = "Saved parameter & feature edits") => {
    const st = get();
    if (!st.hasUnsavedDraft || st.parts.length === 0) return;
    const nextNum = (st.versions[st.versions.length - 1]?.version ?? 0) + 1;
    const snap = createSnapshotFromBuild(
      nextNum,
      "Parameter update",
      reason,
      st.assemblyId,
      st.params,
      st.suppressedFeatures,
      st.parts,
      st.instances,
      st.totalMassGrams,
      st.customSpec,
    );
    set({
      versions: [...st.versions, snap],
      activeVersion: nextNum,
      undoState: { ...st.undoState, hasUnsavedDraft: false },
      hasUnsavedDraft: false,
      toastMessage: `Saved as v${nextNum}`,
    });
    void get().saveCurrentProjectToDb();
  },

  discardUnsavedDraft: () => {
    const st = get();
    const snap = st.versions.find((v) => v.version === st.activeVersion);
    if (!snap) return;
    set({
      params: { ...snap.params },
      suppressedFeatures: { ...snap.suppressedFeatures },
      customSpec: snap.customSpec !== undefined ? snap.customSpec : st.customSpec,
      undoState: { ...st.undoState, hasUnsavedDraft: false },
      hasUnsavedDraft: false,
      toastMessage: `Reset unsaved changes to ${snap.label}`,
    });
  },

  setProjectsDrawerOpen: (projectsDrawerOpen) => set({ projectsDrawerOpen }),

  setCustomJointValue: (jointId, val) =>
    set((state) => ({
      customJointValues: { ...state.customJointValues, [jointId]: val },
    })),

  resetCustomJoints: () => set({ customJointValues: {} }),

  setPartFilament: (partId, filamentId) => {
    const preset = getFilamentById(filamentId);
    if (!preset) return;
    set((state) => ({
      partFilamentOverrides: { ...state.partFilamentOverrides, [partId]: filamentId },
      instances: state.instances.map((inst) =>
        inst.partId === partId
          ? {
              ...inst,
              colorHex: preset.colorHex,
              material: preset.material,
              materialLabel: `${preset.brand} ${preset.name}`,
            }
          : inst,
      ),
      toastMessage: `Applied ${preset.brand} ${preset.name}`,
    }));
  },

  refreshProjectLibrary: async () => {
    const list = await listSavedProjects();
    set({ savedProjects: list });
  },

  saveCurrentProjectToDb: async () => {
    const st = get();
    if (st.activeView !== "workbench") return;
    const id = st.activeProjectId ?? createProjectId();
    if (!st.activeProjectId) set({ activeProjectId: id });
    const now = Date.now();
    const existing = await getSavedProject(id);
    const record: SavedProjectRecord = {
      id,
      title: st.projectTitle || "Untitled Build",
      folder: st.activeProjectFolder || existing?.folder || "My Projects",
      assemblyId: String(st.assemblyId),
      customSpec: st.customSpec,
      params: { ...st.params },
      paramDefs: st.paramDefs,
      suppressedFeatures: { ...st.suppressedFeatures },
      versions: st.versions,
      versionCount: Math.max(1, st.versions.length),
      activeVersion: st.activeVersion,
      mode: st.mode,
      chatMessages: st.chatMessages.slice(-40).map((m) => ({
        id: m.id,
        role: m.role,
        content: m.content,
        timestamp: m.timestamp,
      })),
      pinNotes: st.pinNotes,
      partCount: st.instances.length,
      massGrams: st.totalMassGrams,
      createdAt: existing?.createdAt ?? now,
      updatedAt: now,
    };
    await putSavedProject(record);
    setLastActiveProjectId(id);
    const list = await listSavedProjects();
    set({ savedProjects: list });
  },

  openSavedProject: async (id) => {
    const record = await getSavedProject(id);
    if (!record) {
      get().showToast("Saved project could not be found.");
      return;
    }
    setLastActiveProjectId(record.id);
    const hydratedChat: ChatMessage[] = record.chatMessages.map((m) => ({
      id: m.id,
      role: m.role,
      content: m.content,
      timestamp: m.timestamp,
    }));
    if (record.assemblyId && record.assemblyId !== "custom") {
      await get().loadShowcaseAssembly(record.assemblyId as ShowcaseAssemblyId, { keepChat: true });
      set((state) => ({
        activeView: "workbench",
        activeProjectId: record.id,
        activeProjectFolder: record.folder || "My Projects",
        projectTitle: record.title,
        mode: record.mode ?? "editor",
        params: { ...state.params, ...record.params },
        suppressedFeatures: record.suppressedFeatures ?? {},
        versions: record.versions.length > 0 ? record.versions : state.versions,
        activeVersion: record.activeVersion || 1,
        chatMessages: hydratedChat.length > 0 ? hydratedChat : state.chatMessages,
        pinNotes: record.pinNotes ?? [],
        undoState: createEmptyUndoState(),
        hasUnsavedDraft: false,
        canUndo: false,
        canRedo: false,
      }));
    } else if (record.customSpec) {
      get().setCustomAssembly(record.customSpec);
      set({
        activeView: "workbench",
        activeProjectId: record.id,
        activeProjectFolder: record.folder || "My Projects",
        projectTitle: record.title,
        mode: record.mode === "stress_test" ? "editor" : (record.mode ?? "editor"),
        params: { ...record.params },
        paramDefs: record.paramDefs.length > 0 ? record.paramDefs : (record.customSpec.params ?? []),
        suppressedFeatures: record.suppressedFeatures ?? {},
        versions: record.versions ?? [],
        activeVersion: record.activeVersion || 1,
        chatMessages: hydratedChat,
        pinNotes: record.pinNotes ?? [],
        undoState: createEmptyUndoState(),
        hasUnsavedDraft: false,
        canUndo: false,
        canRedo: false,
      });
    }
    get().showToast(`Opened “${record.title}”`);
  },

  deleteSavedProjectById: async (id) => {
    await deleteSavedProject(id);
    const list = await listSavedProjects();
    set((state) => ({
      savedProjects: list,
      activeProjectId: state.activeProjectId === id ? null : state.activeProjectId,
      toastMessage: "Deleted project from local library.",
    }));
  },

  renameSavedProjectById: async (id, title, folder) => {
    const updated = await renameSavedProject(id, title, folder);
    if (!updated) return;
    const list = await listSavedProjects();
    set((state) => ({
      savedProjects: list,
      projectTitle: state.activeProjectId === id ? updated.title : state.projectTitle,
      activeProjectFolder: state.activeProjectId === id ? updated.folder : state.activeProjectFolder,
      toastMessage: `Renamed to “${updated.title}”`,
    }));
  },

  exportActiveProjectJson: async () => {
    await get().saveCurrentProjectToDb();
    const id = get().activeProjectId;
    if (!id) return;
    const record = await getSavedProject(id);
    if (!record) return;
    const json = serializeProjectBundle(record);
    const slug = record.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "project";
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${slug}.o3d.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    get().showToast(`Exported ${slug}.o3d.json`);
  },

  importProjectJson: async (rawJson) => {
    try {
      const record = parseProjectBundle(rawJson);
      await putSavedProject(record);
      await get().refreshProjectLibrary();
      await get().openSavedProject(record.id);
    } catch (err) {
      get().showToast(`Import failed: ${err instanceof Error ? err.message : "invalid project file"}`);
    }
  },

  toggleBodyHidden: (bodyId) =>
    set((state) => ({
      hiddenBodies: {
        ...state.hiddenBodies,
        [bodyId]: !state.hiddenBodies[bodyId],
      },
      isolatedBodyId: null,
    })),

  showAllBodies: () => set({ hiddenBodies: {}, isolatedBodyId: null }),

  isolateBody: (bodyId) =>
    set((state) => {
      if (!bodyId || state.isolatedBodyId === bodyId) {
        return { isolatedBodyId: null, hiddenBodies: {} };
      }
      const hidden: Record<string, boolean> = {};
      for (const inst of state.instances) {
        if (inst.bodyId !== bodyId) hidden[inst.bodyId] = true;
      }
      return { isolatedBodyId: bodyId, hiddenBodies: hidden };
    }),

  setSelectedBody: (bodyId) => set({ selectedBodyId: bodyId }),
  setHoveredBody: (bodyId) => set({ hoveredBodyId: bodyId }),

  setRenderStyle: (renderStyle) => set({ renderStyle }),
  setFdmLayersEnabled: (fdmLayersEnabled) => set({ fdmLayersEnabled }),
  setShowEdges: (showEdges) => set({ showEdges }),
  setShowFloorGrid: (showFloorGrid) => set({ showFloorGrid }),
  setXrayEnabled: (xrayEnabled) => set({ xrayEnabled }),
  setExplodeAmount: (explodeAmount) => set({ explodeAmount: Math.max(0, Math.min(1, explodeAmount)) }),
  setSectionEnabled: (sectionEnabled) => set({ sectionEnabled }),
  setSectionAxis: (sectionAxis) => set({ sectionAxis }),
  setSectionOffsetMm: (sectionOffsetMm) => set({ sectionOffsetMm }),
  setSectionFlip: (sectionFlip) => set({ sectionFlip }),

  setActiveTool: (tool) =>
    set(() => {
      if (typeof document !== "undefined") {
        if (tool === "edit_by_hand") {
          document.documentElement.setAttribute("data-by-hand", "");
        } else {
          document.documentElement.removeAttribute("data-by-hand");
        }
      }
      return {
        activeTool: tool,
              agentCursor: tool === "edit_by_hand" ? { active: false, following: false, label: "", positionMm: [0, 0, 0] } : get().agentCursor,
      };
    }),

  setSketchTool: (sketchTool) => set({ sketchTool }),
  addMeasurePoint: (pt) =>
    set((state) => {
      const next = state.measurePoints.length >= 2 ? [pt] : [...state.measurePoints, pt];
      return { measurePoints: next };
    }),
  clearMeasurePoints: () => set({ measurePoints: [] }),
  addPinNote: (pin) => {
    const id = `pin-note-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
    set((state) => ({
      pinNotes: [
        ...state.pinNotes,
        {
          ...pin,
          id,
          index: state.pinNotes.length + 1,
          status: "open",
          createdAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ],
      activePinId: id,
    }));
    return id;
  },
  updatePinNote: (id, patch) =>
    set((state) => ({
      pinNotes: state.pinNotes.map((p) => (p.id === id ? { ...p, ...patch } : p)),
    })),
  removePinNote: (id) =>
    set((state) => {
      // Renumber so the viewport labels stay 1..N with no gaps after a delete.
      const kept = state.pinNotes
        .filter((p) => p.id !== id)
        .map((p, i) => ({ ...p, index: i + 1 }));
      return { pinNotes: kept, activePinId: state.activePinId === id ? null : state.activePinId };
    }),
  setActivePin: (activePinId) => set({ activePinId }),
  resolveOpenPins: (reply, pinIds) =>
    set((state) => {
      const targetSet = pinIds && pinIds.length > 0 ? new Set(pinIds) : null;
      return {
        pinNotes: state.pinNotes.map((p) => {
          if (p.status !== "open") return p;
          if (targetSet && !targetSet.has(p.id)) return p;
          return { ...p, status: "resolved" as const, reply };
        }),
      };
    }),
  clearPinNotes: () => set({ pinNotes: [], activePinId: null }),
  addComposerAnchorChip: (bodyId, positionMm) =>
    set((state) => ({
      composerAnchorChips: [
        ...state.composerAnchorChips,
        {
          id: `chip-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
          bodyId,
          positionMm,
          label: `${bodyId} · (${positionMm[0].toFixed(0)}, ${positionMm[1].toFixed(0)}, ${positionMm[2].toFixed(0)}) mm`,
        },
      ],
    })),
  removeComposerAnchorChip: (id) =>
    set((state) => ({ composerAnchorChips: state.composerAnchorChips.filter((c) => c.id !== id) })),
  clearComposerAnchorChips: () => set({ composerAnchorChips: [] }),
  setComposerPrefill: (composerPrefill) => set({ composerPrefill }),

  requestCameraView: (view) =>
    set((state) => ({
      cameraPresetRequest: { view, seq: (state.cameraPresetRequest?.seq ?? 0) + 1 },
    })),
  setKeepViewCube: (keepViewCube) => set({ keepViewCube }),

  setPartsDrawerOpen: (partsDrawerOpen) =>
    set((state) => ({
      partsDrawerOpen,
      versionsDrawerOpen: partsDrawerOpen ? false : state.versionsDrawerOpen,
    })),
  setVersionsDrawerOpen: (versionsDrawerOpen) =>
    set((state) => ({
      versionsDrawerOpen,
      partsDrawerOpen: versionsDrawerOpen ? false : state.partsDrawerOpen,
    })),
  openSettingsModal: (tab = "general") => set({ settingsModalOpen: true, settingsTab: tab }),
  closeSettingsModal: () => set({ settingsModalOpen: false }),
  openApiKeyModal: (gateReason = null) =>
    set({ apiKeyModalOpen: true, apiKeyGateReason: gateReason, settingsModalOpen: false }),
  closeApiKeyModal: () =>
    // Dismissing the gate drops the held action rather than leaving it to fire later from
    // somewhere the user has since navigated away from.
    set({ apiKeyModalOpen: false, apiKeyGateReason: null, pendingPromptAction: null }),
  requireVerifiedKey: (action, reason) =>
    set({
      pendingPromptAction: action,
      apiKeyModalOpen: true,
      apiKeyGateReason:
        reason ??
        "Add and test your AI API key to generate or edit 3D models. Keys stay in your browser only.",
      settingsModalOpen: false,
    }),
  takePendingPromptAction: () => {
    const action = get().pendingPromptAction;
    if (action) set({ pendingPromptAction: null });
    return action;
  },
  setImportModalOpen: (importModalOpen) =>
    set(importModalOpen ? { importModalOpen } : { importModalOpen, droppedImportFile: null }),
  setDroppedImportFile: (droppedImportFile) => set({ droppedImportFile }),
  setHowToPrintModalOpen: (howToPrintModalOpen) => set({ howToPrintModalOpen }),
  showToast: (msg) => {
    set({ toastMessage: msg });
    setTimeout(() => {
      if (get().toastMessage === msg) set({ toastMessage: null });
    }, 2800);
  },

  setNavPreset: (navPreset) => {
    set({ navPreset });
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify({ navPreset, unitSystem: get().unitSystem }));
    } catch {
      // ignore
    }
  },
  setInputDevice: (inputDevice) => set({ inputDevice }),
  setUnitSystem: (unitSystem) => {
    set({ unitSystem });
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify({ navPreset: get().navPreset, unitSystem }));
    } catch {
      // ignore
    }
  },
  setPrinterById: (printerId) => {
    // The 28-machine catalog is fetched on demand so the landing page never carries it.
    void import("@/lib/printers/catalog").then(({ getPrinter, printerLabel }) => {
      const spec = getPrinter(printerId);
      set({
        printerId: spec.id,
        selectedPrinter: printerLabel(spec),
        printerBedMm: [spec.bed[0], spec.bed[1]],
        printerBedHeightMm: spec.bed[2],
        printerExcludeZones: spec.exclude ?? [],
      });
      try {
        localStorage.setItem(PRINTER_STORAGE_KEY, spec.id);
      } catch {
        // ignore
      }
    });
  },
  setPrintColorMode: (printColorMode) => set({ printColorMode }),
  setLetterShortcutsEnabled: (letterShortcutsEnabled) => set({ letterShortcutsEnabled }),

  updateByok: (patch) =>
    set((state) => {
      const next: ByokConfig = { ...state.byok, ...patch };
      // Re-verification is mandatory whenever the endpoint's identity moved on, even if
      // the caller passed `verified: true` along with the change.
      if (next.verified && next.verifiedFingerprint !== byokFingerprint(next)) {
        next.verified = false;
        next.verifiedAt = undefined;
        next.verifiedFingerprint = undefined;
      }
      try {
        localStorage.setItem(BYOK_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Private browsing / quota — the key simply does not survive this tab.
      }
      return { byok: next };
    }),

  markByokVerified: () =>
    set((state) => {
      const next: ByokConfig = {
        ...state.byok,
        verified: true,
        verifiedAt: Date.now(),
        verifiedFingerprint: byokFingerprint(state.byok),
      };
      try {
        localStorage.setItem(BYOK_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore
      }
      return { byok: next };
    }),

  hydrateByokFromStorage: () => {
    try {
      const raw = localStorage.getItem(BYOK_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<ByokConfig>;
        set((state) => {
          const merged: ByokConfig = { ...state.byok, ...parsed, roleOverrides: parsed.roleOverrides ?? {} };
          // A stored `verified` flag only counts if it still describes this exact endpoint.
          if (!isByokVerified(merged)) {
            merged.verified = false;
            merged.verifiedAt = undefined;
            merged.verifiedFingerprint = undefined;
          }
          return { byok: merged };
        });
      }
      const savedPrinter = localStorage.getItem(PRINTER_STORAGE_KEY);
      if (savedPrinter) get().setPrinterById(savedPrinter);
      const rawSettings = localStorage.getItem(SETTINGS_STORAGE_KEY);
      if (rawSettings) {
        const parsed = JSON.parse(rawSettings) as { navPreset?: CadNavPreset; unitSystem?: "metric" | "imperial" };
        set((state) => ({
          navPreset: parsed.navPreset ?? state.navPreset,
          unitSystem: parsed.unitSystem ?? state.unitSystem,
        }));
      }
    } catch {
      // ignore
    }
  },

  saveSessionToStorage: () => {
    try {
      const st = get();
      if (st.activeView !== "workbench") {
        sessionStorage.removeItem(SESSION_STORAGE_KEY);
        return;
      }
      // Persist durable copy (including full version history & pins) into IndexedDB
      void get().saveCurrentProjectToDb();

      // Also keep compact sessionStorage mirror for instant same-tab refresh recovery
      const compactChat = st.chatMessages.slice(-40).map((m) => ({
        ...m,
        attachments: undefined,
        visionCritique: m.visionCritique
          ? {
              iteration: m.visionCritique.iteration,
              verdict: m.visionCritique.verdict,
              scores: m.visionCritique.scores,
              defectCount: m.visionCritique.defectCount,
            }
          : undefined,
      }));
      const snapshot = {
        activeView: st.activeView,
        activeProjectId: st.activeProjectId,
        assemblyId: st.assemblyId,
        customSpec: st.customSpec,
        projectTitle: st.projectTitle,
        mode: st.mode,
        params: st.params,
        paramDefs: st.paramDefs,
        suppressedFeatures: st.suppressedFeatures,
        versions: st.versions.slice(-20),
        activeVersion: st.activeVersion,
        chatMessages: compactChat,
      };
      sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(snapshot));
    } catch {
      // ignore quota / private mode
    }
  },

  hydrateSessionFromStorage: async () => {
    try {
      await get().refreshProjectLibrary();
      const raw = sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (!raw) {
        // Session tab was reopened: keep Home view, projects remain available in My Projects
        const lastId = getLastActiveProjectId();
        if (lastId) set({ activeProjectId: lastId });
        return;
      }
      const saved = JSON.parse(raw) as {
        activeView?: "home" | "workbench";
        activeProjectId?: string | null;
        assemblyId?: ShowcaseAssemblyId | "custom";
        customSpec?: CustomAssemblySpec | null;
        projectTitle?: string;
        mode?: WorkspaceMode;
        params?: Record<string, number>;
        paramDefs?: ParamDef[];
        suppressedFeatures?: Record<string, boolean>;
        versions?: ProjectVersionSnapshot[];
        activeVersion?: number;
        chatMessages?: ChatMessage[];
      };
      if (saved.activeView !== "workbench") return;

      if (saved.activeProjectId) {
        const dbRec = await getSavedProject(saved.activeProjectId);
        if (dbRec) {
          await get().openSavedProject(dbRec.id);
          return;
        }
      }

      if (saved.assemblyId && saved.assemblyId !== "custom") {
        await get().loadShowcaseAssembly(saved.assemblyId);
        set((state) => ({
          activeView: "workbench",
          activeProjectId: saved.activeProjectId ?? createProjectId(),
          mode: saved.mode ?? "editor",
          params: saved.params ? { ...state.params, ...saved.params } : state.params,
          suppressedFeatures: saved.suppressedFeatures ?? {},
          versions: saved.versions && saved.versions.length > 0 ? saved.versions : state.versions,
          activeVersion: saved.activeVersion ?? state.activeVersion,
          chatMessages:
            saved.chatMessages && saved.chatMessages.length > 0
              ? saved.chatMessages
              : state.chatMessages,
        }));
      } else if (saved.customSpec) {
        get().setCustomAssembly(saved.customSpec);
        set((state) => ({
          activeView: "workbench",
          activeProjectId: saved.activeProjectId ?? createProjectId(),
          mode: saved.mode === "stress_test" ? "editor" : (saved.mode ?? "editor"),
          projectTitle: saved.projectTitle || saved.customSpec?.title || state.projectTitle,
          params: saved.params ? { ...state.params, ...saved.params } : state.params,
          suppressedFeatures: saved.suppressedFeatures ?? {},
          versions: saved.versions && saved.versions.length > 0 ? saved.versions : state.versions,
          activeVersion: saved.activeVersion ?? state.activeVersion,
          chatMessages: saved.chatMessages ?? [],
        }));
      }
    } catch {
      // ignore malformed storage
    }
  },

  setComparingVersion: (comparingVersion) => set({ comparingVersion }),
  restoreVersion: (v) =>
    set((state) => {
      const snap = state.versions.find((s) => s.version === v);
      if (!snap) return state;
      const nextUndo = pushUndoSnapshot(
        state.undoState,
        {
          kind: "version",
          label: `Switch to ${snap.label}`,
          timestamp: Date.now(),
          activeVersion: state.activeVersion,
          params: state.params,
          suppressedFeatures: state.suppressedFeatures,
          customSpec: state.customSpec,
        },
        false,
      );
      return {
        params: { ...snap.params },
        suppressedFeatures: { ...snap.suppressedFeatures },
        customSpec: snap.customSpec !== undefined ? snap.customSpec : state.customSpec,
        activeVersion: v,
        comparingVersion: null,
        undoState: { ...nextUndo, hasUnsavedDraft: false },
        hasUnsavedDraft: false,
        canUndo: nextUndo.past.length > 0,
        canRedo: nextUndo.future.length > 0,
      };
    }),

  setTryItScene: (tryItSceneId) => {
    const st = get();
    if (st.assemblyId === "custom") {
      set({
        tryItSceneId,
        tryItPlaying: true,
        tryItReadoutText: "6-DOF desk physics ready — drag, lift, or toss to test",
      });
      return;
    }
    // Only reachable from inside the workbench, where the definitions are already resolved.
    const all = peekShowcaseAssemblies();
    const def = all?.[st.assemblyId];
    const scene = def?.tryItScenes.find((s) => s.id === tryItSceneId) ?? def?.tryItScenes[0];
    if (!scene) {
      set({ tryItSceneId, tryItPlaying: true });
      return;
    }
    set({
      tryItSceneId: scene.id,
      tryItPlaying: true,
      tryItSliderValue: scene.sliderDefault ?? st.tryItSliderValue,
      tryItReadoutText: scene.expectedPassText,
    });
  },
  setTryItPlaying: (tryItPlaying) => set({ tryItPlaying }),
  setTryItMuted: (tryItMuted) => set({ tryItMuted }),
  setTryItInteractMode: (tryItInteractMode) => set({ tryItInteractMode }),
  setTryItSliderValue: (tryItSliderValue) => set({ tryItSliderValue }),
  setTryItWinterLighting: (tryItWinterLighting) => set({ tryItWinterLighting }),
  setTryItReadoutText: (tryItReadoutText) => set({ tryItReadoutText }),

  setBuildDrawerTab: (buildDrawerTab) => set({ buildDrawerTab }),
  setBuildViewBed: (buildViewBed) => set({ buildViewBed }),
  setBuildStepIndex: (buildStepIndex) => set({ buildStepIndex, buildProgress: 0 }),
  setBuildPlaying: (buildPlaying) => set({ buildPlaying }),
  setBuildProgress: (buildProgress) => set({ buildProgress: Math.max(0, Math.min(1, buildProgress)) }),
  setBuildMuted: (buildMuted) => set({ buildMuted }),
  setPrintAnalysis: (printPlacements, printPlateCount, printWarnings) =>
    set({ printPlacements, printPlateCount, printWarnings }),
  setOverlapHits: (overlapHits) => set({ overlapHits }),
  setShowInterferenceOverlay: (showInterferenceOverlay) => set({ showInterferenceOverlay }),

  setLimitGuard: (patch) => set((state) => ({ limitGuard: { ...state.limitGuard, ...patch } })),

  /**
   * Narrows every slider that failed a bound to the widest value the kernel proved builds.
   *
   * Clamping the live value as well matters: a parameter can already sit outside its new
   * safe window (the user dragged there before the sweep finished), and leaving it there
   * would keep the broken geometry on screen while the slider claimed to be in range.
   */
  clampSafeBounds: () => {
    const st = get();
    const risky = st.limitGuard.results.filter((r) => !r.minOk || !r.maxOk);
    if (risky.length === 0) return;

    const byKey = new Map(risky.map((r) => [r.key, r]));
    const paramDefs = st.paramDefs.map((def) => {
      const r = byKey.get(def.key);
      if (!r) return def;
      return {
        ...def,
        min: r.minOk ? def.min : Math.min(r.safeMin, def.max),
        max: r.maxOk ? def.max : Math.max(r.safeMax, def.min),
      };
    });

    const params = { ...st.params };
    for (const def of paramDefs) {
      const v = params[def.key];
      if (typeof v === "number") params[def.key] = Math.min(def.max, Math.max(def.min, v));
    }

    set({
      paramDefs,
      params,
      limitGuard: {
        ...st.limitGuard,
        passedCount: st.limitGuard.testedCount,
        results: st.limitGuard.results.map((r) => ({ ...r, minOk: true, maxOk: true })),
      },
    });
    get().showToast(`Clamped ${risky.length} slider${risky.length === 1 ? "" : "s"} to verified safe bounds`);
  },

  setShowReferenceParts: (showReferenceParts) => set({ showReferenceParts }),

  setFeatureSteps: (featureSteps) =>
    set((state) => ({
      featureSteps,
      // A fresh build reveals the finished model; only an explicit scrub hides steps again.
      timelineStep: state.timelinePlaying ? Math.min(state.timelineStep, featureSteps.length) : featureSteps.length,
    })),
  setTimelineOpen: (timelineOpen) => set({ timelineOpen }),
  setTimelinePlaying: (timelinePlaying) =>
    set((state) => ({
      timelinePlaying,
      // Replaying from a complete model restarts at the first operation.
      timelineStep:
        timelinePlaying && state.timelineStep >= state.featureSteps.length ? 0 : state.timelineStep,
    })),
  setTimelineStep: (step) =>
    set((state) => ({
      timelineStep: Math.max(0, Math.min(state.featureSteps.length, Math.round(step))),
    })),

  setStressExaggeration: (stressExaggeration) => set({ stressExaggeration }),
  setStressAnimate: (stressAnimate) => set({ stressAnimate }),
  setStressLoadScale: (stressLoadScale) => set({ stressLoadScale }),

  setAgentCursor: (cursor) =>
    set((state) => ({ agentCursor: { ...state.agentCursor, ...cursor } })),
  stopFollowingAgent: () =>
    set((state) => ({ agentCursor: { ...state.agentCursor, following: false } })),

  addChatMessage: (msg) =>
    set((state) => ({
      chatMessages: [
        ...state.chatMessages,
        {
          ...msg,
          id: `msg-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ],
    })),

  answerQuestionCard: (msgId, questionId, optionId, customAnswer) =>
    set((state) => ({
      chatMessages: state.chatMessages.map((m) => {
        if (m.id !== msgId || !m.questions) return m;
        return {
          ...m,
          questions: m.questions.map((q) =>
            q.id === questionId ? { ...q, selectedOptionId: optionId, customAnswer } : q,
          ),
        };
      }),
    })),

  submitQuestionCard: (msgId) => {
    const st = get();
    const msg = st.chatMessages.find((m) => m.id === msgId);
    if (!msg?.questions) return;
    const patch: Record<string, number> = {};
    for (const q of msg.questions) {
      const opt = q.options.find((o) => o.id === q.selectedOptionId);
      if (opt?.paramPatch) Object.assign(patch, opt.paramPatch);
    }
    set((state) => ({
      chatMessages: state.chatMessages.map((m) =>
        m.id === msgId ? { ...m, questionsSubmitted: true } : m,
      ),
    }));
    if (Object.keys(patch).length > 0) {
      get().patchParams(patch, "Applied engineering questionnaire preferences");
      get().showToast("Updated parameters from your preferences");
    }
  },

  setChatBusy: (chatBusy, chatStatusText = null) => set({ chatBusy, chatStatusText }),
}));
