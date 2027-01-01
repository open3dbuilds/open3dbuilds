// Incremental JSON Patch Engine for CustomAssemblySpec.
// Allows the CAD Author to send surgical primitive add/update/remove operations instead
// of regenerating all 64 primitives from scratch on small follow-up or Pin-to-Edit changes.

import { evalParamExpr } from "@/lib/kernel/custom-grouping";
import type { CustomAssemblySpec, CustomPrimitiveSpec } from "@/workers/protocol";

export interface AssemblyPatch {
  title?: string;
  description?: string;
  /** Primitives to append to the assembly. */
  add?: CustomPrimitiveSpec[];
  /** Partial property updates matched by primitive `id`. */
  update?: Array<{ id: string } & Partial<Omit<CustomPrimitiveSpec, "id">>>;
  /** Primitive `id`s to delete from the assembly. */
  remove?: string[];
}

function reconcileAxisExpr(
  oldVec: [number, number, number] | undefined,
  newVec: [number, number, number] | undefined,
  oldExpr: [string, string, string] | undefined,
  newExpr: [string, string, string] | undefined,
  vars: Record<string, number>,
): [string, string, string] | undefined {
  if (newExpr !== undefined) return newExpr;
  if (!oldExpr || !newVec) return oldExpr;
  let changed = false;
  const next: [string, string, string] = [oldExpr[0], oldExpr[1], oldExpr[2]];
  for (let i = 0; i < 3; i++) {
    const newVal = newVec[i];
    const oldVal = oldVec ? oldVec[i] : NaN;
    if (!Number.isFinite(newVal)) continue;
    const patchChangedAxis = !Number.isFinite(oldVal) || Math.abs(newVal - oldVal) > 1e-6;
    if (!patchChangedAxis) continue;
    const exprVal = evalParamExpr(oldExpr[i], vars, NaN);
    if (!Number.isFinite(exprVal) || Math.abs(newVal - exprVal) > 1e-6) {
      next[i] = String(newVal);
      changed = true;
    }
  }
  if (!changed) return oldExpr;
  const allLiteral = next.every((e, i) => {
    const trimmed = e.trim();
    return /^[+-]?\d+(?:\.\d+)?$/.test(trimmed) && Math.abs(Number(trimmed) - newVec[i]) <= 1e-6;
  });
  return allLiteral ? undefined : next;
}

/**
 * Applies a surgical patch onto an existing `CustomAssemblySpec` without mutating the input.
 * Returns `{ spec, appliedCount, warnings }`.
 */
export function applyAssemblyPatch(
  current: CustomAssemblySpec,
  patch: AssemblyPatch,
  liveParams?: Record<string, number>,
): { spec: CustomAssemblySpec; appliedCount: number; warnings: string[] } {
  const warnings: string[] = [];
  let appliedCount = 0;

  const vars: Record<string, number> = {};
  for (const def of current.params ?? []) {
    vars[def.key] = def.value;
  }
  if (liveParams) {
    for (const [k, v] of Object.entries(liveParams)) {
      if (typeof v === "number" && Number.isFinite(v)) vars[k] = v;
    }
  }

  const removeSet = new Set(patch.remove ?? []);
  const updateMap = new Map<string, Partial<Omit<CustomPrimitiveSpec, "id">>>();
  for (const upd of patch.update ?? []) {
    const { id, ...rest } = upd;
    updateMap.set(id, rest);
  }

  const nextPrimitives: CustomPrimitiveSpec[] = [];
  const seenIds = new Set<string>();

  for (const prim of current.primitives) {
    if (removeSet.has(prim.id)) {
      appliedCount++;
      continue;
    }
    const upd = updateMap.get(prim.id);
    if (upd) {
      const merged: CustomPrimitiveSpec = { ...prim, ...upd, id: prim.id };
      const nextSizeExpr = reconcileAxisExpr(prim.size, upd.size, prim.sizeExpr, upd.sizeExpr, vars);
      if (nextSizeExpr === undefined) delete merged.sizeExpr;
      else merged.sizeExpr = nextSizeExpr;
      const nextPositionExpr = reconcileAxisExpr(
        prim.position,
        upd.position,
        prim.positionExpr,
        upd.positionExpr,
        vars,
      );
      if (nextPositionExpr === undefined) delete merged.positionExpr;
      else merged.positionExpr = nextPositionExpr;
      nextPrimitives.push(merged);
      seenIds.add(prim.id);
      appliedCount++;
    } else {
      nextPrimitives.push({ ...prim });
      seenIds.add(prim.id);
    }
  }

  for (const id of updateMap.keys()) {
    if (!seenIds.has(id) && !removeSet.has(id)) {
      warnings.push(`Patch update target "${id}" was not found in current primitives.`);
    }
  }

  for (const added of patch.add ?? []) {
    if (seenIds.has(added.id)) {
      // Replace existing primitive with same id cleanly
      const idx = nextPrimitives.findIndex((p) => p.id === added.id);
      if (idx >= 0) nextPrimitives[idx] = { ...added };
    } else {
      nextPrimitives.push({ ...added });
      seenIds.add(added.id);
    }
    appliedCount++;
  }

  if (nextPrimitives.length === 0) {
    warnings.push("Patch would have removed all primitives — kept original assembly.");
    return { spec: current, appliedCount: 0, warnings };
  }

  return {
    spec: {
      ...current,
      title: patch.title?.trim() || current.title,
      description: patch.description?.trim() || current.description,
      primitives: nextPrimitives.slice(0, 64),
    },
    appliedCount,
    warnings,
  };
}
