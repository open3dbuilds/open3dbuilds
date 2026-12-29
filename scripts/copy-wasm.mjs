import fs from "node:fs";
import path from "node:path";

const root = process.cwd();
const outDir = path.join(root, "public", "wasm");
fs.mkdirSync(outDir, { recursive: true });

const copies = [
  ["node_modules/replicad-opencascadejs/src/replicad_single.wasm", "replicad_single.wasm"],
  ["node_modules/manifold-3d/manifold.wasm", "manifold.wasm"],
  ["node_modules/mujoco-js/dist/mujoco_wasm.js", "mujoco_wasm.js"],
];

for (const [srcRel, destName] of copies) {
  const src = path.join(root, srcRel);
  const dest = path.join(outDir, destName);
  if (fs.existsSync(src)) {
    const srcStat = fs.statSync(src);
    const destStat = fs.existsSync(dest) ? fs.statSync(dest) : null;
    if (!destStat || destStat.size !== srcStat.size || destStat.mtimeMs < srcStat.mtimeMs) {
      fs.copyFileSync(src, dest);
      console.log(`[copy-wasm] Copied ${destName} (${(srcStat.size / 1024 / 1024).toFixed(2)} MB)`);
    }
  } else {
    console.warn(`[copy-wasm] Missing ${srcRel}`);
  }
}

// Apply the same React 19 deferred-unmount guard to @react-three/drei/web/Html.js via
// copy-on-write (unlink before write so pnpm's global hardlink store is never mutated)
// so local `next dev --turbopack` runs identically to webpack production builds.
const dreiHtmlPath = path.join(root, "node_modules", "@react-three", "drei", "web", "Html.js");
if (fs.existsSync(dreiHtmlPath)) {
  try {
    const src = fs.readFileSync(dreiHtmlPath, "utf8");
    const oldCreate = "const currentRoot = root.current = ReactDOM.createRoot(el);";
    const oldCleanup = "if (target) target.removeChild(el);\n        currentRoot.unmount();";
    if (!src.includes("__dreiPendingUnmount") && src.includes(oldCreate) && src.includes(oldCleanup)) {
      const patched = src
        .replace(
          oldCreate,
          "if (el.__dreiPendingUnmount) { clearTimeout(el.__dreiPendingUnmount); el.__dreiPendingUnmount = undefined; }\n      const currentRoot = root.current = el.__dreiRoot || (el.__dreiRoot = ReactDOM.createRoot(el));",
        )
        .replace(
          oldCleanup,
          "if (target && el.parentNode === target) target.removeChild(el);\n        el.__dreiPendingUnmount = setTimeout(() => { el.__dreiPendingUnmount = undefined; if (el.__dreiRoot === currentRoot) el.__dreiRoot = undefined; currentRoot.unmount(); }, 0);",
        );
      const realHtml = fs.realpathSync(dreiHtmlPath);
      fs.unlinkSync(realHtml);
      fs.writeFileSync(realHtml, patched, "utf8");
      console.log("[copy-wasm] Applied React 19 deferred-unmount guard to @react-three/drei/web/Html.js");
    }
  } catch (err) {
    console.warn("[copy-wasm] Skipped drei Html.js guard (webpack loader still active):", err.message);
  }
}
