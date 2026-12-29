// Empty browser-side stub for Node.js built-ins referenced inside Emscripten WASM loaders
// (replicad, replicad-opencascadejs, manifold-3d, mujoco-js) behind `ENVIRONMENT_IS_NODE`
// guards. Used by Next.js Turbopack `resolveAlias` to mirror webpack's `resolve.fallback`.
const emptyModule = {};

export default emptyModule;
