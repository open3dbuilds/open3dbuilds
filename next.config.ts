import path from "node:path";
import type { NextConfig } from "next";

// Node.js built-ins referenced inside Emscripten WASM loaders (replicad,
// replicad-opencascadejs, manifold-3d, mujoco-js) behind `ENVIRONMENT_IS_NODE`
// runtime guards. Browser & Web Worker bundles must stub them out under both
// Turbopack (`pnpm dev`) and webpack (`pnpm build`).
const NODE_BUILTIN_FALLBACKS = [
  "fs",
  "path",
  "crypto",
  "module",
  "url",
  "worker_threads",
  "perf_hooks",
] as const;

const TURBOPACK_EMPTY_STUB = "./src/lib/turbopack-empty.ts";

const turbopackResolveAlias: Record<string, { browser: string }> = Object.fromEntries(
  NODE_BUILTIN_FALLBACKS.flatMap((mod) => [
    [mod, { browser: TURBOPACK_EMPTY_STUB }],
    [`node:${mod}`, { browser: TURBOPACK_EMPTY_STUB }],
  ]),
);

const nextConfig: NextConfig = {
  reactStrictMode: true,
  turbopack: {
    resolveAlias: turbopackResolveAlias,
  },
  // Images are served through the optimizer so the four example thumbnails are delivered as
  // AVIF/WebP at the size each breakpoint actually requests.
  images: {
    formats: ["image/avif", "image/webp"],
  },
  async rewrites() {
    const umamiUpstream = process.env.UMAMI_UPSTREAM_URL?.trim().replace(/\/+$/, "");
    if (!umamiUpstream) return [];
    return [
      { source: "/metrics/script.js", destination: `${umamiUpstream}/script.js` },
      { source: "/metrics/api/send", destination: `${umamiUpstream}/api/send` },
    ];
  },
  async headers() {
    return [
      {
        source: "/(.*)",
        headers: [
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "Cross-Origin-Embedder-Policy", value: "credentialless" },
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
        ],
      },
      {
        source: "/examples/:path*",
        headers: [{ key: "Cache-Control", value: "public, max-age=31536000, immutable" }],
      },
      {
        source: "/media/:path*",
        headers: [{ key: "Cache-Control", value: "public, max-age=31536000, immutable" }],
      },
      {
        source: "/wasm/:path*",
        headers: [
          { key: "Cache-Control", value: "public, max-age=31536000, immutable" },
          { key: "Cross-Origin-Resource-Policy", value: "cross-origin" },
        ],
      },
    ];
  },
  webpack(config, { isServer, webpack }) {
    config.experiments = {
      ...config.experiments,
      asyncWebAssembly: true,
      layers: true,
    };
    if (!isServer) {
      // React 19 deferred unmount fix for @react-three/drei <Html> without pnpm lockfile patches
      config.module.rules.push({
        test: /@react-three[\\/]drei[\\/]web[\\/]Html\.js$/,
        use: [{ loader: path.join(process.cwd(), "scripts/drei-html-loader.cjs") }],
      });
      // Strip node: scheme imports from Emscripten WASM loaders (manifold-3d, mujoco-js)
      config.plugins.push(
        new webpack.NormalModuleReplacementPlugin(/^node:/, (resource: { request: string }) => {
          resource.request = resource.request.replace(/^node:/, "");
        }),
      );
      config.resolve.fallback = {
        ...config.resolve.fallback,
        ...Object.fromEntries(NODE_BUILTIN_FALLBACKS.map((mod) => [mod, false])),
      };
    }
    return config;
  },
};

export default nextConfig;
