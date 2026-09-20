import type { NextConfig } from "next";
const nextConfig: NextConfig = {
  reactStrictMode: true,
  distDir: process.env.NEXT_DEMO_DIST_DIR ?? ".next",
  async rewrites() {
    const target = process.env.NEXT_DEMO_API_PROXY;
    return target ? [{ source: "/api/:path*", destination: `${target}/api/:path*` }] : [];
  },
};
export default nextConfig;
