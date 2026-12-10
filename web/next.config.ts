import type { NextConfig } from "next";

// STATIC_EXPORT=1 builds the GitHub Pages site (kayam2x.github.io/labellens). Local dev is unchanged.
const staticExport = process.env.STATIC_EXPORT === "1";
const config: NextConfig = {
  reactStrictMode: true,
  ...(staticExport && {
    output: "export",
    basePath: "/labellens",
    trailingSlash: true,
    images: { unoptimized: true },
  }),
};
export default config;
