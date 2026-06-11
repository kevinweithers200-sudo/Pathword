import type { NextConfig } from "next";

// NO rewrites, NO proxy: the browser calls the backend directly at
// NEXT_PUBLIC_API_BASE_URL (http://localhost:8000/api/v1) per plan §8.6.
// `standalone` output produces .next/standalone/server.js for the slim
// runtime stage of frontend/Dockerfile (§3.5.3).
const nextConfig: NextConfig = {
  output: "standalone",
};

export default nextConfig;
