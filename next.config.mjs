import createNextIntlPlugin from "next-intl/plugin"

// Bundle analyzer is a devDep only used when ANALYZE=true. The frontend
// dev container ships without it — import lazily so `next dev` doesn't
// crash with ERR_MODULE_NOT_FOUND on cold start.
let withBundleAnalyzer = (config) => config
if (process.env.ANALYZE === "true") {
  try {
    const mod = await import("@next/bundle-analyzer")
    withBundleAnalyzer = mod.default({ enabled: true })
  } catch {
    console.warn("[next.config] @next/bundle-analyzer not installed; ANALYZE ignored")
  }
}

// next-intl reads its server config from the path below. Adding the plugin
// is what makes useTranslations() / getTranslations() work in app/ routes.
const withNextIntl = createNextIntlPlugin("./i18n/request.ts")

/** @type {import('next').NextConfig} */
const isProd = process.env.NODE_ENV === "production"

// CSP — strict in prod, relaxed in dev so the Next.js dev overlay + HMR work.
// Update the connect-src to add real downstream APIs in your deployment.
const cspHeader = [
  `default-src 'self'`,
  // 'unsafe-eval' is required by Next's dev runtime; drop it in prod builds.
  `script-src 'self' 'unsafe-inline'${isProd ? "" : " 'unsafe-eval'"}`,
  `style-src 'self' 'unsafe-inline'`,
  `img-src 'self' blob: data: https:`,
  `font-src 'self' data:`,
  `connect-src 'self' https://fonts.googleapis.com https://fonts.gstatic.com`,
  `frame-ancestors 'none'`,
  `base-uri 'self'`,
  `form-action 'self'`,
].join("; ")

const securityHeaders = [
  { key: "X-DNS-Prefetch-Control", value: "on" },
  { key: "X-Frame-Options", value: "DENY" },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  {
    key: "Permissions-Policy",
    value: "camera=(), microphone=(), geolocation=(), interest-cohort=()",
  },
  { key: "Strict-Transport-Security", value: "max-age=63072000; includeSubDomains; preload" },
  { key: "Content-Security-Policy", value: cspHeader },
]

const nextConfig = {
  // The standalone output is what the production Dockerfile copies into the
  // runtime image — see Dockerfile.frontend.
  output: "standalone",
  poweredByHeader: false,
  reactStrictMode: true,

  images: {
    remotePatterns: [{ protocol: "https", hostname: "**" }],
  },

  async rewrites() {
    // In docker-compose the backend is reachable as `backend:8000`. For local
    // `next dev` outside docker, set NEXT_PUBLIC_BACKEND_HOST.
    const backend = process.env.NEXT_PUBLIC_BACKEND_HOST || "http://backend:8000"
    return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }]
  },

  async headers() {
    return [{ source: "/(.*)", headers: securityHeaders }]
  },
}

export default withBundleAnalyzer(withNextIntl(nextConfig))
