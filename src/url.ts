// Root-relative path under the deploy base (GitHub Pages serves the site from /riton-living-clay/).
export const u = (p: string) => import.meta.env.BASE_URL.replace(/\/$/, '') + p;
