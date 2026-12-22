import { defineConfig } from 'astro/config';

// Static marketing prototype: no adapter, no client framework.
// BASE_PATH is set by the GitHub Pages workflow (/riton-living-clay); locally the site serves from /.
export default defineConfig({
  site: process.env.SITE_URL || undefined,
  base: process.env.BASE_PATH || '/',
  trailingSlash: 'never',
  build: { format: 'file' },
  devToolbar: { enabled: false },
});
