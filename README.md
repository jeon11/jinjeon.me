# Jin Jeon · jinjeon.me

The editable Astro site is on the astro-source branch. The master branch contains the published static files for GitHub Pages. The archive/hugo-before-astro branch keeps the previous site.

Use Node 24 and run `npm ci` followed by `npm run dev` for local changes. Run `npm run build` to generate dist. Keep public/CNAME and public/.nojekyll.

In Pages CMS, choose jeon11/jinjeon.me and the astro-source branch. Edit Homepage for the bio and contact information. Keep resume blank to hide it. Case studies are JSON in src/studies. Keep the existing filenames to preserve public URLs. Card and cardSummary are the project list copy. Use five chapters in order, with research questions after the first chapter and outcomes in the fourth. Field notes are Markdown in src/posts.

To publish from an up-to-date local checkout of astro-source with GitHub push access, run `npm ci` then `npm run build`. Check the result with `npm run preview`. Run `bash publish.sh` to copy the build into a temporary checkout of master and push a fast-forward commit. Changes on master are replaced by the built site. Do not edit the generated files there.
