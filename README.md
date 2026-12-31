# blogposts_code

Companion code for blog posts on [iarpit.com](https://www.iarpit.com). Each top-level
folder is a self-contained project — most are interactive single-page web apps
(Vite + React) that can be run and deployed independently.

## Projects

| Project | What it is | Live app |
| --- | --- | --- |
| [`lens-craft`](lens-craft/) | **Lens Craft** — an interactive photography school in the "explorable explanations" style. 14 modules (exposure triangle, depth of field, shutter speed, ISO, composition, light, white balance, focal length, histogram, autofocus, RAW vs JPEG, editing, genre guides, sensor sizes), each with a live canvas widget you drag instead of a wall of text. | Not linked yet: lens-craft.vercel.app belongs to another site |
| [`court-craft`](court-craft/) | **Court Craft** — tennis education, same explorable-explanations approach: every concept ships with a widget you can drag, scrub, or play with. | Not linked yet: court-craft.vercel.app belongs to another site |
| [`court-legends`](court-legends/) | **Court Legends**: one full-page, sourced profile per tennis great (Rod Laver, Arthur Ashe), told set by set in the look of each player's era. Next.js + TypeScript + Tailwind. | [court-legends.vercel.app](https://court-legends.vercel.app) |
| [`how-llms-work`](how-llms-work/) | Interactive explainer of how large language models work — tokens, embeddings, attention, the transformer stack, and next-token prediction — for a mixed audience. | Not linked yet: how-llms-work.vercel.app belongs to another site |
| [`halflife`](halflife/) | **HalfLife** — interactive explainer of radiometric dating and deep time: how counting atoms tells us the Earth is 4.55 billion years old. | Not linked yet: halflife.vercel.app doesn't load |
| [`ekasutra`](ekasutra/) | **Ekasutra (One Thread)** — an immersive exploration of the universal themes connecting the Ramayana and the Mahabharata. | [ekasutra.vercel.app](https://ekasutra.vercel.app) |
| [`chidiya-udd`](chidiya-udd/) | **Chidiya Udd (Bird, Fly!)** — nostalgic pass-and-play reflex game for 2–8 players on one shared screen: raise a hand only when the called-out thing can fly. | Not linked yet: chidiya-udd.vercel.app belongs to another site |
| [`natural-pest-id`](natural-pest-id/) | Garden insect identifier that labels each creature friend, foe, or neutral. Runs fully in the browser against a local Ollama instance — no cloud API or key. | Not linked yet: natural-pest-id.vercel.app doesn't load |
| [`mythcraft`](mythcraft/) | **Mythcraft** — ten familiar claims taken apart: guess myth or fact, then read where the idea came from, three pieces of evidence, and a verdict that reacts to your guess. | Not linked yet: mythcraft.vercel.app belongs to another site |
| [`ai-ecosystem-explorer`](ai-ecosystem-explorer/) | **AI Ecosystem Explorer**: a browsable directory of AI tools and frameworks across the AI stack, from LLM providers and RAG to MCP, observability and vector databases. Next.js. | Not linked yet |
| [`transformer-3d-explorer`](transformer-3d-explorer/) | **Transformer 3D Explorer**: an interactive 3D visualization of how Transformer architectures work. | Not linked yet |
| [`mlops-roadmap-tracker`](mlops-roadmap-tracker/) | **MLOps Roadmap Tracker**: a checklist for working through an MLOps learning roadmap, saved in the browser. | Not linked yet |
| [`web-slinger-watch`](web-slinger-watch/) | **Web-Slinger Watch**: a retro-arcade city map that logs simulated hero sightings, with a radar sweep and alert banners. | Not linked yet |
| [`blog-admin-portal`](blog-admin-portal/) | **Blog Admin Portal**: React + FastAPI blog admin with a rich text editor and streamed AI writing suggestions (Ollama locally, Anthropic when hosted). | — (not a hosted demo) |
| [`unit-testing-datascience`](unit-testing-datascience/) | Python example (pytest) showing how to unit-test data-science code — preprocessing and model logic tested against the Iris dataset. | — (not a web app) |

> Live links follow the `<project>.vercel.app` pattern and still need checking against the Vercel dashboard. Rows marked "Not linked yet" have no confirmed deployment URL.

## Running a web project

All web apps follow the same pattern:

```bash
cd <project>
npm install
npm run dev
```

Most include a `vercel.json` and deploy directly to Vercel with the project's
folder set as the root directory.

## Running the Python project

```bash
cd unit-testing-datascience
pip install -r requirements.txt
pytest
```
