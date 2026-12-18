# One-line addition for vercel/ai

When opening the docs PR (only after Don's OK), add this bullet at the end of the community providers list in:

`content/docs/02-foundations/02-providers-and-models.mdx`

(currently the last item is Upstash AgentKit, as of the `main` tree fetched on 2026-11-25)

```md
- [Idemcore Provider](/providers/community-providers/idemcore) (`@idemcore/ai-sdk-provider`)
```

Do not add a card to `apps/docs/components/docs/model-cards.tsx`. That `CommunityModelCards` grid is a short curated set (Ollama, Anthropic Vertex, Portkey, Cloudflare Workers AI, plus "Write your own"). Recent community-provider PRs only add the MDX page and this list bullet.

The new page itself should go at:

`content/providers/05-community-providers/60-idemcore.mdx`

(The folder was renamed from `03-community-providers`. `56` is unused, but recent PRs append the next number; `59` is Upstash AgentKit, so `60` is the natural next filename. The public URL slug is the unnumbered name: `/providers/community-providers/idemcore`.)
