# api/scripts

`revisions.py` here is the **baked copy** for the API image (Dockerfile COPYs it to
`/app/scripts/revisions.py`; `integrations/` is dockerignored so the canonical
skill path cannot be COPYed directly).

Canonical source: `integrations/skills/docx/scripts/revisions.py` (the docx skill).
**Never edit this copy directly** — edit the canonical file, re-copy it here, and
re-upload it to the docx skill. The guard test in
`packages/api/src/files/revisions.spec.ts` fails if the two copies diverge.
