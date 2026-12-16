# Specifications under `docs/specs`

These rules apply to specifications under `docs/specs/<year>/`, named `<YYYY>-<MM>-<slug>.md`.

Draft specifications describe proposed designs and are not authoritative for current behavior.
Accepted specifications describe reviewed, shipped designs, while code and tests remain the source
of truth.

## Template

Every specification uses this exact top-level structure:

````markdown
# Specification: <name>

```
Status: draft
Date: <Month> <YYYY>
Author(s): <human names>
```

## Problem

Three to five sentences in plain English stating what is broken or missing.

## Proposal

Brief overview followed by focused `###` subsections (sentence-case headings) covering interfaces,
failure behavior, and compatibility. Prefer tight prose paragraphs; use short tables or bullets
only when genuinely clearer, and avoid paragraph-length table cells. Specify exact behavior,
validation bounds, and tie-breakers for every parameter you name.

## Alternatives

Short bullets in the form `- <option>: <consequence>.` stating real rejected options and why.

## Verification

Concrete unit, integration, and baseline/regression checks proving the change is correct.
````

## Writing rules

- Document the proposed or current design directly. Do not narrate how the design evolved or write
  "no longer exists", "used to", or "was replaced".
- State compatibility only relative to the last released behavior.
- Use active voice, present tense, and direct words. Keep specs concise (target 60 to 110 lines).
- Do not use em dashes (`—`), `"not just X, but Y"`, `"it's not about X"`, `"Additionally,"`,
  `"Furthermore,"`, `"Moreover,"`, `"In summary,"`, or hype words (`unlock`, `seamless`, `robust`,
  `elevate`, `game-changing`).

## Status lifecycle

- `draft`: Proposed or under review; design can still change.
- `accepted`: Reviewed and shipped. Promote only when explicitly asked, after rewriting to match
  what shipped and removing any open questions or unchecked tasks.
- `obsoleted by <spec>`: Replaced by a newer accepted specification.
