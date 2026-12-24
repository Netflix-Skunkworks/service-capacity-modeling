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

## What am I trying to do?

Open with one practical question in a blockquote (`> ...`), followed by two to three plain
sentences stating what stays unchanged and what is added.

## Why did I do it this way?

Focused `###` subsections (sentence-case headings) covering the public interface (exact code
signatures with file paths), key design choices, what was intentionally left out, failure
behavior, and compatibility. Specify exact bounds, defaults, and tie-breakers for every parameter
you name.

## How would I use the new code?

A short runnable code snippet plus an abbreviated example output (JSON or return value) showing
what callers pass in and get back.

## Verification

Concrete unit, integration, and baseline/regression checks proving the change is correct.
````

## Writing rules

- Document the proposed or current design directly. Do not narrate how the design evolved or write
  "no longer exists", "used to", or "was replaced".
- State compatibility only relative to the last released behavior.
- Use active voice, present tense, and direct, short declarative sentences. Keep specs concise
  (target 60 to 120 lines).
- Do not use em dashes (`—`), `"not just X, but Y"`, `"it's not about X"`, `"Additionally,"`,
  `"Furthermore,"`, `"Moreover,"`, `"In summary,"`, or hype words (`unlock`, `seamless`, `robust`,
  `elevate`, `game-changing`).

## Status lifecycle

- `draft`: Proposed or under review; design can still change.
- `accepted`: Reviewed and shipped. Promote only when explicitly asked, after rewriting to match
  what shipped and removing any open questions or unchecked tasks.
- `obsoleted by <spec>`: Replaced by a newer accepted specification.
