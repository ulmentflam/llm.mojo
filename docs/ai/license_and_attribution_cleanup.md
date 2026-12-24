# License and attribution cleanup

Directed by Evan Owen on 2026-12-24.

## Requested change

Keep the MIT permission and warranty terms, add the No Claude restriction in
`LICENSE`, and name the modified license accurately in the README. Remove
provider-specific contributor names and co-author trailers from main's history.
The owner explicitly authorized rewriting history and force-pushing main.

## Method

The license change was prepared from `origin/main` in a separate worktree.
Attribution cleanup used git-filter-repo in an isolated clone. Markdown credits
were generalized to AI assistance, retaining the human director, roles, technical
findings, and measurements. Matching co-author trailers were removed from commit
messages. Human author and committer identities and dates were retained.

Functional environment-variable names and historical scratch-file paths remain
as technical references. The restriction and its README link retain the product
name so readers can identify what the license prohibits.

## Verification

The license change passed `make lint`, including its normal pre-commit hook.
A separate audit compared all 703 original commits with their rewritten
counterparts. Each pair retained identical human author and committer metadata;
every changed path was first-party Markdown. Code, third-party files, and license
files were unchanged by the attribution rewrite. No matching co-author trailers
remained in the rewritten history. `git diff --check` passed.

Existing commit IDs quoted inside reports were preserved as historical evidence.
They identify the original history; rewritten commits have new IDs. Other remote
branches and existing clones retain their own histories.

## Canonical license and public rationale

The owner subsequently confirmed the published MIT + NO CLAUDE License
(MITNC-1.0). It replaces the intermediate custom wording. The source is the
[frozen upstream license](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE),
Git blob `52c7eee9b8e8f71d992f3824ba33809580a2261d`, with only the copyright
holder changed from The Shop to Evan Owen. This is a source-available license;
Section 2(c) preserves independent users' choice of tools. Third-party notices
are unchanged.

The README and changelog explain the owner's opposition to Anthropic's policy,
including its effects on research, reproducibility, independent scrutiny,
smaller labs, and educational projects like this repository. The factual
description links to Anthropic's December 18 announcement; the criticism is the
project owner's position.

## Community trace-sharing investigation

The requested project appears to be [Commontraces](https://commontraces.org/),
with source at [MonliH/commontraces](https://github.com/MonliH/commontraces).
Its README, FAQ, and terms were reviewed. They describe local redaction and
explicit publication, acknowledge redaction failures, and dedicate published
contributions to CC0. That also permits Anthropic reuse. The README response
guide makes this tradeoff explicit and requires review of rights, text, and
images before any voluntary publication. At the owner's direction, community
trace contributions are the preferred response; cancelling Claude is also
listed as a way to withdraw financial support.

This investigation did not install its uploader, inspect local session logs,
upload data, or run its tests. It is a documentation review, not a security
audit or endorsement. The MITNC-1.0 license, README rationale, and changelog
update passed `make lint` and the pre-push `make check` gate before publication
at `d761149`.

## AI use statement

Written with AI assistance (Codex), directed by Evan Owen.
