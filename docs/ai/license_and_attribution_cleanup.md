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

## AI use statement

Written with AI assistance (Codex), directed by Evan Owen.
