# Hugging Face model license rollout

Directed by Evan Owen on 2026-12-29.

## Problem and requested result

The project had adopted MIT + NO CLAUDE (MITNC-1.0), but seven public model
cards still declared `license: odc-by` and had no license file. The owner
requested the same license for his model weights, alongside a DeClaude link in
the README response guide. This public report covers those seven public models.

## Changes

All seven public model repositories received the project's full `LICENSE` and:

```yaml
license: other
license_name: mitnc-1.0
license_link: LICENSE
```

The source license matched the frozen upstream MITNC-1.0 Git blob
`52c7eee9b8e8f71d992f3824ba33809580a2261d` after normalizing only the copyright
holder from Evan Owen to The Shop. No license clauses were altered.

The seven public cards now explicitly license the original weights and training
artifacts under MITNC-1.0. FineWeb and third-party tokenizer terms remain
separate. The Muon card's stale ODC-BY weights / MIT code statement was replaced;
its provider-specific historical AI credit was generalized consistently with
the earlier attribution cleanup. Other training and evaluation content stayed
intact.

The local README links DeClaude from the cancellation step and states that the
published original model weights use MITNC-1.0. The changelog records the rollout.
`scripts/write_model_card.py` also emits the new metadata, licensing section,
and adjacent copy of `LICENSE`, so regenerated cards preserve the same terms.

## Published public commits

| Model | License update |
|---|---|
| `gpt2-124m-fineweb-mojo` | [df03c02](https://huggingface.co/ulmentflam/gpt2-124m-fineweb-mojo/commit/df03c02c1ef504aa5636a6762deff849930ab80d) |
| `gpt2-774m-fineweb-mojo` | [9039446](https://huggingface.co/ulmentflam/gpt2-774m-fineweb-mojo/commit/903944640a1639ec9dbdcc7d96d27bb65d90623e) |
| `gpt2-124m-fineweb-fp8-mojo` | [93e70a6](https://huggingface.co/ulmentflam/gpt2-124m-fineweb-fp8-mojo/commit/93e70a6e31a1f7076ab9399f00937abca3a50c71) |
| `gpt2-774m-fineweb-fp8-mojo` | [f385e3d](https://huggingface.co/ulmentflam/gpt2-774m-fineweb-fp8-mojo/commit/f385e3da1d9fe0455aea0d9201ccdd7d04a505c1) |
| `gpt2-124m-fineweb-nvfp4-mojo` | [efc65e5](https://huggingface.co/ulmentflam/gpt2-124m-fineweb-nvfp4-mojo/commit/efc65e5abaf67de8c3e7c01b9eeca3945961ba5e) |
| `gpt2-774m-fineweb-nvfp4-mojo` | [c3ed8dc](https://huggingface.co/ulmentflam/gpt2-774m-fineweb-nvfp4-mojo/commit/c3ed8dcd289a4b06d3c687224f40960f41edbdf5) |
| `gpt2-124m-fineweb-muon-rotary-qknorm-mojo` | [1c4ba80](https://huggingface.co/ulmentflam/gpt2-124m-fineweb-muon-rotary-qknorm-mojo/commit/1c4ba80e0db497f0289fafcde979a25166355e60) |

## Verification and scope

Before publishing, file inventories, blob IDs, sizes, LFS identities, model
cards, privacy settings, and parent commits were recorded. Model-card metadata
was checked locally to ensure only the three license fields changed. Each Hub
update used one atomic commit with the recorded parent as a concurrency guard.

All seven public commits were then read back. The Hub returned the expected
custom-license metadata, and every uploaded text file matched the prepared
bytes. Every pre-existing file outside the edited cards retained its blob ID,
size, and LFS identity: all 20 public weight files were unchanged. Repository visibility
also matched the recorded state. Only license and model-card text was uploaded;
weight files were neither downloaded nor uploaded, and no inference or training
run was needed for this metadata change.

This updates the current model-repository branches. Historical revisions and
their prior license notices were not rewritten.

A make-driven check generated cards for all six recorded precision arms in
`docs/ai/v2_arm_results/`. It parsed their custom-license metadata, compared
each adjacent `LICENSE` byte-for-byte with the project license, checked that
FineWeb dataset attribution remained, and confirmed the recorded validation
loss and repository ID still appeared in the generated card. Verdict:
`model_cards result=pass arms=6`.

## AI use statement

Written with AI assistance (Codex, GPT-6), directed by Evan Owen.
