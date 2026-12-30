# Project constraints

## FIRST PRINCIPLE -- GRILL ME

You should always grill me on ALL technical details and design choices rather than making guessworks or silently setting default values by yourself.

Anti-example: I asked you to redesign the artifact figures, and you silently designed the content of one or several figures without checking details like x-y axis meanings, axis ticks, legends, plot timing, colours, etc. with me.

## Dataset intake idempotency

Before `ingest_local`, `download`, or any future dataset-intake action performs provider/network work, creates an incoming workspace, reads dataset contents, moves files, or records a job, it must check for both canonical-name and canonical-URL/path conflicts. A conflict must abort the action and report the existing dataset and storage path; duplicate datasets must never be processed again. Repeat this check while holding the registry intake lock so concurrent requests cannot bypass it. New intake routes must reuse the shared service preflight rather than implementing their own duplicate handling.

This rule applies to operations using `brainctl`, NOT related to the standalone download scripts in `scripts`.

### Process lock

If a user is running a download from a url, the same process should NOT be started the same canonical-url/path nor another download with the same canonical-name again by another user.

## Registered dataset protection

NEVER remove registered neural datasets nor any field in their meta-data (e.g., `url`). 

Field update:

- If future versions add new fields to the dataset meta (SQL), it should be updated automatically for old neural dataset entries.
- If future version deprecated any field, the field values of previously registered neural datasets should be preserved in the database, but not shown to user.

## Documentation rules

For README.md, docstring, and documentations in the codebase, DONT include excessive implementation details for the public interfaces. Details should be written in docstring of the corresponding modules rather than all stacking in a public interface or `README.md`.

## Repository structure

Please place files in dedicated modules. 

NEVER stack flat files under the repository root or a module root. Create appropriate modules or submodules (or subfolders). This applies to download logs as well.

If a root / module has over 10 files, then you may need to examine whether breaking into subfolders is required. (this is not hard limit, there are situations where large number of files are required, e.g., in a data root with dozens of mat files belonging to different recordings, no appropriate partition exists)

## Dataset audit

AVOID unrestricted recursive scan of a file tree, especially those for datasets. As there can be many small files nested slowing down this progress.

## Dataset download

The scripts for individual dataset downloads in `/data2/neural-data-registry/scripts` should be kept local. Shared download configurations and settings for each provider should become a tracked file. 