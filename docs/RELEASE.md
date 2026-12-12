# Release process

The first public release candidate is **2.0.0**. This is a major version under the project's versioning policy because native retrieval and output contracts change how results are produced and legacy pickle-backed indexes require rebuilding. Add a release date to `CITATION.cff` on the actual publication date. [Release notes](RELEASE_NOTES_V2.md) · [Readiness and owner commands](FINAL_RELEASE_READINESS_REPORT.md)

## Owner review before publication

- Confirm local checks and artifact hashes, and review the exact commit proposed for `main`.
- Open the candidate pull request and verify the hosted test matrix, research integrity, retrieval and citation validation, and dependency audit.
- Review a Docker build if shipping a Docker image. Include Docker limitations in the release if publishing source only.
- Inspect the source package and research aggregate files before attaching them. The release package preserves the synthetic audit label. Keep upstream documents, benchmark items, retained prompts, provider responses and reasoning outside the software archive.
- Tag the exact reviewed `main` commit after CI passes. Publish from a reviewed draft.
- State that the software runs its own experiments and the published IEEE paper reports survey results. The paper DOI remains in the paper citation.

## Zenodo

1. Before publishing the GitHub release, the repository owner can link GitHub to Zenodo and enable archival for this repository.
2. Review the tagged source snapshot, release metadata, software creator attribution, and software license. Handle a separate aggregate bundle with its own review if archival is desired.
3. Publish the approved GitHub release and wait for the corresponding Zenodo record. Check the version, creators, license, files, hashes, and landing-page links.
4. Use the version DOI for the exact archived version and the concept DOI for the software across versions. Update the software citation and README only after reviewing the real identifiers. Preserve the IEEE paper citation in the preferred-citation entry.

See the [Zenodo GitHub integration guide](https://help.zenodo.org/docs/github/).
